"""Pinned historical patch preparation; shared model forward and probability output."""

from collections import deque
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
import time
import numpy as np
import torch
import yaml
from ..compat.selected_unet import load_selected_checkpoint, file_hash
from ..config.resolver import RUNTIME_SCHEMA
from ..core import resolve_parameters
from ..data.storage import GatherStore
from ..data.split import split_dataset
from ..data.records import json_text
from ..data.loading import collate_samples
from ..models import build_model
from ..processing import Pipeline, plan_patches
from ..evaluation.components import step_target_picks
from ..evaluation.first_break_legacy import legacy_patch_values, LegacyBatchAccumulator
from ..outputs import write_predictions
from ..training.supervised import forward
from ..training.runner import atomic_save, RunResult, execution_context
from .interpretation import resolve_interpretation, reconstruct


def legacy_patch_labels(picks, ref):
    """Mask no-arrival rows; retain absolute arrivals before windowing."""
    h = ref.trace_stop - ref.trace_start
    w = ref.time_stop - ref.time_start
    selected = picks[ref.trace_start : ref.trace_stop]
    target = np.full(ref.patch_shape, -1, dtype=np.float32)
    local_picks = np.full(ref.patch_shape[0], -1, dtype=np.int64)
    labeled = selected >= 0
    window = target[:h, :w]
    times = np.arange(ref.time_start, ref.time_stop)
    window[labeled] = (times[None, :] >= selected[labeled, None]).astype(np.float32)
    inside = labeled & (selected >= ref.time_start) & (selected < ref.time_stop)
    local_picks[:h][inside] = selected[inside] - ref.time_start
    return target, local_picks


def validate_record(record, params):
    for field, meaning in [("input", "seismic_amplitude"), ("target", "first_break_step_mask")]:
        if field not in record.fields:
            raise ValueError("Historical patch evaluation requires input and target fields")
        meta = record.provenance.get("fields", {}).get(field, {})
        values = record.fields[field]
        if (
            meta.get("source_sha256") != params["source_hashes"][field]
            or meta.get("format") != "segy"
        ):
            raise ValueError("First-break source provenance differs from pinned material")
        if (
            values.dtype != np.float32
            or values.shape != record.fields["input"].shape
            or values.shape[1] != params["source_samples"]
        ):
            raise ValueError("First-break source dtype/shape differs from pinned material")
        if record.specs[field].axes != ("trace", "time") or record.specs[field].meaning != meaning:
            raise ValueError("First-break source field meaning or axes differ")
        if not np.isfinite(values).all() or (
            field in record.validity and not record.validity[field].all()
        ):
            raise ValueError("Pinned replay requires complete finite fields")
    if record.sampling.get("dt_seconds") != params["source_dt_seconds"]:
        raise ValueError("First-break source sampling differs")
    if not np.array_equal(
        record.source_indices,
        np.arange(record.source_indices[0], record.source_indices[0] + len(record.source_indices)),
    ):
        raise ValueError("First-break replay requires original contiguous trace order")


def replay_first_break(checkpoint, source, recipe, *, runtime=None):
    p = recipe["params"]
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    if rt["num_workers"] != 0 or "resume" in rt:
        raise ValueError("Historical patch replay requires num_workers=0 and no resume")
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    weights, _ = load_selected_checkpoint(checkpoint, p)
    model = build_model(p["model"])
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    manifest = split_dataset(source, p["split"])
    selected = manifest.members["test"]
    if len(manifest.sources) != 1 or manifest.sources[0].count != p["source_gathers"]:
        raise ValueError("First-break replay requires the complete original organized source")
    if [s.key.gather_id for s in selected] != p["test_gather_ids"]:
        raise ValueError("Historical first-break test membership/order differs")
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        identity = {"recipe": recipe, "source_sha256": file_hash(manifest.sources[0].path)}
        run_id = sha256(json_text(identity).encode()).hexdigest()
        manifest.save(root / "split_manifest.json")
        atomic_save(
            root / "resolved_config.yaml",
            yaml.safe_dump({"compatibility": recipe, "runtime": rt}, sort_keys=False),
        )
        pipeline = Pipeline(
            [
                {
                    "id": "clip",
                    "name": "clip_symmetric",
                    "params": {
                        "state_source": "input",
                        "apply_to": ["input"],
                        "percentile": p["clip_percentile"],
                    },
                },
                {"id": "scale", "name": "normalize", "params": p["normalization"]},
                {"id": "patches", "name": "patchify", "params": p["patch"]},
            ]
        )
        cfg = {
            "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
            "model_output": p.get("model_output", {"name": "tensor", "params": {}}),
            "task": {"output_meaning": "first_break_probability"},
            "inference": {
                "interpretation": {
                    "name": "first_break",
                    "params": {"input_domain": "logits", "threshold": p["threshold"]},
                }
            },
        }
        component, params = resolve_interpretation(cfg["inference"])
        interpretation = component.implementation(params)
        metrics = LegacyBatchAccumulator()
        pending = deque()
        sample_ids = []
        with GatherStore(source) as store:

            def batches():
                views, targets, picks = [], [], []
                for item in selected:
                    record = store.read(item.key)
                    validate_record(record, p)
                    absolute, valid, _ = step_target_picks(record.fields["target"])
                    absolute = np.where(valid, absolute, -1).astype(np.int64)
                    refs = plan_patches(record.key, record.fields["input"].shape, p["patch"])
                    pending.append((record, len(refs)))
                    prepared = pipeline.prepare_gather(record, stage="predict")
                    for ref in refs:
                        views.append(pipeline.prepare_sample(prepared, ref, stage="predict"))
                        target, pick = legacy_patch_labels(absolute, ref)
                        targets.append(target)
                        picks.append(pick)
                        sample_ids.append(ref.sample_id)
                        if len(views) == p["batch_size"]:
                            yield collate_samples(views), np.stack(targets), np.stack(picks)
                            views, targets, picks = [], [], []
                if views:
                    yield collate_samples(views), np.stack(targets), np.stack(picks)

            def predictions():
                current = None
                chunks = []
                with torch.no_grad():
                    for batch, targets, picks in batches():
                        output, _ = forward(model, batch, cfg, device)
                        logits = output.primary
                        values = legacy_patch_values(
                            logits,
                            torch.from_numpy(targets[:, None]).to(device),
                            torch.from_numpy(picks).to(device),
                            sides=output.auxiliary.get("sides"),
                            side_weight=p.get("legacy_side_weight", 0.0),
                        )
                        metrics.add(values, len(batch.views))
                        arrays = logits.detach().cpu().numpy()[:, 0]
                        for array, view in zip(arrays, batch.views):
                            if current is None:
                                current, remaining = pending.popleft()
                            if view.ref.key != current.key:
                                raise ValueError("Historical patch order changed")
                            chunks.append((array[None], (view,)))
                            remaining -= 1
                            if remaining == 0:
                                yield reconstruct(current, chunks, pipeline, cfg, interpretation)
                                current, chunks = None, []
                if current is not None or pending:
                    raise ValueError("Historical replay did not complete all receiver segments")

            output = write_predictions(
                root / "predictions.h5", predictions(), run={"run_id": run_id, **identity}
            )
        if len(sample_ids) != p["test_patches"]:
            raise ValueError("Historical patch count differs")
        summary = {
            "test": metrics.summary(),
            "n_test_patches": len(sample_ids),
            "best_epoch": p["checkpoint_epoch"],
            "input_source": "configured_heldout_split",
            "metric_protocol": p["metric_protocol"],
        }
        atomic_save(root / "metrics_summary.json", json_text(summary))
        receipt = {
            "run_id": run_id,
            **identity,
            "gathers": len(selected),
            "patches": len(sample_ids),
            "sample_ids": sample_ids,
            "device": str(device),
            "executed_batch_size": p["batch_size"],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "wall_seconds": time.perf_counter() - started,
        }
        atomic_save(root / "receipt.json", json_text(receipt))
        result = RunResult(
            run_id,
            str(root),
            "success",
            {
                "predictions": output.path,
                "metrics": str(root / "metrics_summary.json"),
                "receipt": str(root / "receipt.json"),
            },
            execution=execution_context(device),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
