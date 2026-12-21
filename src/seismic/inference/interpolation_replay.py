"""Pinned external interpolation orchestration using shared patch processing and forwarding."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import csv
import io
import platform
import time
import numpy as np
import torch
import yaml
from ..compat.selected_unet import load_selected_checkpoint, file_hash
from ..config.resolver import RUNTIME_SCHEMA
from ..core import resolve_parameters
from ..data.storage import GatherStore
from ..data.records import json_text
from ..models import build_model
from ..processing import Pipeline
from ..processing._kernels import (
    spherical_divergence_correction,
    inverse_spherical_divergence_correction,
    mask_traces,
)
from ..evaluation._legacy_metrics import compute_shot_metrics, compute_binned_metrics
from ..outputs import PredictionRecord, write_predictions
from ..training.runner import atomic_save, RunResult, execution_context
from .replay import _forward_replay_gathers


def validate_external_record(record, params):
    field = params["source_field"]
    meta = record.provenance.get("fields", {}).get(field, {})
    x = record.fields[field]
    if meta.get("format") != "segy" or meta.get("source_sha256") != params["source_sha256"]:
        raise ValueError("External interpolation source identity differs")
    if (
        x.shape != tuple(params["gather_shape"])
        or x.dtype != np.float64
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected exact finite IBM-decoded float64 trace/time source")
    if record.specs[field].axes != ("trace", "time") or record.specs[field].meaning != "clean":
        raise ValueError("External replay requires an explicit clean trace/time reference")
    if field in record.validity and not record.validity[field].all():
        raise ValueError("External replay requires complete reference validity")
    if record.sampling.get("dt_seconds") != params["source_dt_seconds"]:
        raise ValueError("Measured source sampling differs; do not replace it with legacy gain dt")
    i = record.key.gather_id
    if not np.all(record.headers["ffid"] == params["ffid_blocks"][i // params["gathers_per_ffid"]]):
        raise ValueError("External replay FFID/order differs")
    h = params["gather_shape"][0]
    if not np.array_equal(record.source_indices, np.arange(i * h, (i + 1) * h)):
        raise ValueError("External replay trace positions differ")


def external_sequence(store, params):
    for key in store.keys:
        record = store.read(key)
        validate_external_record(record, params)
        reference = spherical_divergence_correction(
            record.fields[params["source_field"]].astype(np.float32), **params["gain"]
        )
        normalization = params.get("input_normalization")
        if normalization is not None:
            reference /= np.float32(
                max(normalization["expected_max_abs"], normalization["epsilon"])
            )
        masking = {k: v for k, v in params["mask"].items() if k != "seed"}
        masked, missing = mask_traces(
            reference, rng=np.random.default_rng(params["mask"]["seed"]), **masking
        )
        yield record, masked, reference, {"missing_trace_indices": np.flatnonzero(missing).tolist()}


def restore_prediction(prediction, params):
    """Undo the optional global scaling in the original replay dtype before gain inversion."""
    normalization = params.get("input_normalization")
    if normalization is not None:
        prediction = prediction * np.float32(
            max(normalization["expected_max_abs"], normalization["epsilon"])
        )
    return inverse_spherical_divergence_correction(prediction, **params["gain"])


def interpolation_pipeline(params):
    steps = [{"id": "windows", "name": "patchify", "params": params["patch"]}]
    if params["patch_normalization"] is not None:
        steps.append({"id": "scale", "name": "normalize", "params": params["patch_normalization"]})
    return Pipeline(steps)


def prepare_observation_sample(sample, params):
    """Retain the explicit legacy post-normalization trace mask rule, when selected."""
    rule = params.get("observation_mask")
    if rule is None:
        return sample
    if rule["rule"] != "normalized_patch_trace_max_abs":
        raise ValueError("Unknown historical observation mask rule")
    x = sample.fields[rule["source"]]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Historical observation mask requires finite scalar trace/time patches")
    observed = (np.abs(x).max(axis=-1, keepdims=True) > rule["threshold"]).astype(np.float32)
    observed = np.broadcast_to(observed, x.shape).copy()
    if rule["output"] in sample.fields:
        raise ValueError("Historical observation mask cannot overwrite an existing field")
    return replace(sample, fields={**sample.fields, rule["output"]: observed})


def replay_interpolation(checkpoint, source, recipe, *, runtime=None):
    p = recipe["params"]
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    if rt["num_workers"] != 0 or "resume" in rt:
        raise ValueError("Pinned external replay requires num_workers=0 and no resume")
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; configure CUDA PyTorch or choose cpu")
    weights, _ = load_selected_checkpoint(checkpoint, p)
    model = build_model(p["model"])
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    del weights
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        with GatherStore(source) as store:
            if (
                len(store.refs) != 1
                or len(store.keys) != p["source_gathers"]
                or [k.gather_id for k in store.keys] != list(range(p["source_gathers"]))
            ):
                raise ValueError(
                    "Replay requires the complete independent source in original order"
                )
            identity = {
                "recipe": recipe,
                "source_sha256": file_hash(store.refs[0].path),
                "test_keys": [asdict(k) for k in store.keys],
            }
            run_id = sha256(json_text(identity).encode()).hexdigest()
            atomic_save(
                root / "resolved_config.yaml",
                yaml.safe_dump({"compatibility": recipe, "runtime": rt}, sort_keys=False),
            )
            atomic_save(root / "test_members.json", json_text(identity["test_keys"]))
            pipeline = interpolation_pipeline(p)
            cfg = {
                "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
                "model_output": {"name": "tensor", "params": {}},
            }
            for key in ("model_input", "model_output"):
                if key in p:
                    cfg[key] = p[key]
            shape = (len(store.keys), *p["gather_shape"])
            references, predictions = [np.empty(shape, np.float32) for _ in range(2)]
            sample_ids = []
            mask_indices = []

            def results():
                sequence = external_sequence(store, p)
                for i, (record, masked, reference, state, refs, prediction, coverage) in enumerate(
                    _forward_replay_gathers(
                        model,
                        sequence,
                        pipeline,
                        p,
                        cfg,
                        device,
                        sample_transform=lambda sample: prepare_observation_sample(sample, p),
                    )
                ):
                    if not coverage.all() or not np.isfinite(prediction).all():
                        raise ValueError("Replay requires complete finite reconstruction")
                    references[i] = reference
                    predictions[i] = prediction
                    sample_ids.extend(ref.sample_id for ref in refs)
                    mask_indices.append(state["missing_trace_indices"])
                    restored = restore_prediction(prediction, p)
                    if i % 200 == 0 or i + 1 == len(store.keys):
                        print(f"External replay gathers {i + 1}/{len(store.keys)}", flush=True)
                    yield PredictionRecord(
                        record.key,
                        record.source_indices,
                        restored,
                        "clean",
                        "original_amplitude",
                        coverage,
                        coverage.copy(),
                        record.sampling,
                        {
                            "protocol": recipe["name"],
                            "checkpoint_sha256": p["checkpoint_sha256"],
                            "gain": p["gain"],
                            "missing_trace_indices": state["missing_trace_indices"],
                            "observed_output": p["output_observed"],
                            "metric_domain": p["metric_domain"],
                        },
                    )

            output = write_predictions(
                root / "predictions.h5", results(), run={"run_id": run_id, **identity}
            )
        scale = float(np.abs(references).max())
        if scale != p["metric_normalization"]["expected_max_abs"]:
            raise ValueError("Historical evaluation reference scale differs")
        for values in [references, predictions]:
            values /= np.float32(max(scale, p["metric_normalization"]["epsilon"]))
        per, summary = compute_shot_metrics(
            predictions, references, p["metrics"], **p["metric_params"]
        )
        summary.update(
            compute_binned_metrics(predictions, references, p["gain"]["dt"], **p["binned_params"])
        )
        rows = [
            {"shot_idx": i, **{k: float(v[i]) for k, v in per.items()}}
            for i in range(len(references))
        ]
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_save(root / "metrics_per_shot.csv", text.getvalue())
        atomic_save(root / "metrics_summary.json", json_text(summary))
        atomic_save(
            root / "preparation_state.json",
            json_text(
                {
                    "metric_max_abs": scale,
                    "metric_fit_population": "complete_external_reference",
                    "missing_trace_indices": mask_indices,
                    "patch_normalization": p["patch_normalization"],
                    **(
                        {"input_normalization": p["input_normalization"]}
                        if "input_normalization" in p
                        else {}
                    ),
                    **(
                        {"observation_mask": p["observation_mask"]}
                        if "observation_mask" in p
                        else {}
                    ),
                }
            ),
        )
        receipt = {
            "run_id": run_id,
            **identity,
            "gathers": len(rows),
            "patches": len(sample_ids),
            "sample_ids": sample_ids,
            "legacy_epoch": p["checkpoint_epoch"],
            "executed_batch_size": p["batch_size"],
            "device": str(device),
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
                "metrics_per_shot": str(root / "metrics_per_shot.csv"),
                "receipt": str(root / "receipt.json"),
            },
            execution=execution_context(device),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
