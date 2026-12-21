"""Selected artifact replay through shared source, processing, model and output components."""

from dataclasses import asdict, replace
from collections import deque
from hashlib import sha256
from pathlib import Path
import csv
import platform
import resource
import time
import numpy as np
import torch
import yaml
from ..compat.selected_unet import resolve_replay, load_selected_checkpoint, file_hash
from ..config.resolver import RUNTIME_SCHEMA
from ..core import resolve_parameters
from ..data.storage import GatherStore
from ..data.split import split_dataset
from ..data.records import FieldSpec, json_text
from ..data.loading import collate_samples
from ..models import build_model
from ..processing import Pipeline, plan_patches, extract_patch, OverlapAccumulator
from ..processing.synthetic import normalized_gaussian_sequence
from ..processing._kernels import denormalize
from ..outputs import PredictionRecord, write_predictions
from ..outputs.figures import plot_gather
from ..evaluation.replay import evaluate_replay
from ..training.runner import atomic_save, RunResult, execution_context
from .waveform import forward_waveform_batches


def _forward_replay_gathers(
    model, sequence, pipeline, params, config, device, *, sample_transform=None
):
    """Stream bounded cross-gather batches while retaining ordered restoration state."""
    pending = deque()

    def batches():
        samples = []
        for record, noisy, reference, state in sequence:
            refs = plan_patches(record.key, noisy.shape, params["patch"])
            prepared = replace(
                record,
                fields={"input": noisy},
                specs={"input": FieldSpec(("trace", "time"), "observed")},
                validity={},
            )
            view = pipeline.prepare_gather(prepared, stage="predict")
            pending.append((record, noisy, reference, state, refs))
            for ref in refs:
                sample = pipeline.prepare_sample(view, ref, stage="predict")
                if sample_transform is not None:
                    sample = sample_transform(sample)
                samples.append(sample)
                if len(samples) == params["batch_size"]:
                    yield collate_samples(samples)
                    samples = []
            if params.get("batch_population") != "ordered_test_patches" and samples:
                yield collate_samples(samples)
                samples = []
        if samples:
            yield collate_samples(samples)

    current = None
    for arrays, views in forward_waveform_batches(model, batches(), config, device):
        for array, view in zip(arrays, views):
            if current is None:
                current = pending.popleft()
                record, noisy, reference, state, refs = current
                fusion = OverlapAccumulator(
                    record.key, noisy.shape, dtype=params["accumulator_dtype"]
                )
                index = 0
            if view.ref != refs[index]:
                raise ValueError("Replay batch changed patch identity or order")
            if params.get("patch_restore_field") is not None:
                array = pipeline.restore(array, view, field=params["patch_restore_field"])
            fusion.add(array, view.ref)
            index += 1
            if index == len(refs):
                predicted, coverage, _ = fusion.finish()
                yield (*current, predicted, coverage)
                current = None
    if current is not None or pending:
        raise ValueError("Replay forwarding did not complete every prepared gather")


def replay_selected(checkpoint, source, compatibility, *, runtime=None):
    recipe = resolve_replay(compatibility)
    p = recipe["params"]
    if p.get("preparation") == "first_break_legacy_patches":
        from .first_break_replay import replay_first_break

        return replay_first_break(checkpoint, source, recipe, runtime=runtime)
    if p.get("preparation") == "external_masked_patches":
        from .interpolation_replay import replay_interpolation

        return replay_interpolation(checkpoint, source, recipe, runtime=runtime)
    if p.get("preparation") == "paired_loaded_source":
        from .paired_replay import replay_paired

        return replay_paired(checkpoint, source, recipe, runtime=runtime)
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    if rt["num_workers"] != 0 or "resume" in rt:
        raise ValueError(
            "Ordered historical preparation runs in one process; use num_workers=0 and omit resume"
        )
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; choose cpu or configure a CUDA PyTorch environment")
    weights, embedded = load_selected_checkpoint(checkpoint, p)
    model = build_model(p["model"])
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        manifest = split_dataset(source, p["split"])
        selected = manifest.members["test"]
        if len(manifest.sources) != 1 or manifest.sources[0].count != p["source_gathers"]:
            raise ValueError("Replay requires the complete single imported SEG45 source")
        expected = list(range(p["test_start_gather"], p["test_start_gather"] + p["test_gathers"]))
        if [s.key.gather_id for s in selected] != expected:
            raise ValueError(
                "Historical test membership/order differs; import complete fixed 201-trace blocks with ffid"
            )
        manifest.save(root / "split_manifest.json")
        config = {
            "format": "seismic-next-replay",
            "schema_version": 1,
            "compatibility": recipe,
            "runtime": rt,
        }
        atomic_save(root / "resolved_config.yaml", yaml.safe_dump(config, sort_keys=False))
        source_hashes = [file_hash(ref.path) for ref in manifest.sources]
        identity = {
            "recipe": recipe,
            "checkpoint_sha256": p["checkpoint_sha256"],
            "sources": source_hashes,
            "test_keys": [asdict(s.key) for s in selected],
        }
        run_id = sha256(json_text(identity).encode()).hexdigest()
        scalar_cfg = {
            "model_input": p.get(
                "model_input", {"name": "field_mapping", "params": {"fields": {"x": "input"}}}
            ),
            "model_output": {"name": "tensor", "params": {}},
        }
        pipeline = Pipeline([{"id": "patches", "name": "patchify", "params": p["patch"]}])
        shape = (len(selected), *p["gather_shape"])
        # Only this explicitly bounded test population is retained for historical
        # whole-test frequency-band estimation. The 1809-gather source is streamed.
        inputs = np.empty(shape, dtype=np.float32)
        references = np.empty_like(inputs)
        predictions = np.empty_like(inputs)
        scales = []
        figures = []
        sample_ids = []
        with GatherStore(source) as store:

            def selected_records():
                for sample in selected:
                    record = store.read(sample.key)
                    meta = record.provenance.get("fields", {}).get(p["source_field"], {})
                    if (
                        meta.get("source_sha256") != p["source_sha256"]
                        or meta.get("format") != "segy"
                    ):
                        raise ValueError(
                            "Source provenance differs from the characterized SEG45 artifact"
                        )
                    if (
                        record.fields[p["source_field"]].shape != tuple(p["gather_shape"])
                        or record.specs[p["source_field"]].meaning != "clean"
                    ):
                        raise ValueError(
                            "Historical preparation requires the original clean trace/time field"
                        )
                    if record.sampling.get("dt_seconds") != p["source_dt_seconds"]:
                        raise ValueError(
                            "Source dt differs; do not replace measured metadata with legacy metric dt"
                        )
                    if not np.all(record.headers["ffid"] == p["test_ffid"]):
                        raise ValueError("Historical FFID selection differs")
                    first = sample.key.gather_id * p["gather_shape"][0]
                    if not np.array_equal(
                        record.source_indices, np.arange(first, first + p["gather_shape"][0])
                    ):
                        raise ValueError("Historical source trace positions/order differ")
                    yield record

            sequence = normalized_gaussian_sequence(
                selected_records(),
                field=p["source_field"],
                method=p["normalization"]["method"],
                epsilon=p["normalization"]["epsilon"],
                snr_db=p["noise"]["snr_db"],
                seed=p["noise"]["seed"],
            )

            def result_records():
                forwarded = _forward_replay_gathers(
                    model, sequence, pipeline, p, scalar_cfg, device
                )
                for index, (
                    record,
                    noisy,
                    reference,
                    state,
                    refs,
                    predicted,
                    coverage,
                ) in enumerate(forwarded):
                    if not coverage.all():
                        raise ValueError("Historical replay requires full gather coverage")
                    # Old metrics are at the post-overlap point for input/label too.
                    for original, destination in ((noisy, inputs), (reference, references)):
                        acc = OverlapAccumulator(
                            record.key, noisy.shape, dtype=p["accumulator_dtype"]
                        )
                        for ref in refs:
                            acc.add(extract_patch(original, ref)[0], ref)
                        destination[index] = acc.finish()[0]
                    predictions[index] = predicted
                    restored = denormalize(
                        predicted,
                        state,
                        mode=p["normalization"]["method"],
                        per="shot",
                        epsilon=p["normalization"]["epsilon"],
                    )
                    scales.append({"source_key": asdict(record.key), "stats": state})
                    sample_ids.extend(ref.sample_id for ref in refs)
                    if index < p["max_figures"]:
                        path = root / f"gather_{record.key.gather_id:05d}.png"
                        plot_gather(
                            path,
                            inputs[index],
                            predicted,
                            sampling=record.sampling,
                            target=references[index],
                        )
                        figures.append(str(path))
                    if index % 20 == 0 or index + 1 == len(selected):
                        print(f"Replay gathers {index + 1}/{len(selected)}", flush=True)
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
                            "reference_normalization": state,
                            "metric_domain": p["metric_domain"],
                            "legacy_evaluation_dt": p["legacy_evaluation_dt"],
                        },
                    )

            result_ref = write_predictions(
                root / "predictions.h5", result_records(), run={"run_id": run_id, **identity}
            )
        summary, rows = evaluate_replay(
            inputs,
            predictions,
            references,
            metrics=p["metrics"],
            metric_params=p["metric_params"],
            binned_params=p["binned_params"],
            dt=p["legacy_evaluation_dt"],
        )
        summary.update(
            noise_kind=p["noise"]["kind"],
            snr_db=p["noise"]["snr_db"],
            input_source="volume_with_synthetic_noise",
        )
        atomic_save(root / "metrics_summary.json", json_text(summary))
        with (root / "metrics_per_shot.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        atomic_save(
            root / "preparation_state.json",
            json_text(
                {
                    "scales": scales,
                    "sample_ids": sample_ids,
                    "population": "selected_test_in_source_order",
                    "seed": p["noise"]["seed"],
                }
            ),
        )
        receipt = {
            "run_id": run_id,
            **identity,
            "device": str(device),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "gathers": len(selected),
            "patches": len(sample_ids),
            "metric_elements": int(references.size),
            "wall_seconds": time.perf_counter() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "legacy_epoch": p.get("checkpoint_epoch", 199),
            "original_batch_size": embedded["inference"]["batch_size"],
            "executed_batch_size": p["batch_size"],
            "scope": "Selected historical protocol; reference-derived synthetic preparation is not new input-only preprocessing; frozen waveform arrays unavailable",
        }
        atomic_save(root / "receipt.json", json_text(receipt))
        result = RunResult(
            run_id,
            str(root),
            "success",
            {
                "predictions": result_ref.path,
                "metrics": str(root / "metrics_summary.json"),
                "per_shot": str(root / "metrics_per_shot.csv"),
                "receipt": str(root / "receipt.json"),
                "figures": figures,
            },
            execution=execution_context(device),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
