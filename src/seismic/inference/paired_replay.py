"""Bounded paired-source historical orchestration using shared forward and fusion."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import csv
import platform
import time
from tempfile import TemporaryDirectory
import numpy as np
import torch
import yaml
from ..compat.selected_unet import load_selected_checkpoint, file_hash
from ..config.resolver import RUNTIME_SCHEMA
from ..core import resolve_parameters
from ..data.storage import GatherStore
from ..data.split import split_dataset
from ..data.records import json_text
from ..models import build_model
from ..processing import Pipeline
from ..processing import OverlapAccumulator, extract_patch
from ..processing._kernels import normalize, denormalize
from ..outputs import PredictionRecord, write_predictions
from ..evaluation.paired_replay import evaluate_paired_replay
from ..training.runner import atomic_save, RunResult, execution_context
from .replay import _forward_replay_gathers


def validate_paired_record(record, params):
    for role, field in params["source_fields"].items():
        meta = record.provenance.get("fields", {}).get(field, {})
        if (
            meta.get("source_sha256") != params["source_hashes"][field]
            or meta.get("format") != "segy"
        ):
            raise ValueError("Paired source provenance differs from the pinned SEG-Y bytes")
        array = record.fields[field]
        if (
            array.shape != tuple(params["gather_shape"])
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError("Paired replay requires complete finite float32 trace/time fields")
        if field in record.validity and not record.validity[field].all():
            raise ValueError("Paired replay requires complete field validity")
        if record.specs[field].axes != ("trace", "time"):
            raise ValueError("Paired replay requires explicit trace/time axes")
        if (
            record.specs[field].meaning
            != {"input": "observed", "noise": "noise", "clean": "clean"}[role]
        ):
            raise ValueError(
                "Paired field meaning differs; map explicit observed/noise/clean fields"
            )
    if record.sampling.get("dt_seconds") != params["source_dt_seconds"]:
        raise ValueError("Paired source sampling differs from the recorded dt")
    first = record.key.gather_id * params["gather_shape"][0]
    if not np.array_equal(
        record.source_indices, np.arange(first, first + params["gather_shape"][0])
    ):
        raise ValueError("Paired trace positions/order differ")
    if "receiver_coordinates_sha256" in params:
        for name in ("receiver_x", "receiver_y"):
            if not np.all(record.headers[name] == record.headers[name][0]):
                raise ValueError("Pinned common-receiver identity differs")
        if not np.array_equal(record.headers["ffid"], np.arange(*params["source_ffid_range"])):
            raise ValueError("Pinned source order within receiver gather differs")


def fit_paired_state(store, params, *, work_dir=None):
    """Retain full float32 reduction order for the selected loaded-source protocol."""
    norm = params["normalization"]
    method = norm["method"]
    if norm["scope"] == "gather":
        states, coordinates = [], []
        for key in store.keys:
            record = store.read(key)
            validate_paired_record(record, params)
            _, state = normalize(
                record.fields[params["source_fields"]["input"]],
                mode=method,
                per="global",
                epsilon=norm["epsilon"],
            )
            states.append(state)
            if "receiver_coordinates_sha256" in params:
                coordinates.append(
                    [int(record.headers[n][0]) for n in ("receiver_x", "receiver_y")]
                )
        if (
            coordinates
            and sha256(np.asarray(coordinates, dtype="<i8").tobytes()).hexdigest()
            != params["receiver_coordinates_sha256"]
        ):
            raise ValueError("Ordered receiver coordinates differ from the pinned source")
        return states
    if method not in {"max_abs", "mean_std"}:
        raise ValueError("Paired replay only supports pinned max_abs or mean_std state")
    with TemporaryDirectory(prefix="paired-state-", dir=work_dir) as temporary:
        volume = None
        if method == "mean_std":
            volume = np.memmap(
                Path(temporary) / "input.f32",
                mode="w+",
                dtype=np.float32,
                shape=(len(store.keys), *params["gather_shape"]),
            )
        scale = 0.0
        try:
            for i, key in enumerate(store.keys):
                record = store.read(key)
                validate_paired_record(record, params)
                values = record.fields[params["source_fields"]["input"]]
                if volume is not None:
                    volume[i] = values
                else:
                    scale = max(scale, float(np.abs(values).max()))
            state = (
                {"mean": float(volume.mean()), "std": float(volume.std())}
                if volume is not None
                else {"max_abs": scale}
            )
        finally:
            if volume is not None:
                volume._mmap.close()
    expected = norm.get("expected_stats", {"max_abs": norm.get("expected_max_abs")})
    if state != expected:
        raise ValueError("Loaded-source normalization state differs from the historical artifact")
    return state


def paired_sequence(store, selected, params, scale):
    for i, sample in enumerate(selected):
        stats = (
            scale[sample.key.gather_id]
            if isinstance(scale, list)
            else scale
            if isinstance(scale, dict)
            else {"max_abs": scale}
        )
        record = store.read(sample.key)
        validate_paired_record(record, params)
        if "source_ffid_range" not in params:
            ffid = params["test_ffids"][i] if "test_ffids" in params else params["test_ffid"]
            if not np.all(record.headers["ffid"] == ffid):
                raise ValueError("Paired test FFID differs")
        normalized = {}
        for role, field in params["source_fields"].items():
            normalized[role], _ = normalize(
                record.fields[field],
                mode=params["normalization"]["method"],
                per="global",
                override_stats=stats,
                epsilon=params["normalization"]["epsilon"],
            )
        reference = (
            normalized["clean"]
            if "clean" in normalized
            else normalized["input"] - normalized["noise"]
        )
        yield record, normalized["input"], reference, stats


def restore_paired_clean(clean, stats, params):
    """Legacy affine input/noise subtraction cancels the translation."""
    inverse = params.get("clean_inverse", "affine")
    mode = params["normalization"]["method"]
    if inverse == "difference" and mode == "mean_std":
        return clean * np.maximum(
            np.float32(stats["std"]), np.float32(params["normalization"]["epsilon"])
        )
    if inverse not in {"affine", "difference"}:
        raise ValueError("Unknown paired clean inverse")
    return denormalize(
        clean, stats, mode=mode, per="global", epsilon=params["normalization"]["epsilon"]
    )


def replay_paired(checkpoint, source, recipe, *, runtime=None):
    p = recipe["params"]
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    if rt["num_workers"] != 0 or "resume" in rt:
        raise ValueError("Paired replay requires num_workers=0 and no resume")
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; configure CUDA PyTorch or choose cpu")
    weights, _ = load_selected_checkpoint(checkpoint, p)
    model = build_model(p["model"])
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    manifest = split_dataset(source, p["split"])
    selected = manifest.members["test"]
    if len(manifest.sources) != 1 or manifest.sources[0].count != p["source_gathers"]:
        raise ValueError("Paired replay requires the complete original source population")
    if [s.key.gather_id for s in selected] != list(
        range(p["test_start_gather"], p["test_start_gather"] + p["test_gathers"])
    ):
        raise ValueError("Paired replay test membership/order differs")
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        identity = {
            "recipe": recipe,
            "source_sha256": file_hash(manifest.sources[0].path),
            "test_keys": [asdict(s.key) for s in selected],
        }
        run_id = sha256(json_text(identity).encode()).hexdigest()
        manifest.save(root / "split_manifest.json")
        atomic_save(
            root / "resolved_config.yaml",
            yaml.safe_dump({"compatibility": recipe, "runtime": rt}, sort_keys=False),
        )
        pipeline = Pipeline([{"id": "patches", "name": "patchify", "params": p["patch"]}])
        cfg = {
            "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
            "model_output": {"name": "tensor", "params": {}},
        }
        shape = (len(selected), *p["gather_shape"])
        inputs, references, predictions = [np.empty(shape, dtype=np.float32) for _ in range(3)]
        sample_ids = []
        with GatherStore(source) as store:
            state = fit_paired_state(store, p, work_dir=root)
            atomic_save(
                root / "preparation_state.json",
                json_text(
                    {
                        "stats": state,
                        "population": p["normalization"].get("fit_population", "loaded_source"),
                        "members": [asdict(k) for k in store.keys],
                        "normalization": p["normalization"],
                    }
                ),
            )

            def results():
                sequence = paired_sequence(store, selected, p, state)
                for i, (record, noisy, reference, stats, refs, predicted, coverage) in enumerate(
                    _forward_replay_gathers(model, sequence, pipeline, p, cfg, device)
                ):
                    if not coverage.all() or not np.isfinite(predicted).all():
                        raise ValueError(
                            "Paired replay requires finite complete prediction coverage"
                        )
                    clean = (
                        predicted
                        if p.get("prediction_kind") == "direct_clean"
                        else noisy - predicted
                    )
                    inputs[i], references[i], predictions[i] = noisy, reference, clean
                    if p.get("metric_reconstruct_inputs", False):
                        for original, destination in ((noisy, inputs), (reference, references)):
                            acc = OverlapAccumulator(
                                record.key, original.shape, dtype=p["accumulator_dtype"]
                            )
                            for ref in refs:
                                acc.add(extract_patch(original, ref)[0], ref)
                            destination[i] = acc.finish()[0]
                    sample_ids.extend(ref.sample_id for ref in refs)
                    restored = restore_paired_clean(clean, stats, p)
                    if i % 20 == 0 or i + 1 == len(selected):
                        print(f"Paired replay gathers {i + 1}/{len(selected)}", flush=True)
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
                            "normalization": stats,
                            "metric_domain": p["metric_domain"],
                            "legacy_evaluation_dt": p["legacy_evaluation_dt"],
                            "clean_inverse": p.get("clean_inverse", "affine"),
                        },
                    )

            output = write_predictions(
                root / "predictions.h5", results(), run={"run_id": run_id, **identity}
            )
        if p.get("metric_protocol") == "blending_b1":
            from ..evaluation.blending_replay import evaluate_blending_replay

            summary, rows = evaluate_blending_replay(inputs, predictions, references, p)
            with (root / "metrics_per_shot.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            summary = evaluate_paired_replay(
                inputs,
                references,
                predictions,
                metrics=p["metrics"],
                metric_params=p["metric_params"],
                binned_params=p["binned_params"],
                dt=p["legacy_evaluation_dt"],
                binned_population=p.get("binned_population", "pooled"),
                reference_peak_quantile=p.get("reference_peak_quantile"),
            )
            name = p["model"]["name"]
            summary.update(
                exp=p.get("experiment_id", f"denoise_{name}_base0_level1.0_seed42"),
                model=name,
                level=p.get("level", "1.0"),
                seed="42",
                status="ok",
                num_params_m=sum(v.numel() for v in model.parameters()) / 1e6,
            )
        atomic_save(root / "metrics_summary.json", json_text(summary))
        receipt = {
            "run_id": run_id,
            **identity,
            "gathers": len(selected),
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
                "receipt": str(root / "receipt.json"),
            },
            execution=execution_context(device),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
