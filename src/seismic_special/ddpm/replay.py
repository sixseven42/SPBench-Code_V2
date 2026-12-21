"""Selected corrected-DDIM artifact through shared preparation and reconstruction."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import time
import numpy as np
import torch
import yaml
from seismic.compat.selected_unet import file_hash
from seismic.config.resolver import RUNTIME_SCHEMA
from seismic.core import resolve_parameters
from seismic.processing.schema import obj
from seismic.data.records import json_text
from seismic.data.split import split_dataset
from seismic.data.storage import GatherStore
from seismic.processing import Pipeline
from seismic.processing.synthetic import normalized_gaussian_sequence
from seismic.processing._kernels import denormalize
from seismic.inference.replay import _forward_replay_gathers
from seismic.inference.paired_replay import fit_paired_state, paired_sequence
from seismic.evaluation.replay import evaluate_replay
from seismic.evaluation.paired_replay import compare_paired_frozen
from seismic.outputs import PredictionRecord, write_predictions
from seismic.training.runner import atomic_save, RunResult, execution_context
from ..execution import execution_device
from .models import ConditionalDDPMUNet
from .sampling import build_schedule, Sampler
from .protocol import PROTOCOL
from .blending_protocol import PROTOCOL as BLENDING_PROTOCOL
from . import blending

REPLAY_PROTOCOLS = {"seg45": PROTOCOL, "t02_comp": BLENDING_PROTOCOL}
REPLAY_SELECTION_SCHEMA = obj(
    {
        "protocol": {
            "enum": list(REPLAY_PROTOCOLS),
            "default": "seg45",
            "description": "Explicit pinned historical material selection; never inferred from checkpoint filename.",
        }
    }
)


def resolve_protocol(name):
    resolved = resolve_parameters(
        REPLAY_SELECTION_SCHEMA, {"protocol": name}, location="ddpm.replay"
    )
    return REPLAY_PROTOCOLS[resolved["protocol"]]


def load_selected(checkpoint, *, protocol="seg45"):
    p = resolve_protocol(protocol)
    if file_hash(checkpoint) != p["checkpoint_sha256"]:
        raise ValueError("Selected DDPM checkpoint differs from the pinned artifact")
    bound = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(bound) != {"model", "optimizer", "scheduler", "ddpm_scheduler", "epoch", "extras"}:
        raise ValueError("Selected DDPM requires the characterized six-key container")
    if (
        bound["epoch"] != p["checkpoint_epoch"]
        or sha256(json_text(bound["extras"]["config"]).encode()).hexdigest()
        != p["embedded_config_sha256"]
    ):
        raise ValueError("Selected DDPM epoch or embedded configuration differs")
    model = ConditionalDDPMUNet(**p["model"]["params"])
    model.load_state_dict(bound["model"], strict=True)
    schedule = build_schedule(p["diffusion"], bound["ddpm_scheduler"])
    return Sampler(model, schedule, p["diffusion"])


def replay(checkpoint, source, frozen_record, *, runtime, protocol="seg45"):
    p = resolve_protocol(protocol)
    paired = "source_fields" in p
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime, location="runtime")
    device = execution_device(rt)
    if rt["num_workers"] != 0:
        raise ValueError("Ordered DDPM replay requires num_workers=0")
    if file_hash(frozen_record) != p["frozen_sha256"]:
        raise ValueError("Selected corrected-sampler frozen record differs")
    if paired:
        blending.validate_frozen(frozen_record, p)
    torch.manual_seed(p["diffusion"]["seed"])
    model = load_selected(checkpoint, protocol=protocol).to(device).eval()
    # The retained loader consumed one CPU base-seed draw before forwarding.
    torch.empty((), dtype=torch.int64).random_()
    manifest = split_dataset(source, p["split"])
    selected = manifest.members["test"]
    if (
        len(manifest.sources) != 1
        or manifest.sources[0].count != p["source_gathers"]
        or [s.key.gather_id for s in selected]
        != list(range(p["test_start_gather"], p["test_start_gather"] + p["test_gathers"]))
    ):
        raise ValueError("Selected DDPM source population or test order differs")
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        recipe = {
            "name": "selected_t02_comp_ddpm_corrected"
            if paired
            else "selected_seg45_ddpm_corrected",
            "params": p,
        }
        atomic_save(
            root / "resolved_config.yaml",
            yaml.safe_dump({"compatibility": recipe, "runtime": rt}, sort_keys=False),
        )
        manifest.save(root / "split_manifest.json")
        source_hash = file_hash(manifest.sources[0].path)
        run_id = sha256(json_text([recipe, source_hash]).encode()).hexdigest()
        pipeline = Pipeline([{"id": "patches", "name": "patchify", "params": p["patch"]}])
        cfg = {
            "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
            "model_output": {"name": "tensor", "params": {}},
        }
        arrays = [np.empty((len(selected), *p["gather_shape"]), dtype=np.float32) for _ in range(3)]
        samples, scales = [], []
        with GatherStore(source) as store:
            paired_states = fit_paired_state(store, p, work_dir=root) if paired else None

            def records():
                for item in selected:
                    r = store.read(item.key)
                    meta = r.provenance.get("fields", {}).get(p["source_field"], {})
                    first = item.key.gather_id * p["gather_shape"][0]
                    if (
                        meta.get("source_sha256") != p["source_sha256"]
                        or meta.get("format") != "segy"
                        or r.fields[p["source_field"]].shape != tuple(p["gather_shape"])
                        or r.specs[p["source_field"]].meaning != "clean"
                        or r.sampling.get("dt_seconds") != p["source_dt_seconds"]
                        or not np.all(r.headers["ffid"] == p["test_ffid"])
                        or not np.array_equal(
                            r.source_indices, np.arange(first, first + p["gather_shape"][0])
                        )
                    ):
                        raise ValueError(
                            "Selected source provenance, shape, sampling or trace order differs"
                        )
                    yield r

            def predictions():
                sequence = (
                    paired_sequence(store, selected, p, paired_states)
                    if paired
                    else normalized_gaussian_sequence(
                        records(),
                        field=p["source_field"],
                        method=p["normalization"]["method"],
                        epsilon=p["normalization"]["epsilon"],
                        snr_db=p["noise"]["snr_db"],
                        seed=p["noise"]["seed"],
                    )
                )
                for i, (r, noisy, reference, state, refs, predicted, coverage) in enumerate(
                    _forward_replay_gathers(model, sequence, pipeline, p, cfg, device)
                ):
                    if not coverage.all() or not np.isfinite(predicted).all():
                        raise ValueError("Selected DDPM requires complete finite reconstruction")
                    # Retained DDPM metrics use unfused noisy/reference arrays;
                    # only predictions pass through overlap reconstruction.
                    arrays[0][i], arrays[2][i] = noisy, reference
                    arrays[1][i] = predicted
                    samples.extend(ref.sample_id for ref in refs)
                    scales.append({"source_key": asdict(r.key), "stats": state})
                    if i % 20 == 0 or i + 1 == len(selected):
                        print(f"DDPM replay {i + 1}/{len(selected)} gathers", flush=True)
                    restored = denormalize(
                        predicted,
                        state,
                        mode=p["normalization"]["method"],
                        per="shot",
                        epsilon=p["normalization"]["epsilon"],
                    )
                    yield PredictionRecord(
                        r.key,
                        r.source_indices,
                        restored,
                        "clean",
                        "original_amplitude",
                        coverage,
                        coverage.copy(),
                        r.sampling,
                        {
                            "protocol": recipe["name"],
                            ("input_normalization" if paired else "reference_normalization"): state,
                            "metric_domain": p["metric_domain"],
                        },
                    )

            output = write_predictions(
                root / "predictions.h5",
                predictions(),
                run={"run_id": run_id, "recipe": recipe, "source_sha256": source_hash},
            )
        if paired:
            summary, rows = blending.evaluate(*arrays, p)
            comparison = blending.compare(summary, rows, frozen_record, p, root)
        else:
            summary, rows = evaluate_replay(
                *arrays,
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
            # Preserve the pinned original; only runtime is excluded from the derived comparison input.
            frozen = json.loads(Path(frozen_record).read_text())
            frozen.pop("inference_time_seconds", None)
            scientific = root / "frozen_scientific_summary.json"
            atomic_save(scientific, json_text(frozen))
            comparison = compare_paired_frozen(summary, scientific, file_hash(scientific))
        atomic_save(root / "metrics_summary.json", json_text(summary))
        atomic_save(root / "comparison.json", json_text(comparison))
        with (root / "metrics_per_shot.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        atomic_save(
            root / "preparation_state.json", json_text({"sample_ids": samples, "scales": scales})
        )
        atomic_save(
            root / "receipt.json",
            json_text(
                {
                    "run_id": run_id,
                    "recipe": recipe,
                    "gathers": len(selected),
                    "patches": len(samples),
                    "source_sha256": source_hash,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "wall_seconds": time.monotonic() - started,
                    "comparison_status": comparison["status"],
                    "excluded_frozen_fields": ["inference_time_seconds"],
                }
            ),
        )
        if comparison["status"] != "passed":
            raise ValueError(
                "Historical comparison failed; inspect comparison.json without widening tolerances"
            )
        result = RunResult(
            run_id,
            str(root),
            "success",
            {
                "predictions": output.path,
                "metrics": str(root / "metrics_summary.json"),
                "comparison": str(root / "comparison.json"),
            },
            execution=execution_context(device),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
