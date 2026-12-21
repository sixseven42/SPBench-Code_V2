"""Shared paired historical replay; methods bind loaders and patch-domain outputs."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from seismic.core import resolve_parameters
from seismic.config.resolver import RUNTIME_SCHEMA
from seismic.compat.selected_unet import file_hash
from seismic.data.records import json_text
from seismic.data.storage import GatherStore
from seismic.data.split import split_dataset
from seismic.processing import Pipeline
from seismic.inference.paired_replay import fit_paired_state, paired_sequence, restore_paired_clean
from seismic.inference.replay import _forward_replay_gathers
from seismic.evaluation.paired_replay import evaluate_paired_replay, compare_paired_frozen
from seismic.outputs import PredictionRecord, write_predictions
from seismic.training.runner import atomic_save, RunResult, execution_context
from .execution import execution_device


def execute_paired_replay(
    checkpoint,
    source,
    frozen_record,
    *,
    runtime,
    protocol,
    load_selected,
    recipe_name,
    progress_name,
    seed=None,
):
    p = deepcopy(protocol)
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime, location="runtime")
    if rt["num_workers"] != 0:
        raise ValueError(
            "Selected paired replay uses its shared synchronous forward queue; use num_workers=0"
        )
    device = execution_device(rt)
    if file_hash(frozen_record) != p["frozen_record_sha256"]:
        raise ValueError("Selected frozen record differs")
    model = load_selected(checkpoint).to(device).eval()
    if seed is not None:
        torch.manual_seed(seed)
        # The retained DataLoader consumes one CPU base-seed draw before forwarding.
        torch.empty((), dtype=torch.int64).random_()
    manifest = split_dataset(source, p["split"])
    selected = manifest.members["test"]
    if (
        len(manifest.sources) != 1
        or manifest.sources[0].count != p["source_gathers"]
        or [s.key.gather_id for s in selected]
        != list(range(p["test_start_gather"], p["test_start_gather"] + p["test_gathers"]))
    ):
        raise ValueError("Selected historical source population or test membership differs")
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        recipe = {"name": recipe_name, "params": p}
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
        sample_ids = []
        with GatherStore(source) as store:
            state = fit_paired_state(store, p, work_dir=root)
            atomic_save(
                root / "preparation_state.json",
                json_text(
                    {
                        "stats": state,
                        "population": p["normalization"]["fit_population"],
                        "members": [asdict(k) for k in store.keys],
                    }
                ),
            )

            def predictions():
                sequence = paired_sequence(store, selected, p, state)
                for i, (record, noisy, reference, stats, refs, predicted, coverage) in enumerate(
                    _forward_replay_gathers(model, sequence, pipeline, p, cfg, device)
                ):
                    if not coverage.all() or not np.isfinite(predicted).all():
                        raise ValueError("Selected replay requires complete finite output")
                    clean = noisy - predicted
                    arrays[0][i], arrays[1][i], arrays[2][i] = noisy, reference, clean
                    sample_ids.extend(r.sample_id for r in refs)
                    if i % 20 == 0 or i == len(selected) - 1:
                        print(f"{progress_name} replay {i + 1}/{len(selected)} gathers", flush=True)
                    yield PredictionRecord(
                        record.key,
                        record.source_indices,
                        restore_paired_clean(clean, stats, p),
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
                        },
                    )

            output = write_predictions(
                root / "predictions.h5",
                predictions(),
                run={"run_id": run_id, "recipe": recipe, "source_sha256": source_hash},
            )
        summary = evaluate_paired_replay(
            *arrays,
            metrics=p["metrics"],
            metric_params=p["metric_params"],
            binned_params=p["binned_params"],
            dt=p["legacy_evaluation_dt"],
        )
        summary.update(
            exp=p["experiment_id"],
            model=p["record_model"],
            level="1.0",
            seed="42",
            status="ok",
            num_params_m=sum(v.numel() for v in model.parameters()) / 1e6,
        )
        comparison = compare_paired_frozen(summary, frozen_record, p["frozen_record_sha256"])
        atomic_save(root / "metrics_summary.json", json_text(summary))
        atomic_save(root / "comparison.json", json_text(comparison))
        atomic_save(
            root / "receipt.json",
            json_text(
                {
                    "run_id": run_id,
                    "recipe": recipe,
                    "source_sha256": source_hash,
                    "gathers": len(selected),
                    "patches": len(sample_ids),
                    "sample_ids": sample_ids,
                    "legacy_epoch": p["checkpoint_epoch"],
                    "executed_batch_size": p["batch_size"],
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "numpy": np.__version__,
                    "wall_seconds": time.monotonic() - started,
                    "comparison_status": comparison["status"],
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
