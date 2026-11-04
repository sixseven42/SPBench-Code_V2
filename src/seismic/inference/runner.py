"""Strict independent input-only prediction with per-gather reconstruction."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import yaml
from ..config import resolve_config
from ..data.records import json_text
from ..data.storage import GatherStore
from ..data.selection import select_gathers
from ..data.loading import GatherDataset, collate_samples
from ..models import build_model
from ..processing import Pipeline, NormalizationState, plan_patches
from ..training.runner import RunResult, atomic_save, load_checkpoint
from .waveform import forward_patch_batches
from .interpretation import resolve_interpretation, reconstruct
from ..training.components import required_inputs
from ..outputs import write_predictions
from ..evaluation.components import resolve_evaluation
from ..outputs.figures import plot_prediction
from ..outputs.metrics import write_metrics_csv
from .testing import resolve_test, prepare_test


def predict(checkpoint, source, *, runtime=None, overrides=None):
    return _execute(checkpoint, source, runtime=runtime, overrides=overrides)


def evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime=None):
    return _execute(
        checkpoint,
        source,
        runtime=runtime,
        test_request={"preparation": preparation, "manifest": manifest},
    )


def _execute(checkpoint, source, *, runtime=None, overrides=None, test_request=None):
    bound = load_checkpoint(checkpoint)
    test_keys = None
    if test_request is not None:
        source, test_keys, test_request = resolve_test(
            test_request["preparation"], test_request["manifest"], source, bound
        )

    resolved = resolve_config(bound["config"], runtime=runtime, overrides=overrides)
    if resolved.config_id != bound["config_id"]:
        raise ValueError("Checkpoint configuration identity is inconsistent")
    cfg, rt = resolved.scientific, resolved.runtime
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA is unavailable; choose cpu or expose an allocated GPU in a CUDA torch environment"
        )
    model = build_model(cfg["model"])
    model.load_state_dict(bound["model"], strict=True)
    model.to(device).eval()
    pipeline = Pipeline(cfg["data_pipeline"], input_fields=required_inputs(cfg["model_input"]))
    component, params = resolve_interpretation(cfg["inference"])
    interpretation = component.implementation(params)
    execution_stage = (
        "test" if test_request and test_request["preparation"] == "synthetic" else "predict"
    )
    interpretation.validate(pipeline, cfg, stage=execution_stage)
    evaluation_component, evaluation_params = resolve_evaluation(cfg["evaluation"])
    evaluator = evaluation_component.implementation(evaluation_params)
    reference_field = getattr(evaluator, "reference_field", "target")
    if test_request is not None and not evaluator.metric_names:
        raise ValueError(
            "Test evaluation requires enabled metrics; use predict for unlabeled inputs"
        )
    states = {k: NormalizationState.from_dict(v) for k, v in bound["pipeline_states"].items()}
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    observations = []
    figures = []
    mapper = None
    try:
        atomic_save(
            root / "resolved_config.yaml", yaml.safe_dump({**cfg, "runtime": rt}, sort_keys=False)
        )
        checkpoint_hash = sha256(Path(checkpoint).read_bytes()).hexdigest()
        with GatherStore(source) as store:
            source_refs = store.refs
            selected = (
                select_gathers(store, cfg["data"]["selection"])
                if test_keys is None and "selection" in cfg["data"]
                else None
            )
            keys = (
                test_keys if test_keys is not None else (selected.keys if selected else store.keys)
            )
            if not keys:
                raise ValueError("No test or prediction gathers selected")
            if test_request is not None:
                test_request.update(
                    checkpoint_sha256=checkpoint_hash,
                    config_id=resolved.config_id,
                    sources=[asdict(ref) for ref in source_refs],
                    members=[asdict(key) for key in keys],
                )
                atomic_save(root / "test_request.json", json_text(test_request))
            if selected is not None:
                atomic_save(root / "selection.json", json_text(selected.to_dict()))
            run_id = sha256(
                json_text(
                    [
                        checkpoint_hash,
                        [
                            {k: v for k, v in asdict(ref).items() if k != "path"}
                            for ref in source_refs
                        ],
                    ]
                ).encode()
            ).hexdigest()
            if test_request is not None:
                run_id = sha256(
                    json_text(
                        [run_id, {k: v for k, v in test_request.items() if k != "sources"}]
                    ).encode()
                ).hexdigest()
            mapper = GatherDataset(
                source_refs,
                (),
                pipeline,
                stage=execution_stage,
                field_mapping=cfg["data"]["roles"],
                cache_bytes=0,
            )

            def predictions():
                for gather_index, key in enumerate(keys):
                    record = mapper.read_record(key)
                    shape = (
                        record.fields["input"].shape
                        if "input" in record.fields
                        else next(iter(record.fields.values())).shape
                    )
                    refs = plan_patches(key, shape, pipeline.steps[pipeline.patch_index]["params"])
                    if test_request is not None:
                        record, dataset, receipt = prepare_test(
                            record, refs, pipeline, states, test_request
                        )
                        observations.append(receipt)
                        if reference_field not in record.fields:
                            raise ValueError(
                                f"Test evaluation requires reference field {reference_field!r}; supply it or use predict"
                            )
                    else:
                        dataset = GatherDataset(
                            source_refs,
                            refs,
                            pipeline,
                            stage="predict",
                            states=states,
                            field_mapping=cfg["data"]["roles"],
                            cache_bytes=rt["cache_bytes"],
                        )
                    original = record.fields["input"]
                    try:
                        loader = DataLoader(
                            dataset,
                            batch_size=cfg["inference"]["batch_size"],
                            num_workers=rt["num_workers"],
                            collate_fn=collate_samples,
                        )
                        output = reconstruct(
                            record,
                            forward_patch_batches(model, loader, cfg, device),
                            pipeline,
                            cfg,
                            interpretation,
                        )
                    finally:
                        dataset.close()
                    output.provenance["checkpoint_sha256"] = checkpoint_hash
                    row = evaluator.evaluate(output, record, cfg)
                    if row is None and test_request is not None:
                        raise ValueError(
                            "Test reference meaning must match the interpreted output; map a matching reference_field"
                        )
                    if row is not None:
                        rows.append({"source_key": asdict(key), **row})
                    if gather_index < cfg["outputs"]["params"]["max_figures"]:
                        figure = root / f"gather_{gather_index:05d}.png"
                        plot_prediction(
                            figure,
                            original,
                            output,
                            target=record.fields.get(reference_field)
                            if reference_field in record.specs
                            and record.specs[reference_field].meaning == output.meaning
                            else None,
                            percentile=cfg["outputs"]["params"]["percentile"],
                            comparison_layout=cfg["outputs"]["params"].get(
                                "comparison_layout", "standard"
                            ),
                        )
                        figures.append(str(figure))
                    yield output

            result_ref = write_predictions(
                root / "predictions.h5",
                predictions(),
                run={
                    "run_id": run_id,
                    "checkpoint_sha256": checkpoint_hash,
                    "sources": [asdict(ref) for ref in source_refs],
                },
            )
        metrics = (
            {
                "status": "available"
                if any(row["status"] == "available" for row in rows)
                else "unavailable",
                "per_gather": rows,
                "summary": evaluator.aggregate(rows),
            }
            if rows
            else {
                "status": "not_applicable",
                "reason": "Evaluation disabled or no matching reference label for the declared output",
            }
        )
        if "name" in cfg["evaluation"]:
            metrics.update(
                evaluation=cfg["evaluation"],
                interpretation={"name": component.name, "params": params},
                checkpoint_sha256=checkpoint_hash,
                selected_gathers=len(keys),
                reference_gathers=len(rows),
            )
        if test_request is not None:
            atomic_save(
                root / "test_observations.json",
                json_text(
                    {
                        "format": "seismic-next-test-observations",
                        "schema_version": 1,
                        "run_id": run_id,
                        "gathers": observations,
                    }
                ),
            )
        atomic_save(root / "metrics.json", json_text(metrics))
        write_metrics_csv(root / "metrics.csv", rows, evaluator)
        result = RunResult(
            run_id,
            str(root),
            "success",
            {
                "predictions": result_ref.path,
                "metrics": str(root / "metrics.json"),
                "metrics_status": metrics["status"],
                "figures": figures,
                **(
                    {
                        "test_request": str(root / "test_request.json"),
                        "test_observations": str(root / "test_observations.json"),
                    }
                    if test_request is not None
                    else {}
                ),
                **({"selection": str(root / "selection.json")} if selected is not None else {}),
            },
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
    finally:
        if mapper is not None:
            mapper.close()
