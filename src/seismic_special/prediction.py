"""Special checkpoint binding with shared forward, inverse processing and evaluation."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from torch.utils.data import DataLoader
import yaml
from seismic.data.loading import GatherDataset, collate_samples
from seismic.data.storage import GatherStore
from seismic.data.selection import select_gathers
from seismic.data.records import json_text
from seismic.processing import Pipeline, NormalizationState
from seismic.inference.testing import resolve_test, prepare_test, save_evaluation
from seismic.inference.waveform import forward_patch_batches
from seismic.inference.interpretation import resolve_interpretation, reconstruct
from seismic.evaluation.components import resolve_evaluation
from seismic.outputs import write_predictions
from seismic.outputs.figures import plot_prediction
from seismic.training.runner import atomic_save, RunResult, execution_context
from seismic.compat.selected_unet import file_hash
from .execution import execution_device


def execute_prediction(
    checkpoint, source, *, runtime, load_checkpoint, resolve_config, build_predictor, test=None
):
    bound = load_checkpoint(checkpoint)
    resolved = resolve_config(bound["config"], runtime=runtime)
    cfg, rt = resolved.scientific, resolved.runtime
    device = execution_device(rt)
    keys, request = None, None
    if test is not None:
        source, keys, request = resolve_test(test[0], test[1], source, bound)
    model = build_predictor(bound, cfg, device)
    pipeline = Pipeline(cfg["data_pipeline"])
    states = {k: NormalizationState.from_dict(v) for k, v in bound["pipeline_states"].items()}
    component, params = resolve_interpretation(cfg["inference"])
    interpretation = component.implementation(params)
    stage = "test" if request and request["preparation"] == "synthetic" else "predict"
    interpretation.validate(pipeline, cfg, stage=stage)
    evaluation_component, evaluation_params = resolve_evaluation(cfg["evaluation"])
    evaluator = evaluation_component.implementation(evaluation_params)
    reference_field = getattr(evaluator, "reference_field", "target")
    if request is not None and not evaluator.metric_names:
        raise ValueError("Test requires enabled metrics; use predict for unlabeled input")
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    mapper = None
    try:
        atomic_save(
            root / "resolved_config.yaml", yaml.safe_dump({**cfg, "runtime": rt}, sort_keys=False)
        )
        digest = file_hash(checkpoint)
        rows, observations, figures = [], [], []
        selection = None
        with GatherStore(source) as store:
            if keys is None:
                selection = (
                    select_gathers(store, cfg["data"]["selection"])
                    if "selection" in cfg["data"]
                    else None
                )
                keys = selection.keys if selection else store.keys
                if selection is not None:
                    atomic_save(root / "selection.json", json_text(selection.to_dict()))
            if not keys:
                raise ValueError("No eligible prediction gathers")
            if request is not None:
                request.update(
                    checkpoint_sha256=digest,
                    config_id=resolved.config_id,
                    members=[asdict(k) for k in keys],
                    sources=[asdict(r) for r in store.refs],
                )
                atomic_save(root / "test_request.json", json_text(request))
            run_id = sha256(
                json_text([digest, [asdict(k) for k in keys], request]).encode()
            ).hexdigest()
            mapper = GatherDataset(
                store.refs,
                (),
                pipeline,
                stage=stage,
                field_mapping=cfg["data"]["roles"],
                cache_bytes=0,
            )

            def predictions():
                for index, key in enumerate(keys):
                    record = mapper.read_record(key)
                    refs = pipeline.plan_patches(
                        key,
                        (
                            record.fields["input"].shape
                            if "input" in record.fields
                            else next(iter(record.fields.values())).shape
                        ),
                    )
                    if request is not None:
                        record, dataset, receipt = prepare_test(
                            record, refs, pipeline, states, request, roles=mapper.field_mapping
                        )
                        observations.append(receipt)
                        if reference_field not in record.fields:
                            raise ValueError(
                                "Test requires the configured independent reference; use predict for unlabeled data"
                            )
                    else:
                        dataset = GatherDataset(
                            store.refs,
                            refs,
                            pipeline,
                            stage="predict",
                            states=states,
                            field_mapping=cfg["data"]["roles"],
                            cache_bytes=rt["cache_bytes"],
                        )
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
                    output.provenance.update(
                        checkpoint_sha256=digest, special_format=bound["format"]
                    )
                    if request is not None:
                        receipt["covered_points"] = int(output.coverage.sum())
                    row = evaluator.evaluate(output, record, cfg)
                    if request is not None and row is None:
                        raise ValueError("Test reference meaning differs from output meaning")
                    if row is not None:
                        rows.append({"source_key": asdict(key), **row})
                    if index < cfg["outputs"]["params"]["max_figures"]:
                        figure = root / f"gather_{index:05d}.png"
                        reference = reference_field
                        target = (
                            record.fields.get(reference)
                            if reference in record.specs
                            and record.specs[reference].meaning == output.meaning
                            else None
                        )
                        plot_prediction(
                            figure,
                            record.fields["input"],
                            output,
                            target=target,
                            percentile=cfg["outputs"]["params"]["percentile"],
                            comparison_layout=cfg["outputs"]["params"].get(
                                "comparison_layout", "standard"
                            ),
                        )
                        figures.append(str(figure))
                    yield output

            output = write_predictions(
                root / "predictions.h5",
                predictions(),
                run={
                    "run_id": run_id,
                    "checkpoint_sha256": digest,
                    "sources": [asdict(r) for r in store.refs],
                },
            )
        artifacts = save_evaluation(
            root,
            rows,
            evaluator,
            run_id=run_id,
            checkpoint_hash=digest,
            evaluation=cfg["evaluation"],
            interpretation={"name": component.name, "params": params},
            selected_gathers=len(keys),
            observations=observations,
        )
        if selection is not None:
            artifacts["selection"] = str(root / "selection.json")
        result = RunResult(
            run_id,
            str(root),
            "success",
            {**artifacts, "predictions": output.path, "figures": figures},
            execution=execution_context(device, input_fields=list(pipeline.input_fields)),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
    finally:
        if mapper is not None:
            mapper.close()
