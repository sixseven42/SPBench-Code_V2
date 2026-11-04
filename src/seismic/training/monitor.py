"""Opt-in waveform monitoring with restored gathers and isolated random state."""

from collections import defaultdict
from dataclasses import asdict, replace
import numpy as np
import torch
from ..data.loading import collate_samples
from ..data.records import FieldSpec
from ..evaluation.components import resolve_evaluation
from ..inference.interpretation import resolve_interpretation, reconstruct
from ..outputs.training import plot_sample, plot_curves
from .supervised import forward


def observation_stop(pipeline, stage):
    stop = pipeline.patch_index
    for i, step in enumerate(pipeline.steps):
        if stage not in step["stages"]:
            continue
        if "input" in step["params"].get("apply_to", []):
            stop = min(stop, i)
        if step["name"] in {"add_noise", "trace_mask"} and i >= stop:
            raise ValueError(
                "Gather monitoring requires observations before amplitude transforms and patchify; omit training_monitor or reorder degradation"
            )
    return stop


def validate_monitor(cfg, pipeline, interpretation):
    if "training_monitor" not in cfg["outputs"]["params"]:
        return
    if interpretation.domain != "original_amplitude":
        raise ValueError("Training waveform monitoring requires original-amplitude outputs")
    for stage in ("train", "validation"):
        observation_stop(pipeline, stage)
        interpretation.validate(pipeline, cfg, stage=stage)


def observation_record(dataset, record):
    view = dataset.pipeline.prepare_gather(
        record,
        stage=dataset.stage,
        states=dataset.states,
        epoch=dataset.epoch,
        stop=observation_stop(dataset.pipeline, dataset.stage),
    )
    if "input" not in view.fields or view.domains.get("input", ()):
        raise ValueError("Training monitoring requires an original-amplitude gather observation")
    return replace(
        record,
        fields={**record.fields, "input": view.fields["input"]},
        validity={
            **record.validity,
            "input": view.validity.get("input", np.ones_like(view.structural)),
        },
        specs={**record.specs, "input": FieldSpec(("trace", "time"), "observed")},
    )


def due(epoch, interval):
    return interval > 0 and (epoch + 1) % interval == 0


def monitor_epoch(model, datasets, cfg, device, epoch, root, history):
    settings = cfg["outputs"]["params"].get("training_monitor")
    if settings is None:
        return
    metrics_due = due(epoch, settings["metric_interval"])
    sample_due = due(epoch, settings["sample_interval"])
    result = {"domain": "original_amplitude", "splits": {}, "max_gathers": settings["max_gathers"]}
    if metrics_due or sample_due:
        component, params = resolve_interpretation(cfg["inference"])
        interpretation = component.implementation(params)
        if interpretation.domain != "original_amplitude":
            raise ValueError(
                "Training waveform monitoring requires original-amplitude outputs; omit training_monitor for other domains"
            )
        evaluation, evaluation_params = resolve_evaluation(cfg["evaluation"])
        was_training = model.training
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.manual_seed(settings["seed"] + epoch)
                model.eval()
                for split, dataset in datasets.items():
                    if not metrics_due and split != "validation":
                        continue
                    groups = defaultdict(list)
                    for i, ref in enumerate(dataset.samples):
                        groups[ref.key].append(i)
                    selected = list(groups)[: settings["max_gathers"]]
                    sample_keys = selected if split == "validation" and sample_due else []
                    rng = np.random.default_rng(settings["seed"] + epoch)
                    sample_key = (
                        sample_keys[int(rng.integers(len(sample_keys)))] if sample_keys else None
                    )
                    evaluator = evaluation.implementation(evaluation_params)
                    evaluator.validate(interpretation, cfg)
                    rows = []
                    for key in selected:
                        if not metrics_due and key != sample_key:
                            continue
                        record = observation_record(dataset, dataset.read_record(key))
                        chunks = []
                        indices = groups[key]
                        batch_size = cfg["inference"]["batch_size"]
                        for start in range(0, len(indices), batch_size):
                            views = [dataset[i] for i in indices[start : start + batch_size]]
                            batch = collate_samples(views)
                            output, _ = forward(model, batch, cfg, device)
                            if tuple(output.primary.shape) != tuple(batch.structural.shape):
                                raise ValueError(
                                    "Training monitor requires scalar BCHW waveform output"
                                )
                            chunks.append((output.primary[:, 0].cpu().numpy(), views))
                        prediction = reconstruct(
                            record, chunks, dataset.pipeline, cfg, interpretation
                        )
                        if metrics_due:
                            row = evaluator.evaluate(prediction, record, cfg)
                            if row is None:
                                raise ValueError(
                                    "Training monitor requires an independent matching original-amplitude reference; configure evaluation.reference_field"
                                )
                            rows.append({"source_key": asdict(key), **row})
                        if key == sample_key:
                            all_views = [
                                (a, v) for arrays, views in chunks for a, v in zip(arrays, views)
                            ]
                            array, view = all_views[int(rng.integers(len(all_views)))]
                            ref = view.ref
                            section = np.s_[
                                ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop
                            ]
                            field = getattr(evaluator, "reference_field", "target")
                            if field not in record.fields:
                                raise ValueError(
                                    "Validation sample visualization requires a reference field"
                                )
                            pred = interpretation.patch(array, view, dataset.pipeline)[
                                : ref.trace_stop - ref.trace_start, : ref.time_stop - ref.time_start
                            ]
                            # A residual output must use the same final subtraction as inference.
                            if interpretation.params.get("subtract_from_input"):
                                pred = record.fields["input"][section] - pred
                            if interpretation.params.get("restore_order") == "merge_then_restore":
                                pred = prediction.prediction[section]
                            sampling = dict(record.sampling)
                            if (
                                sampling.get("dt_seconds") is not None
                                and sampling.get("t0_seconds") is not None
                            ):
                                sampling["t0_seconds"] += ref.time_start * sampling["dt_seconds"]
                            path = root / "visualizations" / f"epoch_{epoch:04d}.png"
                            plot_sample(
                                path,
                                record.fields["input"][section],
                                pred,
                                record.fields[field][section],
                                sampling=sampling,
                                title=f"Epoch {epoch + 1}, validation patch {ref.sample_id}",
                                percentile=cfg["outputs"]["params"]["percentile"],
                            )
                            result["sample"] = {
                                "sample_id": ref.sample_id,
                                "source_key": asdict(key),
                                "sampling": sampling,
                                "path": str(path.relative_to(root)),
                            }
                    if metrics_due:
                        result["splits"][split] = evaluator.aggregate(rows)
                        result.setdefault("per_gather", {})[split] = rows
        finally:
            model.train(was_training)
        history[-1]["monitoring"] = result
    if due(epoch, settings["curve_interval"]) or (
        epoch + 1 == cfg["trainer"]["params"]["epochs"] and settings["curve_interval"] > 0
    ):
        plot_curves(root, history)
