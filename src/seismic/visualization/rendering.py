"""Checkpoint visualization orchestration; numerical work stays in shared components."""

from dataclasses import asdict, replace
from pathlib import Path
import time
import traceback
import numpy as np
from .io import digest, signature, write
from .sampling import select, crops
from .figures import plot_first_break


def relocated_manifest(path, sources=None):
    from ..data.split import load_manifest
    from ..data.storage import GatherStore

    manifest = load_manifest(path)
    with GatherStore(sources if sources is not None else manifest.sources) as store:
        actual = {(ref.file_id, ref.revision, ref.count): ref for ref in store.refs}
    expected = [(ref.file_id, ref.revision, ref.count) for ref in manifest.sources]
    if set(actual) != set(expected):
        raise ValueError(
            "Source identities/revisions/counts differ from the saved split; supply the original HDF5 files"
        )
    return replace(manifest, sources=tuple(actual[key] for key in expected))


def render(request):
    import torch
    from torch.utils.data import DataLoader
    from ..config import resolve_config
    from ..data.loading import GatherDataset, collate_samples
    from ..models import build_model
    from ..processing import Pipeline, NormalizationState, plan_patches
    from ..training.components import required_inputs
    from ..training.runner import load_checkpoint, manifest_identity
    from ..training.monitor import observation_record
    from ..inference.interpretation import resolve_interpretation, reconstruct
    from ..inference.waveform import forward_patch_batches
    from ..evaluation.components import resolve_evaluation
    from ..outputs import write_predictions
    from ..outputs.training import plot_sample

    config, runtime = request["config"], request["runtime"]
    root = Path(request["destination"])
    root.mkdir(exist_ok=False)
    started = time.monotonic()
    receipt = {
        "status": "running",
        "identity": request["identity"],
        "checkpoint": request["checkpoint"],
        "completed_epochs": request["epoch"],
        "device": runtime["device"],
        "stage": "validation",
        "figures": [],
        "torch_version": str(torch.__version__),
    }
    write(root / "receipt.json", receipt)
    try:
        torch.set_num_threads(runtime["num_threads"])
        device = torch.device(runtime["device"])
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use device=cpu or expose an allocated GPU")
        if signature(request["checkpoint"]) != request["checkpoint_signature"]:
            raise ValueError("Checkpoint changed before rendering; select a stable checkpoint")
        bound = load_checkpoint(request["checkpoint"])
        if signature(request["checkpoint"]) != request["checkpoint_signature"]:
            raise ValueError("Checkpoint changed while loading; select a stable checkpoint")
        resolved = resolve_config(bound["config"], runtime={"output_dir": str(root)})
        cfg = resolved.scientific
        if resolved.config_id != bound["config_id"] or bound["config_id"] != request["config_id"]:
            raise ValueError("Checkpoint configuration differs from its training directory")
        if cfg["trainer"]["name"] != "supervised":
            raise ValueError(
                "Validation galleries currently support ordinary supervised checkpoints"
            )
        if bound["epoch"] + 1 != request["epoch"]:
            raise ValueError("Checkpoint epoch disagrees with its selected epoch")
        manifest = relocated_manifest(request["manifest"], runtime["sources"])
        if manifest_identity(manifest) != bound["split_identity"]:
            raise ValueError("Saved split differs from the checkpoint training split")
        for path, expected in request["source_signatures"].items():
            if signature(path) != expected:
                raise ValueError(f"Source changed before rendering: {path}")
        selected = select(manifest, config["sampling"]["params"], request["epoch"])
        model = build_model(cfg["model"])
        model.load_state_dict(bound["model"], strict=True)
        model.to(device).eval()
        states = {
            key: NormalizationState.from_dict(value)
            for key, value in bound["pipeline_states"].items()
        }
        del bound
        pipeline = Pipeline(cfg["data_pipeline"], input_fields=required_inputs(cfg["model_input"]))
        component, params = resolve_interpretation(cfg["inference"])
        interpretation = component.implementation(params)
        interpretation.validate(pipeline, cfg, stage="validation")
        if interpretation.domain not in ("original_amplitude", "probability"):
            raise ValueError("No validation gallery renderer for this interpretation domain")
        component, params = resolve_evaluation(cfg["evaluation"])
        evaluator = component.implementation(params)
        evaluator.validate(interpretation, cfg)
        field = getattr(evaluator, "reference_field", "target")
        metrics, selections = [], []
        percentile = config["display"]["params"]["percentile"]

        def predictions():
            for role, ref in selected:
                refs = plan_patches(ref.key, ref.original_shape, pipeline.patch_params)
                dataset = GatherDataset(
                    manifest.sources,
                    refs,
                    pipeline,
                    stage="validation",
                    states=states,
                    field_mapping=cfg["data"]["roles"],
                    cache_bytes=runtime["cache_bytes"],
                )
                try:
                    record = observation_record(dataset, dataset.read_record(ref.key))
                    loader = DataLoader(
                        dataset,
                        batch_size=cfg["inference"]["batch_size"],
                        num_workers=0,
                        collate_fn=collate_samples,
                    )
                    result = reconstruct(
                        record,
                        forward_patch_batches(model, loader, cfg, device),
                        pipeline,
                        cfg,
                        interpretation,
                    )
                finally:
                    dataset.close()
                if not result.coverage.all() or not np.isfinite(result.prediction).all():
                    raise ValueError("Gallery requires complete finite reconstructed predictions")
                expected_meaning = (
                    "first_break_step_mask" if result.domain == "probability" else result.meaning
                )
                if field not in record.fields or record.specs[field].meaning != expected_meaning:
                    raise ValueError(
                        f"Validation gallery requires a matching reference field {field!r}"
                    )
                result.provenance["validation_gallery"] = {
                    "checkpoint_sha256": request["checkpoint_sha256"],
                    "completed_epochs": request["epoch"],
                    "role": role,
                    "stage": "validation",
                }
                metrics.append(
                    {
                        "role": role,
                        "source_key": asdict(ref.key),
                        "metrics": evaluator.evaluate(result, record, cfg),
                    }
                )
                h, w = ref.original_shape
                windows = [[0, h, 0, w]]
                if role.startswith("random_"):
                    windows += crops(
                        config["sampling"]["params"], ref.key, request["epoch"], (h, w)
                    )
                item = {
                    "role": role,
                    "source_key": asdict(ref.key),
                    "shape": [h, w],
                    "sampling": record.sampling,
                    "crops": windows[1:],
                    "domain": result.domain,
                }
                for i, (a, b, c, d) in enumerate(windows):
                    name = f"{role}_gather.png" if i == 0 else f"{role}_patch_{i:02d}.png"
                    title = (
                        f"{cfg['model']['name']} | epoch {request['epoch']} | {role} gather "
                        f"{ref.key.gather_id} | traces [{a},{b}), samples [{c},{d})"
                    )
                    if result.domain == "probability":
                        if field != "target" or "pick_sample" not in result.additional:
                            raise ValueError(
                                "Probability galleries require step target and reconstructed pick_sample"
                            )
                        item["excluded_reference_traces"] = plot_first_break(
                            root / name,
                            record.fields["input"],
                            result,
                            record,
                            [a, b, c, d],
                            title,
                            percentile,
                        )
                    else:
                        sampling = dict(record.sampling)
                        if {"t0_seconds", "dt_seconds"} <= sampling.keys():
                            sampling["t0_seconds"] += c * sampling["dt_seconds"]
                        valid = record.validity.get(field, np.ones((h, w), dtype=bool))
                        target = np.where(valid[a:b, c:d], record.fields[field][a:b, c:d], np.nan)
                        plot_sample(
                            root / name,
                            record.fields["input"][a:b, c:d],
                            result.prediction[a:b, c:d],
                            target,
                            sampling=sampling,
                            title=title,
                            percentile=percentile,
                        )
                    receipt["figures"].append(name)
                selections.append(item)
                yield result

        write(
            root / "resolved_config.json",
            {
                "visualization": config,
                "runtime": runtime,
                "checkpoint_config_id": resolved.config_id,
            },
        )
        write_predictions(
            root / "predictions.h5",
            predictions(),
            run={
                "checkpoint_sha256": request["checkpoint_sha256"],
                "stage": "validation",
                "purpose": "gallery",
            },
        )
        for path, expected in request["source_signatures"].items():
            if signature(path) != expected:
                raise ValueError(f"Source changed during rendering: {path}")
        write(
            root / "selection.json",
            {
                "stage": "validation",
                "completed_epochs": request["epoch"],
                "sampling": config["sampling"],
                "members": selections,
                "crop_semantics": "Display crops of complete restored predictions, not independent patch inference",
            },
        )
        write(
            root / "metrics.json",
            {"scope": "selected_validation_gathers_for_display_only", "rows": metrics},
        )
        lines = [
            f"# 第 {request['epoch']} 轮验证图集",
            "",
            "固定道集用于跨轮比较，随机道集及局部窗用于观察不同位置。",
            "",
            "局部窗裁自完整恢复结果。这里的少量验证指标不替代完整验证或测试指标。",
            "",
        ]
        for name in receipt["figures"]:
            lines += [f"![{name}]({name})", ""]
        (root / "README.md").write_text("\n".join(lines))
        files = [p for p in root.iterdir() if p.is_file() and p.name != "receipt.json"]
        receipt.update(
            status="completed", selections=selections, files={p.name: digest(p) for p in files}
        )
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - started
        write(root / "receipt.json", receipt)
    return receipt
