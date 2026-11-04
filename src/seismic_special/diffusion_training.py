"""Shared diffusion training orchestration; method bindings own all scientific operations."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import random
import torch
from torch.utils.data import DataLoader
import yaml
from seismic.data.loading import collate_samples
from seismic.data.records import json_text
from seismic.training.components import REGISTRY
from seismic.training.runner import atomic_save, manifest_identity, RunResult
from seismic.training.checkpoints import checkpoint_due, validation_due, snapshot_best
from seismic.training.monitor import monitor_epoch
from .execution import execution_device
from .data import prepare_split, prepare_datasets

CHECKPOINT_KEYS = {
    "format",
    "version",
    "config",
    "config_id",
    "model",
    "diffusion_state",
    "optimizer",
    "scheduler",
    "pipeline_states",
    "split_identity",
    "epoch",
    "best_epoch",
    "best_loss",
    "history",
    "torch_rng",
    "python_rng",
    "cuda_rng",
}


def load_diffusion_checkpoint(
    path, *, resolve_config, build_model, build_schedule, checkpoint_format
):
    bound = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(bound, dict)
        or set(bound) != CHECKPOINT_KEYS
        or bound["format"] != checkpoint_format
        or bound["version"] != 1
    ):
        raise ValueError(
            "Unsupported DDPM checkpoint; historical and other method containers are distinct"
        )
    resolved = resolve_config(bound["config"], runtime={"output_dir": "identity-only"})
    if resolved.config_id != bound["config_id"]:
        raise ValueError("DDPM checkpoint configuration identity differs")
    for key in ("model", "diffusion_state", "optimizer", "pipeline_states"):
        if not isinstance(bound[key], dict):
            raise ValueError(f"DDPM checkpoint is missing {key} state")
    if (bound["scheduler"] is None) != (bound["config"]["scheduler"]["name"] == "none"):
        raise ValueError("DDPM LR scheduler state disagrees with config")
    with torch.device("meta"):
        model = build_model(bound["config"]["model"])
    model.load_state_dict(bound["model"], strict=True, assign=True)
    build_schedule(bound["config"]["diffusion"]["params"], bound["diffusion_state"])
    expected = {
        s["id"]
        for s in bound["config"]["data_pipeline"]
        if s["name"] == "normalize" and s["params"]["scope"] == "global"
    }
    if set(bound["pipeline_states"]) != expected:
        raise ValueError("DDPM fitted state keys differ; never infer missing training state")
    return bound


def train_diffusion(
    config,
    *,
    runtime,
    resolve_config,
    build_model,
    build_schedule,
    run_epoch,
    checkpoint_format,
    monitor_predictor=None,
):
    resolved = resolve_config(config, runtime=runtime)
    cfg, rt = resolved.scientific, resolved.runtime
    device = execution_device(rt)
    alias = cfg["data"]["source_alias"]
    if alias not in rt["sources"]:
        raise ValueError(f"Bind runtime.sources.{alias} to prepared data")
    torch.manual_seed(cfg["experiment"]["seed"])
    random.seed(cfg["experiment"]["seed"])
    pipeline, selection, manifest, expanded = prepare_split(cfg, rt["sources"][alias])
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    datasets = []
    try:
        atomic_save(
            root / "resolved_config.yaml", yaml.safe_dump({**cfg, "runtime": rt}, sort_keys=False)
        )
        manifest.save(root / "split_manifest.json")
        if selection is not None:
            atomic_save(root / "selection.json", json_text(selection.to_dict()))
        states = prepare_datasets(cfg, rt, pipeline, manifest, expanded, datasets)
        model = build_model(cfg["model"]).to(device)
        schedule = build_schedule(cfg["diffusion"]["params"]).to(device)
        comp, params = REGISTRY.resolve("optimizer", cfg["optimizer"])
        optimizer = comp.implementation(model.parameters(), **params)
        comp, params = REGISTRY.resolve("scheduler", cfg["scheduler"])
        scheduler = comp.implementation(optimizer, **params)
        tp = cfg["trainer"]["params"]
        history, best, best_epoch = [], float("inf"), -1
        identity = manifest_identity(manifest)
        for epoch in range(tp["epochs"]):
            datasets[1].set_epoch(epoch)
            shared = dict(
                batch_size=tp["batch_size"],
                num_workers=rt["num_workers"],
                collate_fn=collate_samples,
                generator=torch.Generator().manual_seed(cfg["experiment"]["seed"] + epoch),
            )
            train_loader = DataLoader(datasets[1], shuffle=tp["shuffle"], **shared)
            val_loader = DataLoader(datasets[2], shuffle=False, **shared)
            rates = [group["lr"] for group in optimizer.param_groups]
            tm = run_epoch(
                model,
                schedule,
                train_loader,
                cfg,
                device,
                optimizer=optimizer,
                limit=tp["max_train_batches"],
            )
            vn = vr = None
            if validation_due(epoch, tp["epochs"], tp):
                vn = run_epoch(
                    model, schedule, val_loader, cfg, device, limit=tp["max_validation_batches"]
                )
                vr = run_epoch(
                    model,
                    schedule,
                    val_loader,
                    cfg,
                    device,
                    limit=tp["max_validation_batches"],
                    reconstruction=True,
                )
            if scheduler is not None:
                scheduler.step()
            history.append(
                {
                    "epoch": epoch,
                    "train": tm,
                    **(
                        {"validation_noise": vn, "validation_reconstruction": vr}
                        if vr is not None
                        else {}
                    ),
                    "learning_rates": rates,
                }
            )
            if "training_monitor" in cfg["outputs"]["params"]:
                if monitor_predictor is None:
                    raise ValueError("This diffusion method has no monitoring predictor binding")
                predictor = monitor_predictor(model, schedule, cfg).train(model.training)
                monitor_epoch(
                    predictor,
                    {"train": datasets[1], "validation": datasets[2]},
                    cfg,
                    device,
                    epoch,
                    root,
                    history,
                )
            improved = vr is not None and vr["loss"] < best
            if improved:
                best, best_epoch = vr["loss"], epoch
            bound = {
                "format": checkpoint_format,
                "version": 1,
                "config": cfg,
                "config_id": resolved.config_id,
                "model": model.state_dict(),
                "diffusion_state": schedule.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "pipeline_states": {k: v.to_dict() for k, v in states.items()},
                "split_identity": identity,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_loss": best,
                "history": history,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }
            if improved:
                atomic_save(root / "best.pt", bound, binary=True)
            if checkpoint_due(epoch, tp["epochs"], tp):
                path = root / f"epoch_{epoch:04d}.pt"
                atomic_save(path, bound, binary=True)
                if "checkpoint_interval" in tp and best_epoch >= 0:
                    snapshot_best(path, root / "best.pt")
            atomic_save(root / "history.json", json_text(history))
            print(
                (
                    f"DDPM epoch {epoch}: noise={vn['loss']:.8g}, reconstruction={vr['loss']:.8g}"
                    if vr is not None
                    else f"DDPM epoch {epoch}: validation skipped"
                ),
                flush=True,
            )
        run_id = sha256(
            json_text([resolved.config_id, identity, bound["pipeline_states"]]).encode()
        ).hexdigest()
        result = RunResult(
            run_id,
            str(root),
            "success",
            {
                "checkpoint": str(root / "best.pt"),
                "last_checkpoint": str(path),
                "history": str(root / "history.json"),
                "split_manifest": str(root / "split_manifest.json"),
            },
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
    finally:
        for dataset in datasets:
            dataset.close()
