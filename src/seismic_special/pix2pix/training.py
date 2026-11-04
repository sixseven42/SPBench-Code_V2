"""Dual-optimizer lifecycle composed with shared data, preparation, and storage."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import random
import torch
from seismic.training.checkpoints import validation_due
from torch.utils.data import DataLoader
import yaml
from seismic.data.records import json_text
from seismic.data.loading import collate_samples
from seismic.training.components import REGISTRY
from seismic.training.runner import atomic_save, manifest_identity, RunResult
from .config import resolve_config, build_model
from .alternating import run_epoch
from ..execution import execution_device
from ..data import prepare_split, prepare_datasets

CHECKPOINT_KEYS = {
    "format",
    "version",
    "config",
    "config_id",
    "model",
    "discriminator",
    "optimizer",
    "d_optimizer",
    "scheduler",
    "d_scheduler",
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


def load_checkpoint(path):
    bound = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(bound, dict)
        or set(bound) != CHECKPOINT_KEYS
        or bound["format"] != "seismic-special-checkpoint"
        or bound["version"] != 1
    ):
        raise ValueError(
            "Unsupported special checkpoint; ordinary and historical containers are distinct"
        )
    resolved = resolve_config(bound["config"], runtime={"output_dir": "identity-only"})
    if resolved.config_id != bound["config_id"]:
        raise ValueError("Special checkpoint configuration identity differs")
    # Missing state is never reconstructed from defaults, even for prediction.
    for name in ("model", "discriminator", "optimizer", "d_optimizer", "pipeline_states"):
        if not isinstance(bound[name], dict):
            raise ValueError(f"Special checkpoint is missing {name} state")
    for key in ("scheduler", "d_scheduler"):
        if (bound[key] is None) != (bound["config"][key]["name"] == "none"):
            raise ValueError(f"Special checkpoint {key} state disagrees with config")
    for name, family in (("model", "model"), ("discriminator", "discriminator")):
        # Validate exact tensor keys and shapes without allocating a second real model.
        with torch.device("meta"):
            model = build_model(bound["config"][name], family=family)
        model.load_state_dict(bound[name], strict=True, assign=True)
    expected_states = {
        step["id"]
        for step in bound["config"]["data_pipeline"]
        if step["name"] == "normalize" and step["params"]["scope"] == "global"
    }
    if set(bound["pipeline_states"]) != expected_states:
        raise ValueError(
            "Special checkpoint fitted state keys differ; never infer missing training state"
        )
    return bound


def train(config, *, runtime):
    resolved = resolve_config(config, runtime=runtime)
    cfg, rt = resolved.scientific, resolved.runtime
    device = execution_device(rt)
    alias = cfg["data"]["source_alias"]
    if alias not in rt["sources"]:
        raise ValueError(f"Bind runtime.sources.{alias} to prepared data")
    source = rt["sources"][alias]
    torch.manual_seed(cfg["experiment"]["seed"])
    random.seed(cfg["experiment"]["seed"])
    pipeline, selection, manifest, expanded = prepare_split(cfg, source)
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
        g = build_model(cfg["model"]).to(device)
        d = build_model(cfg["discriminator"], family="discriminator").to(device)
        optimizers, schedulers = [], []
        for model, prefix in ((g, ""), (d, "d_")):
            component, params = REGISTRY.resolve("optimizer", cfg[prefix + "optimizer"])
            optimizer = component.implementation(model.parameters(), **params)
            component, params = REGISTRY.resolve("scheduler", cfg[prefix + "scheduler"])
            optimizers.append(optimizer)
            schedulers.append(component.implementation(optimizer, **params))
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
            rates = [[group["lr"] for group in op.param_groups] for op in optimizers]
            tm = run_epoch(
                g,
                d,
                train_loader,
                cfg,
                device,
                optimizers=optimizers,
                limit=tp["max_train_batches"],
            )
            vm = None
            if validation_due(epoch, tp["epochs"], tp):
                vm = run_epoch(g, d, val_loader, cfg, device, limit=tp["max_validation_batches"])
            for scheduler in schedulers:
                if scheduler is not None:
                    scheduler.step()
            history.append(
                {
                    "epoch": epoch,
                    "train": tm,
                    **({"validation": vm} if vm is not None else {}),
                    "learning_rates": rates,
                }
            )
            improved = vm is not None and vm["values"]["loss"] < best
            if improved:
                best, best_epoch = vm["values"]["loss"], epoch
            bound = {
                "format": "seismic-special-checkpoint",
                "version": 1,
                "config": cfg,
                "config_id": resolved.config_id,
                "model": g.state_dict(),
                "discriminator": d.state_dict(),
                "optimizer": optimizers[0].state_dict(),
                "d_optimizer": optimizers[1].state_dict(),
                "scheduler": None if schedulers[0] is None else schedulers[0].state_dict(),
                "d_scheduler": None if schedulers[1] is None else schedulers[1].state_dict(),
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
            path = root / f"epoch_{epoch:04d}.pt"
            atomic_save(path, bound, binary=True)
            if improved:
                atomic_save(root / "best.pt", bound, binary=True)
            atomic_save(root / "history.json", json_text(history))
            print(
                f"Special epoch {epoch}: validation MSE {vm['values']['loss']:.8g}"
                if vm is not None
                else f"Special epoch {epoch}: validation skipped",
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
