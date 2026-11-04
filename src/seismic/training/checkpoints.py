"""Periodic snapshots and explicit best companions for reliable epoch resume."""

from pathlib import Path
import os
import shutil
from copy import deepcopy


def best_matches(best, checkpoint):
    from ..config.resolver import resolve_config

    if (
        resolve_config(best["config"], runtime={"output_dir": "unused"}).config_id
        != best["config_id"]
    ):
        return False
    left, right = deepcopy(best["config"]), deepcopy(checkpoint["config"])
    for cfg in (left, right):
        cfg["trainer"]["params"].pop("epochs")
        cfg["data"].pop("source_alias")
    return (
        left == right
        and best["epoch"] == checkpoint["best_epoch"]
        and best["best_loss"] == checkpoint["best_loss"]
        and best["split_identity"] == checkpoint["split_identity"]
        and best["pipeline_states"] == checkpoint["pipeline_states"]
    )


def validation_due(epoch, total_epochs, params):
    """Keep validation cadence independent of snapshot and plotting intervals."""
    return (epoch + 1) % params.get("validation_interval", 1) == 0 or epoch + 1 == total_epochs


def checkpoint_due(epoch, total_epochs, params):
    return (epoch + 1) % params.get("checkpoint_interval", 1) == 0 or epoch + 1 == total_epochs


def best_companion(path, checkpoint):
    """Select the material that belongs to this checkpoint, never a newer best."""
    path = Path(path).resolve()
    if "checkpoint_interval" in checkpoint["config"]["trainer"]["params"]:
        if path.name == "best.pt":
            return path
        return path.with_suffix(".best.pt")
    return path.parent / f"epoch_{checkpoint['best_epoch']:04d}.pt"


def snapshot_best(path, best_path):
    """Link immutable serialized bytes; atomic best replacement preserves old links."""
    destination = Path(path).with_suffix(".best.pt")
    if destination.exists():
        raise FileExistsError(destination)
    try:
        os.link(best_path, destination)
    except OSError:
        shutil.copyfile(best_path, destination)
