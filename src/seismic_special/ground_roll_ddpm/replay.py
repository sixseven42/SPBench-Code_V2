"""Selected dual-DDPM weights and retained patch residual comparison protocol."""

from hashlib import sha256
import torch
from seismic.compat.selected_unet import file_hash
from seismic.data.records import json_text
from ..paired_replay import execute_paired_replay
from .config import build_model
from .sampling import build_schedule, Sampler
from .protocol import PROTOCOL


class PatchResidual(Sampler):
    def forward(self, x):
        return x - super().forward(x)


def load_selected(checkpoint):
    p = PROTOCOL
    if file_hash(checkpoint) != p["checkpoint_sha256"]:
        raise ValueError("Selected dual-DDPM checkpoint differs from the pinned artifact")
    bound = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(bound) != {"model", "optimizer", "scheduler", "ddpm_scheduler", "epoch", "extras"}:
        raise ValueError("Selected dual DDPM requires the characterized six-key container")
    if (
        bound["epoch"] != p["checkpoint_epoch"]
        or sha256(json_text(bound["extras"]["config"]).encode()).hexdigest()
        != p["embedded_config_sha256"]
    ):
        raise ValueError("Selected dual-DDPM embedded configuration or epoch differs")
    model = build_model(p["model"])
    model.load_state_dict(bound["model"], strict=True)
    schedule = build_schedule(p["diffusion"], bound["ddpm_scheduler"])
    return PatchResidual(model, schedule, p["diffusion"])


def replay(checkpoint, source, frozen_record, *, runtime):
    return execute_paired_replay(
        checkpoint,
        source,
        frozen_record,
        runtime=runtime,
        protocol=PROTOCOL,
        load_selected=load_selected,
        recipe_name="selected_ground_roll_dual_ddpm",
        progress_name="Dual DDPM",
        seed=PROTOCOL["diffusion"]["seed"],
    )
