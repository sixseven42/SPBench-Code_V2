"""Selected historical Pix2Pix adapter composed with existing paired replay primitives."""

from hashlib import sha256
import torch
from seismic.compat.selected_unet import file_hash
from seismic.data.records import json_text
from .config import build_model
from .protocol import PROTOCOL


def load_selected(checkpoint):
    p = PROTOCOL
    if file_hash(checkpoint) != p["checkpoint_sha256"]:
        raise ValueError("Selected Pix2Pix checkpoint bytes differ from the pinned artifact")
    bound = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(bound) != {
        "model",
        "discriminator",
        "optimizer",
        "d_optimizer",
        "scheduler",
        "d_scheduler",
        "epoch",
        "extras",
    }:
        raise ValueError(
            "Selected historical Pix2Pix requires the characterized eight-key container"
        )
    if (
        bound["epoch"] != p["checkpoint_epoch"]
        or sha256(json_text(bound["extras"]["config"]).encode()).hexdigest()
        != p["embedded_config_sha256"]
    ):
        raise ValueError("Selected Pix2Pix embedded configuration or epoch differs")
    g = build_model(p["model"])
    g.load_state_dict(bound["model"], strict=True)
    d = build_model(
        {"name": "pix2pix_discriminator", "params": {"in_channels": 1}}, family="discriminator"
    )
    d.load_state_dict(bound["discriminator"], strict=True)
    return g


def replay(checkpoint, source, frozen_record, *, runtime):
    from ..paired_replay import execute_paired_replay

    return execute_paired_replay(
        checkpoint,
        source,
        frozen_record,
        runtime=runtime,
        protocol=PROTOCOL,
        load_selected=load_selected,
        recipe_name="selected_ground_roll_pix2pix",
        progress_name="Pix2Pix",
    )
