"""Dual DDPM checkpoint and sampling binding for the shared prediction orchestrator."""

import torch
from ..prediction import execute_prediction
from .config import resolve_config, build_model
from .training import load_checkpoint
from .sampling import build_schedule, Sampler


def build_predictor(bound, cfg, device):
    model = build_model(cfg["model"])
    model.load_state_dict(bound["model"], strict=True)
    schedule = build_schedule(cfg["diffusion"]["params"], bound["diffusion_state"])
    torch.manual_seed(cfg["diffusion"]["params"]["seed"])
    return Sampler(model.to(device).eval(), schedule, cfg["diffusion"]["params"]).eval()


def predict(checkpoint, source, *, runtime):
    return execute_prediction(
        checkpoint,
        source,
        runtime=runtime,
        load_checkpoint=load_checkpoint,
        resolve_config=resolve_config,
        build_predictor=build_predictor,
    )


def evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime):
    return execute_prediction(
        checkpoint,
        source,
        runtime=runtime,
        test=(preparation, manifest),
        load_checkpoint=load_checkpoint,
        resolve_config=resolve_config,
        build_predictor=build_predictor,
    )
