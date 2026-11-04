"""Method binding for shared diffusion training and strict checkpoint loading."""

from ..diffusion_training import CHECKPOINT_KEYS as CHECKPOINT_KEYS
from ..diffusion_training import load_diffusion_checkpoint, train_diffusion
from ..execution import execution_device as execution_device
from .config import resolve_config, build_model
from .sampling import build_schedule, Sampler
from .lifecycle import run_epoch

CHECKPOINT_FORMAT = "seismic-special-ddpm-checkpoint"


def load_checkpoint(path):
    return load_diffusion_checkpoint(
        path,
        resolve_config=resolve_config,
        build_model=build_model,
        build_schedule=build_schedule,
        checkpoint_format=CHECKPOINT_FORMAT,
    )


def train(config, *, runtime):
    return train_diffusion(
        config,
        runtime=runtime,
        resolve_config=resolve_config,
        build_model=build_model,
        build_schedule=build_schedule,
        run_epoch=run_epoch,
        checkpoint_format=CHECKPOINT_FORMAT,
        monitor_predictor=lambda model, schedule, cfg: Sampler(
            model, schedule, cfg["diffusion"]["params"], validation=True
        ),
    )
