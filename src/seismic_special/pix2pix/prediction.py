"""Pix2Pix checkpoint adapter for shared special prediction orchestration."""

from ..prediction import execute_prediction
from .config import resolve_config, build_model
from .training import load_checkpoint


def build_predictor(bound, cfg, device):
    model = build_model(cfg["model"])
    model.load_state_dict(bound["model"], strict=True)
    return model.to(device).eval()


def _execute(checkpoint, source, *, runtime, test=None):
    return execute_prediction(
        checkpoint,
        source,
        runtime=runtime,
        test=test,
        load_checkpoint=load_checkpoint,
        resolve_config=resolve_config,
        build_predictor=build_predictor,
    )


def predict(checkpoint, source, *, runtime):
    return _execute(checkpoint, source, runtime=runtime)


def evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime):
    return _execute(checkpoint, source, runtime=runtime, test=(preparation, manifest))
