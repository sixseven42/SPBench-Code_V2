"""Small executable registration examples; no production registry side effects on import."""

import numpy as np
import torch
from torch import nn
from seismic.models.registry import REGISTRY as MODELS
from seismic.training.components import REGISTRY as TRAINING
from seismic.training._contracts import LossDefinition, LossResult, LossTerm
from seismic.training.losses import mse_objective, supervised_population
from seismic.processing.pipeline import REGISTRY as PROCESSING, Transform
from seismic.processing.schema import obj
from seismic.evaluation.components import REGISTRY as EVALUATION, WaveformEvaluation

MODEL_SCHEMA = obj(
    {
        "initial_gain": {
            "type": "number",
            "default": 1.0,
            "description": "Initial trainable scalar gain.",
        },
        "initial_bias": {
            "type": "number",
            "default": 0.0,
            "description": "Initial trainable scalar bias.",
        },
    }
)
LOSS_SCHEMA = obj(
    {
        "coefficient": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1.0,
            "description": "Positive multiplier for both objective and epoch log.",
        }
    }
)
SCALE_SCHEMA = obj(
    {
        "factor": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 2.0,
            "description": "Fixed positive reversible amplitude factor.",
        },
        "apply_to": {
            "type": "array",
            "items": {"enum": ["input", "target"]},
            "minItems": 1,
            "uniqueItems": True,
            "description": "Waveform roles sharing the same factor.",
        },
    },
    ("apply_to",),
)
EVALUATION_SCHEMA = obj(
    {
        "reference_field": {
            "type": "string",
            "minLength": 1,
            "default": "target",
            "description": "Existing original-amplitude reference role.",
        }
    }
)


class TutorialAffine(nn.Module):
    def __init__(self, initial_gain=1.0, initial_bias=0.0):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(float(initial_gain)))
        self.bias = nn.Parameter(torch.tensor(float(initial_bias)))

    def forward(self, x):
        return self.gain * x + self.bias


def scaled_mse(context, *, coefficient):
    result = mse_objective(context)
    if result.objective is None:
        return result
    term = result.terms["mse"]
    return LossResult(
        result.objective * coefficient,
        {
            "scaled_mse": LossTerm(
                term.numerator,
                term.denominator,
                term.population,
                weight=coefficient,
                minimum=term.minimum,
            ),
        },
    )


class TutorialScale(Transform):
    def apply(self, view, *, pipeline, step, stage, state):
        factor = self.params["factor"]
        for name in self.selected_fields(view, stage):
            view.fields[name] = np.where(view.structural, view.fields[name] * factor, 0)
        view.states[step["id"]] = {"factor": factor}

    def inverse(self, array, saved, *, ref, kind):
        return array / saved["factor"]


class TutorialMSE(WaveformEvaluation):
    def __init__(self, params):
        super().__init__({**params, "metrics": ["mse"]})


_registered = False


def register():
    global _registered
    if _registered:
        return
    MODELS.register("model", "tutorial_affine", MODEL_SCHEMA, TutorialAffine)
    TRAINING.register(
        "loss",
        "tutorial_scaled_mse",
        LOSS_SCHEMA,
        LossDefinition(scaled_mse, fields=("target",), population=supervised_population),
    )
    PROCESSING.register("processing", "tutorial_scale", SCALE_SCHEMA, TutorialScale)
    EVALUATION.register("evaluation", "tutorial_mse", EVALUATION_SCHEMA, TutorialMSE)
    _registered = True
