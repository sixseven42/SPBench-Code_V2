"""Shared test-only mask model helpers; no production registration."""

import torch
from seismic.models.registry import REGISTRY


MODEL_NAME = "test_e07_mask_model"


class MaskModel(torch.nn.Module):
    """A test-only model whose output genuinely depends on both inputs."""

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.5))
        self.missing_value = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, wave, *, observed):
        missing = 1 - observed
        return self.gain * wave + self.missing_value * missing


def register_test_model():
    REGISTRY.register(
        "model",
        MODEL_NAME,
        {"type": "object", "properties": {}, "additionalProperties": False},
        MaskModel,
    )
