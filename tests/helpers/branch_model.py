"""Shared test-only branch model helpers; no production registration."""

import torch
from seismic.models.registry import REGISTRY as MODELS
from seismic.training._contracts import (
    LossContext,
    LossDefinition,
    LossResult,
    LossTerm,
)
from seismic.training.components import REGISTRY
from seismic.training.losses import MSE, supervised_population


class BranchModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.main = torch.nn.Parameter(torch.tensor(0.3))
        self.side = torch.nn.Parameter(torch.tensor(0.7))

    def forward(self, x):
        return {
            "prediction": self.main * x,
            "heads": [self.side * x],
            "residual": (self.side - self.main).reshape(1),
        }


def auxiliary_mse(ctx):
    main = MSE(ctx)
    side = MSE(
        LossContext(ctx.auxiliary["sides"][0], {}, ctx.fields, ctx.structural, ctx.label_validity)
    )
    return LossResult(
        main.objective + 0.2 * side.objective,
        {
            "main": main.terms["mse"],
            "side": LossTerm(
                side.terms["mse"].numerator, side.terms["mse"].denominator, "valid_elements", 0.2
            ),
        },
    )


def register_extensions():
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    MODELS.register("model", "test_branch", empty, BranchModel)
    REGISTRY.register(
        "loss",
        "test_aux_mse",
        empty,
        LossDefinition(
            auxiliary_mse,
            fields=("target",),
            population=supervised_population,
            auxiliary=lambda p: ("sides",),
        ),
    )
