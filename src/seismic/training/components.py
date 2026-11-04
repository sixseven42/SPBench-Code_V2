"""Registered ordinary loss, optimizer, scheduler, and adapter components."""

import torch
from ..core import Registry
from ..processing.schema import obj
from .losses import (
    MSE,
    L1,
    OBSERVED_L1,
    BCE_DICE,
    HUNET,
    HYBRID_MSE_AFM,
    ANET_SSIM_L1,
    WRDL_SSIM_HUBER,
    FOURIER_L1,
    CFUNET,
)
from ._contracts import ForwardResult, LossDefinition

REGISTRY = Registry()
EMPTY = obj({})
REGISTRY.register("loss", "mse", EMPTY, MSE)
L1_SCHEMA = obj(
    {
        "reduction": {
            "enum": ["mean"],
            "default": "mean",
            "description": "Mean absolute error over structural and label-valid elements; epoch aggregation uses the same population. No observed-mask filtering.",
        },
    }
)
REGISTRY.register("loss", "l1", L1_SCHEMA, L1)
AFM_SCHEMA = obj(
    {
        "lambda_afm": {
            "type": "number",
            "minimum": 0,
            "default": 0.1,
            "description": "AFM coefficient added to MSE; historical Enhanced recipe uses 0.001.",
        },
        "eps": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 0.001,
            "description": "Target spectral magnitude floor in the retained adaptive weights.",
        },
    }
)
REGISTRY.register("loss", "hybrid_mse_afm", AFM_SCHEMA, HYBRID_MSE_AFM)
ADAM_SCHEMA = obj(
    {
        "lr": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1e-3,
            "description": "Learning rate.",
        },
        "betas": {
            "type": "array",
            "items": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
            "minItems": 2,
            "maxItems": 2,
            "default": [0.9, 0.999],
            "description": "Adam momentum coefficients.",
        },
        "eps": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1e-8,
            "description": "Denominator epsilon.",
        },
        "weight_decay": {
            "type": "number",
            "minimum": 0,
            "default": 0.0,
            "description": "Weight decay coefficient (Adam: coupled; AdamW: decoupled).",
        },
        "amsgrad": {"type": "boolean", "default": False, "description": "Enable AMSGrad variant."},
    }
)
REGISTRY.register("optimizer", "adam", ADAM_SCHEMA, torch.optim.Adam)
REGISTRY.register("optimizer", "adamw", ADAM_SCHEMA, torch.optim.AdamW)
REGISTRY.register("scheduler", "none", EMPTY, lambda optimizer: None)
STEP_LR_SCHEMA = obj(
    {
        "step_size": {"type": "integer", "minimum": 1, "description": "Epoch interval."},
        "gamma": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 0.1,
            "description": "Multiplicative learning rate factor.",
        },
    },
    ("step_size",),
)
COSINE_SCHEMA = obj(
    {
        "t_max": {"type": "integer", "minimum": 1, "description": "Explicit period in epochs."},
        "min_lr": {
            "type": "number",
            "minimum": 0,
            "default": 0.0,
            "description": "Minimum learning rate.",
        },
    },
    ("t_max",),
)
REGISTRY.register("scheduler", "step", STEP_LR_SCHEMA, torch.optim.lr_scheduler.StepLR)
REGISTRY.register(
    "scheduler",
    "cosine",
    COSINE_SCHEMA,
    lambda optimizer, t_max, min_lr: torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=min_lr
    ),
)
INPUT_SCHEMA = obj(
    {
        "fields": {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": {"type": "string"},
            "description": "Forward argument to batch field mapping.",
        }
    },
    ("fields",),
)
CONCAT_SCHEMA = obj(
    {
        "fields": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string"},
            "description": "Fields concatenated along the channel dimension.",
        },
        "argument": {"type": "string", "default": "x", "description": "Forward keyword argument."},
    },
    ("fields",),
)
KEY_SCHEMA = obj(
    {
        "key": {
            "type": "string",
            "description": "Mapping output key selecting the primary prediction.",
        }
    },
    ("key",),
)


def mapped_input(model, batch_fields, **params):
    selected = {arg: batch_fields[name] for arg, name in params["fields"].items()}
    if any(not torch.isfinite(x).all() for x in selected.values()):
        raise ValueError("Model input contains nonfinite values")
    return model(**selected)


def concat_input(model, batch_fields, **params):
    values = [batch_fields[name] for name in params["fields"]]
    if any(not torch.isfinite(x).all() for x in values):
        raise ValueError("Model input contains nonfinite values")
    return model(**{params["argument"]: torch.cat(values, dim=1)})


def tensor_output(value):
    if not isinstance(value, torch.Tensor):
        raise ValueError(
            "Tensor output adapter requires a Tensor; select an explicit structured output adapter"
        )
    return value


def key_output(value, *, key):
    if not isinstance(value, dict) or key not in value:
        raise ValueError("Configured model output key is absent")
    return tensor_output(value[key])


REGISTRY.register("model_input", "field_mapping", INPUT_SCHEMA, mapped_input)
REGISTRY.register("model_input", "channel_concat", CONCAT_SCHEMA, concat_input)
REGISTRY.register("model_output", "tensor", EMPTY, tensor_output)
REGISTRY.register("model_output", "key", KEY_SCHEMA, key_output)


def required_inputs(block):
    _, params = REGISTRY.resolve("model_input", block)
    fields = params["fields"]
    return tuple(dict.fromkeys(fields.values() if isinstance(fields, dict) else fields))


STRUCTURED_SCHEMA = obj(
    {
        "primary": {
            "type": "string",
            "minLength": 1,
            "description": "Mapping key containing the primary prediction.",
        },
        "auxiliary": {
            "type": "object",
            "additionalProperties": {"type": "string", "minLength": 1},
            "default": {},
            "description": "Auxiliary role to raw mapping key; only explicitly selected outputs are exposed.",
        },
    },
    ("primary",),
)
OBSERVED_L1_SCHEMA = obj(
    {
        "eps": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1e-6,
            "description": "Positive lower bound for the observed-count denominator.",
        }
    }
)
BCE_DICE_SCHEMA = obj(
    {
        "bce_weight": {
            "type": "number",
            "minimum": 0,
            "default": 0.5,
            "description": "BCE valid-element mean coefficient; zero disables this term.",
        },
        "dice_weight": {
            "type": "number",
            "minimum": 0,
            "default": 0.5,
            "description": "Mean per-valid-sample Dice loss coefficient; at least one BCE/Dice coefficient must be positive.",
        },
        "smooth": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1.0,
            "description": "Positive smoothing in each sample Dice numerator and denominator.",
        },
        "pos_weight": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "default": None,
            "description": "Optional positive-class BCE weight; denominator remains the valid-element count.",
        },
    }
)
HUNET_SCHEMA = obj(
    {
        **BCE_DICE_SCHEMA["properties"],
        "side_weight": {
            "type": "number",
            "minimum": 0,
            "description": "Coefficient for every side BCE/Dice loss; zero removes the side dependency.",
        },
    },
    ("side_weight",),
)


def structured_output(value, *, primary, auxiliary):
    if not isinstance(value, dict):
        raise ValueError("Structured output requires a mapping; adapt model output explicitly")
    missing = {primary, *auxiliary.values()} - set(value)
    if missing:
        raise ValueError(f"Configured model output keys are absent: {sorted(missing)}")
    return ForwardResult(value[primary], {role: value[key] for role, key in auxiliary.items()})


# Capabilities belong to adapters, never to per-task/model name lists.
tensor_output.auxiliary_names = lambda params: ()
key_output.auxiliary_names = lambda params: ()
structured_output.auxiliary_names = lambda params: tuple(params["auxiliary"])
REGISTRY.register("model_output", "structured", STRUCTURED_SCHEMA, structured_output)
REGISTRY.register("loss", "normalized_observed_l1", OBSERVED_L1_SCHEMA, OBSERVED_L1)
REGISTRY.register("loss", "bce_dice", BCE_DICE_SCHEMA, BCE_DICE)
REGISTRY.register("loss", "first_break_hunet", HUNET_SCHEMA, HUNET)


def validate_training_contract(config):
    component, params = REGISTRY.resolve("loss", config["loss"])
    loss = component.implementation
    if not isinstance(loss, LossDefinition):
        raise ValueError(
            "Registered loss requires a LossDefinition with explicit dependencies and population"
        )
    loss.validate(params)
    adapter, output_params = REGISTRY.resolve("model_output", config["model_output"])
    declared = getattr(adapter.implementation, "auxiliary_names", None)
    if declared is not None:
        missing = set(loss.auxiliary(params)) - set(declared(output_params))
        if missing:
            raise ValueError(
                f"Loss requires auxiliary outputs {sorted(missing)}; select an output adapter exposing them"
            )


# SSIM composites retain their distinct historical formulas and populations.
def _positive(default, description):
    return dict(type="number", default=default, exclusiveMinimum=0, description=description)


ANET_LOSS_SCHEMA = obj(
    {
        "lambda_l1": {
            "type": "number",
            "default": 1.0,
            "minimum": 0,
            "description": "Coefficient of L1 added to negative global-patch SSIM.",
        },
        "ssim_mode": {
            "type": "string",
            "enum": ["global_patch"],
            "default": "global_patch",
            "description": "Per-sample SSIM over all channels and spatial elements.",
        },
        "c1": _positive(1e-4, "Constant in the luminance factor."),
        "c2": _positive(9e-4, "Constant in the covariance factor."),
    }
)
WRDL_LOSS_SCHEMA = obj(
    {
        "ssim_weight": {
            "type": "number",
            "minimum": 0,
            "default": 1.0,
            "description": "Coefficient of 1-localSSIM; at least one loss weight must be positive.",
        },
        "huber_weight": {
            "type": "number",
            "minimum": 0,
            "default": 1.0,
            "description": "Coefficient of Huber.",
        },
        "huber_delta": _positive(1.0, "Huber quadratic-to-linear transition."),
        "window_size": {
            "type": "integer",
            "minimum": 3,
            "not": {"multipleOf": 2},
            "default": 11,
            "description": "Odd Gaussian SSIM window; retained zero padding includes edge centers.",
        },
        "window_sigma": _positive(1.5, "Gaussian window standard deviation."),
        "data_range": _positive(2.0, "Declared amplitude range for SSIM constants."),
        "c1_factor": _positive(0.01, "C1 equals (factor * data_range)**2."),
        "c2_factor": _positive(0.03, "C2 equals (factor * data_range)**2."),
    }
)
REGISTRY.register("loss", "anet_ssim_l1", ANET_LOSS_SCHEMA, ANET_SSIM_L1)
REGISTRY.register("loss", "ssim_l1", ANET_LOSS_SCHEMA, ANET_SSIM_L1)
REGISTRY.register("loss", "wrdl_ssim_huber", WRDL_LOSS_SCHEMA, WRDL_SSIM_HUBER)


FOURIER_L1_SCHEMA = obj(
    {
        "fft_norm": {
            "type": "string",
            "default": "backward",
            "enum": ["backward", "ortho", "forward"],
            "description": "FFT normalization; sum complex spectral differences within each sample, then batch mean.",
        }
    }
)
CFUNET_LOSS_SCHEMA = obj(
    {
        **FOURIER_L1_SCHEMA["properties"],
        "alpha": {
            "type": "number",
            "minimum": 0,
            "default": 1.0,
            "description": "Fourier coefficient added to half the coarse/final squared-error sample sums.",
        },
    }
)
REGISTRY.register("loss", "fourier_l1", FOURIER_L1_SCHEMA, FOURIER_L1)
REGISTRY.register("loss", "cfunet_mse_fourier", CFUNET_LOSS_SCHEMA, CFUNET)
