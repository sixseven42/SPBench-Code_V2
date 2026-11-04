"""Ordinary models use the same schema registry and training interface."""

from ..core import Registry
from .common import UNet, DnCNN, ResUNet, AttentionUNet, UNetPlusPlus, FBResNet, FFCNN
from .common.enhanced_unet import EnhancedAttentionUNet
from .interpolation import Li2022CAUNet, Liu2022WRDL, Yu2022ANet, Park2022CFUNet
from .interpolation.schema import CAUNET_SCHEMA, WRDL_SCHEMA, ANET_SCHEMA, CFUNET_SCHEMA
from .first_break import FirstBreakUNet, FirstBreakResUNet, FirstBreakAttentionUNet
from .first_break import DnCNNSeg, DSUNet, STUNet, HUNet
from .first_break.schema import DNCNN_SEG_SCHEMA, DSU_NET_SCHEMA, STUNET_SCHEMA, HUNET_MODEL_SCHEMA
from .multiples import DNNDAT, SAGAN
from .multiples.schema import DNNDAT_SCHEMA, SAGAN_SCHEMA
from .ground_roll import SANet, DFBCNN, PhysicsConstrainedDNN
from .ground_roll.schema import SANET_SCHEMA, DFB_SCHEMA, PHYSICS_DNN_SCHEMA


def integer(default, minimum, description):
    return {"type": "integer", "minimum": minimum, "default": default, "description": description}


UNET_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "in_channels": integer(1, 1, "Input channels."),
        "out_channels": integer(1, 1, "Output channels."),
        "base_channels": integer(32, 1, "First encoder width."),
        "depth": integer(4, 2, "Encoder/pooling depth."),
    },
}
DNCNN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "in_channels": integer(1, 1, "Input channels; equals output for residual reconstruction."),
        "out_channels": integer(1, 1, "Output channels; equals input."),
        "depth": integer(17, 2, "Convolution depth."),
        "base_channels": integer(64, 1, "Hidden channel width."),
        "kernel_size": {
            **integer(3, 1, "Odd kernel preserving spatial shape."),
            "not": {"multipleOf": 2},
        },
    },
}
FBRESNET_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "in_channels": integer(1, 1, "Input channels; must equal output channels."),
        "out_channels": integer(1, 1, "Output channels; must equal input channels."),
        "num_residual_blocks": integer(8, 1, "Number of residual backbone blocks."),
        "base_channels": integer(64, 1, "Backbone hidden width."),
        "kernel_size": {
            **integer(3, 1, "Odd convolution kernel preserving shape."),
            "not": {"multipleOf": 2},
        },
        "edge_cnn_layers": integer(3, 1, "CNN edge depth around the residual blocks."),
        "feedback_lambda": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "default": 0.5,
            "description": "Convex update weight on the current input.",
        },
        "feedback_threshold": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 0.1,
            "description": "Stopping energy relative to the initial residual energy, per sample.",
        },
        "max_feedback_iters": integer(20, 1, "Maximum core evaluations when feedback is enabled."),
        "use_feedback": {
            "type": "boolean",
            "default": False,
            "description": "Enable feedback during evaluation.",
        },
        "training_feedback": {
            "type": "boolean",
            "default": False,
            "description": "Also enable feedback during training; requires use_feedback.",
        },
    },
}
FFCNN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "in_channels": integer(1, 1, "Input waveform channels."),
        "out_channels": integer(1, 1, "Output waveform channels."),
        "depth": integer(17, 2, "Low-resolution convolution depth."),
        "base_channels": integer(64, 1, "Low-resolution hidden width."),
        "kernel_size": {
            **integer(3, 1, "Odd convolution kernel preserving shape."),
            "not": {"multipleOf": 2},
        },
        "noise_level": {
            "type": "number",
            "minimum": 0,
            "default": 0.1,
            "description": "Constant model-side conditioning map in the input amplitude domain; not SNR in dB.",
        },
        "downscale": integer(2, 1, "Pixel-unshuffle/shuffle spatial factor."),
        "pad_to_even": {
            "type": "boolean",
            "default": True,
            "description": "Replicate bottom/right edges to multiples of downscale, then crop; false requires divisible sizes.",
        },
    },
}
SCRN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "in_nc": integer(1, 1, "Input and output waveform channels."),
        "config": {
            "type": ["array", "null"],
            "default": None,
            "minItems": 5,
            "maxItems": 5,
            "items": {"type": "integer", "minimum": 0},
            "description": "Five stage block counts; null means [1,1,1,1,1]. Zero-block stages are supported.",
        },
        "dim": integer(
            64, 1, "Hidden width; must be a multiple of 64 when attention blocks are present."
        ),
        "drop_path_rate": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "default": 0.0,
            "description": "Linearly scheduled training-only stochastic-depth probability.",
        },
        "input_resolution": integer(
            128,
            1,
            "Configured resolution deciding shifted-window use; <=8 disables shifts, not a resize operation.",
        ),
    },
    "allOf": [
        {
            "if": {
                "properties": {
                    "config": {
                        "anyOf": [
                            {"type": "null"},
                            {"type": "array", "contains": {"type": "integer", "minimum": 1}},
                        ]
                    }
                }
            },
            "then": {"properties": {"dim": {"minimum": 64, "multipleOf": 64}}},
        }
    ],
}


def _build_scrn(**params):
    try:
        from .common.scrn import SCRN
    except ImportError as error:
        raise ImportError(
            "SCRN requires the scrn extra; install seismic-benchmark-next[scrn]."
        ) from error
    return SCRN(**params)


REGISTRY = Registry()
REGISTRY.register("model", "unet", UNET_SCHEMA, UNet)
REGISTRY.register("model", "dncnn", DNCNN_SCHEMA, DnCNN)
REGISTRY.register("model", "res_unet", UNET_SCHEMA, ResUNet)
REGISTRY.register("model", "atten_unet", UNET_SCHEMA, AttentionUNet)
REGISTRY.register("model", "unet_plusplus", UNET_SCHEMA, UNetPlusPlus)
REGISTRY.register("model", "fbresnet", FBRESNET_SCHEMA, FBResNet)
REGISTRY.register("model", "ffcnn", FFCNN_SCHEMA, FFCNN)
REGISTRY.register("model", "SCRN", SCRN_SCHEMA, _build_scrn)
REGISTRY.register("model", "sanet", SANET_SCHEMA, SANet)
REGISTRY.register("model", "dfb_cnn", DFB_SCHEMA, DFBCNN)
REGISTRY.register("model", "physics_dnn", PHYSICS_DNN_SCHEMA, PhysicsConstrainedDNN)
REGISTRY.register("model", "enhanced_atten_unet", UNET_SCHEMA, EnhancedAttentionUNet)

REGISTRY.register("model", "dnndat", DNNDAT_SCHEMA, DNNDAT)
REGISTRY.register("model", "sagan", SAGAN_SCHEMA, SAGAN)

REGISTRY.register("model", "li2022_caunet", CAUNET_SCHEMA, Li2022CAUNet)
REGISTRY.register("model", "liu2022_wrdl", WRDL_SCHEMA, Liu2022WRDL)
REGISTRY.register("model", "yu2022_anet", ANET_SCHEMA, Yu2022ANet)


REGISTRY.register("model", "park2022_cfunet", CFUNET_SCHEMA, Park2022CFUNet)


REGISTRY.register("model", "first_break_unet", UNET_SCHEMA, FirstBreakUNet)
REGISTRY.register("model", "first_break_res_unet", UNET_SCHEMA, FirstBreakResUNet)
REGISTRY.register("model", "first_break_atten_unet", UNET_SCHEMA, FirstBreakAttentionUNet)


REGISTRY.register("model", "dncnn_seg", DNCNN_SEG_SCHEMA, DnCNNSeg)
REGISTRY.register("model", "dsu_net", DSU_NET_SCHEMA, DSUNet)
REGISTRY.register("model", "stunet", STUNET_SCHEMA, STUNet)
REGISTRY.register("model", "hunet", HUNET_MODEL_SCHEMA, HUNet)


def resolve_model(block):
    return REGISTRY.resolve("model", block)


def build_model(block):
    component, params = resolve_model(block)
    return component.implementation(**params)
