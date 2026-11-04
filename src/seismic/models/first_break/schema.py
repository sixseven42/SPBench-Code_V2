"""Unique parameters for the remaining ordinary first-break architectures."""


def integer(default, minimum, description):
    return {"type": "integer", "minimum": minimum, "default": default, "description": description}


def obj(properties):
    return {"type": "object", "additionalProperties": False, "properties": properties}


def levels(default, minimum, description):
    return {
        "type": "array",
        "items": {"type": "integer", "minimum": minimum},
        "minItems": 4,
        "maxItems": 4,
        "default": default,
        "description": description,
    }


CHANNELS = {
    "in_channels": integer(1, 1, "Input channels."),
    "out_channels": integer(1, 1, "Output logit channels; independent of input channels."),
}
ODD_KERNEL = {**integer(3, 1, "Positive odd convolution kernel size."), "not": {"multipleOf": 2}}
DNCNN_SEG_SCHEMA = obj(
    {
        **CHANNELS,
        "depth": integer(17, 2, "Number of convolution layers."),
        "base_channels": integer(64, 1, "Hidden convolution width."),
        "kernel_size": ODD_KERNEL,
    }
)
DSU_NET_SCHEMA = obj(
    {
        **CHANNELS,
        "channels": levels([32, 64, 128, 256], 1, "Four encoder widths in order."),
        "kernel_size": ODD_KERNEL,
        "extension_scope": {
            "type": "number",
            "minimum": 0,
            "default": 4.0,
            "description": "Multiplier of accumulated snake offsets in raw pixel coordinates.",
        },
        "pad_multiple": {
            **integer(8, 8, "Bottom/right zero-padding multiple; output is cropped to input size."),
            "multipleOf": 8,
        },
    }
)
STUNET_SCHEMA = obj(
    {
        **CHANNELS,
        "embed_dim": integer(
            96, 1, "Stage-zero width; nonempty stages must divide evenly into their heads."
        ),
        "patch_size": integer(
            4,
            1,
            "Internal nonoverlapping square patch projection size, unrelated to dataset windows.",
        ),
        "depths": levels([2, 2, 6, 2], 0, "Swin blocks in four stages; zero blocks are supported."),
        "num_heads": levels([3, 6, 12, 24], 1, "Attention heads for each nonempty stage."),
        "window_size": integer(
            7, 1, "Attention window width; alternate blocks use half-window shifts."
        ),
        "mlp_ratio": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 4.0,
            "description": "MLP hidden-width multiplier; each active stage must have positive integer width.",
        },
        "qkv_bias": {
            "type": "boolean",
            "default": True,
            "description": "Include attention projection bias.",
        },
        **{
            k: {
                "type": "number",
                "minimum": 0,
                **({"exclusiveMaximum": 1} if k == "drop_path_rate" else {"maximum": 1}),
                "default": d,
                "description": desc,
            }
            for k, d, desc in (
                ("drop_rate", 0.0, "MLP/projection dropout probability."),
                ("attn_drop_rate", 0.0, "Attention dropout probability."),
                ("drop_path_rate", 0.1, "Maximum linearly spaced stochastic-depth probability."),
            )
        },
        "dilations": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "default": [1, 2, 4, 8],
            "description": "Bottleneck residual convolution dilation sequence; empty disables these blocks.",
        },
    }
)
HUNET_MODEL_SCHEMA = obj(
    {
        **CHANNELS,
        "depth": integer(4, 2, "Encoder levels; returns depth+1 side outputs when enabled."),
        "base_channels": integer(32, 1, "Stage-zero convolution width."),
        "return_sides": {
            "type": "boolean",
            "default": True,
            "description": "Return a fused/sides mapping for deep supervision; false returns only fused logits.",
        },
    }
)
