"""Parameter contracts for ordinary ground-roll networks."""

from ...processing.schema import obj


def integer(default, minimum, description):
    return dict(type="integer", default=default, minimum=minimum, description=description)


def positive(default, description):
    return dict(type="number", default=default, exclusiveMinimum=0, description=description)


def odd(default, description):
    return {**integer(default, 1, description), "not": {"multipleOf": 2}}


CHANNELS = {
    "in_channels": integer(1, 1, "Input waveform channels."),
    "out_channels": integer(
        1, 1, "Output channels; DFB and Physics DNN require equality with input."
    ),
}
SANET_SCHEMA = obj(
    {
        **CHANNELS,
        "base_channels": integer(
            32, 1, "Hidden width; with blocks, at least the number of branches."
        ),
        "num_blocks": integer(8, 0, "Multi-branch attention block count; zero bypasses branches."),
        "kernel_sizes": {
            "type": ["array", "null"],
            "default": None,
            "items": {"type": "integer"},
            "description": "Null selects [3,5,7]; active blocks require a nonempty list of positive odd kernels.",
        },
    }
)
DFB_SCHEMA = obj(
    {
        **CHANNELS,
        "lowpass_sigma": positive(1.5, "Gaussian filter sigma in pixels."),
        "v_max": positive(
            3200.0, "Retained RT grid coefficient; does not consume physical dt/dx metadata."
        ),
        "n_velocities": {
            "type": "integer",
            "default": 0,
            "not": {"const": 1},
            "description": "Positive bin count >=2 capped at input width; <=0 uses min(9999,width).",
        },
        "cnn1_kernel_size": odd(5, "Low-frequency CNN odd kernel."),
        "cnn1_depth": integer(9, 2, "Low-frequency CNN convolution depth."),
        "cnn1_base_channels": integer(100, 1, "Low-frequency CNN hidden width."),
        "cnn2_kernel_size": odd(3, "High-frequency CNN odd kernel."),
        "cnn2_depth": integer(5, 2, "High-frequency CNN convolution depth."),
        "cnn2_base_channels": integer(64, 1, "High-frequency CNN hidden width."),
    }
)
PHYSICS_DNN_SCHEMA = obj(
    {
        **CHANNELS,
        "n_channels": integer(64, 1, "Internal feature width."),
        "n_mpic_blocks": integer(6, 0, "Residual modality block count."),
        "spatial_kernel_size": {
            "type": "integer",
            "default": 5,
            "description": "Positive odd kernel when spatial blocks are active.",
        },
        **{
            f"use_{name}": {"type": "boolean", "default": True, "description": description}
            for name, description in {
                "spatial": "Enable spatial convolutions.",
                "frequency": "Enable radial FFT gate and eagerly allocated per-bin weights.",
                "hilbert": "Retain the historical dim=-2 rFFT/scale/irFFT branch; not an analytic envelope.",
            }.items()
        },
        "freq_init_center": {
            "type": "number",
            "default": 0.15,
            "description": "Gate initialization; active frequency blocks require 0 < value <= 1.",
        },
        "freq_init_sigma": {
            "type": "number",
            "default": 0.05,
            "description": "Gate width initialization; active frequency blocks require 0 < value <= 1.",
        },
        "input_size": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {"type": "integer", "minimum": 1},
            "default": [256, 128],
            "description": "Canonical H,W for frequency parameters; runtime sizes interpolate weights, not inputs.",
        },
    }
)
PHYSICS_DNN_SCHEMA["allOf"] = [
    {
        "if": {"properties": {"n_mpic_blocks": {"minimum": 1}, "use_spatial": {"const": True}}},
        "then": {"properties": {"spatial_kernel_size": {"minimum": 1, "not": {"multipleOf": 2}}}},
    },
    {
        "if": {"properties": {"n_mpic_blocks": {"minimum": 1}, "use_frequency": {"const": True}}},
        "then": {
            "properties": {
                k: {"exclusiveMinimum": 0, "maximum": 1}
                for k in ("freq_init_center", "freq_init_sigma")
            }
        },
    },
]
