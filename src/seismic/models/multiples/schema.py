"""Unique parameter contracts for the retained supervised multiples models."""

from ...processing.schema import obj


def integer(default, description):
    return dict(type="integer", minimum=1, default=default, description=description)


def choice(default, values, description):
    return dict(type="string", enum=values, default=default, description=description)


CHANNELS = {
    "in_channels": integer(1, "Input waveform channels."),
    "out_channels": integer(1, "Direct prediction channels; meaning belongs to the experiment."),
}
DNNDAT_SCHEMA = obj(
    {
        **CHANNELS,
        "dropout": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.5,
            "description": "Training-only Dropout2d after convolutions 12 and 15; zero disables it.",
        },
        "upsample_mode": choice(
            "nearest",
            ["nearest", "bilinear"],
            "Factor-two upsampling followed by skip-size correction.",
        ),
        "final_activation": choice(
            "tanh", ["tanh", "identity"], "Activation after convolution 28."
        ),
    }
)
SAGAN_SCHEMA = obj(
    {
        **CHANNELS,
        "base_channels": integer(
            64, "First encoder width; bottleneck width is 16 times this value."
        ),
        "norm": choice(
            "none",
            ["none", "batch", "instance"],
            "Convolution normalization; instance requires more than one bottleneck spatial element.",
        ),
        "final_activation": choice(
            "identity", ["identity", "tanh"], "Activation after output head."
        ),
    }
)
