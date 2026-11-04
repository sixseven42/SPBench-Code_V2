"""Pinned ordinary-noise artifacts; all computation remains in shared components."""

from copy import deepcopy
from .selected_unet import PROTOCOL, _register_pinned_replay

ARTIFACTS = {
    "dncnn": (
        "565c9f7cd0e56fc787eba0a3e5d356ce419919bef13234d8e7db8100ab275f28",
        "b14bcf4bcb91e43ec3de953cdaddb6cf3b6a544bbff33ee4dfc49204b273f0ef",
        193,
        16,
        {"base_channels": 64, "depth": 17, "in_channels": 1, "kernel_size": 3, "out_channels": 1},
        "x",
    ),
    "SCRN": (
        "ebcbbfb2ae1c4dd5e968f692795c34897a732467d09c309b91c0b036e0f95d28",
        "583d937d0725bf17323c847f4ed7fc89b368ead6e83d137cb5ec8f6b5f49947b",
        199,
        38,
        {
            "in_nc": 1,
            "config": [1, 1, 1, 1, 1],
            "dim": 64,
            "drop_path_rate": 0.0,
            "input_resolution": 128,
        },
        "x0",
    ),
    "fbresnet": (
        "51da1d64c57995e86a3e9bda5378a7e867b0e6ced4f08ef3f1ab76c68868a1f6",
        "d13fe06665c34ca5a861ecad93f5ed4f25d09c05e528178e3c8f09bf4b27e475",
        195,
        16,
        {
            "in_channels": 1,
            "out_channels": 1,
            "num_residual_blocks": 8,
            "base_channels": 64,
            "kernel_size": 3,
            "edge_cnn_layers": 3,
            "feedback_lambda": 0.5,
            "feedback_threshold": 0.1,
            "max_feedback_iters": 20,
            "use_feedback": False,
            "training_feedback": False,
        },
        "x",
    ),
    "ffcnn": (
        "f75761c57ea69ae8962822480498fd0d6f9a42b558bbfbda702282753c5f1446",
        "651e3b0e8b308db3c60641763574841bb0433fb03a64d5167627a71f91c96bec",
        188,
        16,
        {
            "in_channels": 1,
            "out_channels": 1,
            "depth": 17,
            "base_channels": 64,
            "kernel_size": 3,
            "noise_level": 0.1,
            "downscale": 2,
            "pad_to_even": True,
        },
        "x",
    ),
}
PROTOCOLS, SCHEMAS = {}, {}
for _name, (_weights, _config, _epoch, _batch, _params, _input) in ARTIFACTS.items():
    _protocol = deepcopy(PROTOCOL)
    _protocol.update(
        checkpoint_sha256=_weights,
        embedded_config_sha256=_config,
        checkpoint_epoch=_epoch,
        batch_population="ordered_test_patches",
        model={"name": _name, "params": _params},
        model_input={"name": "field_mapping", "params": {"fields": {_input: "input"}}},
    )
    PROTOCOLS[_name] = _protocol
    SCHEMAS[_name] = _register_pinned_replay(f"selected_seg45_{_name.lower()}", _protocol, _batch)
