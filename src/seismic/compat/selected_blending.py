"""Pinned ordinary T02 blending artifact; all algorithms remain shared."""

from copy import deepcopy
from .selected_unet import REGISTRY, canonical_parameters

PROTOCOL = {
    "checkpoint_sha256": "5183a0a1fa3e39d2f916b732ee3ff7c3298bf150ad5290b4bdc2fbd028afbcb2",
    "embedded_config_sha256": "ba734e1f8f88d239c57785e9802255ef4a704746f277ce3649ed468d8d272aeb",
    "source_hashes": {
        "input": "7ecd4b269c137934e71ae27b38374dd5af1eed6a65940481ad22c405e7b6a095",
        "target": "db09b7a94b293081cf6bb70c16f8e9fe2b99c17d8daad88fd3d842aba6a80030",
    },
    "checkpoint_epoch": 195,
    "model": {
        "name": "unet",
        "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
    },
    "preparation": "paired_loaded_source",
    "source_fields": {"input": "input", "clean": "target"},
    "source_gathers": 386,
    "gather_shape": [270, 2000],
    "source_dt_seconds": 0.002,
    "legacy_evaluation_dt": 0.002,
    "split": {"unit": "gather", "assignment": "sequential", "counts": [300, 43, 43]},
    "test_gathers": 43,
    "test_start_gather": 343,
    "normalization": {
        "method": "max_abs",
        "scope": "gather",
        "epsilon": 1e-06,
        "state_source": "input",
        "fit_population": "current_gather",
    },
    "patch": {"size": [128, 256], "overlap": 0.5},
    "accumulator_dtype": "float32",
    "batch_population": "ordered_test_patches",
    "prediction_kind": "direct_clean",
    "metric_reconstruct_inputs": True,
    "metric_protocol": "blending_b1",
    "metric_domain": "input_normalized_clean_after_overlap",
    "snr_min_signal_energy": 1e-08,
    "receiver_coordinates_sha256": "36a2bb0b4af13997b345eaa3f42a10e33ada3bd9734c02a74959e304a1221d38",
    "source_ffid_range": [1, 271],
    "frozen_hashes": {
        "metrics_summary.json": "0c94e10cc211c93c119780d22f73dc6bf6c93aa5bc7e87667797c1421ebbe87f",
        "metrics_per_shot.csv": "3b4fb5bf98cef9480cfe3a9bfc769c8ae1bcb41f901a8ae245690e0699eeca88",
    },
    "batch_size": 360,
    "metrics": ["snr", "psnr", "ssim", "mae", "mse", "rmse"],
    "metric_params": {
        "psnr_peak": 1.0,
        "ssim_data_range": 2.0,
        "eps": 1e-12,
        "ssim_window_size": 11,
        "ssim_sigma": 1.5,
    },
    "binned_params": {
        "eb_enabled": True,
        "eb_bins": [[5, 20], [20, 40], [40, 70], [70, 100]],
        "eb_smooth_sigma": 1.0,
        "fb_enabled": True,
        "fb_rel_threshold": 0.001,
        "fb_band_ratios": [0.2, 0.3, 0.3, 0.2],
        "fb_band_names": ["low", "mid", "high", "very_high"],
        "fb_taper_width": None,
        "eps": 1e-08,
    },
}
SOURCE_FILES = {
    "input": "T02_pseudo_deblended_common_receiver_mod.sgy",
    "target": "T02_forwarding_acoustic_common_receiver.sgy",
}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        k: {
            "const": v,
            "default": v,
            "description": "Pinned historical " + k.replace("_", " ") + ".",
        }
        for k, v in PROTOCOL.items()
    },
}
SCHEMA["properties"]["source_files"] = {
    "const": SOURCE_FILES,
    "description": "Readable original filenames; runtime supplies paths.",
}
REGISTRY.register("replay", "selected_blending_unet", SCHEMA, canonical_parameters)


# Same audited T02_mod preprocessing and evaluation, with model-specific artifacts.
VARIANT_ARTIFACTS = {
    "dncnn": {
        "checkpoint_sha256": "fa307fe6bd104141c17bd2090cbee8a113950e0620acdb509d52dcda3b00bec2",
        "embedded_config_sha256": "326f4be32162528bb4ebfc75fb62135c57de05436cc0e22a92eca7277aaedd9e",
        "model": {
            "name": "dncnn",
            "params": {
                "in_channels": 1,
                "out_channels": 1,
                "depth": 17,
                "base_channels": 64,
                "kernel_size": 3,
            },
        },
        "frozen_hashes": {
            "metrics_summary.json": "a83bb1b47c35731b588d692b5f01a1fcfcd68bc451967b3dc3601d9bc8270eec",
            "metrics_per_shot.csv": "b3c814c89d917f9889f74f4fcdca97816cbfb6270f65016d5bec3869a47fdd79",
        },
        "checkpoint_epoch": 165,
        "batch_size": 142,
    },
    "res_unet": {
        "checkpoint_sha256": "b3e3bb702200a1b1c73c5f6bb4af4c6b97d9d5a50861b95fae81aaf9ef791c29",
        "embedded_config_sha256": "d6e2e259aa2f346345b2161b0866abb803c0e69219d405a3eafb9df7d91d20c0",
        "model": {
            "name": "res_unet",
            "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
        },
        "frozen_hashes": {
            "metrics_summary.json": "2e0f4109d14e81ad707722eb11efac2f15ec7073c1639fedc07692498e65a7b8",
            "metrics_per_shot.csv": "d10f629cadb7be709d4d0c2ad3d2ac701057d9e09f8674c334fef102c7430e5e",
        },
        "checkpoint_epoch": 189,
        "batch_size": 320,
    },
    "atten_unet": {
        "checkpoint_sha256": "77072b6dc06b605e76237fa4d1996640dcd836d125480ec9bbe9272080e1da86",
        "embedded_config_sha256": "ddd6c6acd1d3eb6b7778a643aa9de0eeb7f120825f62c0a9c9bb210f088a6c25",
        "model": {
            "name": "atten_unet",
            "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
        },
        "frozen_hashes": {
            "metrics_summary.json": "c52f0efcbed4dd95be4297f26ad606f9c339cb7cb0c357396f18a3b2abdc7fcc",
            "metrics_per_shot.csv": "54afc0651011faea72b44e117aafc3f866ffd15f984995e56b08f4211e39428f",
        },
        "checkpoint_epoch": 190,
        "batch_size": 360,
    },
}

VARIANT_PROTOCOLS = {}
VARIANT_SCHEMAS = {}
for _name, _artifact in VARIANT_ARTIFACTS.items():
    _protocol = {**deepcopy(PROTOCOL), **deepcopy(_artifact)}
    _schema = deepcopy(SCHEMA)
    for _key, _value in _artifact.items():
        _schema["properties"][_key].update(const=deepcopy(_value), default=deepcopy(_value))
    VARIANT_PROTOCOLS[_name] = _protocol
    VARIANT_SCHEMAS[_name] = _schema
    REGISTRY.register("replay", "selected_blending_" + _name, _schema, canonical_parameters)
