"""Selected SEG45 historical protocol boundary; contains no inference algorithms."""

from hashlib import sha256
from copy import deepcopy
from pathlib import Path
import json
import torch
import yaml
from ..core.schema import Registry

PROTOCOL = {
    "checkpoint_sha256": "6917ec2c1e35f0328f365e141d55c904bce83d0a2675a60e20cf70914d80abbd",
    "embedded_config_sha256": "27add8fa4fca1f0bcc3620df89c4c49c7f95b6b6caf6bc4af295c148382fa2a2",
    "source_sha256": "fb551f0817cead21c081cd2e565783ad04119a963eb87e7ba61e84a9a09d4794",
    "source_field": "clean",
    "source_gathers": 1809,
    "gather_shape": [201, 625],
    "source_dt_seconds": 0.008,
    "legacy_evaluation_dt": 0.002,
    "split": {
        "unit": "field_group",
        "group_fields": ["ffid"],
        "assignment": "explicit",
        "members": {"train": [0, 4, 8, 2, 6, 1, 3], "validation": [5], "test": [7]},
    },
    "test_ffid": 37,
    "test_gathers": 201,
    "test_start_gather": 1407,
    "model": {
        "name": "unet",
        "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
    },
    "normalization": {
        "method": "max_abs",
        "scope": "gather",
        "epsilon": 1e-6,
        "state_source": "clean_reference",
    },
    "noise": {
        "kind": "gaussian",
        "snr_db": 5.0,
        "seed": 42,
        "rng": "PCG64",
        "population": "selected_test_in_source_order",
    },
    "patch": {"size": [128, 256], "overlap": 0.5},
    "accumulator_dtype": "float32",
    "metric_domain": "reference_normalized_after_overlap_reconstruction",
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
        "eps": 1e-8,
    },
}
DESCRIPTIONS = {
    "checkpoint_sha256": "Exact selected historical weight bytes; other artifacts need another translator.",
    "embedded_config_sha256": "Canonical JSON digest of the complete checkpoint-bound old config.",
    "source_sha256": "Original SEG45 source content identity recorded by import.",
    "source_field": "Explicit clean waveform field in raw HDF5.",
    "source_gathers": "Complete fixed-block source population.",
    "gather_shape": "Trace/time shape; does not infer axes.",
    "source_dt_seconds": "Actual source metadata, never replaced by historical evaluation dt.",
    "legacy_evaluation_dt": "Historical frequency diagnostic dt only.",
    "split": "Shared splitter configuration, preserving sequential FFID groups.",
    "test_ffid": "Selected historical held-out group identity.",
    "test_gathers": "Required full historical test population.",
    "test_start_gather": "Expected first zero-based gather index in the original source order.",
    "model": "Shared registered architecture; state_dict loads strictly with unchanged keys.",
    "normalization": "Historical clean-reference scale, explicitly separated from new input-only policy.",
    "noise": "One reproducible ordered draw stream over the selected test population.",
    "patch": "Shared patch grid geometry.",
    "accumulator_dtype": "Historical reconstruction precision.",
    "metric_domain": "Compare normalized reconstructed arrays, before restoring original amplitude.",
    "metrics": "Historical scalar metrics in recorded order.",
    "metric_params": "Explicit scalar metric parameters consumed by the retained kernels.",
    "binned_params": "Explicit energy/frequency diagnostic parameters consumed by retained kernels.",
}


def _default_pinned_hashes(schema, protocol):
    """Keep exact artifact identities internal while accepting older explicit digests."""
    for key, value in protocol.items():
        if key.endswith("_sha256") or key == "source_hashes":
            schema["properties"][key]["default"] = deepcopy(value)
            if key in schema["required"]:
                schema["required"].remove(key)


def canonical_parameters(**params):
    """Discard validated display aliases without changing execution identity."""
    params.pop("source_files", None)
    return params


SOURCE_FILES = {"clean": "SEG_45Shot_shots1-9.sgy"}
REPLAY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {k: {"const": v, "description": DESCRIPTIONS[k]} for k, v in PROTOCOL.items()},
    "required": list(PROTOCOL),
}
REPLAY_SCHEMA["properties"].update(
    {
        "source_files": {
            "const": SOURCE_FILES,
            "description": "Readable original SEG-Y filenames, not runtime paths; omitted from canonical execution parameters.",
        },
        "batch_size": {
            "type": "integer",
            "minimum": 1,
            "maximum": 192,
            "default": 4,
            "description": "Inference microbatch; original GPU run used 192. Recorded explicitly for CPU execution.",
        },
        "max_figures": {
            "type": "integer",
            "minimum": 0,
            "default": 1,
            "description": "Display artifacts only; zero disables figures.",
        },
    }
)
_default_pinned_hashes(REPLAY_SCHEMA, PROTOCOL)
REGISTRY = Registry()
REGISTRY.register("replay", "selected_seg45_unet", REPLAY_SCHEMA, canonical_parameters)


def _register_pinned_replay(name, protocol, batch_size):
    schema = deepcopy(REPLAY_SCHEMA)
    for key, value in protocol.items():
        schema["properties"][key] = {
            "const": value,
            "description": DESCRIPTIONS.get(
                key,
                {
                    "checkpoint_epoch": "Exact zero-based epoch in the pinned artifact.",
                    "model_input": "Explicit shared input adapter preserving the historical forward argument.",
                    "batch_population": "Stream patches in test order across gather boundaries.",
                }.get(key),
            ),
        }
    schema["properties"]["batch_size"].update(
        maximum=batch_size,
        default=batch_size,
        description="Inference batch across gathers; defaults to the pinned historical batch. Smaller batches can change GPU rounding.",
    )
    schema["required"] = list(protocol)
    _default_pinned_hashes(schema, protocol)
    REGISTRY.register("replay", name, schema, canonical_parameters)
    return schema


# Independently pinned artifacts with the same characterized scientific protocol.
VARIANT_ARTIFACTS = {
    "res_unet": (
        "cd6efe59a6776d6dbf6f58ef9fa149dbe2ca8ac5027d59d9104e6434992190f0",
        "dcd4005fba5a4b55b3ac278400c7364d94551f1b6096302055ddb9a5095b9301",
        199,
        320,
    ),
    "atten_unet": (
        "cb686d754fd818a712979bc3ad7cd15eb05e40c7e3db0ab139106cf2ad9b02c5",
        "b0ba053fb0e4f6b58c2f1120ad29e7a885e0611dc462628103953f0d981f3029",
        198,
        360,
    ),
    "unet_plusplus": (
        "06acc82f1969d337566bf9ddebdf27cd152f5e164067342bb4a76335f53ac482",
        "15871e4bccc9766ccbcfa6a084245cd1a196d8c6846baa10dab4196c9e4b1f45",
        107,
        192,
    ),
}
VARIANT_PROTOCOLS = {}
VARIANT_SCHEMAS = {}
for _name, (_weight_hash, _config_hash, _epoch, _batch_size) in VARIANT_ARTIFACTS.items():
    _protocol = deepcopy(PROTOCOL)
    _protocol.update(
        checkpoint_sha256=_weight_hash,
        embedded_config_sha256=_config_hash,
        checkpoint_epoch=_epoch,
        batch_population="ordered_test_patches",
    )
    _protocol["model"]["name"] = _name
    VARIANT_PROTOCOLS[_name] = _protocol
    VARIANT_SCHEMAS[_name] = _register_pinned_replay(
        f"selected_seg45_{_name}", _protocol, _batch_size
    )


GPU_UNET_PROTOCOL = deepcopy(PROTOCOL)
GPU_UNET_PROTOCOL.update(checkpoint_epoch=199, batch_population="ordered_test_patches")
GPU_UNET_SCHEMA = _register_pinned_replay(
    "selected_seg45_unet_historical_batch", GPU_UNET_PROTOCOL, 192
)


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_replay(value):
    if isinstance(value, (str, Path)):
        value = yaml.safe_load(Path(value).read_text())
    component, params = REGISTRY.resolve("replay", value)
    return {"name": value["name"], "params": component.implementation(**params)}


def load_selected_checkpoint(path, params):
    if file_hash(path) != params["checkpoint_sha256"]:
        raise ValueError(
            "Historical checkpoint hash differs; use the selected original artifact, not guessed weights"
        )
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or set(value) != {
        "model",
        "optimizer",
        "scheduler",
        "epoch",
        "extras",
    }:
        raise ValueError(
            "Unsupported legacy checkpoint container; expected the characterized five keys"
        )
    if not isinstance(value["extras"], dict) or set(value["extras"]) != {"config"}:
        raise ValueError("Selected checkpoint requires its exact embedded configuration")
    config = value["extras"]["config"]
    digest = sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != params["embedded_config_sha256"]:
        raise ValueError("Historical embedded configuration identity differs")
    if "checkpoint_epoch" in params and value["epoch"] != params["checkpoint_epoch"]:
        raise ValueError("Historical checkpoint epoch differs")
    return value["model"], config
