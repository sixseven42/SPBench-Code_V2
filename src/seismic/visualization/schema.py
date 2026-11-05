"""Single parameter source for independent validation visualization."""

from pathlib import Path
import yaml
from ..core import resolve_parameters


def obj(properties, required=()):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


SAMPLING_SCHEMA = obj(
    {
        "fixed_gathers": {
            "type": "integer",
            "minimum": 0,
            "default": 1,
            "description": "Validation gathers held fixed across epochs.",
        },
        "random_gathers": {
            "type": "integer",
            "minimum": 0,
            "default": 1,
            "description": "Epoch-seeded validation gathers excluding fixed members.",
        },
        "patches_per_random_gather": {
            "type": "integer",
            "minimum": 0,
            "default": 4,
            "description": "Unique display crops per random gather; capped by available positions.",
        },
        "patch_size": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 2,
            "maxItems": 2,
            "default": [128, 256],
            "description": "Display window [trace,time]; clipped to real shape, not a training patch override.",
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "default": 42,
            "description": "Independent sampling seed; neither model name nor training RNG is used.",
        },
    }
)
DISPLAY_SCHEMA = obj(
    {
        "percentile": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 100,
            "default": 99.0,
            "description": "Display-only amplitude percentile; probability uses [0,1].",
        },
    }
)
CHECKPOINT_SCHEMA = obj(
    {
        "interval": {
            "type": "integer",
            "minimum": 1,
            "default": 10,
            "description": "Select existing checkpoints at completed-epoch multiples; does not save weights.",
        },
        "include_final": {
            "type": "boolean",
            "default": True,
            "description": "Also select the configured final epoch when its periodic checkpoint exists.",
        },
    }
)
CONFIG_SCHEMA = obj(
    {
        "format": {"const": "seismic-next-visualization"},
        "schema_version": {"const": 1},
        "checkpoints": {**CHECKPOINT_SCHEMA, "default": {}},
        "sampling": {
            **obj(
                {"name": {"const": "fixed_random"}, "params": SAMPLING_SCHEMA}, ("name", "params")
            ),
            "default": {"name": "fixed_random", "params": {}},
        },
        "display": {
            **obj({"name": {"const": "comparison"}, "params": DISPLAY_SCHEMA}, ("name", "params")),
            "default": {"name": "comparison", "params": {}},
        },
    },
    ("format", "schema_version"),
)
RUNTIME_SCHEMA = obj(
    {
        "train_dir": {
            "type": "string",
            "minLength": 1,
            "description": "Training directory containing resolved_config.yaml and split_manifest.json.",
        },
        "output_dir": {
            "type": "string",
            "minLength": 1,
            "description": "Separate gallery directory; matching completed outputs may be reused.",
        },
        "checkpoint": {
            "type": ["string", "null"],
            "minLength": 1,
            "default": None,
            "description": "One checkpoint, including best.pt; null scans periodic epoch files.",
        },
        "sources": {
            "type": ["array", "null"],
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "default": None,
            "description": "Optional relocated original HDF5 files; stored identities must match the saved split.",
        },
        "device": {
            "type": "string",
            "pattern": "^(cpu|cuda(:[0-9]+)?)$",
            "default": "cpu",
            "description": "Explicit inference device; no GPU discovery or allocation.",
        },
        "num_threads": {
            "type": "integer",
            "minimum": 1,
            "default": 2,
            "description": "CPU threads per isolated inference worker.",
        },
        "workers": {
            "type": "integer",
            "minimum": 1,
            "default": 1,
            "description": "Concurrent checkpoint processes; GPU execution requires one worker.",
        },
        "cache_bytes": {
            "type": "integer",
            "minimum": 0,
            "default": 67108864,
            "description": "Prepared-gather cache per inference worker, in bytes.",
        },
        "poll_seconds": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 10,
            "description": "Polling delay while following atomically saved checkpoints.",
        },
    },
    ("train_dir", "output_dir"),
)


def load(value):
    return yaml.safe_load(Path(value).read_text()) if isinstance(value, (str, Path)) else value


def resolve(config, runtime):
    config = resolve_parameters(CONFIG_SCHEMA, load(config), location="visualization")
    runtime = resolve_parameters(RUNTIME_SCHEMA, load(runtime), location="visualization.runtime")
    p = config["sampling"]["params"]
    if p["fixed_gathers"] + p["random_gathers"] == 0:
        raise ValueError("Select at least one fixed or random validation gather")
    if runtime["device"] != "cpu" and runtime["workers"] != 1:
        raise ValueError("GPU visualization supports one worker; set workers=1 or use cpu")
    for name in ("train_dir", "output_dir", "checkpoint"):
        if runtime[name] is not None:
            runtime[name] = str(Path(runtime[name]).resolve())
    if runtime["sources"] is not None:
        runtime["sources"] = [str(Path(p).resolve()) for p in runtime["sources"]]
    train, output = Path(runtime["train_dir"]), Path(runtime["output_dir"])
    if train == output or train.is_relative_to(output):
        raise ValueError(
            "Use a separate gallery output directory, not the training directory or its parent"
        )
    return config, runtime
