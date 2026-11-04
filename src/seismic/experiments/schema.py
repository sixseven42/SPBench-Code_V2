"""Single source of truth for sequential batch plans and machine bindings."""

from copy import deepcopy
from ..processing.schema import obj
from ..config.resolver import RUNTIME_SCHEMA

PATH = {"type": "string", "minLength": 1}
REFERENCE = {
    "oneOf": [
        obj({"binding": PATH}, ("binding",)),
        obj({"job": PATH, "artifact": PATH}, ("job", "artifact")),
    ],
    "description": "External runtime.files binding or an earlier successful job artifact.",
}
TRAIN_SCHEMA = obj(
    {
        "config": {**PATH, "description": "Experiment YAML, relative to the batch plan file."},
        "seed": {
            "type": "integer",
            "minimum": 0,
            "description": "Optional experiment.seed only; split and degradation seeds remain explicit in the experiment.",
        },
        "resume": REFERENCE,
    },
    ("config",),
)
PREDICT_SCHEMA = obj(
    {
        "checkpoint": REFERENCE,
        "source_alias": {
            **PATH,
            "description": "Selected profile.sources alias; all sources are predicted without splitting.",
        },
        "compatibility": {
            **PATH,
            "description": "Optional pinned historical recipe YAML, relative to the plan.",
        },
    },
    ("checkpoint", "source_alias"),
)
TEST_SCHEMA = obj(
    {
        "checkpoint": REFERENCE,
        "manifest": REFERENCE,
        "source_alias": {
            **PATH,
            "description": "Selected profile.sources alias for all external test gathers.",
        },
        "preparation": {
            "enum": ["existing", "synthetic"],
            "description": "Explicit existing observations or fixed test-stage synthesis.",
        },
    },
    ("checkpoint", "preparation"),
)
ACTION_SCHEMAS = {"train": TRAIN_SCHEMA, "test": TEST_SCHEMA, "predict": PREDICT_SCHEMA}
JOB_SCHEMA = obj(
    {
        "id": {
            "type": "string",
            "pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$",
            "description": "Unique readable directory-safe job identity.",
        },
        "name": {"enum": list(ACTION_SCHEMAS), "description": "Existing public API action."},
        "params": {
            "type": "object",
            "description": "Action-owned parameters, validated against the corresponding schema.",
        },
        "profile": {
            "type": "string",
            "default": "default",
            "minLength": 1,
            "description": "Machine profile name in the batch runtime.",
        },
    },
    ("id", "name", "params"),
)
BATCH_SCHEMA = obj(
    {
        "format": {"const": "seismic-next-batch", "description": "Batch plan schema identity."},
        "schema_version": {"const": 1, "description": "Batch plan schema version."},
        "on_failure": {
            "enum": ["continue", "stop"],
            "default": "continue",
            "description": "Continue independent jobs or stop after a failed action; interrupted processes always stop.",
        },
        "jobs": {
            "type": "array",
            "minItems": 1,
            "items": JOB_SCHEMA,
            "description": "Ordered explicit jobs; references must name an earlier job.",
        },
    },
    ("format", "schema_version", "jobs"),
)
PROFILE_SCHEMA = deepcopy(RUNTIME_SCHEMA)
for key in ("output_dir", "resume"):
    PROFILE_SCHEMA["properties"].pop(key)
PROFILE_SCHEMA["required"] = []
BATCH_RUNTIME_SCHEMA = obj(
    {
        "output_dir": {
            **PATH,
            "description": "Batch workspace; an existing matching workspace resumes without overwriting attempts.",
        },
        "profiles": {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": PROFILE_SCHEMA,
            "description": "Named existing single-run resources and dataset path bindings.",
        },
        "files": {
            "type": "object",
            "additionalProperties": PATH,
            "default": {},
            "description": "Named external checkpoint or split-manifest paths; no user-supplied digests.",
        },
    },
    ("output_dir", "profiles"),
)
