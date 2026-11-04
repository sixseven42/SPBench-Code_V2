"""Single configuration schema for unit assignment."""

from ...core.schema import resolve_parameters

NAMES = ("train", "validation", "test")
SPLIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "unit": {
            "enum": ["gather", "field_group", "patch"],
            "default": "gather",
            "description": "Assign gathers, source-local constant-header groups, or preplanned samples.",
        },
        "group_fields": {
            "type": "array",
            "items": {"type": "string"},
            "uniqueItems": True,
            "default": [],
            "description": "Stored header names forming a field_group tuple.",
        },
        "assignment": {
            "enum": ["sequential", "random", "explicit"],
            "description": "Unit allocation algorithm.",
        },
        "ratios": {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0},
            "minItems": 3,
            "maxItems": 3,
            "description": "Positive weights in train/validation/test order; normalized before largest-remainder allocation.",
        },
        "counts": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 3,
            "maxItems": 3,
            "description": "Exact unit counts summing to all selected units.",
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "description": "Explicit PCG64 seed for random assignment only.",
        },
        "members": {
            "type": "object",
            "required": list(NAMES),
            "additionalProperties": False,
            "properties": {
                name: {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "minItems": 1,
                    "uniqueItems": True,
                }
                for name in NAMES
            },
            "description": "Explicit unit indices in deterministic source/gather order; cover every unit exactly once.",
        },
    },
    "required": ["assignment"],
}


def resolve_split(values):
    config = resolve_parameters(SPLIT_SCHEMA, values, location="split")
    if (config["unit"] == "field_group") != bool(config["group_fields"]):
        raise ValueError("group_fields must be nonempty exactly for field_group")
    if (config["assignment"] == "random") != ("seed" in config):
        raise ValueError("random requires seed; omit seed for other assignments")
    if config["assignment"] == "explicit":
        if "members" not in config or "ratios" in config or "counts" in config:
            raise ValueError("explicit requires members and forbids ratios/counts")
    elif ("ratios" in config) == ("counts" in config) or "members" in config:
        raise ValueError("Provide exactly one of ratios/counts for sequential/random")
    return config
