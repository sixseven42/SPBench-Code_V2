"""Single parameter definitions for external data import."""

from ...core.schema import resolve_parameters


def obj(properties, required=()):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


HEADER = obj(
    {
        "name": {
            "type": "string",
            "pattern": "^[A-Za-z_][A-Za-z0-9_]*$",
            "description": "Stored header name.",
        },
        "byte": {
            "type": "integer",
            "minimum": 1,
            "maximum": 239,
            "description": "One-based offset in the 240-byte trace header.",
        },
        "dtype": {
            "enum": ["int16", "int32", "uint16", "uint32"],
            "description": "Header integer encoding.",
        },
    },
    ("name", "byte", "dtype"),
)
SOURCE = obj(
    {
        "path": {
            "type": "string",
            "minLength": 1,
            "description": "Explicit source path, relative to the config file if supplied.",
        },
        "format": {
            "enum": ["npy", "npz", "segy"],
            "description": "Source decoder; sgy files use segy.",
        },
        "key": {
            "type": "string",
            "minLength": 1,
            "description": "Required NPZ member, forbidden for other formats.",
        },
        "meaning": {
            "type": "string",
            "minLength": 1,
            "description": "Explicit physical meaning, never inferred from filenames.",
        },
        "units": {"type": "string", "description": "Optional physical units."},
        "related_to": {"type": "string", "description": "Optional existing field relation."},
        "validity_of": {
            "type": "string",
            "description": "Store this source as boolean validity of the named field instead of a waveform.",
        },
        "endian": {
            "enum": ["auto", "big", "little"],
            "description": "Per-source SEG-Y endian override.",
        },
    },
    ("path", "format", "meaning"),
)
ORGANIZATIONS = {
    "array": obj({}),
    "receiver_lines": obj(
        {
            **{
                key: {**HEADER, "description": description}
                for key, description in (
                    ("shot_header", "Contiguous shot identity; retained for whole-shot splitting."),
                    ("line_header", "Receiver line identity; nonzero values take precedence."),
                    ("x_header", "Raw receiver X header; coordinate scalar is not applied."),
                    ("y_header", "Raw receiver Y header; coordinate scalar is not applied."),
                )
            },
            "distance_floor": {
                "type": "number",
                "minimum": 0,
                "default": 1000.0,
                "description": "Minimum raw-coordinate neighbor jump threshold.",
            },
            "median_multiplier": {
                "type": "number",
                "exclusiveMinimum": 0,
                "default": 5.0,
                "description": "Multiplier of the median positive neighbor distance.",
            },
        },
        ("shot_header", "line_header", "x_header", "y_header"),
    ),
    "header_groups": obj(
        {
            "keys": {
                "type": "array",
                "items": HEADER,
                "minItems": 1,
                "description": "Ascending tuple of header grouping keys.",
            }
        },
        ("keys",),
    ),
    "fixed_traces": obj(
        {
            "traces_per_gather": {
                "type": "integer",
                "minimum": 1,
                "description": "Group size; incomplete tail is discarded.",
            }
        },
        ("traces_per_gather",),
    ),
}
IMPORT_SCHEMA = obj(
    {
        "sources": {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
            "additionalProperties": SOURCE,
            "description": "Field name to explicit source description.",
        },
        "primary_source": {
            "type": "string",
            "description": "Field whose source establishes organization and source metadata.",
        },
        "organization": obj(
            {"name": {"enum": list(ORGANIZATIONS)}, "params": {"type": "object"}},
            ("name", "params"),
        ),
        "trace_order": {
            "type": "array",
            "items": HEADER,
            "default": [],
            "description": "Stable ascending within-gather sort; empty preserves source order.",
        },
        "headers": {
            "type": "array",
            "items": HEADER,
            "default": [],
            "description": "Additional numeric trace headers to retain.",
        },
        "endian": {
            "enum": ["auto", "big", "little"],
            "default": "auto",
            "description": "Default SEG-Y byte order; auto must yield a unique supported layout.",
        },
        "geometry": {
            "type": "boolean",
            "default": False,
            "description": "Read standard SEG-Y source/receiver X/Y, scalar and coordinate units; never Z.",
        },
        "metadata": obj(
            {
                "dt_seconds": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": "Fallback sampling interval in seconds.",
                },
                "t0_seconds": {"type": "number", "description": "Fallback time origin in seconds."},
            }
        ),
        "output": {
            "type": "string",
            "minLength": 1,
            "description": "New HDF5 destination; existing files are never overwritten.",
        },
    },
    ("sources", "primary_source", "organization", "output"),
)
IMPORT_SCHEMA["properties"]["metadata"]["default"] = {}


def resolve_import(values):
    config = resolve_parameters(IMPORT_SCHEMA, values, location="import")
    # Pattern/additionalProperties maps are validated above; component defaults
    # are intentionally owned by the organization schema.
    organization = config["organization"]
    organization["params"] = resolve_parameters(
        ORGANIZATIONS[organization["name"]], organization["params"], location="organization.params"
    )
    if config["primary_source"] not in config["sources"]:
        raise ValueError("primary_source must name one of sources")
    if "validity_of" in config["sources"][config["primary_source"]]:
        raise ValueError("primary_source must be a waveform, not validity")
    formats = {s["format"] for s in config["sources"].values()}
    is_segy = formats == {"segy"}
    if "segy" in formats and not is_segy:
        raise ValueError(
            "Mixed SEG-Y/array pairing is unsupported; import paired sources in the same format family"
        )
    if (organization["name"] == "array") == is_segy:
        raise ValueError(
            "Use array organization for NPY/NPZ, header_groups, fixed_traces or receiver_lines for SEG-Y"
        )
    if not is_segy and (
        config["trace_order"]
        or config["headers"]
        or config["geometry"]
        or config["endian"] != "auto"
    ):
        raise ValueError("Trace header ordering/geometry/endian options require SEG-Y sources")
    for name, source in config["sources"].items():
        if (source["format"] == "npz") != ("key" in source):
            raise ValueError(f"{name}: NPZ requires an explicit key; NPY/SEG-Y must omit key")
        if source["format"] != "segy" and "endian" in source:
            raise ValueError(f"{name}: endian only applies to SEG-Y")
        if "validity_of" in source:
            target = source["validity_of"]
            if target not in config["sources"] or "validity_of" in config["sources"][target]:
                raise ValueError(f"{name}: validity_of must refer to an existing waveform field")
    return config
