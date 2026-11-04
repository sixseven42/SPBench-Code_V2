"""Schemas for sample construction and input-derived signal transforms."""

from ..core.schema import resolve_parameters


def obj(properties, required=()):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


PAIR = {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 2, "maxItems": 2}
PATCH_SCHEMA = obj(
    {
        "size": {
            **PAIR,
            "description": "Patch trace/time shape; undersized gathers are right-padded.",
        },
        "stride": {
            **PAIR,
            "description": "Explicit two-axis stride; mutually exclusive with overlap.",
        },
        "overlap": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "description": "Stride becomes max(1,round(size*(1-overlap))) per axis.",
        },
    },
    ("size",),
)
NORMALIZE_SCHEMA = obj(
    {
        "method": {
            "enum": ["max_abs", "minmax", "mean_std", "pan2020_symmetric"],
            "description": "Reference normalization formula.",
        },
        "scope": {
            "enum": ["global", "gather", "trace", "patch"],
            "description": "Statistic population; patch currently supports max_abs only.",
        },
        "epsilon": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1e-6,
            "description": "Positive denominator floor saved with state.",
        },
        "state_source": {
            "type": "string",
            "minLength": 1,
            "description": "Current input field used to fit statistics; never a current label.",
        },
        "observed_mask": {
            "type": "string",
            "pattern": "^[A-Za-z_][A-Za-z0-9_]*$",
            "description": "Optional aligned input observation field: bool or numeric 0/1, where 1 means observed. Excludes missing points from fit statistics; requires missing_fill.",
        },
        "missing_fill": {
            "type": "number",
            "description": "Explicit finite normalized-domain fill for unobserved input points; required exactly when observed_mask is set. Does not mask targets or predictions.",
        },
        "apply_to": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
            "description": "Aligned fields transformed with the same state.",
        },
    },
    ("method", "scope", "state_source", "apply_to"),
)


def resolve_patch(params):
    params = resolve_parameters(PATCH_SCHEMA, params, location="patch")
    if ("stride" in params) == ("overlap" in params):
        raise ValueError("Specify exactly one of stride/overlap")
    if "stride" not in params:
        params["stride"] = [
            max(1, round(size * (1 - params["overlap"]))) for size in params["size"]
        ]
    return params


def resolve_normalize(params):
    params = resolve_parameters(NORMALIZE_SCHEMA, params, location="normalize")
    if ("observed_mask" in params) != ("missing_fill" in params):
        raise ValueError(
            "Specify observed_mask and missing_fill together; choose the normalized input fill explicitly"
        )
    if "observed_mask" in params:
        if params["scope"] == "trace":
            raise ValueError(
                "Observed-mask fitting supports global/gather/patch; per-trace fitting requires a separate empty-trace policy"
            )
        if params["observed_mask"] in {params["state_source"], "target", *params["apply_to"]}:
            raise ValueError(
                "observed_mask must be an independent input field, not the waveform, target, or a normalized field"
            )
        import math

        if not math.isfinite(params["missing_fill"]):
            raise ValueError(
                "missing_fill must be finite; choose a normalized-domain fill such as 0"
            )
    if params["scope"] == "patch" and params["method"] != "max_abs":
        raise ValueError(
            "Patch normalization currently implements only max_abs; select max_abs or a gather/global formula"
        )
    return params
