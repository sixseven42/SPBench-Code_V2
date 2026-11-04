"""Result collection paths; independent of training dependencies."""

from ..processing.schema import obj

PATH = {"type": "string", "minLength": 1}

COLLECTION_SCHEMA = obj(
    {
        "sources": {
            "type": "array",
            "minItems": 1,
            "items": PATH,
            "description": "Explicit batch or single-run directories; relative paths use the current directory.",
        },
        "output_dir": {
            **PATH,
            "description": "New directory outside input trees for results.csv, results.md and results.json.",
        },
    },
    ("sources", "output_dir"),
)
