"""Metadata-only experiment eligibility, independent of allocation and storage."""

from .core import GatherSelection, select_gathers, resolve_selection, REGISTRY, MIN_TRACES_SCHEMA

__all__ = [
    "GatherSelection",
    "select_gathers",
    "resolve_selection",
    "REGISTRY",
    "MIN_TRACES_SCHEMA",
]
