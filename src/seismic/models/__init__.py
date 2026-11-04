"""Model construction independent of datasets and training loops."""

from .registry import REGISTRY, build_model, resolve_model

__all__ = ["REGISTRY", "build_model", "resolve_model"]
