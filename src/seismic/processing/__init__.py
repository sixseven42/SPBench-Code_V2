"""Sample and signal primitives with explicit state and provenance."""

from .normalization import Normalizer, NormalizationState, validate_statistical_isolation
from .patches import plan_patches, extract_patch, OverlapAccumulator
from .randomness import source_rng

__all__ = [
    "Normalizer",
    "NormalizationState",
    "validate_statistical_isolation",
    "plan_patches",
    "extract_patch",
    "OverlapAccumulator",
    "source_rng",
]

from .pipeline import Pipeline, Transform, REGISTRY

__all__ += ["Pipeline", "Transform", "REGISTRY"]
