"""Task-independent dataset and sample assignment."""

from .assignment import SplitManifest, split_dataset, split_sources, load_manifest

__all__ = ["SplitManifest", "split_dataset", "split_sources", "load_manifest"]
