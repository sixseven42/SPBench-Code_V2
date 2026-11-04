"""Shared training primitives independent of task-specific algorithms."""

from .losses import masked_mse

__all__ = ["masked_mse"]
