"""Standard result persistence built on shared data storage."""

from .hdf5 import PredictionRecord, PredictionField, write_predictions, read_predictions

__all__ = ["PredictionField", "PredictionRecord", "write_predictions", "read_predictions"]
