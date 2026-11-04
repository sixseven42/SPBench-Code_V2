"""Reference grid planning with explicit windows and structural padding."""

from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..data.records import SampleRef, json_text
from ._kernels import _gen_uniform_starts
from .schema import resolve_patch


def plan_patches(key, shape, params):
    """Build references only; never read data or assign train/test membership."""
    params = resolve_patch(params)
    if len(shape) != 2 or any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in shape
    ):
        raise ValueError("Patch source shape must be positive integer trace/time dimensions")
    h, w = params["size"]
    dh, dw = params["stride"]
    refs = []
    for t in _gen_uniform_starts(shape[0], h, dh):
        for u in _gen_uniform_starts(shape[1], w, dw):
            bounds = [int(t), min(int(t) + h, shape[0]), int(u), min(int(u) + w, shape[1])]
            identity = sha256(json_text([asdict(key), bounds, params["size"]]).encode()).hexdigest()
            refs.append(SampleRef(key, identity, *bounds, tuple(shape), (h, w)))
    return tuple(refs)


def extract_patch(array, ref):
    array = np.asarray(array)
    if array.shape != ref.original_shape:
        raise ValueError("Patch source shape differs from its reference")
    real = array[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
    output = np.zeros(ref.patch_shape, dtype=array.dtype)
    valid = np.zeros(ref.patch_shape, dtype=bool)
    h, w = real.shape
    output[:h, :w] = real
    valid[:h, :w] = True
    return output, valid


class OverlapAccumulator:
    """One gather's sum/count fusion, preserving absent coverage as NaN."""

    def __init__(self, key, shape, *, dtype=np.float64):
        if np.dtype(dtype).kind != "f":
            raise ValueError("Reconstruction accumulator dtype must be floating")
        self.key, self.shape = key, tuple(shape)
        self.total = np.zeros(shape, dtype=dtype)
        self.count = np.zeros(shape, dtype=np.int64)
        self._seen = set()

    def add(self, prediction, ref, *, prediction_valid=None):
        prediction = np.asarray(prediction)
        if (
            ref.key != self.key
            or ref.original_shape != self.shape
            or prediction.shape != ref.patch_shape
        ):
            raise ValueError("Prediction and sample reference do not match this gather accumulator")
        if ref.sample_id in self._seen:
            raise ValueError("Duplicate sample prediction; do not count it twice")
        if prediction_valid is None:
            prediction_valid = np.ones(ref.patch_shape, dtype=bool)
        if np.shape(prediction_valid) != ref.patch_shape or np.asarray(
            prediction_valid
        ).dtype != np.dtype(bool):
            raise ValueError("prediction_valid must be boolean with the exact patch shape")
        h, w = ref.trace_stop - ref.trace_start, ref.time_stop - ref.time_start
        valid = prediction_valid[:h, :w]
        values = prediction[:h, :w]
        if not np.all(np.isfinite(values[valid])):
            raise ValueError(
                "Valid predictions contain nonfinite values; mark missing predictions explicitly"
            )
        region = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
        self.total[region] += np.where(valid, values, 0)
        self.count[region] += valid
        self._seen.add(ref.sample_id)

    def finish(self):
        coverage = self.count > 0
        output = np.full(self.shape, np.nan, dtype=self.total.dtype)
        np.divide(self.total, self.count, out=output, where=coverage)
        return output, coverage, self.count.copy()
