"""Shared test-only normalization helpers; no production registration."""

import numpy as np
from seismic.data import SampleRef


def whole(record):
    shape = record.fields["input"].shape
    return SampleRef(
        record.key, f"whole-{record.key.gather_id}", 0, shape[0], 0, shape[1], shape, shape
    )


class MemoryReader:
    def __init__(self, records):
        self.records = {r.key: r for r in records}
        self.calls = []

    def read(self, key):
        self.calls.append(key)
        return self.records[key]


def expected_stats(values, method):
    x = np.asarray(values, dtype=np.float64)
    if method == "mean_std":
        return {"mean": x.mean(), "std": x.std()}
    if method == "minmax":
        return {"min": x.min(), "max": x.max()}
    return {"max_abs": np.abs(x).max()}


def formula(values, stats, method):
    x = np.asarray(values, dtype=np.float64)
    if method == "mean_std":
        return (x - stats["mean"]) / max(stats["std"], 1e-6)
    if method == "minmax":
        return (x - stats["min"]) / max(stats["max"] - stats["min"], 1e-6)
    scaled = x / max(stats["max_abs"], 1e-6)
    return (scaled + 1) / 2 if method == "pan2020_symmetric" else scaled


def close(actual, expected, dtype):
    # Float32 reductions/affine arithmetic and overlap fusion accumulate rounding;
    # float64 uses a tighter bound. Absolute allowance is scaled to signal size.
    rtol, atol = (1e-5, 1e-6) if np.dtype(dtype) == np.dtype("float32") else (1e-10, 1e-12)
    scale = max(float(np.abs(expected).max()), 1)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale)
