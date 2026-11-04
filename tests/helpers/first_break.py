"""Shared deterministic test data, without test collection dependencies."""

import numpy as np
from seismic.data import GatherRecord, GatherKey, FieldSpec


def make_record(n=3, width=18, labels=True):
    x = np.random.default_rng(n).normal(size=(n, width)).astype(np.float32)
    fields = {"input": x}
    specs = {"input": FieldSpec(("trace", "time"), "waveform")}
    if labels:
        fields["target"] = (np.arange(width)[None, :] >= (np.arange(n) + 2)[:, None]).astype(
            np.float32
        )
        specs["target"] = FieldSpec(("trace", "time"), "first_break_step_mask")
    return GatherRecord(
        fields,
        specs,
        np.arange(n) * 3,
        sampling={"dt_seconds": 0.004, "t0_seconds": 0.1},
        key=GatherKey("test", 1, 0),
    )
