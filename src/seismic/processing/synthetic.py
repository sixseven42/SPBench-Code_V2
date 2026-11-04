"""Explicit ordered synthetic preparation; never an input-only prediction transform."""

import numpy as np
from . import _kernels


def normalized_gaussian_sequence(records, *, field, method, epsilon, snr_db, seed):
    """Yield (record, input, reference, state), sharing one PCG64 draw sequence.

    The caller selects the complete ordered population before this operation.
    No derived data are persisted and no labels enter ordinary prediction.
    """
    rng = np.random.default_rng(seed)
    for record in records:
        clean = np.asarray(record.fields[field], dtype=np.float32)
        if clean.ndim != 2 or not np.isfinite(clean).all():
            raise ValueError("Synthetic preparation requires finite 2D clean gathers")
        reference, state = _kernels.normalize(clean, mode=method, per="shot", epsilon=epsilon)
        noisy, _ = _kernels.add_noise(reference, kind="gaussian", snr_db=snr_db, rng=rng)
        yield record, noisy, reference, state
