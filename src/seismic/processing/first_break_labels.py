"""Complete-trace step-label interpretation and explicit loss eligibility."""

import numpy as np
from .schema import obj

FIRST_BREAK_LABEL_VALIDITY_SCHEMA = obj(
    {
        "field": {
            "type": "string",
            "minLength": 1,
            "description": "Existing first_break_step_mask supervision field; never a model input.",
        },
    },
    ("field",),
)


def step_target_picks(target, label_valid=None):
    """Interpret complete binary step labels; never infer validity from a sentinel."""
    target = np.asarray(target)
    if target.ndim != 2 or target.dtype.kind not in "biuf":
        raise ValueError("First-break labels must be real binary trace/time arrays")
    valid = np.ones(target.shape, dtype=bool) if label_valid is None else np.asarray(label_valid)
    if valid.dtype != bool or valid.shape != target.shape:
        raise ValueError("Label validity must be boolean and match the step label")
    if not np.all((target[valid] == 0) | (target[valid] == 1)):
        raise ValueError(
            "Valid first-break labels must be explicit binary 0/1; supply validity for missing labels"
        )
    complete = valid.all(axis=1)
    selected = target[complete]
    if np.any(np.diff(selected.astype(np.int8), axis=1) < 0):
        raise ValueError("Complete first-break labels must be nondecreasing binary steps")
    positive = np.any(np.where(valid, target, 0) == 1, axis=1)
    supervised = complete & positive
    picks = np.where(supervised, np.argmax(np.where(valid, target, 0), axis=1), np.nan).astype(
        np.float64
    )
    return (
        picks,
        supervised,
        {
            "incomplete_label_traces": int((~complete).sum()),
            "no_arrival_label_traces": int((complete & ~positive).sum()),
        },
    )


def first_break_loss_validity(target, label_valid=None):
    """Exclude only complete all-zero traces; preserve existing partial validity."""
    # Reuse the evaluation label contract, without changing its exclusion counts.
    step_target_picks(target, label_valid)
    target = np.asarray(target)
    valid = np.ones(target.shape, dtype=bool) if label_valid is None else np.asarray(label_valid)
    no_arrival = valid.all(axis=1) & np.all(target == 0, axis=1)
    return valid & ~no_arrival[:, None]
