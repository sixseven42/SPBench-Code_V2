"""Original-domain restoration metrics with explicit coverage and denominators."""

import numpy as np


def evaluate_prediction(
    prediction,
    target,
    *,
    coverage,
    prediction_valid,
    label_valid=None,
    metrics=("mse", "mae", "snr"),
):
    if (
        prediction.shape != target.shape
        or coverage.shape != target.shape
        or prediction_valid.shape != target.shape
    ):
        raise ValueError("Metric fields and masks must have identical shapes")
    if label_valid is None:
        label_valid = np.ones_like(coverage)
    if label_valid.shape != target.shape or any(
        mask.dtype != np.dtype(bool) for mask in (coverage, prediction_valid, label_valid)
    ):
        raise ValueError("Metric masks must be boolean and exactly aligned")
    if set(metrics) - {"mse", "mae", "snr"}:
        raise ValueError(
            "Unregistered metric name; add its explicit domain/denominator implementation"
        )
    requested = coverage & label_valid
    missing = requested & ~prediction_valid
    # Missing predictions cannot improve a reconstruction score by disappearing
    # from its denominator; report unavailable instead of scoring a subset.
    count = int(requested.sum())
    summary = {
        "eligible_elements": count,
        "missing_predictions": int(missing.sum()),
        "domain": "original_amplitude",
    }
    if count == 0 or missing.any():
        return {**summary, "status": "unavailable", "values": {}}
    p = prediction[requested].astype(np.float64)
    y = target[requested].astype(np.float64)
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Metric eligible values must be finite")
    error = p - y
    values = {}
    special = {}
    for name in metrics:
        if name == "mse":
            value = float(np.square(error).mean())
        elif name == "mae":
            value = float(np.abs(error).mean())
        else:
            signal = float(np.square(y).sum())
            noise = float(np.square(error).sum())
            value = (
                10 * np.log10(signal / noise)
                if signal > 0 and noise > 0
                else float("inf")
                if signal > 0
                else float("nan")
                if noise == 0
                else float("-inf")
            )
        if np.isfinite(value):
            values[name] = float(value)
        else:
            values[name] = None
            special[name] = "nan" if np.isnan(value) else "+inf" if value > 0 else "-inf"
    return {**summary, "status": "available", "values": values, "nonfinite": special}


def aggregate_gathers(rows):
    names = {name for row in rows for name in row.get("values", {})}
    values = {}
    counts = {}
    for name in sorted(names):
        selected = [
            row["values"][name]
            for row in rows
            if row.get("status") == "available" and row["values"].get(name) is not None
        ]
        values[name] = float(np.mean(selected)) if selected else None
        counts[name] = len(selected)
    return {
        "weighting": "equal_gather",
        "values": values,
        "finite_gather_counts": counts,
        "gathers": len(rows),
        "unavailable_gathers": sum(row.get("status") != "available" for row in rows),
    }
