"""Retained clean-domain summary evaluation for explicitly paired observations."""

import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from ._legacy_metrics import compute_shot_metrics, compute_binned_metrics


def evaluate_paired_replay(
    noisy,
    clean,
    predicted,
    *,
    metrics,
    metric_params,
    binned_params,
    dt,
    binned_population="pooled",
    reference_peak_quantile=None,
):
    if (
        noisy.shape != clean.shape
        or predicted.shape != clean.shape
        or clean.ndim != 3
        or not clean.size
    ):
        raise ValueError("Paired replay requires aligned nonempty gather/trace/time arrays")
    if not all(np.isfinite(x).all() for x in (noisy, clean, predicted)):
        raise ValueError("Paired replay requires finite complete arrays")
    if binned_population not in {"pooled", "gather"}:
        raise ValueError("Binned population must be pooled or gather")
    metric_params = dict(metric_params)
    if reference_peak_quantile is not None:
        if not 0 < reference_peak_quantile <= 1:
            raise ValueError("Reference peak quantile must be in (0, 1]")
        peak = float(np.quantile(np.abs(clean), reference_peak_quantile))
        metric_params.update(psnr_peak=peak, ssim_data_range=2 * peak)
    arrays = [x.reshape(1, -1, clean.shape[-1]) for x in (noisy, clean, predicted)]
    _, before = compute_shot_metrics(arrays[0], arrays[1], metrics, **metric_params)
    _, after = compute_shot_metrics(arrays[2], arrays[1], metrics, **metric_params)
    binned_prediction, binned_reference = (
        (arrays[2], arrays[1]) if binned_population == "pooled" else (predicted, clean)
    )
    binned = compute_binned_metrics(binned_prediction, binned_reference, dt, **binned_params)
    return {"before": before, "after": after, "after_binned": binned}


def compare_paired_frozen(actual, frozen_file, expected_sha256):
    """Compare every frozen metric using the existing replay tolerance budget."""
    data = Path(frozen_file).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Frozen paired evaluation identity differs")
    expected = json.loads(data)
    failures, comparisons = [], []

    def visit(value, reference, path, metric):
        if isinstance(reference, dict):
            if not isinstance(value, dict) or set(value) != set(reference):
                failures.append({"path": path, "error": "Metric key sets differ"})
                return
            for k, item in reference.items():
                visit(value[k], item, path + "." + k, k)
        elif isinstance(reference, list):
            if not isinstance(value, list) or len(value) != len(reference):
                failures.append({"path": path, "error": "Metric vector lengths differ"})
                return
            for i, item in enumerate(reference):
                visit(value[i], item, f"{path}[{i}]", metric)
        else:
            limit = delta = None
            if reference is None or isinstance(reference, (str, bool)) or metric == "num_params_m":
                okay = value == reference
            else:
                limit = {"snr": 1e-3, "psnr": 1e-3, "ssim": 1e-4}.get(metric, 0.0) + 1e-4 * abs(
                    float(reference)
                )
                delta = None if value is None else abs(float(value) - float(reference))
                okay = delta is not None and np.isfinite(delta) and delta <= limit
            cell = {
                "path": path,
                "actual": value,
                "reference": reference,
                "difference": delta,
                "limit": limit,
                "passed": bool(okay),
            }
            comparisons.append(cell)
            if not okay:
                failures.append(cell)

    visit(actual, expected, "record", "")
    return {
        "status": "failed" if failures else "passed",
        "compared_cells": len(comparisons),
        "failures": failures,
        "comparisons": comparisons,
        "limits": {"relative": 1e-4, "absolute": {"snr": 1e-3, "psnr": 1e-3, "ssim": 1e-4}},
        "scope": "All frozen clean-domain summary fields; no frozen per-gather metrics or full predicted waveforms",
    }
