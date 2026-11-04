"""Explicit retained evaluation policy and fixed-budget frozen-result comparison."""

from decimal import Decimal
from pathlib import Path
import csv
import json
import numpy as np
from ._legacy_metrics import compute_shot_metrics, compute_binned_metrics


def evaluate_replay(noisy, prediction, reference, *, metrics, metric_params, binned_params, dt):
    arrays = (noisy, prediction, reference)
    if len({a.shape for a in arrays}) != 1 or reference.ndim != 3 or not reference.shape[0]:
        raise ValueError("Replay evaluation requires aligned nonempty [gather,trace,time] arrays")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Replay requires every expected prediction and reference to be finite")
    per, summary = {}, {}
    for name, array in (("noisy", noisy), ("denoised", prediction)):
        per[name], summary[name] = compute_shot_metrics(array, reference, metrics, **metric_params)
        summary[name].update(compute_binned_metrics(array, reference, dt, **binned_params))
    per["delta"] = {key: per["denoised"][key] - per["noisy"][key] for key in metrics}
    summary["delta"] = {key: round(float(np.mean(per["delta"][key])), 6) for key in metrics}
    for key, value in summary["noisy"].items():
        if key in metrics or key.endswith(("_frequency_range_hz", "_energy_ratio")):
            continue
        other = summary["denoised"][key]
        summary["delta"][key] = None if value is None or other is None else round(other - value, 6)
    rows = [
        {
            "shot_idx": i,
            **{f"{role}_{key}": float(per[role][key][i]) for role in per for key in metrics},
        }
        for i in range(reference.shape[0])
    ]
    return summary, rows


def compare_frozen(summary, rows, frozen_directory, *, layout="denoising", expected_hashes=None):
    """Compare all metric cells; runtime seconds are not a scientific metric.

    Summary budget is abs_limit + 1e-4*abs(reference). CSV additionally
    admits half of the last displayed decimal unit from each frozen token.
    """
    root = Path(frozen_directory)
    if layout not in {"denoising", "interpolation"}:
        raise ValueError("Unknown frozen metric layout")
    if expected_hashes is not None:
        from hashlib import sha256

        for filename, digest in expected_hashes.items():
            if sha256((root / filename).read_bytes()).hexdigest() != digest:
                raise ValueError("Frozen metric artifact identity differs")
    expected = json.loads((root / "metrics_summary.json").read_text())
    with (root / "metrics_per_shot.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        expected_rows = list(reader)
    failures = []
    comparisons = []

    def check(path, actual, reference, metric, rounding=0.0):
        if reference is None or isinstance(reference, (str, bool)):
            okay = actual == reference
            delta = limit = None
        else:
            limit = (
                {"snr": 1e-3, "psnr": 1e-3, "ssim": 1e-4}.get(metric, 0.0)
                + 1e-4 * abs(float(reference))
                + rounding
            )
            delta = None if actual is None else abs(float(actual) - float(reference))
            okay = delta is not None and np.isfinite(delta) and delta <= limit
        cell = {
            "path": path,
            "actual": actual,
            "reference": reference,
            "difference": delta,
            "limit": limit,
            "csv_rounding": rounding,
            "passed": bool(okay),
        }
        comparisons.append(cell)
        if not okay:
            failures.append(cell)

    if layout == "denoising":
        for role in ("noisy", "denoised", "delta"):
            if set(summary.get(role, {})) != set(expected[role]):
                failures.append({"path": role, "error": "Metric key sets differ"})
            for metric, ref in expected[role].items():
                value = summary.get(role, {}).get(metric)
                if isinstance(ref, list):
                    if not isinstance(value, list) or len(value) != len(ref):
                        failures.append(
                            {"path": role + "." + metric, "error": "Metric vector shape differs"}
                        )
                        continue
                    for j, (a, b) in enumerate(zip(value, ref)):
                        check(f"{role}.{metric}[{j}]", a, b, metric)
                else:
                    check(role + "." + metric, value, ref, metric)
        for key in ("noise_kind", "snr_db", "input_source"):
            check(key, summary.get(key), expected[key], key)
    else:
        expected.pop("inference_time_seconds", None)
        scientific = {k: v for k, v in summary.items() if k != "inference_time_seconds"}
        if set(scientific) != set(expected):
            failures.append({"path": "summary", "error": "Metric key sets differ"})
        for metric, ref in expected.items():
            value = scientific.get(metric)
            if isinstance(ref, list):
                if not isinstance(value, list) or len(value) != len(ref):
                    failures.append({"path": metric, "error": "Metric vector shape differs"})
                    continue
                for j, (a, b) in enumerate(zip(value, ref)):
                    check(f"{metric}[{j}]", a, b, metric)
            else:
                check(metric, value, ref, metric)
    if len(rows) != len(expected_rows):
        failures.append(
            {
                "path": "rows",
                "error": "Full test row count differs",
                "actual": len(rows),
                "expected": len(expected_rows),
            }
        )
    for i, (actual, ref) in enumerate(zip(rows, expected_rows)):
        if (
            set(actual) != set(columns)
            or actual.get("shot_idx") != i
            or ref.get("shot_idx") != str(i)
        ):
            failures.append({"path": f"rows[{i}]", "error": "Row identity/order/columns differ"})
            continue
        for key in columns:
            if key == "shot_idx":
                continue
            token = ref[key]
            decimal = Decimal(token)
            if not decimal.is_finite():
                failures.append(
                    {
                        "path": f"rows[{i}].{key}",
                        "error": "Nonfinite frozen token requires explicit policy",
                    }
                )
                continue
            half = float(Decimal(10) ** decimal.as_tuple().exponent / 2)
            check(
                f"rows[{i}].{key}",
                actual[key],
                float(decimal),
                key.split("_", 1)[1] if layout == "denoising" else key,
                half,
            )
    return {
        "status": "passed" if not failures else "failed",
        "compared_cells": len(comparisons),
        "expected_rows": len(expected_rows),
        "actual_rows": len(rows),
        "failures": failures,
        "comparisons": comparisons,
        "limits": {
            "relative": 1e-4,
            "absolute": {"snr": 1e-3, "psnr": 1e-3, "ssim": 1e-4},
            "csv": "half last displayed unit",
        },
        "scope": "Full test metrics; frozen full prediction arrays are unavailable",
    }
