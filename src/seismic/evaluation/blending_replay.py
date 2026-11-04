"""Pinned B1 metrics; source: legacy engine/evaluation/blending.py at 2a8525b."""

import csv
import json
from decimal import Decimal
from pathlib import Path
import numpy as np
from .replay import evaluate_replay
from ..compat.selected_unet import file_hash


def evaluate_blending_replay(inputs, predictions, references, params):
    """Retain reconstructed float32 gather metrics and the original SafeSNR."""
    summary, rows = evaluate_replay(
        inputs,
        predictions,
        references,
        metrics=params["metrics"],
        metric_params=params["metric_params"],
        binned_params=params["binned_params"],
        dt=params["legacy_evaluation_dt"],
    )
    snrs, counts = {}, {"total": len(references)}
    signal = np.mean(references**2, axis=(1, 2))
    valid = signal >= params["snr_min_signal_energy"]
    for role, array in (("input", inputs), ("denoised", predictions)):
        noise = np.mean((array - references) ** 2, axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 10.0 * np.log10(signal / np.maximum(noise, params["metric_params"]["eps"]))
        values = np.where(valid, values, np.nan).astype(np.float32, copy=False)
        counts[role] = int(np.count_nonzero(valid & np.isfinite(values)))
        if not counts[role]:
            raise ValueError("B1 SafeSNR requires finite valid input and prediction gathers")
        snrs[role] = values
        summary["noisy" if role == "input" else role]["snr"] = round(float(np.nanmean(values)), 4)
    snrs["delta"] = snrs["denoised"] - snrs["input"]
    summary["delta"]["snr"] = round(float(np.nanmean(snrs["delta"])), 6)
    output_rows = []
    for i, row in enumerate(rows):
        new = {k.replace("noisy_", "input_", 1): v for k, v in row.items()}
        for role, values in snrs.items():
            new[role + "_snr"] = float(values[i])
        output_rows.append(new)
    roles = {}
    for role, old in (("input", "noisy"), ("denoised", "denoised"), ("delta", "delta")):
        values = summary[old]
        roles[role] = {
            "metrics": {k: v for k, v in values.items() if k in params["metrics"]},
            "binned": {k: v for k, v in values.items() if k not in params["metrics"]},
        }
    result = {
        "artifact_type": "canonical_blending_role_metrics",
        "schema_version": 1,
        "task": "blending_noise_suppression",
        "target_type": "clean",
        "sample_kind": "gather",
        "sample_axis_name": "common_receiver_gather",
        "roles": roles,
        "snr_valid_gathers": counts,
        "n_gathers": len(references),
        "sample_counts": [int(np.prod(references.shape[1:]))] * len(references),
        "metric_point": {
            "name": "postprocess_step_output",
            "params": {"step_id": "reconstruct_gathers"},
        },
        "value_domain": {
            "name": "pipeline_lineage",
            "params": {"active_data_step_ids": ["signal_norm"]},
        },
        "aggregation": {"name": "sample_mean", "params": {}},
    }
    return result, output_rows


def compare_blending_frozen(summary, rows, frozen_directory, expected_hashes):
    """Exact summary/identity; CSV uses the existing replay rounding budget."""
    root = Path(frozen_directory)
    for name in ("metrics_summary.json", "metrics_per_shot.csv"):
        if file_hash(root / name) != expected_hashes[name]:
            raise ValueError("Frozen blending artifact identity differs")
    expected = json.loads((root / "metrics_summary.json").read_text())
    expected.pop("runtime", None)
    actual = {k: v for k, v in summary.items() if k != "runtime"}
    comparisons, failures = [], []

    def exact(a, b, path):
        if isinstance(b, dict):
            if not isinstance(a, dict) or set(a) != set(b):
                failures.append({"path": path, "error": "Key sets differ"})
                return
            for k in b:
                exact(a[k], b[k], path + "." + k)
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                failures.append({"path": path, "error": "Vector lengths differ"})
                return
            for i, v in enumerate(b):
                exact(a[i], v, f"{path}[{i}]")
        else:
            cell = {"path": path, "actual": a, "reference": b, "passed": a == b}
            comparisons.append(cell)
            if not cell["passed"]:
                failures.append(cell)

    exact(actual, expected, "summary")
    summary_cells = len(comparisons)
    with (root / "metrics_per_shot.csv").open(newline="") as stream:
        frozen_rows = list(csv.DictReader(stream))
    if len(rows) != len(frozen_rows):
        failures.append({"path": "rows", "error": "Population lengths differ"})
    for i, (row, frozen) in enumerate(zip(rows, frozen_rows)):
        if set(row) != set(frozen) or row.get("shot_idx") != i or frozen["shot_idx"] != str(i):
            failures.append({"path": f"rows[{i}]", "error": "Row identity/order/columns differ"})
            continue
        exact(row["shot_idx"], i, f"rows[{i}].shot_idx")
        for key, token in frozen.items():
            if key == "shot_idx":
                continue
            reference = Decimal(token)
            value = row[key]
            if not reference.is_finite():
                okay = token.lower() == "nan" and np.isnan(value)
                limit = None
            else:
                metric = key.split("_", 1)[1]
                limit = (
                    {"snr": 1e-3, "psnr": 1e-3, "ssim": 1e-4}.get(metric, 0.0)
                    + 1e-4 * abs(float(reference))
                    + float(Decimal(10) ** reference.as_tuple().exponent / 2)
                )
                okay = np.isfinite(value) and abs(value - float(reference)) <= limit
            cell = {
                "path": f"rows[{i}].{key}",
                "actual": value,
                "reference": token,
                "limit": limit,
                "passed": bool(okay),
            }
            comparisons.append(cell)
            if not okay:
                failures.append(cell)
    return {
        "status": "passed" if not failures else "failed",
        "compared_cells": len(comparisons),
        "exact_summary_cells": summary_cells,
        "failures": failures,
        "comparisons": comparisons,
        "scope": "Exact scientific summary, ordered CSV within displayed precision; no frozen full waveforms",
    }
