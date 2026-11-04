"""Retained blending metric/CSV layouts adapted to shared scientific kernels."""

import csv
import json
from pathlib import Path
from seismic.compat.selected_unet import file_hash
from seismic.data.records import json_text
from seismic.evaluation.blending_replay import evaluate_blending_replay, compare_blending_frozen
from seismic.training.runner import atomic_save


def validate_frozen(frozen_record, params):
    root = Path(frozen_record).parent
    if Path(frozen_record).name != "metrics_summary.json":
        raise ValueError(
            "Blending replay requires metrics_summary.json with its two sibling CSV files"
        )
    for name, digest in params["frozen_hashes"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Selected blending frozen artifact differs: {name}")
    return root


def evaluate(inputs, predictions, references, params):
    canonical, rows = evaluate_blending_replay(inputs, predictions, references, params)
    summary = {
        role: {**values["metrics"], **values["binned"]}
        for role, values in canonical["roles"].items()
    }
    counts = canonical["snr_valid_gathers"]
    dp = params["diffusion"]
    summary.update(
        input_source="paired_blended_common_receiver_gathers",
        sample_steps=dp["inference_steps"],
        use_ddim=dp["use_ddim"],
        ddim_eta=dp["ddim_eta"],
        input_snr_valid_count=counts["input"],
        denoised_snr_valid_count=counts["denoised"],
        snr_total_count=counts["total"],
    )
    # The retained "restored" key aliases normalized denoised metrics, not raw amplitudes.
    summary["restored"] = dict(summary["denoised"])
    return summary, rows


def compare(summary, rows, frozen_record, params, root):
    frozen_root = validate_frozen(frozen_record, params)
    scientific = json.loads(Path(frozen_record).read_text())
    scientific.pop("inference_time_seconds", None)
    comparisons, failures = [], []
    metric_keys = {
        f"{role}_{metric}"
        for role in ("input", "denoised", "delta")
        for metric in params["metrics"]
    }
    expected_count = params["test_gathers"]
    if len(rows) != expected_count:
        raise ValueError("Blending comparison requires the complete selected test population")
    for filename, identity_keys in [
        ("metrics_per_gather.csv", {"gather_idx"}),
        ("metrics_per_sample.csv", {"sample_idx", "sample_kind", "sample_id"}),
    ]:
        with (frozen_root / filename).open(newline="") as stream:
            reader = csv.DictReader(stream)
            if set(reader.fieldnames or ()) != identity_keys | metric_keys:
                raise ValueError(
                    "Frozen blending CSV columns differ from the selected metric contract"
                )
            originals = list(reader)
        if len(originals) != expected_count:
            raise ValueError("Frozen blending CSV population differs")
        normalized = []
        for index, old in enumerate(originals):
            gather = str(params["test_start_gather"] + index)
            expected = (
                {"gather_idx": gather}
                if filename == "metrics_per_gather.csv"
                else {"sample_idx": str(index), "sample_kind": "gather", "sample_id": gather}
            )
            for key, value in expected.items():
                cell = {
                    "path": f"{filename}[{index}].{key}",
                    "actual": value,
                    "reference": old[key],
                    "passed": value == old[key],
                }
                comparisons.append(cell)
                if not cell["passed"]:
                    failures.append(cell)
            normalized.append({"shot_idx": index, **{k: old[k] for k in sorted(metric_keys)}})
        # Explicit layout conversion preserves the original numeric tokens/rounding.
        derived = Path(root) / "frozen_layouts" / filename.removesuffix(".csv")
        derived.mkdir(parents=True, exist_ok=False)
        atomic_save(derived / "metrics_summary.json", json_text(scientific))
        with (derived / "metrics_per_shot.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(normalized[0]))
            writer.writeheader()
            writer.writerows(normalized)
        hashes = {
            name: file_hash(derived / name)
            for name in ("metrics_summary.json", "metrics_per_shot.csv")
        }
        result = compare_blending_frozen(summary, rows, derived, hashes)
        cells = result["comparisons"]
        if filename == "metrics_per_sample.csv":
            cells = cells[result["exact_summary_cells"] :]
        for cell in cells:
            cell = {**cell, "path": filename + ":" + cell["path"]}
            comparisons.append(cell)
        failures.extend(
            {**cell, "path": filename + ":" + cell["path"]} for cell in result["failures"]
        )
    return {
        "status": "failed" if failures else "passed",
        "compared_cells": len(comparisons),
        "comparisons": comparisons,
        "failures": failures,
        "limits": {
            "summary": "exact",
            "csv_relative": 1e-4,
            "csv_absolute": {"snr": 1e-3, "psnr": 1e-3, "ssim": 1e-4},
            "csv_rounding": "half last displayed unit",
        },
        "scope": "All scientific summary fields and both ordered CSV layouts; no frozen full waveforms",
    }
