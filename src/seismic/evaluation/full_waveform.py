"""Original-amplitude scalar and reference-defined band diagnostics."""

from dataclasses import replace
import numpy as np
from ..processing.schema import obj
from .metrics import evaluate_prediction, aggregate_gathers
from ._legacy_energy import energy_binned_weak_signal_metrics
from ._legacy_frequency import estimate_effective_band, build_auto_bands, _bandpass_filter

FULL_WAVEFORM_SCHEMA = obj(
    {
        "reference_field": {
            "type": "string",
            "minLength": 1,
            "default": "clean",
            "description": "Independent original-amplitude reference field.",
        },
        "input_field": {
            "type": "string",
            "minLength": 1,
            "default": "input",
            "description": "Original-amplitude observation for before/after diagnostics.",
        },
        "metrics": {
            "type": "array",
            "items": {"enum": ["mse", "mae", "snr", "psnr"]},
            "minItems": 1,
            "uniqueItems": True,
            "default": ["mse", "mae", "snr", "psnr"],
            "description": "Original-amplitude scalar metrics; PSNR uses the valid reference maximum absolute amplitude.",
        },
        "energy_bins": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0, "maximum": 100},
                "minItems": 2,
                "maxItems": 2,
            },
            "default": [[5, 20], [20, 40], [40, 70], [70, 100]],
            "description": "Reference energy rank-percentile intervals; empty disables energy diagnostics.",
        },
        "energy_smooth_sigma": {
            "type": "number",
            "minimum": 0,
            "default": 1.0,
            "description": "Gaussian sigma in samples for the reference energy map.",
        },
        "frequency_bands": {
            "type": "boolean",
            "default": True,
            "description": "Enable reference-derived frequency diagnostics using source dt_seconds.",
        },
        "frequency_threshold": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 1,
            "default": 0.001,
            "description": "Effective-band threshold relative to peak mean reference spectral power.",
        },
        "frequency_ratios": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "number", "exclusiveMinimum": 0},
            "default": [0.2, 0.3, 0.3, 0.2],
            "description": "Positive frequency band width fractions summing to one.",
        },
        "frequency_names": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
            "default": ["low", "mid", "high", "very_high"],
            "description": "Unique names aligned with the frequency width fractions.",
        },
        "epsilon": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1e-8,
            "description": "Retained band NE and frequency-energy denominator stabilization; scalar SNR/PSNR keep exact zero-error limits.",
        },
    }
)


def finite_values(values):
    clean, special = {}, {}
    for name, value in values.items():
        if np.isfinite(value):
            clean[name] = float(value)
        else:
            clean[name] = None
            special[name] = "nan" if np.isnan(value) else "+inf" if value > 0 else "-inf"
    return clean, special


def energy_name(low, high):
    return {
        (5, 20): "very_weak_5_20",
        (20, 40): "weak_20_40",
        (40, 70): "medium_40_70",
        (70, 100): "strong_70_100",
    }.get((low, high), f"bin_{low}_{high}")


class FullWaveformEvaluation:
    domains = {"original_amplitude"}
    count_columns = ("eligible_elements", "missing_predictions")

    def __init__(self, params):
        self.params = params
        self.reference_field = params["reference_field"]
        self.metric_names = list(params["metrics"])
        self.band_names = []
        bins = params["energy_bins"]
        if any(lo >= hi for lo, hi in bins) or len({tuple(b) for b in bins}) != len(bins):
            raise ValueError("Energy intervals must be distinct and have low < high")
        for lo, hi in bins:
            self.band_names.extend(
                f"eb_wse_{energy_name(lo, hi)}_{metric}" for metric in ("snr", "ne")
            )
        if params["frequency_bands"]:
            build_auto_bands(0, 1, params["frequency_ratios"], params["frequency_names"])
            self.band_names.extend(
                f"fb_fre_{name}_{metric}"
                for name in params["frequency_names"]
                for metric in ("snr", "ne", "energy_ratio")
            )
        self.metric_names += self.band_names

    def validate(self, interpretation, config):
        if interpretation.domain not in self.domains:
            raise ValueError("Full waveform evaluation requires original-amplitude predictions")

    def _score(self, prediction, reference, result, label_valid, dt):
        p = self.params
        scalars = [m for m in p["metrics"] if m != "psnr"]
        row = evaluate_prediction(
            prediction,
            reference,
            coverage=result.coverage,
            prediction_valid=result.prediction_valid,
            label_valid=label_valid,
            metrics=scalars,
        )
        row.setdefault("nonfinite", {})
        eligible = result.coverage & label_valid
        if "psnr" in p["metrics"] and row["status"] == "available":
            y = reference[eligible].astype(np.float64)
            err = prediction[eligible].astype(np.float64) - y
            peak, mse = float(np.max(np.abs(y))), float(np.mean(err**2))
            psnr = (
                10 * np.log10(peak**2 / mse)
                if peak > 0 and mse > 0
                else float("inf")
                if peak > 0
                else float("nan")
                if mse == 0
                else float("-inf")
            )
            vals, special = finite_values({"psnr": psnr})
            row["values"].update(vals)
            row["nonfinite"].update(special)
            row["psnr_peak"] = peak
        complete = result.coverage.all() and result.prediction_valid.all() and label_valid.all()
        if self.band_names and not complete:
            row["values"].update({name: None for name in self.band_names})
            row["band_status"] = "unavailable_incomplete_gather"
            return row
        if row["status"] != "available":
            return row
        values = {}
        if p["energy_bins"]:
            energy = energy_binned_weak_signal_metrics(
                reference,
                prediction,
                bins=p["energy_bins"],
                smooth_sigma=p["energy_smooth_sigma"],
                eps=p["epsilon"],
            )
            row["energy_bin_counts"] = {name: item["num_samples"] for name, item in energy.items()}
            for name, item in energy.items():
                values[f"eb_wse_{name}_snr"] = item["SNR"]
                values[f"eb_wse_{name}_ne"] = item["NE"]
        if p["frequency_bands"]:
            if dt is None or not np.isfinite(dt) or dt <= 0:
                raise ValueError(
                    "Frequency diagnostics require positive source dt_seconds; repair metadata or disable frequency_bands"
                )
            lower, upper = estimate_effective_band(
                reference, dt, rel_threshold=p["frequency_threshold"]
            )
            bands = build_auto_bands(lower, upper, p["frequency_ratios"], p["frequency_names"])
            row["frequency_bands_hz"] = {name: [lo, hi] for name, (lo, hi) in bands}
            row["dt_seconds"] = float(dt)
            total = float(np.sum(reference.astype(np.float64) ** 2))
            for name, (lo, hi) in bands:
                ref = _bandpass_filter(reference, dt, lo, hi, taper_width=0.1 * (hi - lo))
                pred = _bandpass_filter(prediction, dt, lo, hi, taper_width=0.1 * (hi - lo))
                signal = float(np.sum(ref**2))
                error = float(np.sum((pred - ref) ** 2))
                values[f"fb_fre_{name}_snr"] = (
                    10 * np.log10(signal / (error + p["epsilon"])) if signal > 0 else float("-inf")
                )
                values[f"fb_fre_{name}_ne"] = np.sqrt(error) / (np.sqrt(signal) + p["epsilon"])
                values[f"fb_fre_{name}_energy_ratio"] = signal / (total + p["epsilon"])
        vals, special = finite_values(values)
        row["values"].update(vals)
        row["nonfinite"].update(special)
        if self.band_names:
            row["band_status"] = "available"
        return row

    def evaluate(self, result, record, config):
        if (
            self.reference_field not in record.fields
            or record.specs[self.reference_field].meaning != result.meaning
        ):
            return None
        ref = record.fields[self.reference_field]
        valid = record.validity.get(self.reference_field, np.ones(ref.shape, dtype=bool))
        dt = record.sampling.get("dt_seconds")
        row = self._score(result.prediction, ref, result, valid, dt)
        row["protocol"] = "original_amplitude_reference_bands_v1"
        name = self.params["input_field"]
        if name in record.fields:
            input_valid = record.validity.get(name, np.ones(ref.shape, dtype=bool))
            input_result = replace(result, prediction_valid=result.coverage & input_valid)
            before = self._score(record.fields[name], ref, input_result, valid, dt)
            row["input"] = before
            row["delta"] = {
                k: row["values"].get(k) - before["values"][k]
                if row["values"].get(k) is not None and before["values"].get(k) is not None
                else None
                for k in self.metric_names
            }
        return row

    def aggregate(self, rows):
        summary = aggregate_gathers(rows)
        before = [row["input"] for row in rows if "input" in row]
        summary["domain"] = "original_amplitude"
        summary["protocol"] = "original_amplitude_reference_bands_v1"
        if before:
            summary["input"] = aggregate_gathers(before)
            summary["delta"] = aggregate_gathers(
                [
                    {"status": row["status"], "values": row["delta"]}
                    for row in rows
                    if "delta" in row
                ]
            )
        return summary
