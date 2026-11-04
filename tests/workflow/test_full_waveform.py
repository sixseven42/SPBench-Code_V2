"""Original-amplitude metrics, shared reference partitions and missing-data contracts."""

from dataclasses import replace
import numpy as np
import pytest
from seismic.core import resolve_parameters
from seismic.data.records import GatherRecord, GatherKey, FieldSpec
from seismic.outputs import PredictionRecord
from seismic.evaluation.full_waveform import FullWaveformEvaluation, FULL_WAVEFORM_SCHEMA
from seismic.evaluation._legacy_energy import energy_binned_weak_signal_metrics
from seismic.evaluation._legacy_frequency import (
    estimate_effective_band,
    build_auto_bands,
    _bandpass_filter,
)


def case(clean=None):
    if clean is None:
        t = np.arange(256) * 0.008
        clean = np.arange(1, 4)[:, None] * (
            np.sin(2 * np.pi * 8 * t) + 0.3 * np.sin(2 * np.pi * 24 * t)
        )
    pred = 0.8 * clean + 0.1
    key = GatherKey("source", 0, 0)
    record = GatherRecord(
        {"clean": clean, "input": clean + 0.2},
        {
            "clean": FieldSpec(("trace", "time"), "clean"),
            "input": FieldSpec(("trace", "time"), "observed"),
        },
        np.arange(len(clean)),
        {"dt_seconds": 0.008, "t0_seconds": 0},
        key=key,
    )
    mask = np.ones(clean.shape, dtype=bool)
    result = PredictionRecord(
        key,
        record.source_indices,
        pred,
        "clean",
        "original_amplitude",
        mask,
        mask.copy(),
        record.sampling,
        {},
    )
    return result, record


def evaluator(**kwargs):
    return FullWaveformEvaluation(resolve_parameters(FULL_WAVEFORM_SCHEMA, kwargs))


def test_scalar_and_band_formula_with_shared_before_after_reference():
    out, rec = case()
    e = evaluator()
    row = e.evaluate(out, rec, {})
    ref, pred = rec.fields["clean"], out.prediction
    mse = np.mean((ref - pred) ** 2)
    assert row["values"]["mse"] == mse
    assert row["values"]["mae"] == np.mean(abs(ref - pred))
    assert row["values"]["psnr"] == pytest.approx(10 * np.log10(np.max(abs(ref)) ** 2 / mse))
    assert row["values"]["snr"] == pytest.approx(
        10 * np.log10(np.sum(ref**2) / np.sum((ref - pred) ** 2))
    )
    assert row["input"]["frequency_bands_hz"] == row["frequency_bands_hz"]
    assert row["input"]["energy_bin_counts"] == row["energy_bin_counts"]
    assert row["input"]["psnr_peak"] == row["psnr_peak"]
    for name, item in energy_binned_weak_signal_metrics(ref, pred).items():
        assert row["values"][f"eb_wse_{name}_ne"] == item["NE"]
        assert row["values"][f"eb_wse_{name}_snr"] == item["SNR"]
    bounds = estimate_effective_band(ref, 0.008)
    for name, (lo, hi) in build_auto_bands(*bounds):
        r = _bandpass_filter(ref, 0.008, lo, hi, taper_width=0.1 * (hi - lo))
        p = _bandpass_filter(pred, 0.008, lo, hi, taper_width=0.1 * (hi - lo))
        err, sig = np.sum((p - r) ** 2), np.sum(r**2)
        assert row["values"][f"fb_fre_{name}_snr"] == pytest.approx(
            10 * np.log10(sig / (err + 1e-8))
        )
        assert row["values"][f"fb_fre_{name}_ne"] == pytest.approx(
            np.sqrt(err) / (np.sqrt(sig) + 1e-8)
        )
    second = e.evaluate(replace(out, prediction=out.prediction * 2), rec, {})
    agg = e.aggregate([row, second])
    assert agg["values"]["mse"] == (row["values"]["mse"] + second["values"]["mse"]) / 2
    assert agg["finite_gather_counts"]["mse"] == 2


def test_original_amplitude_scaling_and_metadata_frequency():
    out, rec = case()
    e = evaluator()
    a = e.evaluate(out, rec, {})
    b = e.evaluate(
        replace(out, prediction=out.prediction * 7),
        replace(rec, fields={k: v * 7 for k, v in rec.fields.items()}),
        {},
    )
    assert b["values"]["mse"] == pytest.approx(a["values"]["mse"] * 49)
    assert b["values"]["mae"] == pytest.approx(a["values"]["mae"] * 7)
    for k in ("snr", "psnr"):
        assert b["values"][k] == pytest.approx(a["values"][k])
    c = e.evaluate(out, replace(rec, sampling={"dt_seconds": 0.002}), {})
    for name, band in a["frequency_bands_hz"].items():
        np.testing.assert_allclose(c["frequency_bands_hz"][name], np.array(band) * 4)
    with pytest.raises(ValueError, match="dt_seconds"):
        e.evaluate(out, replace(rec, sampling={}), {})


@pytest.mark.parametrize("damage", ["coverage", "prediction", "label", "input"])
def test_incomplete_data_never_invents_masked_fft(damage):
    out, rec = case()
    if damage == "coverage":
        out.coverage[0, 0] = False
        out.prediction_valid[0, 0] = False
    elif damage == "prediction":
        out.prediction_valid[0, 0] = False
    else:
        mask = np.ones(out.prediction.shape, dtype=bool)
        mask[0, 0] = False
        rec.validity["clean" if damage == "label" else "input"] = mask
    row = evaluator().evaluate(out, rec, {})
    checked = row["input"] if damage == "input" else row
    assert checked["band_status"] == "unavailable_incomplete_gather"
    assert checked["values"]["fb_fre_low_snr"] is None
    if damage in ("prediction", "input"):
        assert checked["status"] == "unavailable"


@pytest.mark.parametrize(
    "zero,error,special", [(False, False, "+inf"), (True, False, "nan"), (True, True, "-inf")]
)
def test_psnr_limits_and_no_reference(zero, error, special):
    out, rec = case(np.zeros((3, 64)) if zero else np.ones((3, 64)))
    out = replace(out, prediction=rec.fields["clean"] + int(error))
    e = evaluator(frequency_bands=False, energy_bins=[])
    row = e.evaluate(out, rec, {})
    assert row["values"]["psnr"] is None and row["nonfinite"]["psnr"] == special
    assert e.evaluate(out, replace(rec, fields={"input": rec.fields["input"]}), {}) is None
    assert e.aggregate([row])["finite_gather_counts"]["psnr"] == 0


@pytest.mark.parametrize(
    "params",
    [
        {"energy_bins": [[20, 5]]},
        {"energy_bins": [[5, 20], [5, 20]]},
        {"frequency_ratios": [0.3, 0.5]},
        {"frequency_names": ["low"]},
    ],
)
def test_invalid_partitions_rejected(params):
    with pytest.raises(ValueError):
        evaluator(**params)
