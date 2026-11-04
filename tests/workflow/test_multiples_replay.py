"""Pinned multiple suppression data, legacy affine subtraction and metric populations."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from seismic.compat import resolve_replay
from seismic.compat.selected_multiples import PROTOCOLS
from seismic.data.records import GatherRecord, FieldSpec, GatherKey
from seismic.inference.paired_replay import paired_sequence, fit_paired_state, restore_paired_clean
from seismic.evaluation.paired_replay import evaluate_paired_replay
from seismic.evaluation._legacy_metrics import compute_shot_metrics, compute_binned_metrics
from seismic.processing.normalization import Normalizer, NormalizationState


@pytest.mark.parametrize("name", PROTOCOLS)
def test_readable_recipe_and_pinned_protocol(name):
    block = {"name": "selected_multiples_" + name, "params": deepcopy(PROTOCOLS[name])}
    path = (
        Path(__file__).resolve().parents[2]
        / f"configs/reproduction/multiples/total_nodw_{name}.yaml"
    )
    assert "sha256" not in path.read_text()
    assert resolve_replay(path) == resolve_replay(block)
    for key, value in [
        ("batch_size", 64),
        ("patch", {"size": [128, 256], "overlap": 0.5}),
        ("binned_population", "pooled"),
        ("clean_inverse", "affine"),
        ("reference_peak_quantile", 0.99),
        ("checkpoint_epoch", 0),
        ("source_files", {"input": "other.sgy", "target": "multiples.sgy"}),
        ("checkpoint_sha256", "wrong"),
    ]:
        broken = deepcopy(block)
        broken["params"][key] = value
        with pytest.raises(ValueError):
            resolve_replay(broken)


def paired_fixture(method):
    params = deepcopy(PROTOCOLS["sagan" if method == "mean_std" else "dnndat"])
    params.update(gather_shape=[3, 5], source_gathers=2, test_ffids=[575, 576])
    values = (np.arange(30, dtype=np.float32).reshape(2, 3, 5) + 10) / 7
    stats = (
        {"mean": float(values.mean()), "std": float(values.std())}
        if method == "mean_std"
        else {"max_abs": float(np.abs(values).max())}
    )
    params["normalization"]["expected_stats"] = stats
    records = []
    for i, x in enumerate(values):
        records.append(
            GatherRecord(
                {"input": x, "target": x * np.float32(0.3)},
                {
                    "input": FieldSpec(("trace", "time"), "observed"),
                    "target": FieldSpec(("trace", "time"), "noise"),
                },
                np.arange(i * 3, (i + 1) * 3),
                {"dt_seconds": 0.004},
                {"ffid": np.full(3, 575 + i)},
                provenance={
                    "fields": {
                        f: {"format": "segy", "source_sha256": h}
                        for f, h in params["source_hashes"].items()
                    }
                },
                key=GatherKey("fixture", 1, i),
            )
        )
    store = SimpleNamespace(keys=[r.key for r in records], read=lambda k: records[k.gather_id])
    return store, records, params, stats


@pytest.mark.parametrize("method", ["mean_std", "max_abs"])
def test_full_source_state_exact_and_affine_difference(tmp_path, method):
    store, records, p, expected = paired_fixture(method)
    stats = fit_paired_state(store, p, work_dir=tmp_path)
    assert stats == expected
    assert not list(tmp_path.iterdir())
    members = [SimpleNamespace(key=r.key) for r in records]
    for r, x, clean, state in paired_sequence(store, members, p, stats):
        center = np.float32(stats.get("mean", 0))
        scale = np.float32(stats["std"] if method == "mean_std" else stats["max_abs"])
        input_expected = (r.fields["input"] - center) / scale
        noise_expected = (r.fields["target"] - center) / scale
        np.testing.assert_array_equal(x, input_expected)
        np.testing.assert_array_equal(clean, input_expected - noise_expected)
        restored = restore_paired_clean(clean, state, p)
        np.testing.assert_array_equal(restored, clean * scale)
        np.testing.assert_allclose(restored, r.fields["input"] - r.fields["target"], rtol=3e-7)
        if method == "mean_std":
            assert not np.allclose(restored, clean * scale + center)
    p["normalization"]["expected_stats"] = {k: v + 1 for k, v in stats.items()}
    with pytest.raises(ValueError, match="normalization state"):
        fit_paired_state(store, p, work_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_per_gather_ffid_and_incomplete_label_rejection(tmp_path):
    store, records, p, stats = paired_fixture("mean_std")
    records[1].headers["ffid"][:] = 575
    with pytest.raises(ValueError, match="FFID"):
        list(paired_sequence(store, [SimpleNamespace(key=r.key) for r in records], p, stats))
    records[0].validity["target"] = np.zeros((3, 5), bool)
    with pytest.raises(ValueError, match="validity"):
        fit_paired_state(store, p, work_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mean", [3.25, -2.5])
def test_direct_noise_inverse_matches_legacy_difference_with_shared_state(mean):
    normalizer = Normalizer(
        {
            "method": "mean_std",
            "scope": "global",
            "state_source": "input",
            "apply_to": ["input", "target"],
        },
        input_field="input",
    )
    stats = {"mean": mean, "std": 2.0}
    state = NormalizationState(normalizer.params, stats, {}, normalizer.signature)
    values = np.arange(30, dtype=np.float32).reshape(5, 6) / 8 + mean
    prediction = (np.arange(30, dtype=np.float32).reshape(5, 6) % 9) / 4 - 1
    params = deepcopy(PROTOCOLS["sagan"])
    params["normalization"]["epsilon"] = normalizer.params["epsilon"]
    legacy = restore_paired_clean(normalizer.apply(values, state) - prediction, stats, params)
    current = values - normalizer.inverse(prediction, state, kind="direct_noise")
    # Binary-exact inputs isolate offset semantics from floating-point rounding.
    np.testing.assert_array_equal(current, legacy)
    np.testing.assert_array_equal(current, values - (prediction * 2 + mean))
    assert not np.array_equal(current, legacy + mean)


def test_binned_gather_population_and_reference_peak():
    rng = np.random.default_rng(4)
    clean = rng.normal(size=(2, 12, 25)).astype(np.float32)
    clean[1] *= 30
    noisy = clean + rng.normal(scale=2, size=clean.shape).astype(np.float32)
    prediction = clean + rng.normal(scale=0.1, size=clean.shape).astype(np.float32)
    p = PROTOCOLS["sagan"]
    kwargs = dict(
        metrics=p["metrics"],
        metric_params=p["metric_params"],
        binned_params=p["binned_params"],
        dt=0.002,
        reference_peak_quantile=0.999,
    )
    result = evaluate_paired_replay(noisy, clean, prediction, binned_population="gather", **kwargs)
    metric_params = dict(p["metric_params"])
    peak = float(np.quantile(np.abs(clean), 0.999))
    metric_params.update(psnr_peak=peak, ssim_data_range=2 * peak)
    for key, x in [("before", noisy), ("after", prediction)]:
        assert (
            result[key]
            == compute_shot_metrics(
                x.reshape(1, -1, 25), clean.reshape(1, -1, 25), p["metrics"], **metric_params
            )[1]
        )
    assert result["after_binned"] == compute_binned_metrics(
        prediction, clean, 0.002, **p["binned_params"]
    )
    pooled = evaluate_paired_replay(noisy, clean, prediction, **kwargs)
    assert result["after_binned"] != pooled["after_binned"]
    assert result["before"] == pooled["before"]
    assert kwargs["metric_params"] == p["metric_params"]
    with pytest.raises(ValueError, match="population"):
        evaluate_paired_replay(noisy, clean, prediction, binned_population="unknown", **kwargs)
