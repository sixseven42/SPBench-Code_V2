"""Independent source replay, patch restoration order and frozen CSV budgets."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import os
import sys
import types
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from seismic.compat import resolve_replay
from seismic.compat.selected_interpolation import PROTOCOLS
from seismic.data.records import GatherRecord, GatherKey, FieldSpec
from seismic.inference.interpolation_replay import (
    external_sequence,
    interpolation_pipeline,
    restore_prediction,
    validate_external_record,
)
from seismic.inference.replay import _forward_replay_gathers
from seismic.evaluation.replay import compare_frozen
from seismic.processing._kernels import spherical_divergence_correction


@pytest.mark.parametrize("name", PROTOCOLS)
def test_protocol_defaults_readable_and_pinned(name):
    p = deepcopy(PROTOCOLS[name])
    block = {"name": "selected_interpolation_" + name, "params": p}
    filename = {
        "li2022_caunet": "caunet",
        "liu2022_wrdl": "wrdl",
        "yu2022_anet": "anet",
        "park2022_cfunet": "cfunet",
    }.get(name, name)
    path = (
        Path(__file__).resolve().parents[2]
        / f"configs/reproduction/interpolation/segc3_{filename}.yaml"
    )
    assert "sha256" not in path.read_text()
    assert resolve_replay(path) == resolve_replay(block)
    for key, value in [
        ("batch_size", 32),
        ("output_observed", "input"),
        ("source_gathers", 201),
        ("gain", {"dt": 0.008, "t0": 0.0, "power": 1.2}),
        ("patch_restore_field", "invalid_field"),
        ("metric_population", "missing_only"),
        ("checkpoint_sha256", "wrong"),
    ]:
        broken = deepcopy(block)
        broken["params"][key] = value
        with pytest.raises(ValueError):
            resolve_replay(broken)


def fixture():
    p = deepcopy(PROTOCOLS["li2022_caunet"])
    p.update(
        gather_shape=[17, 19],
        source_gathers=2,
        gathers_per_ffid=1,
        ffid_blocks=[16, 26],
        batch_size=7,
    )
    p["patch"] = {"size": [8, 8], "overlap": 0.5}
    records = []
    for i in range(2):
        x = (np.arange(17 * 19, dtype=np.float64).reshape(17, 19) + 1) * (i + 1)
        records.append(
            GatherRecord(
                {"clean": x},
                {"clean": FieldSpec(("trace", "time"), "clean")},
                np.arange(i * 17, (i + 1) * 17),
                {"dt_seconds": 0.008},
                {"ffid": np.full(17, p["ffid_blocks"][i])},
                provenance={
                    "fields": {"clean": {"format": "segy", "source_sha256": p["source_sha256"]}}
                },
                key=GatherKey("fixture", 1, i),
            )
        )
    store = SimpleNamespace(keys=[r.key for r in records], read=lambda k: records[k.gather_id])
    return store, records, p


def test_gain_mask_patch_restore_before_cross_gather_merge():
    store, records, p = fixture()
    pipeline = interpolation_pipeline(p)
    cfg = {
        "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
        "model_output": {"name": "tensor", "params": {}},
    }

    class Ones(torch.nn.Module):
        def forward(self, x):
            return torch.ones_like(x)

    forwarded = list(
        _forward_replay_gathers(
            Ones(), external_sequence(store, p), pipeline, p, cfg, torch.device("cpu")
        )
    )
    assert len(forwarded) == 2
    for record, masked, reference, state, refs, prediction, coverage in forwarded:
        expected_ref = spherical_divergence_correction(
            record.fields["clean"].astype(np.float32), **p["gain"]
        )
        np.testing.assert_array_equal(reference, expected_ref)
        np.testing.assert_array_equal(masked[::2], reference[::2])
        assert not masked[1::2].any()
        assert state["missing_trace_indices"] == list(range(1, 17, 2))
        sums = np.zeros_like(reference)
        counts = np.zeros_like(reference)
        scales = []
        for ref in refs:
            index = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            scale = max(np.abs(masked[index]).max(), np.float32(1e-6))
            scales.append(scale)
            sums[index] += scale
            counts[index] += 1
        assert len(set(scales)) > 1
        np.testing.assert_array_equal(prediction, sums / counts)
        assert coverage.all()


def test_global_reference_scale_precedes_mask_and_patch_without_local_rescaling():
    store, records, p = fixture()
    p.update(patch_normalization=None, patch_restore_field=None)
    p["input_normalization"] = {"expected_max_abs": 9.5, "epsilon": 1e-8}
    pipeline = interpolation_pipeline(p)
    seen = []

    class Capture(torch.nn.Module):
        def forward(self, x):
            seen.extend(x.detach().numpy())
            return x

    cfg = {
        "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
        "model_output": {"name": "tensor", "params": {}},
    }
    result = list(
        _forward_replay_gathers(
            Capture(), external_sequence(store, p), pipeline, p, cfg, torch.device("cpu")
        )
    )
    cursor = 0
    for record, masked, reference, state, refs, prediction, coverage in result:
        clean = record.fields["clean"].astype(np.float32)
        times = np.maximum(np.arange(clean.shape[1]) * 0.002, 0.002)
        gain = (times**1.2).astype(np.float32)
        expected = clean * gain / np.float32(9.5)
        np.testing.assert_allclose(reference, expected, rtol=2e-7, atol=1e-7)
        expected[1::2] = 0
        np.testing.assert_array_equal(masked[1::2], 0)
        for ref in refs:
            window = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            np.testing.assert_allclose(seen[cursor][0], expected[window], rtol=2e-7, atol=1e-7)
            cursor += 1
        np.testing.assert_allclose(prediction, expected, rtol=3e-7, atol=1e-7)
        # Keep the independent float64 gain above. Exercise the actual dtype-matched
        # inverse here so a different power implementation cannot bias the round trip.
        restored = restore_prediction(prediction, p)
        original_masked = clean.copy()
        original_masked[1::2] = 0
        np.testing.assert_allclose(restored, original_masked, rtol=4e-7, atol=1e-6)
        assert coverage.all()


@pytest.mark.parametrize("mutation", ["dt", "axes", "validity", "hash", "ffid", "indices", "dtype"])
def test_source_drift_rejected(mutation):
    _, records, p = fixture()
    r = records[0]
    if mutation == "dt":
        r.sampling["dt_seconds"] = 0.002
    elif mutation == "axes":
        r.specs["clean"] = replace(r.specs["clean"], axes=("time", "trace"))
    elif mutation == "validity":
        r.validity["clean"] = np.zeros((17, 19), bool)
    elif mutation == "hash":
        r.provenance["fields"]["clean"]["source_sha256"] = "wrong"
    elif mutation == "ffid":
        r.headers["ffid"][:] = 99
    elif mutation == "indices":
        r.source_indices = r.source_indices[::-1]
    else:
        r.fields["clean"] = r.fields["clean"].astype(np.float32)
    with pytest.raises(ValueError):
        validate_external_record(r, p)


def test_retained_preprocessing_and_patch_scales():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original preprocessing comparison")
    package = types.ModuleType("c2d_legacy_tools")
    package.__path__ = [str(Path(root) / "tools")]
    sys.modules[package.__name__] = package

    def module(filename):
        path = Path(root) / "tools" / filename
        spec = importlib.util.spec_from_file_location("c2d_legacy_tools." + path.stem, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    old = module("preprocessing.py")
    patching = module("patching.py")
    store, records, p = fixture()
    volume = np.stack([r.fields["clean"].astype(np.float32) for r in records])
    gained = old.spherical_divergence_correction(volume, **p["gain"])
    masked, missing = old.mask_traces(
        gained, mode="uniform", ratio=0.5, rng=np.random.default_rng(42)
    )
    windows, info = patching.patchify_uniform(masked, patch_size=(8, 8), overlap=0.5, output_ndim=4)
    scales = patching.fit_patch_max_abs_scale(windows, eps=1e-6)
    norm = patching.apply_patch_max_abs_scale(windows, scales)
    pipeline = interpolation_pipeline(p)
    seen = []

    class Capture(torch.nn.Module):
        def forward(self, x):
            seen.extend(x.detach().numpy())
            return x

    cfg = {
        "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
        "model_output": {"name": "tensor", "params": {}},
    }
    result = list(
        _forward_replay_gathers(
            Capture(), external_sequence(store, p), pipeline, p, cfg, torch.device("cpu")
        )
    )
    np.testing.assert_array_equal(np.stack(seen), norm)
    expected = patching.unpatchify_uniform(patching.inverse_patch_max_abs_scale(norm, scales), info)
    np.testing.assert_array_equal(np.stack([r[-2] for r in result]), expected)


def test_flat_frozen_comparison_includes_rows_and_excludes_timing(tmp_path):
    summary = {"snr": 2.1234, "mse": 0.00012, "fb_range": [1.0, 2.0]}
    (tmp_path / "metrics_summary.json").write_text(
        json.dumps({**summary, "inference_time_seconds": 999})
    )
    (tmp_path / "metrics_per_shot.csv").write_text("shot_idx,snr,mse\n0,2.12,0.000120\n")
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    rows = [{"shot_idx": 0, "snr": 2.1234, "mse": 0.00012}]
    result = compare_frozen(summary, rows, tmp_path, layout="interpolation", expected_hashes=hashes)
    assert result["status"] == "passed" and result["compared_cells"] == 6
    rows[0]["mse"] = 0.001
    assert compare_frozen(summary, rows, tmp_path, layout="interpolation")["status"] == "failed"
    rows[0]["shot_idx"] = 1
    assert compare_frozen(summary, rows, tmp_path, layout="interpolation")["status"] == "failed"
    with pytest.raises(ValueError, match="identity"):
        compare_frozen(
            summary,
            rows,
            tmp_path,
            layout="interpolation",
            expected_hashes={"metrics_summary.json": "wrong"},
        )
