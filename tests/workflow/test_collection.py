"""Saved-result collection: identities, adapters, invalid evidence and read-only behavior."""

from copy import deepcopy
from hashlib import sha256
import csv
import json
from pathlib import Path
import subprocess
import sys

import h5py
import pytest
import yaml

from seismic import api
from seismic.experiments.collection import _Snapshot
from seismic.experiments._result_adapters import LEGACY_PICK_METRICS
from tests.workflow.test_batch import setup

ROOT = Path(__file__).resolve().parents[2]


def save(root, name, value):
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(yaml.safe_dump(value) if name.endswith("yaml") else json.dumps(value))


def ordinary(root, *, status="available", first_break=False):
    key = {"file_id": "source", "revision": 1, "gather_id": 0}
    source = {"file_id": "source", "revision": 1, "path": "/missing/source.h5", "count": 1}
    cfg = {
        "task": {
            "name": "first_break" if first_break else "blending",
            "target_meaning": "clean",
            "output_meaning": "clean",
        },
        "model": {"name": "unet", "params": {}},
        "experiment": {"seed": 42},
        "loss": {"name": "mse", "params": {}},
        "data": {"roles": {"input": "input", "target": "clean"}},
        "data_pipeline": [
            {"name": "normalize", "params": {"method": "max_abs", "scope": "gather"}},
            {"name": "patchify", "params": {"size": [8, 8], "stride": [4, 4]}},
        ],
        "evaluation": {"name": "first_break_picks" if first_break else "waveform", "params": {}},
    }
    values = (
        {"coverage": 0.5, "mae_conditional": 2.0}
        if first_break
        else {"mse": 2.5, "mae": 1.0, "snr": None}
    )
    counts = (
        {
            "supervised_traces": 8,
            "produced_picks": 4,
            "missing_predictions": 4,
            "incomplete_label_traces": 1,
            "no_arrival_label_traces": 2,
        }
        if first_break
        else {"eligible_elements": 64, "missing_predictions": 0}
    )
    summary = {
        "values": values,
        "weighting": "pooled_supervised_trace" if first_break else "equal_gather",
        "gathers": 1,
        "unavailable_gathers": int(status == "unavailable"),
    }
    if first_break:
        summary.update(protocol="complete_gather_binary_step_pooled_trace_v1", **counts)
    else:
        summary["finite_gather_counts"] = {"mse": 1, "mae": 1, "snr": 0}
    metrics = {
        "status": status,
        "summary": summary,
        "per_gather": [
            {
                "source_key": key,
                "status": status,
                "domain": "sample_index" if first_break else "original_amplitude",
                "values": values,
                "nonfinite": {"snr": "+inf"},
                **counts,
            }
        ],
    }
    if status == "not_applicable":
        metrics = {"status": status, "reason": "No matching reference"}
    save(root, "resolved_config.yaml", cfg)
    save(root, "metrics.json", metrics)
    save(
        root,
        "artifacts.json",
        {
            "status": "success",
            "run_id": "run",
            "artifacts": {
                "metrics": str(root / "metrics.json"),
                "predictions": str(root / "predictions.h5"),
            },
        },
    )
    save(
        root,
        "test_request.json",
        {
            "format": "seismic-next-test",
            "schema_version": 1,
            "preparation": "existing",
            "members": [key],
            "sources": [source],
        },
    )
    save(
        root,
        "test_observations.json",
        {
            "format": "seismic-next-test-observations",
            "schema_version": 1,
            "run_id": "run",
            "gathers": [
                {
                    "source_key": key,
                    "shape": [8, 8],
                    "observation_sha256": "observation",
                    "mask_sha256": {"observed": "mask"},
                }
            ],
        },
    )
    with h5py.File(root / "predictions.h5", "w") as f:
        f.create_dataset("run", data=json.dumps({"run_id": "run", "sources": [source]}))
    return cfg, metrics


def collect(tmp_path, roots, name="summary"):
    return api.collect_results(roots, output_dir=tmp_path / name)


def test_same_conditions_group_models_scales_seeds_and_deduplicate(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ordinary(a)
    cfg, _ = ordinary(b)
    cfg["model"]["name"] = "res_unet"
    cfg["experiment"]["seed"] = 43
    cfg["data_pipeline"][0]["params"] = {"method": "mean_std", "scope": "patch"}
    save(b, "resolved_config.yaml", cfg)
    alias = tmp_path / "alias"
    alias.symlink_to(a, target_is_directory=True)
    result = collect(tmp_path, [a, b, a, alias])
    rows = result["rows"]
    assert len(rows) == 2
    assert rows[0]["comparison_group"] == rows[1]["comparison_group"] is not None
    assert rows[0]["metrics"] == {"mse": 2.5, "mae": 1.0, "snr": None}
    assert rows[0]["counts"]["eligible_elements"] == 64
    assert rows[0]["evidence"]["evaluation"]["per_gather"][0]["nonfinite"]["snr"] == "+inf"
    with Path(result["artifacts"]["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["metric.snr"] == ""
    assert table[0]["metric.mse"] == "2.5"
    assert "metric.epoch" not in table[0]
    assert json.loads(Path(result["artifacts"]["json"]).read_text())["rows"] == rows


@pytest.mark.parametrize(
    "change",
    ["observation", "mask", "reference", "domain", "weighting", "coverage", "member", "validity"],
)
def test_different_scientific_conditions_never_group(tmp_path, change):
    a, b = tmp_path / "a", tmp_path / "b"
    ordinary(a)
    cfg, metrics = ordinary(b)
    if change in {"observation", "mask", "member"}:
        p = b / "test_observations.json"
        obs = json.loads(p.read_text())
        if change == "observation":
            obs["gathers"][0]["observation_sha256"] = "different"
        elif change == "mask":
            obs["gathers"][0]["mask_sha256"] = {"observed": "different"}
        else:
            obs["gathers"][0]["source_key"]["gather_id"] = 1
            req = json.loads((b / "test_request.json").read_text())
            req["members"][0]["gather_id"] = 1
            save(b, "test_request.json", req)
            metrics["per_gather"][0]["source_key"]["gather_id"] = 1
        save(b, "test_observations.json", obs)
    elif change == "reference":
        cfg["data"]["roles"]["target"] = "another_clean"
    elif change == "domain":
        metrics["per_gather"][0]["domain"] = "another_domain"
    elif change == "weighting":
        metrics["summary"]["weighting"] = "another_weighting"
    elif change == "coverage":
        cfg["data_pipeline"][1]["params"]["stride"] = [8, 8]
    else:
        metrics["per_gather"][0]["eligible_elements"] = 32
    save(b, "resolved_config.yaml", cfg)
    save(b, "metrics.json", metrics)
    rows = collect(tmp_path, [a, b])["rows"]
    assert rows[0]["comparison_group"] != rows[1]["comparison_group"]


def test_first_break_counts_no_label_and_no_valid_population(tmp_path):
    a, b, c = [tmp_path / v for v in "abc"]
    ordinary(a, first_break=True)
    ordinary(b, status="not_applicable")
    _, metrics = ordinary(c, status="unavailable", first_break=True)
    metrics["summary"]["values"] = {k: None for k in metrics["summary"]["values"]}
    save(c, "metrics.json", metrics)
    rows = collect(tmp_path, [a, b, c])["rows"]
    assert [r["evaluation_status"] for r in rows] == ["available", "not_applicable", "unavailable"]
    assert rows[0]["counts"]["supervised_traces"] == 8
    assert rows[0]["counts"]["produced_picks"] == 4
    assert rows[0]["counts"]["no_arrival_label_traces"] == 2
    assert rows[1]["metrics"] == {}
    assert rows[2]["metrics"]["mae_conditional"] is None


def historical(root, family):
    names = {
        "noise": "selected_seg45_unet",
        "interpolation": "selected_interpolation_wrdl",
        "paired": "selected_ground_roll_sanet",
        "blending": "selected_blending_atten_unet",
        "ddpm_blending": "selected_t02_comp_ddpm_corrected",
        "picks": "selected_halfmile_first_break_unet",
    }
    p = {
        "model": {"name": "unet"},
        "source_sha256": "source",
        "metric_domain": "legacy_normalized",
        "test_gather_ids": [0],
        "normalization": {"method": "max_abs", "scope": "gather"},
    }
    if family == "picks":
        p["metric_protocol"] = "legacy_patch_batch_weighted_v1"
    recipe = {"name": names[family], "params": p}
    scalar = {
        "mse": 1.5,
        "snr": 4.0,
        "eb_wse_weak_20_40_ne": 0.7,
        "fb_fre_low_frequency_range_hz": [1, 2],
    }
    summary = {
        "noise": {k: scalar for k in ("noisy", "denoised", "delta")},
        "interpolation": scalar,
        "paired": {
            "before": scalar,
            "after": scalar,
            "after_binned": scalar,
            "num_params_m": 25,
            "seed": "42",
        },
        "blending": {
            "roles": {k: {"metrics": scalar, "binned": {}} for k in ("input", "denoised", "delta")},
            "n_gathers": 1,
            "sample_counts": [64],
            "snr_valid_gathers": {"total": 1},
        },
        "ddpm_blending": {
            **{k: scalar for k in ("input", "denoised", "delta", "restored")},
            "input_snr_valid_count": 1,
            "denoised_snr_valid_count": 1,
            "snr_total_count": 1,
        },
        "picks": {
            "test": {k: 1.0 for k in LEGACY_PICK_METRICS},
            "best_epoch": 19,
            "n_test_patches": 7,
        },
    }[family]
    save(root, "resolved_config.yaml", {"compatibility": recipe})
    save(root, "receipt.json", {"recipe": recipe, "run_id": "historic", "gathers": 1, "patches": 7})
    save(root, "metrics_summary.json", summary)
    save(
        root,
        "artifacts.json",
        {
            "status": "success",
            "run_id": "historic",
            "artifacts": {
                "metrics": str(root / "metrics_summary.json"),
                "receipt": str(root / "receipt.json"),
            },
        },
    )
    save(root, "comparison.json", {"status": "failed", "failures": ["Original tolerance exceeded"]})
    return summary


@pytest.mark.parametrize(
    "family", ["noise", "interpolation", "paired", "blending", "ddpm_blending", "picks"]
)
def test_historical_adapters_keep_comparison_failure_and_only_metrics(tmp_path, family):
    root = tmp_path / "run"
    summary = historical(root, family)
    row = collect(tmp_path, root)["rows"][0]
    assert row["integrity"] == "metadata_snapshot", row["issues"]
    assert row["status"] == "success"
    assert row["comparison_status"] == "failed"
    assert row["evidence"]["historical_summary"] == summary
    assert row["comparison_group"]
    assert not any("epoch" in k or "params" in k or "frequency_range" in k for k in row["metrics"])
    assert row["counts"]["patches"] == 7
    if family == "ddpm_blending":
        assert row["counts"]["snr_total_count"] == 1
        assert row["metrics"]["denoised.snr"] == 4.0
        assert "restored.snr" not in row["metrics"]
    if family == "picks":
        ordinary(tmp_path / "new", first_break=True)
        new = collect(tmp_path, tmp_path / "new", "newsummary")["rows"][0]
        assert new["protocol"] != row["protocol"]
        assert new["comparison_group"] != row["comparison_group"]
        assert "test.loss" in row["metrics"]
        assert row["training"] is None


@pytest.mark.parametrize("broken", ["metrics", "receipt", "artifact", "config", "members"])
def test_incomplete_or_corrupt_success_never_exports_trusted_scores(tmp_path, broken):
    root = tmp_path / "run"
    ordinary(root)
    if broken == "metrics":
        (root / "metrics.json").write_text("broken JSON")
    elif broken == "receipt":
        save(root, "test_observations.json", {"schema_version": 2})
    elif broken == "artifact":
        (root / "predictions.h5").unlink()
    elif broken == "config":
        (root / "resolved_config.yaml").unlink()
    else:
        req = json.loads((root / "test_request.json").read_text())
        req["members"].append(deepcopy(req["members"][0]))
        save(root, "test_request.json", req)
    row = collect(tmp_path, root)["rows"][0]
    assert row["integrity"] == "invalid"
    assert row["comparison_group"] is None
    assert row["metrics"] == {}
    assert row["issues"]


@pytest.mark.parametrize("damage", ["checkpoint", "predictions", "summary", "missing_row", "count"])
def test_standalone_test_rejects_mixed_or_incomplete_results(tmp_path, damage):
    root = tmp_path / "run"
    cfg, metrics = ordinary(root)
    request = json.loads((root / "test_request.json").read_text())
    request["checkpoint_sha256"] = "a" * 64
    metrics.update(
        checkpoint_sha256="b" * 64 if damage == "checkpoint" else "a" * 64,
        evaluation=cfg["evaluation"],
        selected_gathers=2 if damage == "count" else 1,
        reference_gathers=1,
    )
    if damage == "predictions":
        with h5py.File(root / "predictions.h5", "r+") as handle:
            handle["run"][()] = json.dumps({"run_id": "another"})
    if damage == "summary":
        metrics["summary"]["values"] = {**metrics["summary"]["values"], "mse": 0}
    if damage == "missing_row":
        observations = json.loads((root / "test_observations.json").read_text())
        extra = {**request["members"][0], "gather_id": 1}
        request["members"].append(extra)
        observations["gathers"].append({**observations["gathers"][0], "source_key": extra})
        save(root, "test_observations.json", observations)
        metrics["selected_gathers"] = 2
    save(root, "test_request.json", request)
    save(root, "metrics.json", metrics)
    row = collect(tmp_path, root)["rows"][0]
    assert row["integrity"] == "invalid"
    assert not row["metrics"] and row["issues"]


def test_predict_sources_and_unknown_group_without_test_evidence(tmp_path):
    root = tmp_path / "predict"
    ordinary(root)
    (root / "test_request.json").unlink()
    (root / "test_observations.json").unlink()
    row = collect(tmp_path, root)["rows"][0]
    assert row["action"] == "predict"
    assert row["metrics"]["mse"] == 2.5
    assert row["sources"][0]["path"] == "/missing/source.h5"
    assert row["comparison_group"] is None
    assert row["comparability"] == "unknown"


def test_nonfinite_json_and_spreadsheet_escape(tmp_path):
    root = tmp_path / "run"
    cfg, metrics = ordinary(root)
    metrics["summary"]["values"]["mse"] = float("nan")
    cfg["task"]["name"] = "=CMD()"
    save(root, "metrics.json", metrics)
    save(root, "resolved_config.yaml", cfg)
    result = collect(tmp_path, root)
    assert result["rows"][0]["metrics"]["mse"] is None
    assert result["nonfinite"]
    csv_text = Path(result["artifacts"]["csv"]).read_text(encoding="utf-8-sig")
    assert "'=CMD()" in csv_text
    assert "NaN" not in Path(result["artifacts"]["json"]).read_text()


def test_snapshot_detects_change_and_output_never_overwrites_inputs(tmp_path):
    root = tmp_path / "run"
    ordinary(root)
    snap = _Snapshot()
    snap.read(root / "metrics.json")
    (root / "metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        snap.check()
    with pytest.raises(ValueError, match="outside"):
        api.collect_results(root, output_dir=root / "summary")
    with pytest.raises(ValueError, match="already exists"):
        api.collect_results(root, output_dir=root)
    with pytest.raises(ValueError, match="does not exist"):
        collect(tmp_path, tmp_path / "absent")


def test_real_batch_training_test_predict_and_cli_read_only(tmp_path):
    plan, rt, _ = setup(tmp_path)
    api.run_batch(plan, runtime=rt)
    batch = Path(rt["output_dir"])
    before = {str(p): sha256(p.read_bytes()).hexdigest() for p in batch.rglob("*") if p.is_file()}
    run = batch / "jobs/test/attempt-0001/run"
    result = collect(tmp_path, [run, batch, batch])
    rows = result["rows"]
    assert len(rows) == 3
    assert all(r["integrity"] == "collected_metadata_verified" for r in rows), [
        r["issues"] for r in rows
    ]
    train, test, predict = rows
    assert train["metrics"] == {}
    assert train["training"]["epochs"] == json.loads(Path(train["paths"]["history"]).read_text())
    assert test["metrics"] == json.loads((run / "metrics.json").read_text())["summary"]["values"]
    assert predict["evaluation_status"] == "not_applicable"
    assert predict["sources"]
    after = {str(p): sha256(p.read_bytes()).hexdigest() for p in batch.rglob("*") if p.is_file()}
    assert before == after
    cli = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/collect.py"),
            str(batch),
            "--output-dir",
            str(tmp_path / "cli"),
        ],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout)["rows"] == 3
    # Tampering is shown as an invalid collection row, not silently trusted or recomputed.
    saved = json.loads((run / "metrics.json").read_text())
    saved["summary"]["values"]["mse"] = 99.0
    save(run, "metrics.json", saved)
    invalid = collect(tmp_path, batch, "invalid")["rows"][1]
    assert invalid["integrity"] == "invalid"
    assert invalid["metrics"] == {}


def test_failed_blocked_pending_and_active_batch_preserved(tmp_path, monkeypatch):
    import fcntl
    from seismic.experiments import runner

    plan, rt, _ = setup(tmp_path)
    original = runner._invoke

    def fail(job, *args):
        if job["id"] == "fit":
            raise RuntimeError("Intentional training failure")
        return original(job, *args)

    monkeypatch.setattr(runner, "_invoke", fail)
    api.run_batch(plan, runtime=rt)
    batch = Path(rt["output_dir"])
    rows = collect(tmp_path, batch)["rows"]
    assert [r["status"] for r in rows] == ["failed", "blocked", "blocked"]
    assert rows[0]["batch"]["attempts"]
    assert rows[0]["model"]["name"] == "unet"
    assert all(not r["metrics"] for r in rows)
    # Holding the writer lock does not lead the collector to read in-progress metrics.
    with (batch / ".batch.lock").open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = collect(tmp_path, batch, "active")["rows"]
        assert all(r["integrity"] == "deferred" for r in active)
    state = json.loads((batch / "state.json").read_text())
    state["jobs"]["external"]["status"] = "pending"
    save(batch, "state.json", state)
    assert collect(tmp_path, batch, "pending")["rows"][-1]["status"] == "pending"


def test_collection_has_no_training_or_plotting_imports(tmp_path):
    root = tmp_path / "run"
    ordinary(root)
    code = """import builtins,sys
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'torch','matplotlib'}:raise AssertionError('collection imported '+name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from seismic.api import collect_results
assert collect_results(sys.argv[1],output_dir=sys.argv[2])['rows'][0]['status']=='success'
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(root), str(tmp_path / "out")],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_standalone_batch_child_verifies_receipt_and_active_lock(tmp_path):
    import fcntl

    plan, rt, _ = setup(tmp_path)
    api.run_batch(plan, runtime=rt)
    batch = Path(rt["output_dir"])
    run = batch / "jobs/test/attempt-0001/run"
    row = collect(tmp_path, run)["rows"][0]
    assert row["integrity"] == "collected_metadata_verified"
    with (batch / ".batch.lock").open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert collect(tmp_path, run, "active-child")["rows"][0]["integrity"] == "deferred"
    (run.parent / "request.json").write_text("{}")
    assert collect(tmp_path, run, "broken-child")["rows"][0]["integrity"] == "invalid"


@pytest.mark.parametrize("change", ["version", "evaluation"])
def test_conflicting_or_future_scientific_metadata_rejected(tmp_path, change):
    root = tmp_path / "run"
    cfg, metrics = ordinary(root)
    if change == "version":
        cfg["schema_version"] = 2
        save(root, "resolved_config.yaml", cfg)
    else:
        metrics["evaluation"] = {"name": "none", "params": {}}
        save(root, "metrics.json", metrics)
    row = collect(tmp_path, root)["rows"][0]
    assert row["integrity"] == "invalid"
    assert row["metrics"] == {}


@pytest.mark.parametrize("changed", [False, True])
def test_full_waveform_comparison_identity_keeps_physical_band_definitions(tmp_path, changed):
    roots = [tmp_path / name for name in ("a", "b")]
    for index, root in enumerate(roots):
        cfg, metrics = ordinary(root)
        cfg["evaluation"] = {"name": "waveform_full", "params": {"reference_field": "target"}}
        cfg["model"]["name"] = "dncnn" if index else "unet"
        metrics["summary"]["protocol"] = "original_amplitude_reference_bands_v1"
        metrics["summary"]["values"]["psnr"] = 20.0
        dt = 0.002 if index and changed else 0.008
        metrics["per_gather"][0].update(
            psnr_peak=3.0,
            dt_seconds=dt,
            frequency_bands_hz={"low": [1.0, 10.0]},
            energy_bin_counts={"weak_20_40": 12},
        )
        save(root, "resolved_config.yaml", cfg)
        save(root, "metrics.json", metrics)
    rows = collect(tmp_path, roots)["rows"]
    assert all(r["comparability"] == "recorded_identity" for r in rows)
    assert all(r["metrics"]["psnr"] == 20.0 for r in rows)
    assert (rows[0]["comparison_group"] == rows[1]["comparison_group"]) == (not changed)
    assert (
        rows[0]["comparison_identity"]["validity"]
        == "coverage_label_valid_scalar_complete_gather_bands_v1"
    )
