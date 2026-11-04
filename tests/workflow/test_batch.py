"""Sequential orchestration, preserved attempts and interrupted-process recovery."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pytest
import yaml
from seismic import api
from seismic.experiments import resolve_batch
from seismic.experiments import runner
from seismic.outputs import read_predictions
from seismic.training.runner import load_checkpoint
from tests.helpers.data import data

ROOT = Path(__file__).resolve().parents[2]


def setup(tmp_path):
    source = data(tmp_path)
    external = data(tmp_path, "external", labeled=False)
    cfg = yaml.safe_load((ROOT / "examples/tutorial/blending.yaml").read_text())
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(cfg))
    plan = {
        "format": "seismic-next-batch",
        "schema_version": 1,
        "jobs": [
            {"id": "fit", "name": "train", "params": {"config": str(config), "seed": 42}},
            {
                "id": "test",
                "name": "test",
                "params": {
                    "checkpoint": {"job": "fit", "artifact": "checkpoint"},
                    "manifest": {"job": "fit", "artifact": "split_manifest"},
                    "preparation": "existing",
                },
            },
            {
                "id": "external",
                "name": "predict",
                "params": {
                    "checkpoint": {"job": "fit", "artifact": "checkpoint"},
                    "source_alias": "external",
                },
            },
        ],
    }
    rt = {
        "output_dir": str(tmp_path / "batch"),
        "profiles": {"default": {"sources": {"prepared": source.path, "external": external.path}}},
    }
    return plan, rt, source


def state(rt):
    return json.loads((Path(rt["output_dir"]) / "state.json").read_text())


def result(rt, job="fit", attempt=1):
    return json.loads(
        (Path(rt["output_dir"]) / f"jobs/{job}/attempt-{attempt:04d}/completed.json").read_text()
    )["result"]


def test_train_test_predict_matches_single_runs_and_verified_skip(tmp_path):
    plan, rt, source = setup(tmp_path)
    batch = api.run_batch(plan, runtime=rt)
    assert batch.status == "success" and set(batch.jobs.values()) == {"success"}
    trained = result(rt)
    direct = api.train(
        plan["jobs"][0]["params"]["config"],
        runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "direct")},
    )
    a, b = [load_checkpoint(v["artifacts"]["checkpoint"]) for v in [trained, asdict(direct)]]
    assert a["history"] == b["history"]
    for key in a["model"]:
        np.testing.assert_array_equal(a["model"][key], b["model"][key])
    p = api.predict(
        direct.artifacts["checkpoint"],
        rt["profiles"]["default"]["sources"]["external"],
        runtime={"output_dir": str(tmp_path / "direct-predict")},
    )
    for a, b in zip(
        read_predictions(p.artifacts["predictions"]),
        read_predictions(result(rt, "external")["artifacts"]["predictions"]),
    ):
        np.testing.assert_array_equal(a.prediction, b.prediction)
    api.run_batch(plan, runtime=rt)
    assert all(len(j["attempts"]) == 1 for j in state(rt)["jobs"].values())


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "future",
        "wrong_artifact",
        "both_test_sources",
        "missing_profile",
        "traversal",
        "unknown_param",
    ],
)
def test_invalid_plan_rejected_before_workspace(tmp_path, change):
    plan, rt, _ = setup(tmp_path)
    if change == "duplicate":
        plan["jobs"][1]["id"] = "fit"
    elif change == "future":
        plan["jobs"][1]["params"]["checkpoint"]["job"] = "external"
    elif change == "wrong_artifact":
        plan["jobs"][1]["params"]["checkpoint"]["artifact"] = "history"
    elif change == "both_test_sources":
        plan["jobs"][1]["params"]["source_alias"] = "external"
    elif change == "missing_profile":
        plan["jobs"][0]["profile"] = "missing"
    elif change == "traversal":
        plan["jobs"][0]["id"] = "../outside"
    else:
        plan["jobs"][0]["params"]["guess"] = "yes"
    with pytest.raises(ValueError):
        api.run_batch(plan, runtime=rt)
    assert not Path(rt["output_dir"]).exists()


def test_paths_profiles_seed_and_config_freezing(tmp_path, monkeypatch):
    plan, rt, _ = setup(tmp_path)
    plan["jobs"][0]["params"]["config"] = "experiment.yaml"
    plan["jobs"][0]["params"]["seed"] = 43
    cfg = yaml.safe_load((tmp_path / "experiment.yaml").read_text())
    cfg["data"]["split"].update(assignment="random", seed=17)
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(cfg))
    p = tmp_path / "batch.yaml"
    p.write_text(yaml.safe_dump(plan))
    rt["output_dir"] = "relative-output"
    rt["profiles"]["default"]["sources"] = {
        k: Path(v).name for k, v in rt["profiles"]["default"]["sources"].items()
    }
    r = tmp_path / "runtime.yaml"
    r.write_text(yaml.safe_dump(rt))
    monkeypatch.chdir(tmp_path.parent)
    resolved = resolve_batch(p, r)
    assert resolved["output_dir"] == str(tmp_path / "relative-output")
    cfg = resolved["plan"]["jobs"][0]["params"]["config"]
    original = yaml.safe_load((tmp_path / "experiment.yaml").read_text())
    assert cfg["experiment"]["seed"] == 43 and original["experiment"]["seed"] == 42
    assert cfg["data"]["split"]["seed"] == 17


def test_failure_blocks_dependents_continues_independent_and_retries(tmp_path, monkeypatch):
    plan, rt, _ = setup(tmp_path)
    extra = deepcopy(plan["jobs"][0])
    extra["id"] = "other"
    plan["jobs"].append(extra)
    invoke = runner._invoke

    def fail(job, *args):
        if job["id"] == "fit":
            raise RuntimeError("transient test failure")
        return invoke(job, *args)

    monkeypatch.setattr(runner, "_invoke", fail)
    r = api.run_batch(plan, runtime=rt)
    assert r.jobs == {"fit": "failed", "test": "blocked", "external": "blocked", "other": "success"}
    assert "transient test failure" in state(rt)["jobs"]["fit"]["attempts"][0]["error"]
    monkeypatch.setattr(runner, "_invoke", invoke)
    assert api.run_batch(plan, runtime=rt).status == "incomplete"
    assert api.run_batch(plan, runtime=rt, retry_failed=True).status == "success"
    assert len(state(rt)["jobs"]["fit"]["attempts"]) == 2
    assert len(state(rt)["jobs"]["other"]["attempts"]) == 1
    assert (Path(rt["output_dir"]) / "jobs/fit/attempt-0001/execution.log").is_file()


def test_stop_policy_does_not_start_later_jobs(tmp_path, monkeypatch):
    plan, rt, _ = setup(tmp_path)
    plan["on_failure"] = "stop"

    def fail(*args):
        raise RuntimeError("failed")

    monkeypatch.setattr(runner, "_invoke", fail)
    r = api.run_batch(plan, runtime=rt)
    assert r.jobs == {"fit": "failed", "test": "pending", "external": "pending"}


@pytest.mark.parametrize(
    "change", ["configuration", "runtime", "input", "output", "request", "missing_completion"]
)
def test_resume_rejects_changed_identity_or_artifacts(tmp_path, change):
    plan, rt, source = setup(tmp_path)
    plan["jobs"] = plan["jobs"][:1]
    api.run_batch(plan, runtime=rt)
    if change == "configuration":
        plan["jobs"][0]["params"]["seed"] = 43
    elif change == "runtime":
        rt["profiles"]["default"]["num_threads"] = 2
    elif change == "input":
        with open(source.path, "ab") as f:
            f.write(b"changed")
    elif change == "output":
        Path(result(rt)["artifacts"]["history"]).write_text("changed")
    elif change == "request":
        (Path(rt["output_dir"]) / "jobs/fit/attempt-0001/request.json").write_text("{}")
    else:
        (Path(rt["output_dir"]) / "jobs/fit/attempt-0001/completed.json").unlink()
    with pytest.raises(ValueError):
        api.run_batch(plan, runtime=rt, retry_failed=True)
    assert len(state(rt)["jobs"]["fit"]["attempts"]) == 1


def test_completed_receipt_recovers_crash_before_state_publish(tmp_path, monkeypatch):
    plan, rt, _ = setup(tmp_path)
    save = runner._save

    def crash(path, value):
        if path.name == "state.json" and value["jobs"]["fit"]["status"] == "success":
            raise KeyboardInterrupt()
        return save(path, value)

    monkeypatch.setattr(runner, "_save", crash)
    with pytest.raises(KeyboardInterrupt):
        api.run_batch(plan, runtime=rt)
    assert state(rt)["jobs"]["fit"]["status"] == "running"
    monkeypatch.setattr(runner, "_save", save)
    assert api.run_batch(plan, runtime=rt).status == "success"
    assert len(state(rt)["jobs"]["fit"]["attempts"]) == 1


def test_real_process_lock_and_sigkill_recovery(tmp_path):
    plan, rt, _ = setup(tmp_path)
    p = tmp_path / "batch.yaml"
    p.write_text(yaml.safe_dump(plan))
    r = tmp_path / "runtime.yaml"
    r.write_text(yaml.safe_dump(rt))
    marker = tmp_path / "started"
    code = """
import sys,time
from pathlib import Path
from seismic.experiments import runner
from seismic.api import run_batch
def hold(*args):
    Path(sys.argv[3]).write_text('started')
    time.sleep(30)
runner._invoke=hold
run_batch(sys.argv[1],runtime=sys.argv[2])
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(p), str(r), str(marker)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists(), proc.communicate(timeout=1)
        with pytest.raises(RuntimeError, match="already active"):
            api.run_batch(plan, runtime=rt)
    finally:
        proc.kill()
        proc.communicate(timeout=5)
    assert api.run_batch(plan, runtime=rt).status == "success"
    attempts = state(rt)["jobs"]["fit"]["attempts"]
    assert len(attempts) == 2 and attempts[0]["status"] == "interrupted"


@pytest.mark.parametrize("periodic", [False, True])
def test_explicit_resume_and_predict_only_external_checkpoint(tmp_path, periodic):
    plan, rt, _ = setup(tmp_path)
    plan["jobs"] = plan["jobs"][:1]
    if periodic:
        config_path = Path(plan["jobs"][0]["params"]["config"])
        cfg = yaml.safe_load(config_path.read_text())
        cfg["trainer"]["params"]["checkpoint_interval"] = 20
        config_path.write_text(yaml.safe_dump(cfg))
    api.run_batch(plan, runtime=rt)
    last = result(rt)["artifacts"]["last_checkpoint"]
    cfg = yaml.safe_load(Path(plan["jobs"][0]["params"]["config"]).read_text())
    cfg["trainer"]["params"]["epochs"] = 2
    extended = tmp_path / "extended.yaml"
    extended.write_text(yaml.safe_dump(cfg))
    resume = {
        "format": "seismic-next-batch",
        "schema_version": 1,
        "jobs": [
            {
                "id": "resume",
                "name": "train",
                "params": {"config": str(extended), "resume": {"binding": "last"}},
            }
        ],
    }
    rt2 = deepcopy(rt)
    rt2["output_dir"] = str(tmp_path / "resume-batch")
    rt2["files"] = {"last": last}
    if periodic:
        frozen = resolve_batch(resume, runtime=rt2)
        companion = str(Path(last).with_suffix(".best.pt").resolve())
        assert companion in frozen["input_signatures"]
    assert api.run_batch(resume, runtime=rt2).status == "success"
    ck = load_checkpoint(result(rt2, "resume")["artifacts"]["last_checkpoint"])
    assert ck["epoch"] == 1 and len(ck["history"]) == 2
    infer = {
        "format": "seismic-next-batch",
        "schema_version": 1,
        "jobs": [
            {
                "id": "predict",
                "name": "predict",
                "params": {"checkpoint": {"binding": "model"}, "source_alias": "external"},
            }
        ],
    }
    rt3 = deepcopy(rt)
    rt3["output_dir"] = str(tmp_path / "predict-batch")
    rt3["files"] = {"model": last}
    assert api.run_batch(infer, runtime=rt3).status == "success"
    assert result(rt3, "predict")["artifacts"]["metrics_status"] == "not_applicable"


def test_cli_json_and_resume(tmp_path):
    plan, rt, _ = setup(tmp_path)
    p = tmp_path / "batch.yaml"
    p.write_text(yaml.safe_dump(plan))
    r = tmp_path / "runtime.yaml"
    r.write_text(yaml.safe_dump(rt))
    command = [sys.executable, str(ROOT / "scripts/batch.py"), str(p), "--runtime", str(r)]
    for _ in range(2):
        completed = subprocess.run(command, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout)["status"] == "success"
    assert len(state(rt)["jobs"]["fit"]["attempts"]) == 1


def test_interruption_after_reserving_attempt_before_directory_creation(tmp_path, monkeypatch):
    plan, rt, _ = setup(tmp_path)
    save = runner._save

    def crash(path, value):
        save(path, value)
        if path.name == "state.json" and value["jobs"]["fit"]["status"] == "running":
            raise KeyboardInterrupt()

    monkeypatch.setattr(runner, "_save", crash)
    with pytest.raises(KeyboardInterrupt):
        api.run_batch(plan, runtime=rt)
    assert not (Path(rt["output_dir"]) / "jobs/fit/attempt-0001").exists()
    monkeypatch.setattr(runner, "_save", save)
    assert api.run_batch(plan, runtime=rt).status == "success"
    assert len(state(rt)["jobs"]["fit"]["attempts"]) == 2


def test_mid_run_source_change_never_publishes_success(tmp_path, monkeypatch):
    plan, rt, source = setup(tmp_path)
    plan["jobs"] = plan["jobs"][:1]
    invoke = runner._invoke

    def mutate(*args):
        result = invoke(*args)
        with open(source.path, "ab") as handle:
            handle.write(b"changed during execution")
        return result

    monkeypatch.setattr(runner, "_invoke", mutate)
    assert api.run_batch(plan, runtime=rt).jobs == {"fit": "failed"}
    assert not (Path(rt["output_dir"]) / "jobs/fit/attempt-0001/completed.json").exists()
    assert "changed during execution" in state(rt)["jobs"]["fit"]["attempts"][0]["error"]


def test_machine_profiles_bind_each_jobs_actual_sources(tmp_path):
    plan, rt, source = setup(tmp_path)
    other = data(tmp_path, "other")
    rt["profiles"]["alternate"] = {"sources": {"prepared": other.path}}
    extra = deepcopy(plan["jobs"][0])
    extra.update(id="other", profile="alternate")
    plan["jobs"].append(extra)
    resolved = resolve_batch(plan, rt)["plan"]
    assert resolved["jobs"][0]["runtime"]["sources"] == {"prepared": source.path}
    assert resolved["jobs"][-1]["runtime"]["sources"] == {"prepared": other.path}
    assert source.path in resolved["inputs"] and other.path in resolved["inputs"]
