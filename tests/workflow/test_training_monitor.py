"""Monitoring isolation, restored-gather metrics and periodic checkpoint resume."""

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from seismic.api import train, resolve_config, predict
from seismic.training.runner import load_checkpoint
from seismic.training.checkpoints import best_companion
from seismic.outputs import read_predictions
from tests.helpers.data import data
from tests.helpers.experiments import experiment


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def monitored(scope="gather", epochs=3):
    c = experiment("dncnn", scope, epochs)
    c["evaluation"] = {"name": "waveform_full", "params": {"reference_field": "target"}}
    c["trainer"]["params"]["checkpoint_interval"] = 2
    c["outputs"]["params"].update(
        comparison_layout="residual",
        training_monitor={
            "sample_interval": 1,
            "curve_interval": 2,
            "metric_interval": 1,
            "max_gathers": 1,
        },
    )
    return c


def equal_model(a, b):
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
    torch.testing.assert_close(a["torch_rng"], b["torch_rng"], rtol=0, atol=0)


@pytest.mark.parametrize("scope", ["gather", "patch", "global"])
def test_monitor_does_not_change_training_and_original_domain_metrics(tmp_path, scope):
    ref = data(tmp_path)
    cfg = monitored(scope, epochs=2)
    rt = {"sources": {"prepared": ref.path}}
    a = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "monitored")})
    base = deepcopy(cfg)
    base["outputs"]["params"].pop("training_monitor")
    b = train(base, runtime={**rt, "output_dir": str(tmp_path / "plain")})
    ca, cb = [load_checkpoint(r.artifacts["last_checkpoint"]) for r in (a, b)]
    equal_model(ca, cb)
    assert (tmp_path / "monitored/visualizations/epoch_0000.png").stat().st_size > 1000
    assert (tmp_path / "monitored/loss_curve.png").is_file()
    assert (tmp_path / "monitored/metrics_curve.png").is_file()
    assert not (tmp_path / "monitored/epoch_0000.pt").exists()
    assert (tmp_path / "monitored/epoch_0001.best.pt").is_file()
    out = predict(
        a.artifacts["last_checkpoint"], ref, runtime={"output_dir": str(tmp_path / "prediction")}
    )
    rows = json.loads(Path(out.artifacts["metrics"]).read_text())["per_gather"]
    monitored_row = ca["history"][-1]["monitoring"]["per_gather"]["validation"][0]
    row = next(r for r in rows if r["source_key"] == monitored_row["source_key"])
    assert row["values"] == monitored_row["values"]
    assert row["input"] == monitored_row["input"]
    assert all(
        p.domain == "original_amplitude" for p in read_predictions(out.artifacts["predictions"])
    )


def test_periodic_resume_matches_full_and_keeps_best_companion(tmp_path):
    ref = data(tmp_path)
    cfg = monitored(epochs=2)
    cfg["outputs"]["params"].pop("training_monitor")
    rt = {"sources": {"prepared": ref.path}}
    one = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "one")})
    checkpoint = load_checkpoint(one.artifacts["last_checkpoint"])
    companion = best_companion(one.artifacts["last_checkpoint"], checkpoint)
    old = companion.read_bytes()
    # A later atomic best replacement must not mutate the snapshot companion.
    from seismic.training.runner import atomic_save

    atomic_save(tmp_path / "one/best.pt", checkpoint, binary=True)
    assert companion.read_bytes() == old
    cfg["trainer"]["params"]["epochs"] = 3
    resumed = train(
        cfg,
        runtime={
            **rt,
            "output_dir": str(tmp_path / "resumed"),
            "resume": one.artifacts["last_checkpoint"],
        },
    )
    full = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "full")})
    a, b = [load_checkpoint(r.artifacts["last_checkpoint"]) for r in (resumed, full)]
    equal_model(a, b)
    assert a["history"] == b["history"]
    assert (tmp_path / "full/epoch_0002.pt").is_file()
    ca, cb = [load_checkpoint(r.artifacts["checkpoint"]) for r in (resumed, full)]
    equal_model(ca, cb)
    companion.unlink()
    with pytest.raises(ValueError, match="companion"):
        train(
            cfg,
            runtime={
                **rt,
                "output_dir": str(tmp_path / "missing"),
                "resume": one.artifacts["last_checkpoint"],
            },
        )


def test_new_fields_are_opt_in_and_unrelated_lifecycles_reject_them():
    cfg = experiment("dncnn")
    resolved = resolve_config(cfg, runtime={"output_dir": "unused"}).scientific
    assert "checkpoint_interval" not in resolved["trainer"]["params"]
    assert "training_monitor" not in resolved["outputs"]["params"]
    assert "comparison_layout" not in resolved["outputs"]["params"]
    from seismic_special.pix2pix.config import resolve_config as pix

    c = yaml.safe_load(Path("configs/special/pix2pix_ground_roll.yaml").read_text())
    for block in ("checkpoint_interval", "training_monitor"):
        bad = deepcopy(c)
        bad["trainer" if block == "checkpoint_interval" else "outputs"]["params"][block] = (
            2 if block == "checkpoint_interval" else {}
        )
        with pytest.raises(ValueError):
            pix(bad, runtime={"output_dir": "unused"})


def test_ddpm_monitor_preserves_model_and_rng(tmp_path):
    from seismic.data import GatherRecord, FieldSpec
    from seismic.data.storage import write_dataset
    from seismic_special.ddpm.training import train as ddpm_train, load_checkpoint as load

    cfg = yaml.safe_load(Path("configs/special/ddpm_random_noise.yaml").read_text())
    cfg["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    cfg["model"]["params"] = {"base_channels": 8, "channel_mults": [1, 2], "time_emb_dim": 16}
    cfg["diffusion"]["params"].update(num_timesteps=8, eval_sample_steps=2, inference_steps=3)
    cfg["data_pipeline"][-1]["params"] = {"size": [16, 16], "stride": [8, 8]}
    cfg["outputs"]["params"]["max_figures"] = 0
    cfg["trainer"]["params"].update(epochs=2, checkpoint_interval=2)
    cfg["evaluation"] = {"name": "waveform_full", "params": {"reference_field": "clean"}}
    cfg["outputs"]["params"]["training_monitor"] = {
        "sample_interval": 1,
        "curve_interval": 2,
        "metric_interval": 1,
        "max_gathers": 1,
    }
    from hashlib import sha256

    rng = np.random.default_rng(3)
    records = []
    for _ in range(4):
        values = rng.normal(size=(24, 24)).astype("float32")
        records.append(
            GatherRecord(
                {"clean": values},
                {"clean": FieldSpec(("trace", "time"), "clean")},
                np.arange(24),
                {"dt_seconds": 0.008},
                provenance={
                    "fields": {"clean": {"source_sha256": sha256(values.tobytes()).hexdigest()}}
                },
            )
        )
    ref = write_dataset(tmp_path / "ddpm.h5", records)
    rt = {"sources": {"prepared": ref.path}}
    a = ddpm_train(cfg, runtime={**rt, "output_dir": str(tmp_path / "with")})
    cfg["outputs"]["params"].pop("training_monitor")
    b = ddpm_train(cfg, runtime={**rt, "output_dir": str(tmp_path / "without")})
    ca, cb = [load(r.artifacts["last_checkpoint"]) for r in (a, b)]
    equal_model(ca, cb)
    assert (tmp_path / "with/visualizations/epoch_0001.png").exists()
    rows = ca["history"][-1]["monitoring"]["per_gather"]["validation"]
    assert rows[0]["band_status"] == "available"
    assert rows[0]["dt_seconds"] == 0.008


def test_best_saved_before_period_and_retained_when_resume_never_improves(tmp_path, monkeypatch):
    import seismic.training.runner as runner

    original = runner.run_epoch

    def fixed_validation(*args, **kwargs):
        row = original(*args, **kwargs)
        if kwargs.get("optimizer") is None:
            row["loss"] = 1.0
        return row

    monkeypatch.setattr(runner, "run_epoch", fixed_validation)
    cfg = monitored(epochs=2)
    cfg["outputs"]["params"].pop("training_monitor")
    ref = data(tmp_path)
    rt = {"sources": {"prepared": ref.path}}
    first = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "first")})
    best = load_checkpoint(first.artifacts["checkpoint"])
    last = load_checkpoint(first.artifacts["last_checkpoint"])
    assert best["epoch"] == 0 and last["epoch"] == 1
    assert not (tmp_path / "first/epoch_0000.pt").exists()
    cfg["trainer"]["params"]["epochs"] = 3
    resumed = train(
        cfg,
        runtime={
            **rt,
            "output_dir": str(tmp_path / "resume"),
            "resume": first.artifacts["last_checkpoint"],
        },
    )
    continued_best = load_checkpoint(resumed.artifacts["checkpoint"])
    equal_model(best, continued_best)
    assert continued_best["epoch"] == 0
    companion = best_companion(first.artifacts["last_checkpoint"], last)
    corrupted = deepcopy(best)
    corrupted["best_loss"] = 0.5
    runner.atomic_save(companion, corrupted, binary=True)
    with pytest.raises(ValueError, match="does not match"):
        train(
            cfg,
            runtime={
                **rt,
                "output_dir": str(tmp_path / "corrupt"),
                "resume": first.artifacts["last_checkpoint"],
            },
        )
