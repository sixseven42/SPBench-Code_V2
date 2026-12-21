"""Sparse validation, unvalidated snapshots and exact ordinary resume."""

import importlib
import json
from pathlib import Path
import pytest
import torch
from seismic.api import train
from seismic.data.records import json_text
from seismic.training.runner import load_checkpoint
from tests.helpers.data import data
from tests.helpers.experiments import experiment


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_sparse_validation_resume_before_and_after_first_best(tmp_path):
    source = data(tmp_path)
    cfg = experiment("dncnn", "gather", 3)
    cfg["trainer"]["params"].update(validation_interval=2, checkpoint_interval=1)
    runtime = {"sources": {"prepared": source.path}}
    run = train(cfg, runtime={**runtime, "output_dir": str(tmp_path / "full")})
    last = load_checkpoint(run.artifacts["last_checkpoint"])
    assert [r["epoch"] for r in last["history"] if "validation" in r] == [1, 2]
    assert run.execution["validation_epochs"] == [2, 3]
    assert Path(run.artifacts["history"]).read_text() == json_text(last["history"])
    early = tmp_path / "full/epoch_0000.pt"
    assert load_checkpoint(early)["best_epoch"] == -1
    assert not early.with_suffix(".best.pt").exists()
    assert (tmp_path / "full/epoch_0001.best.pt").exists()
    for epoch in (0, 1):
        resumed = train(
            cfg,
            runtime={
                **runtime,
                "output_dir": str(tmp_path / f"resume{epoch}"),
                "resume": str(tmp_path / f"full/epoch_{epoch:04d}.pt"),
            },
        )
        result = load_checkpoint(resumed.artifacts["last_checkpoint"])
        assert result["history"] == last["history"]
        assert Path(resumed.artifacts["history"]).read_text() == json_text(last["history"])
        assert result["best_epoch"] == last["best_epoch"]
        for key in last["model"]:
            torch.testing.assert_close(result["model"][key], last["model"][key], rtol=0, atol=0)
        torch.testing.assert_close(result["torch_rng"], last["torch_rng"], rtol=0, atol=0)


def test_ten_epoch_cadence_keeps_training_and_final_validation(tmp_path):
    source = data(tmp_path)
    cfg = experiment("dncnn", "gather", 11)
    cfg["trainer"]["params"].update(
        validation_interval=10, max_train_batches=1, max_validation_batches=1, checkpoint_interval=5
    )
    run = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    history = json.loads(Path(run.artifacts["history"]).read_text())
    assert len(history) == 11 and all(row["train"]["updates"] == 1 for row in history)
    assert [row["epoch"] + 1 for row in history if "validation" in row] == [10, 11]
    assert Path(run.artifacts["checkpoint"]).is_file()
    assert not (tmp_path / "train/epoch_0004.best.pt").exists()


@pytest.mark.parametrize("method", ["pix2pix", "ddpm", "ground_roll_ddpm"])
def test_special_validation_is_not_executed_between_intervals(tmp_path, method, monkeypatch):
    helper = importlib.import_module(f"tests.special.test_{method}")
    source = helper.source(tmp_path) if method == "ddpm" else helper.paired(tmp_path)
    cfg = helper.recipe()
    cfg["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    cfg["trainer"]["params"].update(
        epochs=3, validation_interval=2, max_train_batches=1, max_validation_batches=1
    )
    cfg["outputs"]["params"]["max_figures"] = 0
    module = importlib.import_module(f"seismic_special.{method}.training")
    original = module.run_epoch
    calls = []

    def traced(*args, **kwargs):
        calls.append(
            ("optimizer" in kwargs or "optimizers" in kwargs, kwargs.get("reconstruction", False))
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "run_epoch", traced)
    run = module.train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    history = json.loads(Path(run.artifacts["history"]).read_text())
    label = "validation" if method == "pix2pix" else "validation_reconstruction"
    assert [r["epoch"] for r in history if label in r] == [1, 2]
    assert sum(training for training, _ in calls) == 3
    assert sum(not training for training, _ in calls) == (2 if method == "pix2pix" else 4)
    assert Path(run.artifacts["checkpoint"]).is_file()


@pytest.mark.parametrize("links", [True, False])
def test_best_update_preserves_previous_snapshot(tmp_path, monkeypatch, links):
    from seismic.training.runner import save_epoch

    if not links:

        def unavailable(*args):
            raise OSError("No hard link support")

        monkeypatch.setattr("os.link", unavailable)
    encoded, history = [], []
    for epoch in range(2):
        history.append({"epoch": epoch, "note": "Δ"})
        snapshot = save_epoch(
            tmp_path,
            {
                "history": history,
                "epoch": epoch,
                "best_epoch": epoch,
                "config": {"trainer": {"params": {"epochs": 2}}},
            },
            encoded,
        )
        assert snapshot.read_bytes() == (tmp_path / "best.pt").read_bytes()
        assert (tmp_path / "history.json").read_text() == json_text(history)
    assert torch.load(tmp_path / "epoch_0000.pt", weights_only=True)["epoch"] == 0
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 1
