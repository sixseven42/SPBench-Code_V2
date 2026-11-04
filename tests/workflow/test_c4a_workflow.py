"""Ordinary C1/C2a components through the shared train, test and prediction APIs."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml
from seismic.api import train, evaluate_test, predict
from seismic.models import build_model
from seismic.outputs import read_predictions
from seismic.training.runner import load_checkpoint
from seismic.data.storage import write_dataset
from tests.helpers.first_break import make_record


def data(path, name="train", labeled=True, no_arrival=False):
    records = [make_record(n=n, labels=labeled) for n in (3, 9, 5, 21)]
    if labeled and no_arrival:
        for record in records:
            record.fields["target"][0] = 0
    return write_dataset(path / (name + ".h5"), records)


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["unet", "res_unet", "atten_unet"])
@pytest.mark.parametrize("ignore_no_arrival", [False, True])
def test_public_recipe_train_test_resume_and_input_only_process(tmp_path, name, ignore_no_arrival):
    source = data(tmp_path, no_arrival=ignore_no_arrival)
    path = (
        "examples/tutorial/first_break.yaml"
        if name == "unet"
        else f"tests/fixtures/configs/first_break/smoke_first_break_{name}.yaml"
    )
    cfg = yaml.safe_load((ROOT / path).read_text())
    cfg["outputs"]["params"]["max_figures"] = 0
    if ignore_no_arrival:
        cfg["data_pipeline"].insert(
            0,
            {
                "id": "label_validity",
                "name": "first_break_label_validity",
                "stages": ["train", "validation"],
                "params": {"field": "target"},
            },
        )
    torch.manual_seed(cfg["experiment"]["seed"])
    initial = build_model(cfg["model"]).state_dict()
    rt = {"sources": {"prepared": source.path}}
    run = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "train")})
    saved = load_checkpoint(run.artifacts["checkpoint"])
    assert saved["history"][0]["train"]["updates"] == 2
    assert "primary/bce" in saved["history"][0]["train"]["terms"]
    first_weight = next(iter(initial))
    assert not torch.equal(initial[first_weight], saved["model"][first_weight])
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        preparation="existing",
        manifest=run.artifacts["split_manifest"],
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (prediction,) = read_predictions(tested.artifacts["predictions"])
    assert prediction.source_key.gather_id == 3 and prediction.prediction.shape == (21, 18)
    assert prediction.coverage.all() and np.isfinite(prediction.prediction).all()
    cfg["trainer"]["params"]["epochs"] = 2
    resumed = train(
        cfg,
        runtime={
            **rt,
            "resume": run.artifacts["last_checkpoint"],
            "output_dir": str(tmp_path / "resumed"),
        },
    )
    continuous = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "continuous")})
    a = load_checkpoint(resumed.artifacts["last_checkpoint"])
    b = load_checkpoint(continuous.artifacts["last_checkpoint"])
    assert a["history"] == b["history"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    external = data(tmp_path, "external", labeled=False)
    Path(source.path).rename(tmp_path / "training_source_hidden.h5")
    local = predict(
        run.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "local")}
    )
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "process")}))
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/infer.py"),
            run.artifacts["checkpoint"],
            external.path,
            "--runtime",
            str(runtime),
        ],
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt["artifacts"]["metrics_status"] == "not_applicable"
    for a, b in zip(
        read_predictions(local.artifacts["predictions"]),
        read_predictions(receipt["artifacts"]["predictions"]),
    ):
        np.testing.assert_array_equal(a.prediction, b.prediction)
