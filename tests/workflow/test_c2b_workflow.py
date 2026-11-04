"""Ordinary C2b components through the shared train, test and prediction APIs."""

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
from tests.helpers.data import data
from seismic.data.storage import GatherStore, write_dataset
from seismic.data.records import FieldSpec

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["sanet", "dfb_cnn", "physics_dnn", "enhanced_atten_unet"])
def test_public_recipe_train_test_resume_and_input_only_process(tmp_path, name):
    original = data(tmp_path)

    def pairs():
        with GatherStore(original) as store:
            for key in store.keys:
                record = store.read(key)
                record.fields["clean"] = record.fields["target"].copy()
                record.fields["target"] = record.fields["input"] - record.fields["clean"]
                record.specs["clean"] = FieldSpec(("trace", "time"), "clean")
                record.specs["target"] = FieldSpec(("trace", "time"), "noise")
                yield record

    source = write_dataset(tmp_path / "noise_pairs.h5", pairs())
    path = (
        "examples/tutorial/ground_roll.yaml"
        if name == "sanet"
        else f"tests/fixtures/configs/ground_roll/smoke_{name}.yaml"
    )
    cfg = yaml.safe_load((ROOT / path).read_text())
    cfg["outputs"]["params"]["max_figures"] = 0
    torch.manual_seed(cfg["experiment"]["seed"])
    initial_model = build_model(cfg["model"])
    initial = initial_model.state_dict()
    rt = {"sources": {"prepared": source.path}}
    run = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "train")})
    saved = load_checkpoint(run.artifacts["checkpoint"])
    assert saved["history"][0]["train"]["updates"] == 2
    assert "mse" in saved["history"][0]["train"]["terms"]
    first_weight = next(iter(dict(initial_model.named_parameters())))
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
    if name == "enhanced_atten_unet":
        assert (
            saved["history"][0]["train"]["terms"]["afm"]["population"] == "complete_patch_batches"
        )
    with GatherStore(source) as store:
        reference = store.read(prediction.source_key).fields["clean"].astype(np.float64)
    metrics = json.loads(Path(tested.artifacts["metrics"]).read_text())
    assert (
        metrics["per_gather"][0]["values"]["mse"]
        == np.square(prediction.prediction.astype(np.float64) - reference).mean()
    )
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
