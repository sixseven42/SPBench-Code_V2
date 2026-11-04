"""Ordinary C2d components through the shared train, test and prediction APIs."""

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

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["li2022_caunet", "liu2022_wrdl", "yu2022_anet"])
def test_public_recipe_train_test_resume_and_input_only_process(tmp_path, name):
    from seismic.data.records import GatherRecord, FieldSpec
    from seismic.data.storage import write_dataset

    rng = np.random.default_rng(7)
    records = [
        GatherRecord(
            {"clean": rng.normal(size=(n, 25)).astype(np.float32)},
            {"clean": FieldSpec(("trace", "time"), "clean")},
            np.arange(n),
        )
        for n in [17, 19, 21, 23]
    ]
    source = write_dataset(tmp_path / "source.h5", records)
    cfg = yaml.safe_load(
        (ROOT / f"tests/fixtures/configs/interpolation/smoke_{name}.yaml").read_text()
    )
    cfg["outputs"]["params"]["max_figures"] = 0
    torch.manual_seed(cfg["experiment"]["seed"])
    initial_model = build_model(cfg["model"])
    initial = initial_model.state_dict()
    rt = {"sources": {"prepared": source.path}}
    run = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "train")})
    saved = load_checkpoint(run.artifacts["checkpoint"])
    assert saved["history"][0]["train"]["updates"] == 2
    assert ("huber" if name == "liu2022_wrdl" else "l1") in saved["history"][0]["train"]["terms"]
    first_weight = next(iter(dict(initial_model.named_parameters())))
    assert not torch.equal(initial[first_weight], saved["model"][first_weight])
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        preparation="synthetic",
        manifest=run.artifacts["split_manifest"],
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (prediction,) = read_predictions(tested.artifacts["predictions"])
    assert prediction.source_key.gather_id == 3 and prediction.prediction.shape == (23, 25)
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
