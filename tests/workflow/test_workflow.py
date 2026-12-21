import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
import yaml
from seismic.api import train, predict, resolve_config, evaluate_test
from seismic.data.storage import write_dataset
from seismic.data import GatherRecord, FieldSpec
from seismic.outputs import read_predictions
from seismic.training.runner import load_checkpoint
from tests.helpers.data import data
from tests.helpers.experiments import experiment


@pytest.mark.parametrize(
    "model,scope", [("unet", "gather"), ("dncnn", "gather"), ("unet", "global"), ("dncnn", "patch")]
)
def test_train_independent_predict_hdf5_and_label_independence(tmp_path, model, scope):
    ref = data(tmp_path)
    cfg = experiment(model, scope)
    result = train(
        cfg, runtime={"sources": {"prepared": ref.path}, "output_dir": str(tmp_path / "train")}
    )
    assert result.status == "success"
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    assert checkpoint["history"][0]["train"]["updates"] > 0
    external = data(tmp_path, "external", False)
    # Prediction must not read or reopen any original training data.
    Path(ref.path).rename(tmp_path / "training_moved.h5")
    output = predict(
        result.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert output.artifacts["metrics_status"] == "not_applicable"
    predictions = list(read_predictions(output.artifacts["predictions"]))
    assert [p.prediction.shape for p in predictions] == [(9, 18), (19, 18), (12, 18), (21, 18)]
    assert all(p.coverage.all() and np.isfinite(p.prediction).all() for p in predictions)
    labeled = data(tmp_path, "external_labeled", True)
    with_labels = predict(
        result.artifacts["checkpoint"],
        labeled,
        runtime={"output_dir": str(tmp_path / "with_labels")},
    )
    assert with_labels.artifacts["metrics_status"] == "available"
    for a, b in zip(predictions, read_predictions(with_labels.artifacts["predictions"])):
        np.testing.assert_array_equal(a.prediction, b.prediction)
    metrics = json.loads(Path(with_labels.artifacts["metrics"]).read_text())
    assert metrics["summary"]["gathers"] == 4
    assert metrics["per_gather"][0]["eligible_elements"] == 9 * 18


def test_epoch_resume_equals_uninterrupted(tmp_path):
    ref = data(tmp_path)
    cfg = experiment("dncnn")
    rt = {"sources": {"prepared": ref.path}}
    one = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "one")})
    cfg["trainer"]["params"]["epochs"] = 2
    resumed = train(
        cfg,
        runtime={
            **rt,
            "output_dir": str(tmp_path / "resume"),
            "resume": one.artifacts["last_checkpoint"],
        },
    )
    full = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "full")})
    a = load_checkpoint(resumed.artifacts["last_checkpoint"])
    b = load_checkpoint(full.artifacts["last_checkpoint"])
    assert a["history"] == b["history"]
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)


def test_cli_new_process_and_machine_path_identity(tmp_path):
    ref = data(tmp_path)
    cfg = experiment("dncnn")
    a = resolve_config(
        cfg, runtime={"sources": {"prepared": ref.path}, "output_dir": str(tmp_path / "a")}
    )
    b = resolve_config(
        cfg, runtime={"sources": {"prepared": "/other/source.h5"}, "output_dir": "/other/run"}
    )
    assert a.config_id == b.config_id
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "runtime.yaml").write_text(yaml.safe_dump(a.runtime))
    script = Path(__file__).resolve().parents[2] / "scripts/train.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            str(tmp_path / "experiment.yaml"),
            "--runtime",
            str(tmp_path / "runtime.yaml"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    external = data(tmp_path, "external", False)
    (tmp_path / "predict.yaml").write_text(
        yaml.safe_dump({"output_dir": str(tmp_path / "prediction")})
    )
    script = script.with_name("infer.py")
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            result["artifacts"]["checkpoint"],
            external.path,
            "--runtime",
            str(tmp_path / "predict.yaml"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["artifacts"]["metrics_status"] == "not_applicable"


def test_nonpublished_two_channel_composition_and_noise_supervision(tmp_path):
    from seismic.api import open_dataset

    original = data(tmp_path)
    with open_dataset(original) as store:
        records = []
        for record in store:
            record.fields["mask"] = np.ones_like(record.fields["input"])
            record.specs["mask"] = FieldSpec(("trace", "time"), "observation_mask")
            record.fields["target"] = record.fields["input"] - record.fields["target"]
            record.specs["target"] = FieldSpec(("trace", "time"), "noise")
            records.append(record)
    ref = write_dataset(tmp_path / "noise.h5", records)
    cfg = experiment("unet", "global")
    cfg["task"].update(target_meaning="noise", output_meaning="noise")
    cfg["model"]["params"]["in_channels"] = 2
    cfg["model_input"] = {"name": "channel_concat", "params": {"fields": ["input", "mask"]}}
    cfg["data"]["roles"]["mask"] = "mask"
    cfg["inference"]["kind"] = "direct_noise"
    result = train(
        cfg, runtime={"sources": {"prepared": ref.path}, "output_dir": str(tmp_path / "train")}
    )
    prediction = predict(
        result.artifacts["checkpoint"], ref, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert prediction.status == "success" and prediction.artifacts["metrics_status"] == "available"
    assert Path(prediction.artifacts["figures"][0]).stat().st_size > 1000
    tested = evaluate_test(
        result.artifacts["checkpoint"],
        preparation="existing",
        source=ref,
        runtime={"output_dir": str(tmp_path / "test")},
    )
    assert tested.execution["input_fields"] == ["input", "mask"]
    receipt = json.loads(Path(tested.artifacts["test_observations"]).read_text())["gathers"][0]
    assert receipt["source_fields"] == {"input": "input", "mask": "mask"}
    assert len(receipt["auxiliary_sha256"]["mask"]) == 64


def test_tampered_missing_state_and_strict_weights_fail(tmp_path):
    ref = data(tmp_path)
    cfg = experiment("dncnn", "global")
    result = train(
        cfg, runtime={"sources": {"prepared": ref.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    checkpoint["pipeline_states"] = {}
    path = tmp_path / "bad_state.pt"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="missing fitted"):
        predict(path, ref, runtime={"output_dir": str(tmp_path / "bad_predict")})
    assert not (tmp_path / "bad_predict/predictions.h5").exists()
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    checkpoint["model"].pop(next(iter(checkpoint["model"])))
    path = tmp_path / "bad_weights.pt"
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        predict(path, ref, runtime={"output_dir": str(tmp_path / "bad_weights")})


def test_random_patch_split_consumed_by_training(tmp_path):
    x = np.arange(32 * 32, dtype="float32").reshape(32, 32) / 1000
    record = GatherRecord(
        {"input": x, "target": x * 0.8},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "clean"),
        },
        np.arange(32),
    )
    ref = write_dataset(tmp_path / "patch_source.h5", [record])
    cfg = experiment("dncnn", "global")
    cfg["data"]["split"] = {
        "unit": "patch",
        "assignment": "random",
        "counts": [2, 1, 1],
        "seed": 42,
    }
    cfg["data_pipeline"][1]["params"]["stride"] = [16, 16]
    result = train(
        cfg, runtime={"sources": {"prepared": ref.path}, "output_dir": str(tmp_path / "train")}
    )
    state = load_checkpoint(result.artifacts["checkpoint"])["pipeline_states"]["scale"]
    assert state["population"]["count"] == 2 * 16 * 16
    output = predict(
        result.artifacts["checkpoint"], ref, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert next(read_predictions(output.artifacts["predictions"])).prediction.shape == (32, 32)
