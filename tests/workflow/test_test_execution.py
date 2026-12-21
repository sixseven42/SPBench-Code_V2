"""Test population, observation identity, independent reference and shared execution."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml
from seismic.api import evaluate_test, train, predict, open_dataset, import_data
from seismic.data import FieldSpec
from seismic.data.storage import write_dataset
from seismic.outputs import read_predictions
from seismic.processing import Pipeline
from seismic.inference import runner
from seismic.inference.testing import array_digest
from seismic.training.runner import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def configuration(task="noise_clean", scope="gather"):
    cfg = yaml.safe_load((ROOT / f"configs/validation/{task}_{scope}.yaml").read_text())
    cfg["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    cfg["outputs"]["params"]["max_figures"] = 0
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    next(s for s in cfg["data_pipeline"] if s["name"] == "patchify")["params"].update(
        size=[16, 16], stride=[8, 8]
    )
    return cfg


@pytest.fixture
def clean(tmp_path):
    x = np.random.default_rng(91).normal(size=(4, 19, 18)).astype("float32")
    path = tmp_path / "clean.npy"
    np.save(path, x)
    return import_data(
        {
            "sources": {"clean": {"path": str(path), "format": "npy", "meaning": "clean"}},
            "primary_source": "clean",
            "organization": {"name": "array", "params": {}},
            "output": str(tmp_path / "clean.h5"),
        }
    ).dataset


def fitted(tmp_path, clean, cfg):
    return train(
        cfg, runtime={"sources": {"prepared": clean.path}, "output_dir": str(tmp_path / "train")}
    )


@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
@pytest.mark.parametrize("task", ["noise_clean", "noise_noise", "interpolation"])
def test_nine_combinations_restore_clean_reference(tmp_path, clean, scope, task, monkeypatch):
    cfg = configuration(task, scope)
    trained = fitted(tmp_path, clean, cfg)
    original_manifest = Path(trained.artifacts["split_manifest"]).read_bytes()
    bound = load_checkpoint(trained.artifacts["checkpoint"])

    def oracle(model, loader, config, device):
        assert not model.training
        for batch in loader:
            # Oracle target proves inverse ordering and residual subtraction, independent of model fit.
            yield batch.fields["target"][:, 0].numpy(), batch.views

    monkeypatch.setattr(runner, "forward_patch_batches", oracle)
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **kw: pytest.fail("Test must not refit"))
    output = evaluate_test(
        trained.artifacts["checkpoint"],
        preparation="synthetic",
        manifest=trained.artifacts["split_manifest"],
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (prediction,) = read_predictions(output.artifacts["predictions"])
    assert output.execution["device"] == "cpu"
    assert output.execution["torch"] == str(torch.__version__)
    receipt = json.loads(Path(output.artifacts["test_observations"]).read_text())["gathers"][0]
    assert receipt["covered_points"] == prediction.coverage.sum()
    assert receipt["source_fields"]["input"] is None
    assert prediction.source_key.gather_id == 3
    with open_dataset(clean) as store:
        record = store.read(store.keys[3])
    np.testing.assert_allclose(prediction.prediction, record.fields["clean"], rtol=1e-5, atol=1e-6)
    metrics = json.loads(Path(output.artifacts["metrics"]).read_text())
    assert metrics["selected_gathers"] == metrics["reference_gathers"] == 1
    assert metrics["per_gather"][0]["values"]["mse"] < 1e-12
    assert Path(trained.artifacts["split_manifest"]).read_bytes() == original_manifest
    assert (
        load_checkpoint(trained.artifacts["checkpoint"])["pipeline_states"]
        == bound["pipeline_states"]
    )


def test_gapped_windows_report_actual_coverage(tmp_path, clean):
    cfg = configuration()
    patch = next(s for s in cfg["data_pipeline"] if s["name"] == "patchify")
    patch["params"].update(size=[8, 8], stride=[12, 12])
    trained = fitted(tmp_path, clean, cfg)
    tested = evaluate_test(
        trained.artifacts["checkpoint"],
        preparation="synthetic",
        manifest=trained.artifacts["split_manifest"],
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (prediction,) = read_predictions(tested.artifacts["predictions"])
    receipt = json.loads(Path(tested.artifacts["test_observations"]).read_text())["gathers"][0]
    assert receipt["covered_points"] == prediction.coverage.sum() == 4 * 8 * 8
    assert receipt["covered_points"] < np.prod(receipt["shape"])


def test_external_existing_synthetic_and_unlabeled(tmp_path, clean, monkeypatch):
    cfg = configuration("noise_noise", "global")
    trained = fitted(tmp_path, clean, cfg)
    checkpoint = trained.artifacts["checkpoint"]
    pipe = Pipeline(cfg["data_pipeline"])
    pairs, unlabeled, raw_hashes = [], [], []
    with open_dataset(clean) as store:
        for record in store:
            # Only the construction prefix is needed to freeze existing observed data.
            view = pipe.prepare_gather(record, stage="test", stop=2)
            x = view.fields["input"]
            raw_hashes.append(array_digest(x))
            observed = replace(
                record,
                fields={"input": x, "clean": record.fields["clean"]},
                specs={
                    "input": FieldSpec(("trace", "time"), "observed"),
                    "clean": record.specs["clean"],
                },
            )
            pairs.append(observed)
            unlabeled.append(
                replace(
                    observed,
                    fields={"input": x},
                    specs={"input": observed.specs["input"]},
                    provenance={},
                )
            )
    paired = write_dataset(tmp_path / "paired.h5", pairs)
    external = write_dataset(tmp_path / "unlabeled.h5", unlabeled)
    # External prediction must work after the training dataset disappears.
    Path(clean.path).rename(tmp_path / "hidden.h5")
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **kw: pytest.fail("Test must not refit"))
    results = []
    for workers in [0, 2]:
        result = evaluate_test(
            checkpoint,
            preparation="existing",
            source=paired,
            runtime={
                "output_dir": str(tmp_path / f"external{workers}"),
                "num_workers": workers,
                "cache_bytes": 0,
            },
        )
        receipt = json.loads(Path(result.artifacts["test_observations"]).read_text())
        assert [r["observation_sha256"] for r in receipt["gathers"]] == raw_hashes
        results.append(list(read_predictions(result.artifacts["predictions"])))
    assert len(results[0]) == 4
    for a, b in zip(*results):
        np.testing.assert_array_equal(a.prediction, b.prediction)
    plain = predict(checkpoint, external, runtime={"output_dir": str(tmp_path / "unlabeled")})
    assert plain.artifacts["metrics_status"] == "not_applicable"
    for a, b in zip(results[0], read_predictions(plain.artifacts["predictions"])):
        np.testing.assert_array_equal(a.prediction, b.prediction)
    with pytest.raises(ValueError, match="requires reference"):
        evaluate_test(
            checkpoint,
            preparation="existing",
            source=external,
            runtime={"output_dir": str(tmp_path / "missing")},
        )
    assert not (tmp_path / "missing/predictions.h5").exists()
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "cli")}))
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/test.py"),
            checkpoint,
            "--source",
            paired.path,
            "--preparation",
            "existing",
            "--runtime",
            str(runtime),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_manifest_substitution_and_explicit_mode(tmp_path, clean):
    trained = fitted(tmp_path, clean, configuration())
    manifest = json.loads(Path(trained.artifacts["split_manifest"]).read_text())
    manifest["members"]["validation"], manifest["members"]["test"] = (
        manifest["members"]["test"],
        manifest["members"]["validation"],
    )
    swapped = tmp_path / "swapped.json"
    swapped.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differs from"):
        evaluate_test(trained.artifacts["checkpoint"], preparation="synthetic", manifest=swapped)
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_test(trained.artifacts["checkpoint"], preparation="existing")
    with pytest.raises(ValueError):
        evaluate_test(trained.artifacts["checkpoint"], preparation="auto", source=clean)


def test_observations_independent_of_target_scope_and_repeat(clean):
    hashes = {"noise": set(), "mask": set()}
    with open_dataset(clean) as store:
        record = store.read(store.keys[0])
    for task in ["noise_clean", "noise_noise", "interpolation"]:
        for scope in ["gather", "patch"]:
            pipe = Pipeline(configuration(task, scope)["data_pipeline"])
            for _ in range(2):
                _, raw = pipe.prepare_test_gather(record)
                hashes["mask" if task == "interpolation" else "noise"].add(
                    array_digest(raw["input"])
                )
    assert all(len(v) == 1 for v in hashes.values())
    assert hashes["mask"] != hashes["noise"]


def test_reject_transformed_or_patch_observations(clean):
    cfg = configuration()
    with open_dataset(clean) as store:
        record = store.read(store.keys[0])
    steps = deepcopy(cfg["data_pipeline"])
    scale = deepcopy(steps[2])
    scale["id"] = "clean_scale"
    scale["params"].update(state_source="input", apply_to=["input", "clean"])
    raw = replace(record, fields={**record.fields, "input": record.fields["clean"]})
    with pytest.raises(ValueError, match="precede amplitude"):
        Pipeline([scale, *steps]).prepare_test_gather(raw)
    steps = [steps[3], steps[0], steps[1]]
    with pytest.raises(ValueError, match="gather observations"):
        Pipeline(steps).prepare_test_gather(record)


def test_patch_manifest_rejected_without_broadening_membership(tmp_path, clean):
    from seismic.data.split import split_dataset
    from seismic.processing import plan_patches
    from seismic.training.runner import manifest_identity
    from seismic.inference.testing import resolve_test

    with open_dataset(clean) as store:
        refs = [
            plan_patches(key, (19, 18), {"size": [16, 16], "stride": [16, 16]})[0]
            for key in store.keys
        ]
    manifest = split_dataset(
        clean, {"unit": "patch", "assignment": "sequential", "counts": [2, 1, 1]}, samples=refs
    )
    path = tmp_path / "patch_split.json"
    manifest.save(path)
    with pytest.raises(ValueError, match="whole-gather members"):
        resolve_test("synthetic", path, None, {"split_identity": manifest_identity(manifest)})


def test_empty_observed_patch_fails_in_test_entry(tmp_path, clean):
    cfg = configuration("interpolation", "patch")
    cfg["data_pipeline"][0]["params"] = {
        "source": "clean",
        "output": "input",
        "observed_mask": "observed",
        "mode": "continuous",
        "missing_traces": 17,
        "start": 0,
        "refresh": "fixed",
    }
    # Train using a usable patch mask, then test the preparation boundary directly.
    pipe = Pipeline(cfg["data_pipeline"])
    with open_dataset(clean) as store:
        record = store.read(store.keys[0])
    view, raw = pipe.prepare_test_gather(record)
    assert not raw["observed"][:16].any()
    from seismic.processing import plan_patches

    ref = plan_patches(record.key, (19, 18), {"size": [16, 16], "stride": [8, 8]})[0]
    with pytest.raises(ValueError, match="valid|observ"):
        pipe.prepare_sample(view, ref, stage="test")


def test_external_synthetic_uses_all_sources_without_training(tmp_path, clean, monkeypatch):
    from seismic.training import supervised

    cfg = configuration("noise_noise", "gather")
    trained = fitted(tmp_path, clean, cfg)
    original_forward = runner.forward_patch_batches

    def checked_forward(model, batches, config, device):
        before = {k: v.clone() for k, v in model.state_dict().items()}

        def check(module, args):
            assert not torch.is_grad_enabled()
            assert not module.training

        handle = model.register_forward_pre_hook(check)
        try:
            yield from original_forward(model, batches, config, device)
        finally:
            handle.remove()
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key])
        assert all(p.grad is None for p in model.parameters())

    monkeypatch.setattr(runner, "forward_patch_batches", checked_forward)
    monkeypatch.setattr(supervised, "run_epoch", lambda *a, **kw: pytest.fail("No training loop"))
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **kw: pytest.fail("No refit"))
    output = evaluate_test(
        trained.artifacts["checkpoint"],
        preparation="synthetic",
        source=clean,
        runtime={"output_dir": str(tmp_path / "external")},
    )
    assert len(list(read_predictions(output.artifacts["predictions"]))) == 4
    request = json.loads(Path(output.artifacts["test_request"]).read_text())
    assert request["origin"] == "external_all_eligible"
    assert [k["gather_id"] for k in request["members"]] == [0, 1, 2, 3]
