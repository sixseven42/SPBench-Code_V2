"""Validation selection, isolated inference, incremental discovery and artifact protection."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch
import yaml

from seismic.api import train, predict
from seismic.data.split import load_manifest
from seismic.outputs import read_predictions
from seismic.visualization import visualize
from seismic.visualization.io import locked
from seismic.visualization.sampling import crops, select
from seismic.visualization.schema import resolve
from tests.helpers.data import data
from tests.helpers.experiments import experiment

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {
    "format": "seismic-next-visualization",
    "schema_version": 1,
    "checkpoints": {"interval": 1},
    "sampling": {"name": "fixed_random", "params": {"patch_size": [5, 7]}},
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("visualization")
    source = data(root)
    cfg = experiment("dncnn", "patch", epochs=2)
    cfg["data"]["split"]["counts"] = [1, 2, 1]
    cfg["trainer"]["params"]["checkpoint_interval"] = 1
    rt = {"sources": {"prepared": source.path}, "output_dir": str(root / "train"), "num_threads": 1}
    run = train(cfg, runtime=rt)
    return root, source, run


def runtime(trained, tmp_path, **kwargs):
    return {
        "train_dir": str(trained[0] / "train"),
        "output_dir": str(tmp_path / "gallery"),
        "num_threads": 1,
        "poll_seconds": 0.05,
        **kwargs,
    }


def test_selection_and_constraints(trained, tmp_path):
    config, rt = resolve(CONFIG, runtime(trained, tmp_path))
    manifest = load_manifest(trained[0] / "train/split_manifest.json")
    params = config["sampling"]["params"]
    first, second = [select(manifest, params, epoch) for epoch in (1, 2)]
    assert first[0] == second[0]
    assert select(replace(manifest, config={"model": "unrelated"}), params, 1) == first
    assert {ref.key for _, ref in first} == {ref.key for ref in manifest.members["validation"]}
    windows = crops(params, first[1][1].key, 1, (9, 18))
    assert len(windows) == len({tuple(w) for w in windows}) == 4
    assert all(0 <= a < b <= 9 and 0 <= c < d <= 18 for a, b, c, d in windows)
    assert crops(params, first[1][1].key, 1, (2, 3)) == [[0, 2, 0, 3]]
    with pytest.raises(ValueError, match="reduce"):
        select(manifest, {**params, "random_gathers": 2}, 1)
    members = dict(manifest.members)
    members["validation"] = (replace(first[0][1], trace_start=1),)
    with pytest.raises(ValueError, match="complete-gather"):
        select(replace(manifest, members=members), params, 1)
    members["validation"] = manifest.members["train"]
    with pytest.raises(ValueError, match="overlaps"):
        select(replace(manifest, members=members), {**params, "random_gathers": 0}, 1)
    with pytest.raises(ValueError, match="separate"):
        resolve(CONFIG, runtime(trained, tmp_path, output_dir=str(trained[0])))
    with pytest.raises(ValueError, match="GPU"):
        resolve(CONFIG, runtime(trained, tmp_path, device="cuda", workers=2))
    with pytest.raises(ValueError, match="at least one"):
        resolve(
            {
                **CONFIG,
                "sampling": {
                    "name": "fixed_random",
                    "params": {"fixed_gathers": 0, "random_gathers": 0},
                },
            },
            rt,
        )


def test_single_equivalence_rng_reuse_and_conflicts(trained, tmp_path):
    rt = runtime(trained, tmp_path, checkpoint=trained[2].artifacts["last_checkpoint"])
    numpy_state, python_state, torch_state = (
        np.random.get_state(),
        random.getstate(),
        torch.get_rng_state(),
    )
    result = visualize(CONFIG, runtime=rt)
    assert result["status"] == "completed"
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == python_state
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)
    node = Path(rt["output_dir"]) / "single_epoch_0002"
    assert len(list(node.glob("*.png"))) == 6
    assert len(json.loads((node / "selection.json").read_text())["members"]) == 2
    reference = predict(
        rt["checkpoint"],
        trained[1],
        runtime={"output_dir": str(tmp_path / "predict"), "num_threads": 1},
    )
    expected = {p.source_key: p for p in read_predictions(reference.artifacts["predictions"])}
    for actual in read_predictions(node / "predictions.h5"):
        ref = expected[actual.source_key]
        np.testing.assert_array_equal(actual.prediction, ref.prediction)
        np.testing.assert_array_equal(actual.coverage, ref.coverage)
        np.testing.assert_array_equal(actual.prediction_valid, ref.prediction_valid)
    before = (node / "receipt.json").read_bytes()
    rerun = visualize(CONFIG, runtime=rt)
    assert rerun["nodes"][0]["reused"]
    assert (node / "receipt.json").read_bytes() == before
    with pytest.raises(ValueError, match="binding changed"):
        visualize(
            {**CONFIG, "display": {"name": "comparison", "params": {"percentile": 90}}}, runtime=rt
        )
    (node / "fixed_01_gather.png").write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed or missing"):
        visualize(CONFIG, runtime=rt, retry_failed=True)


def test_batch_missing_and_source_relocation(trained, tmp_path):
    local = tmp_path / "train"
    shutil.copytree(trained[0] / "train", local)
    (local / "epoch_0000.pt").unlink()
    moved = tmp_path / "moved.h5"
    shutil.copyfile(trained[1].path, moved)
    rt = runtime(trained, tmp_path, train_dir=str(local), sources=[str(moved)])
    result = visualize(CONFIG, runtime=rt)
    assert result["status"] == "incomplete" and result["missing_epochs"] == [1]
    assert result["nodes"][0]["status"] == "completed"
    assert len(list(Path(rt["output_dir"]).glob("epoch_*"))) == 1
    wrong = data(tmp_path, name="wrong")
    with pytest.raises(ValueError, match="Source identities"):
        visualize(CONFIG, runtime={**rt, "sources": [wrong.path]})


def test_overlap_after_source_move(tmp_path):
    source = data(tmp_path)
    cfg = experiment("dncnn", "patch", epochs=1)
    cfg["data_pipeline"][0]["params"] = {"size": [16, 16], "overlap": 0.5}
    cfg["data"]["split"]["counts"] = [1, 2, 1]
    cfg["trainer"]["params"]["checkpoint_interval"] = 1
    rt = {
        "sources": {"prepared": source.path},
        "output_dir": str(tmp_path / "train"),
        "num_threads": 1,
    }
    run = train(cfg, runtime=rt)
    moved = Path(source.path).rename(tmp_path / "moved.h5")
    checkpoint = run.artifacts["last_checkpoint"]
    gallery = runtime((tmp_path,), tmp_path, checkpoint=checkpoint, sources=[str(moved)])
    assert visualize(CONFIG, runtime=gallery)["status"] == "completed"
    reference = predict(
        checkpoint, str(moved), runtime={"output_dir": str(tmp_path / "predict"), "num_threads": 1}
    )
    expected = {p.source_key: p for p in read_predictions(reference.artifacts["predictions"])}
    saved = tmp_path / "gallery" / "single_epoch_0001" / "predictions.h5"
    for actual in read_predictions(saved):
        np.testing.assert_array_equal(actual.prediction, expected[actual.source_key].prediction)
        np.testing.assert_array_equal(actual.coverage, expected[actual.source_key].coverage)


def test_failure_retry_archives_and_strict_weights(trained, tmp_path):
    local = tmp_path / "train"
    shutil.copytree(trained[0] / "train", local)
    checkpoint = local / "epoch_0001.pt"
    valid = checkpoint.read_bytes()
    bound = torch.load(checkpoint, weights_only=True)
    bound["model"].pop(next(iter(bound["model"])))
    torch.save(bound, checkpoint)
    rt = runtime(trained, tmp_path, train_dir=str(local), checkpoint=str(checkpoint))
    result = visualize(CONFIG, runtime=rt)
    assert result["status"] == "failed"
    node = Path(rt["output_dir"]) / "single_epoch_0002"
    receipt = (node / "receipt.json").read_bytes()
    assert b"Missing key" in receipt
    assert visualize(CONFIG, runtime=rt)["status"] == "failed"
    assert (node / "receipt.json").read_bytes() == receipt
    assert visualize(CONFIG, runtime=rt, retry_failed=True)["status"] == "failed"
    archive = list((Path(rt["output_dir"]) / "attempts").iterdir())
    assert len(archive) == 1 and (archive[0] / "receipt.json").read_bytes() == receipt
    checkpoint.write_bytes(valid)
    with pytest.raises(ValueError, match="identity conflict"):
        visualize(CONFIG, runtime=rt, retry_failed=True)


def test_watch_initialization_new_weights_and_termination(trained, tmp_path):
    local = tmp_path / "train"
    rt = runtime(
        trained, tmp_path, train_dir=str(local), output_dir=str(local / "gallery"), workers=2
    )

    def publish():
        time.sleep(0.15)
        local.mkdir()
        for name in ("resolved_config.yaml", "split_manifest.json", "epoch_0000.pt"):
            shutil.copyfile(trained[0] / "train" / name, local / name)
        time.sleep(0.3)
        for name in ("epoch_0001.pt", "artifacts.json"):
            shutil.copyfile(trained[0] / "train" / name, local / name)

    thread = threading.Thread(target=publish)
    thread.start()
    try:
        result = visualize(CONFIG, runtime=rt, watch=True)
    finally:
        thread.join()
    assert result["status"] == "completed" and len(result["nodes"]) == 2
    assert result["training_status"] == "success"
    (local / "artifacts.json").write_text(json.dumps({"status": "failed"}))
    failed_training = visualize(CONFIG, runtime=rt, watch=True)
    assert failed_training["status"] == "incomplete"
    assert failed_training["training_status"] == "failed"
    with pytest.raises(ValueError, match="either"):
        visualize(
            CONFIG,
            runtime={**rt, "checkpoint": trained[2].artifacts["last_checkpoint"]},
            watch=True,
        )


def test_lock_and_cli(trained, tmp_path):
    rt = runtime(trained, tmp_path)
    with locked(Path(rt["output_dir"])):
        with pytest.raises(RuntimeError, match="Another"):
            visualize(CONFIG, runtime=rt)
    for entry in (
        [sys.executable, "-m", "seismic.visualization.cli"],
        [sys.executable, str(ROOT / "scripts/visualize.py")],
    ):
        result = subprocess.run([*entry, "--help"], capture_output=True, text=True)
        assert result.returncode == 0 and "--watch" in result.stdout
    config = tmp_path / "config.yaml"
    profile = tmp_path / "runtime.yaml"
    config.write_text(yaml.safe_dump(CONFIG))
    profile.write_text(
        yaml.safe_dump({**rt, "checkpoint": trained[2].artifacts["last_checkpoint"]})
    )
    result = subprocess.run(
        [sys.executable, "-m", "seismic.visualization.cli", str(config), "--runtime", str(profile)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "completed"


def test_global_frozen_normalization(trained, tmp_path):
    cfg = experiment("dncnn", "global")
    cfg["data"]["split"]["counts"] = [1, 2, 1]
    run = train(
        cfg,
        runtime={
            "output_dir": str(tmp_path / "train"),
            "sources": {"prepared": trained[1].path},
            "num_threads": 1,
        },
    )
    config = deepcopy(CONFIG)
    config["sampling"]["params"]["random_gathers"] = 0
    result = visualize(
        config,
        runtime={
            "train_dir": run.output_dir,
            "output_dir": str(tmp_path / "gallery"),
            "num_threads": 1,
        },
    )
    assert result["status"] == "completed"
    public = predict(
        run.artifacts["last_checkpoint"],
        trained[1],
        runtime={"output_dir": str(tmp_path / "predict"), "num_threads": 1},
    )
    actual = next(read_predictions(tmp_path / "gallery/epoch_0001/predictions.h5"))
    expected = next(
        p
        for p in read_predictions(public.artifacts["predictions"])
        if p.source_key == actual.source_key
    )
    np.testing.assert_array_equal(actual.prediction, expected.prediction)


def test_binding_mismatch_and_patch_partition(trained, tmp_path):
    local = tmp_path / "train"
    shutil.copytree(trained[0] / "train", local)
    manifest = load_manifest(local / "split_manifest.json")
    config, _ = resolve(CONFIG, runtime(trained, tmp_path))
    with pytest.raises(ValueError, match="patch splits"):
        select(
            replace(manifest, config={**manifest.config, "unit": "patch"}),
            config["sampling"]["params"],
            1,
        )
    raw = json.loads((local / "split_manifest.json").read_text())
    raw["members"]["validation"].reverse()
    (local / "split_manifest.json").write_text(json.dumps(raw))
    result = visualize(
        CONFIG,
        runtime=runtime(
            trained, tmp_path, train_dir=str(local), checkpoint=str(local / "epoch_0001.pt")
        ),
    )
    assert result["status"] == "failed"
    assert "Saved split differs" in result["nodes"][0]["error"]
    saved = yaml.safe_load((local / "resolved_config.yaml").read_text())
    saved["model"]["params"]["base_channels"] += 1
    (local / "resolved_config.yaml").write_text(yaml.safe_dump(saved))
    with pytest.raises(ValueError, match="binding changed"):
        visualize(
            CONFIG,
            runtime=runtime(
                trained, tmp_path, train_dir=str(local), checkpoint=str(local / "epoch_0001.pt")
            ),
        )


def test_interrupt_stops_only_owned_workers(trained, tmp_path, monkeypatch):
    from seismic.visualization import runner
    from types import SimpleNamespace

    processes = []
    original = subprocess.Popen

    def delayed_worker(*args, **kwargs):
        process = original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        processes.append(process)
        return process

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner.subprocess, "Popen", delayed_worker)
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=interrupt))
    try:
        with pytest.raises(KeyboardInterrupt):
            visualize(CONFIG, runtime=runtime(trained, tmp_path))
        assert processes and all(p.poll() is not None for p in processes)
        state = json.loads((tmp_path / "gallery/status.json").read_text())
        assert state["status"] == "interrupted"
        receipt = json.loads((tmp_path / "gallery/epoch_0001/receipt.json").read_text())
        assert receipt["status"] == "failed"
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_first_break_crop_does_not_create_new_pick(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from seismic.visualization.figures import plot_first_break
    from seismic.outputs.training import pyplot

    plt = pyplot()
    target = np.zeros((3, 12), dtype=np.float32)
    target[0, 2:] = 1
    target[1, 8:] = 1
    record = SimpleNamespace(
        fields={"target": target}, validity={}, sampling={"t0_seconds": 0.1, "dt_seconds": 0.008}
    )
    prediction = SimpleNamespace(
        prediction=target,
        additional={
            "pick_sample": SimpleNamespace(
                values=np.array([3.0, 9.0, np.nan]), prediction_valid=np.array([True, True, False])
            )
        },
    )
    plotted = []
    original = plt.Axes.plot

    def capture(self, x, y, *args, **kwargs):
        plotted.append((np.array(y), kwargs.get("label")))
        return original(self, x, y, *args, **kwargs)

    monkeypatch.setattr(plt.Axes, "plot", capture)
    plot_first_break(
        tmp_path / "pick.png", np.ones((3, 12)), prediction, record, [0, 3, 5, 11], "Crop check", 99
    )
    truth = [values for values, label in plotted if label == "Reference pick"]
    assert len(truth) == 2
    for values in truth:
        np.testing.assert_array_equal(values, [np.nan, 0.1 + 8 * 0.008, np.nan])


def test_templates_and_generated_tables():
    from scripts.generate_visualization_reference import tables, START, END

    config, rt = resolve(
        ROOT / "configs/visualization/validation.yaml",
        ROOT / "configs/runtime/visualize-runtime.yaml",
    )
    assert config["checkpoints"]["interval"] == 10
    assert rt["device"] == "cpu"
    for name, chinese in (
        ("src/seismic/visualization/README.md", False),
        ("docs/visualization.md", True),
    ):
        text = (ROOT / name).read_text()
        assert START + "\n" + tables(chinese) + "\n" + END in text
