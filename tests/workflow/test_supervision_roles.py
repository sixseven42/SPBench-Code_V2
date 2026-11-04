"""Public import and training checks for supervised meaning and role validity."""

from pathlib import Path

import numpy as np
import pytest
import torch

from seismic.api import import_data, train
from seismic.training.runner import load_checkpoint
from tests.helpers.experiments import experiment


def import_pair(path, destination, meanings, *, validity=False):
    sources = {
        name: {
            "path": str(path),
            "format": "npz",
            "key": name,
            "meaning": meaning,
            **({"related_to": "input"} if name != "input" else {}),
        }
        for name, meaning in meanings.items()
    }
    if validity:
        sources["target_validity"] = {
            "path": str(path),
            "format": "npz",
            "key": "target_validity",
            "meaning": "label_validity",
            "validity_of": "target",
        }
    return import_data(
        {
            "sources": sources,
            "primary_source": "input",
            "organization": {"name": "array", "params": {}},
            "metadata": {"dt_seconds": 0.008},
            "output": str(destination),
        }
    ).dataset


@pytest.mark.parametrize("mismatched_part", ["train", "validation", "test", None])
def test_training_checks_all_supervised_members(tmp_path, mismatched_part):
    rng = np.random.default_rng(71)
    refs = []
    for part, count in (("train", 2), ("validation", 1), ("test", 1)):
        path = tmp_path / f"{part}.npz"
        np.savez(
            path,
            input=rng.normal(size=(count, 16, 16)).astype("float32"),
            target=rng.normal(size=(count, 16, 16)).astype("float32"),
        )
        refs.append(
            import_pair(
                path,
                tmp_path / f"{part}.h5",
                {
                    "input": "observed",
                    "target": "noise" if part == mismatched_part else "clean",
                },
            ).path
        )
    cfg = experiment()
    cfg["outputs"]["params"]["max_figures"] = 0
    root = tmp_path / "train"
    runtime = {"sources": {"prepared": refs}, "output_dir": str(root), "num_threads": 1}
    if mismatched_part in {"train", "validation"}:
        with pytest.raises(ValueError, match="target meaning"):
            train(cfg, runtime=runtime)
        assert not list(root.glob("*.pt"))
    else:
        # Test labels are not consumed by training or model selection.
        result = train(cfg, runtime=runtime)
        assert result.status == "success"
        assert Path(result.artifacts["checkpoint"]).is_file()


def test_training_remapped_clean_matches_source_without_stale_target(tmp_path):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(4, 16, 16)).astype("float32")
    path = tmp_path / "pair.npz"
    np.savez(
        path, input=x, target=x.copy(), clean=x.copy(), target_validity=np.zeros_like(x, dtype=bool)
    )
    cfg = experiment()
    cfg["data"]["roles"]["target"] = "clean"
    cfg["outputs"]["params"]["max_figures"] = 0
    checkpoints = []
    for stale in (True, False):
        ref = import_pair(
            path,
            tmp_path / f"data_{stale}.h5",
            {
                "input": "observed",
                "clean": "clean",
                **({"target": "clean"} if stale else {}),
            },
            validity=stale,
        )
        result = train(
            cfg,
            runtime={
                "sources": {"prepared": ref.path},
                "output_dir": str(tmp_path / f"train_{stale}"),
                "num_threads": 1,
            },
        )
        checkpoints.append(load_checkpoint(result.artifacts["checkpoint"]))
    assert checkpoints[0]["history"] == checkpoints[1]["history"]
    for name, tensor in checkpoints[0]["model"].items():
        torch.testing.assert_close(tensor, checkpoints[1]["model"][name], rtol=0, atol=0)
