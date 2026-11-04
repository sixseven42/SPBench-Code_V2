"""Pinned legacy metrics stay separate from corrected complete-gather semantics."""

import ast
import os
from pathlib import Path
from typing import Optional
import numpy as np
import pytest
import torch
from seismic.compat import resolve_replay
from seismic.data.records import GatherKey
from seismic.processing import plan_patches
from seismic.inference.first_break_replay import legacy_patch_labels
from seismic.evaluation.first_break_legacy import legacy_patch_values, LegacyBatchAccumulator


def test_absolute_arrivals_are_not_recreated_at_window_start():
    ref = plan_patches(GatherKey("test", 1, 0), (3, 12), {"size": [4, 8], "stride": [4, 4]})[-1]
    target, picks = legacy_patch_labels(np.array([2, 7, -1]), ref)
    np.testing.assert_array_equal(picks, [-1, 3, -1, -1])
    np.testing.assert_array_equal(target[0], np.ones(8))
    np.testing.assert_array_equal(target[1], [0, 0, 0, 1, 1, 1, 1, 1])
    assert np.all(target[2:] == -1)


def test_legacy_missed_pick_error_is_explicit_and_batch_weighted():
    values = legacy_patch_values(
        torch.full((1, 1, 1, 4), -10.0),
        torch.tensor([[[[0.0, 0.0, 1.0, 1.0]]]]),
        torch.tensor([[2]]),
    )
    assert values["MeanAbsoluteError"] == 3 and values["MeanBiasError"] == -3
    assert values["GatherCoverage"] == 0 and values["HitRate9px"] == 0
    acc = LegacyBatchAccumulator()
    acc.add({"a": 2.0, "b": float("nan")}, 3)
    acc.add({"a": 4.0, "b": 5.0}, 1)
    assert acc.summary() == {"a": 2.5, "b": 5.0}


@pytest.mark.parametrize("seed", [3, 19, 42])
def test_metrics_and_loss_exact_old_batch_kernels(seed):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for old metric equivalence")
    names = {
        "_BinaryMetric",
        "DiceMetric",
        "IoUMetric",
        "PickMAE",
        "PickRMSE",
        "MeanBiasError",
        "GatherCoverage",
        "PickWithin",
    }
    path = Path(root) / "utils/metrics.py"
    tree = ast.parse(path.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    ns = {
        "torch": torch,
        "Optional": Optional,
        "Any": object,
        "BaseMetric": object,
        "BAD_FIRST_BREAK_PICK_INDEX": -1,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    path = Path(root) / "utils/losses.py"
    tree = ast.parse(path.read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_bce_dice_loss"
    )
    ns.update(nn=torch.nn)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), ns)
    torch.manual_seed(seed)
    p = torch.randn(3, 1, 5, 17)
    target = (torch.rand_like(p) > 0.5).float()
    target[0, :, 0] = -1
    target[2] = -1
    picks = torch.randint(-1, 17, (3, 5))
    picks[2] = -1
    actual = legacy_patch_values(p, target, picks)
    mapping = {
        "dice": "DiceMetric",
        "iou": "IoUMetric",
        "MeanAbsoluteError": "PickMAE",
        "RootMeanSquaredError": "PickRMSE",
        "MeanBiasError": "MeanBiasError",
        "GatherCoverage": "GatherCoverage",
    }
    for key, cls in mapping.items():
        assert actual[key] == ns[cls]()(p, target, target_pick=picks)
    for n in (1, 3, 5, 7, 9):
        assert actual[f"HitRate{n}px"] == ns["PickWithin"](tolerance=n)(
            p, target, target_pick=picks
        )
    assert actual["loss"] == float(ns["_bce_dice_loss"](p, target, 0.5, 0.5, 1.0, None))


@pytest.mark.parametrize("name", ["unet", "res_unet", "atten_unet"])
def test_pinned_recipe_rejects_scientific_override(name):
    recipe = resolve_replay({"name": "selected_halfmile_" + name, "params": {}})
    assert recipe["params"]["test_patches"] == 3236
    assert recipe["params"]["model"]["name"] == "first_break_" + name
    with pytest.raises(ValueError):
        resolve_replay({"name": recipe["name"], "params": {"threshold": 0.6}})


def test_frozen_comparison_rejects_identity_missing_and_changed_metrics(tmp_path):
    import json
    from hashlib import sha256
    from seismic.evaluation.first_break_legacy import compare_first_break_frozen

    values = legacy_patch_values(
        torch.zeros(1, 1, 1, 4), torch.tensor([[[[0.0, 0.0, 1.0, 1.0]]]]), torch.tensor([[2]])
    )
    summary = {
        "test": values,
        "n_test_patches": 1,
        "best_epoch": 12,
        "input_source": "configured_heldout_split",
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    digest = sha256(path.read_bytes()).hexdigest()
    assert compare_first_break_frozen(summary, path, digest)["compared_cells"] == 16
    assert compare_first_break_frozen(summary, path, digest)["status"] == "passed"
    summary["test"]["dice"] += 1e-8
    assert compare_first_break_frozen(summary, path, digest)["status"] == "failed"
    with pytest.raises(ValueError, match="identity"):
        compare_first_break_frozen(summary, path, "0" * 64)
    summary["test"].pop("loss")
    with pytest.raises(ValueError, match="13"):
        compare_first_break_frozen(summary, path, digest)


def test_legacy_hunet_side_loss_matches_original_tensor_accumulation():
    import importlib.util

    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original HUNet loss")
    path = Path(root) / "utils/losses.py"
    spec = importlib.util.spec_from_file_location("c4b_legacy_losses", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(27)
    primary = torch.randn(3, 1, 5, 17)
    sides = [torch.randn_like(primary) for _ in range(5)]
    target = (torch.rand_like(primary) > 0.5).float()
    target[0, :, 0] = -1
    target[2] = -1
    picks = torch.randint(-1, 17, (3, 5))
    actual = legacy_patch_values(primary, target, picks, sides=sides, side_weight=0.2)
    expected = module.FirstBreakHUNetLoss(side_weight=0.2)((primary, sides), target)
    assert actual["loss"] == float(expected)
    plain = legacy_patch_values(primary, target, picks)
    assert {k: v for k, v in actual.items() if k != "loss"} == {
        k: v for k, v in plain.items() if k != "loss"
    }
    assert actual["loss"] > plain["loss"]
    with pytest.raises(ValueError, match="side sequence"):
        legacy_patch_values(primary, target, picks, side_weight=0.2)


@pytest.mark.parametrize("name", ["dncnn_seg", "dsu_net", "stunet", "hunet"])
def test_c4b_pinned_material_and_output_contract(name):
    p = resolve_replay({"name": "selected_halfmile_" + name, "params": {}})["params"]
    assert p["model"]["name"] == name
    assert p["test_patches"] == 3236 and len(p["test_gather_ids"]) == 549
    if name == "hunet":
        assert p["legacy_side_weight"] == 0.2
        assert p["model_output"]["params"]["auxiliary"] == {"sides": "sides"}
    else:
        assert "legacy_side_weight" not in p and "model_output" not in p
    with pytest.raises(ValueError):
        resolve_replay({"name": "selected_halfmile_" + name, "params": {"batch_size": 32}})
