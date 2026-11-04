"""Complete-trace supervision eligibility before time windows are constructed."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from seismic.data import FieldSpec
from seismic.data.loading import collate_samples
from seismic.evaluation.components import step_target_picks
from seismic.evaluation.first_break_legacy import legacy_bce_dice
from seismic.processing import Pipeline, plan_patches
from seismic.processing.first_break_labels import first_break_loss_validity
from seismic.training._contracts import LossContext
from seismic.training.losses import bce_dice_objective
from seismic.training.supervised import run_epoch
from tests.helpers.first_break import make_record

ROOT = Path(__file__).resolve().parents[2]


def step():
    return {
        "id": "labels",
        "name": "first_break_label_validity",
        "params": {"field": "target"},
        "stages": ["train", "validation"],
    }


def pipeline():
    return Pipeline(
        [
            step(),
            {"id": "windows", "name": "patchify", "params": {"size": [4, 6], "stride": [4, 6]}},
        ]
    )


def record():
    r = make_record(n=3, width=12)
    r.fields["target"][:] = 0
    r.fields["target"][1, 9:] = 1  # A real arrival after the first all-zero window.
    r.fields["target"][2] = 1  # Arrival at sample zero is supervised.
    return r


@pytest.mark.parametrize("stage", ["train", "validation"])
def test_complete_trace_decision_survives_zero_windows_padding_and_existing_validity(stage):
    r = record()
    r.validity["target"] = np.ones_like(r.fields["target"], dtype=bool)
    r.validity["target"][2, 3] = False
    original = deepcopy(r)
    pipe = pipeline()
    view = pipe.prepare_gather(r, stage=stage)
    expected = r.validity["target"].copy()
    expected[0] = False
    np.testing.assert_array_equal(view.validity["target"], expected)
    refs = plan_patches(r.key, r.fields["input"].shape, pipe.patch_params)
    for ref in refs:
        sample = pipe.prepare_sample(view, ref, stage=stage)
        assert not sample.validity["target"][0].any()
        assert sample.validity["target"][1].all()
        assert not sample.structural[3].any()
        assert not sample.validity["target"][3].any()
        if ref.time_start == 0:
            assert not sample.fields["target"][1].any()
            assert sample.validity["target"][1].all()
    np.testing.assert_array_equal(r.fields["input"], original.fields["input"])
    np.testing.assert_array_equal(r.fields["target"], original.fields["target"])
    np.testing.assert_array_equal(r.validity["target"], original.validity["target"])


def test_test_counts_and_unlabeled_predict_are_unchanged():
    r = record()
    pipe = pipeline()
    tested = pipe.prepare_gather(r, stage="test")
    assert tested.validity == {}
    _, supervised, counts = step_target_picks(tested.fields["target"])
    assert supervised.tolist() == [False, True, True]
    assert counts == {"incomplete_label_traces": 0, "no_arrival_label_traces": 1}
    external = replace(r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]})
    prediction = pipe.prepare_gather(external, stage="predict")
    assert set(prediction.fields) == {"input"} and prediction.validity == {}
    # Without the opt-in step, existing configurations keep the original labels.
    old = Pipeline(pipe.steps[1:]).prepare_gather(r, stage="train")
    assert old.validity == {}


def test_incomplete_traces_are_not_inferred_to_have_no_arrival():
    y = np.zeros((2, 8), dtype=np.float32)
    valid = np.ones_like(y, dtype=bool)
    valid[0, 3] = False
    y[0, 3] = np.nan
    result = first_break_loss_validity(y, valid)
    np.testing.assert_array_equal(result[0], valid[0])
    assert not result[1].any()
    # No valid positive label is required to retain existing partial supervision.
    assert result[0].sum() == 7


@pytest.mark.parametrize("invalid", [0.5, -1, np.nan])
def test_invalid_valid_labels_fail(invalid):
    y = np.zeros((1, 8), dtype=np.float32)
    y[0, 2] = invalid
    with pytest.raises(ValueError, match="binary"):
        first_break_loss_validity(y)


def test_nonstep_label_and_invalid_validity_fail():
    with pytest.raises(ValueError, match="nondecreasing"):
        first_break_loss_validity(np.array([[0, 1, 0]], dtype=np.float32))
    with pytest.raises(ValueError, match="boolean"):
        first_break_loss_validity(np.zeros((2, 3)), np.ones((2, 3)))


def test_stage_position_dependency_and_meaning_are_explicit():
    windows = pipeline().steps[1]
    with pytest.raises(ValueError, match="before patchify"):
        Pipeline([windows, step()])
    for stages in (["train", "test"], ["predict"]):
        with pytest.raises(ValueError, match="train/validation"):
            Pipeline([{**step(), "stages": stages}, windows])
    with pytest.raises(ValueError, match="prediction input"):
        Pipeline([{**step(), "params": {"field": "input"}}, windows])
    r = record()
    r.specs["target"] = FieldSpec(("trace", "time"), "noise")
    with pytest.raises(ValueError, match="first_break_step_mask"):
        pipeline().prepare_gather(r, stage="train")
    with pytest.raises(ValueError, match="first_break_step_mask"):
        pipeline().prepare_gather(replace(r, fields={"input": r.fields["input"]}), stage="train")


@pytest.mark.parametrize("sides", [0, 5])
def test_loss_and_gradients_match_legacy_ignore_and_keep_prearrival_negative(sides):
    r = record()
    pipe = pipeline()
    view = pipe.prepare_gather(r, stage="train")
    ref = plan_patches(r.key, (3, 12), pipe.patch_params)[0]
    sample = pipe.prepare_sample(view, ref, stage="train")
    batch = collate_samples([sample])
    target = batch.fields["target"]
    valid = batch.structural & batch.label_validity["target"]
    values = torch.linspace(-1, 1, target.numel()).reshape(target.shape)
    new = [values.clone().requires_grad_() for _ in range(1 + sides)]
    old = [values.clone().requires_grad_() for _ in range(1 + sides)]
    context = LossContext(
        new[0], {"sides": new[1:]}, batch.fields, batch.structural, batch.label_validity
    )
    result = bce_dice_objective(
        context,
        bce_weight=0.5,
        dice_weight=0.5,
        smooth=1.0,
        pos_weight=None,
        side_weight=0.2 if sides else 0.0,
    )
    legacy_target = target.masked_fill(~valid, -1)
    expected = legacy_bce_dice(old[0], legacy_target)
    for side in old[1:]:
        expected = expected + 0.2 * legacy_bce_dice(side, legacy_target)
    torch.testing.assert_close(result.objective, expected, rtol=1e-6, atol=1e-7)
    result.objective.backward()
    expected.backward()
    for a, b in zip(new, old):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-6, atol=1e-7)
        assert not a.grad[0, 0, 0].any()  # No-arrival full trace is ignored.
        assert a.grad[0, 0, 1].abs().sum() > 0  # Pre-arrival zero window is trained.
        assert not a.grad[0, 0, 3].any()  # Structural padding is still ignored.


def test_all_ignored_batch_skips_forward_optimizer_and_batchnorm():
    r = record()
    r.fields["target"][:] = 0
    pipe = pipeline()
    view = pipe.prepare_gather(r, stage="train")
    ref = plan_patches(r.key, (3, 12), pipe.patch_params)[0]
    batch = collate_samples([pipe.prepare_sample(view, ref, stage="train")])
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(1), torch.nn.Conv2d(1, 1, 1))
    before = deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters())
    config = yaml.safe_load((ROOT / "configs/first_break/halfmile_unet.yaml").read_text())
    with pytest.raises(ValueError, match="no valid objective population"):
        run_epoch(model, [batch], config, "cpu", optimizer=optimizer)
    assert optimizer.state == {}
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
