"""Shared training contracts: objective math, gradients, state and independent prediction."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from seismic.api import train, predict, resolve_config, open_dataset
from seismic.data import FieldSpec
from seismic.data.loading.dataset import BatchRecord
from seismic.data.storage import write_dataset
from seismic.models.registry import REGISTRY as MODELS
from seismic.outputs import read_predictions
from seismic.training._contracts import (
    ForwardResult,
    LossContext,
    LossDefinition,
    LossResult,
    LossTerm,
    LossAccumulator,
)
from seismic.training.components import REGISTRY, structured_output
from seismic.training.losses import BCE_DICE, HUNET, OBSERVED_L1
from seismic.training.runner import load_checkpoint
from seismic.training.supervised import forward, run_epoch
from tests.helpers.experiments import experiment
from tests.helpers.data import data
from tests.helpers.data import ragged
from tests.helpers.experiments import external_masked
from tests.helpers.branch_model import register_extensions, BranchModel


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(REGISTRY, "_entries", REGISTRY._entries.copy())
    monkeypatch.setattr(MODELS, "_entries", MODELS._entries.copy())
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def context(prediction, target, valid=None, observed=None, sides=None):
    valid = torch.ones_like(target, dtype=torch.bool) if valid is None else valid
    fields = {"target": target}
    if observed is not None:
        fields["observed"] = observed
    return LossContext(
        prediction,
        {} if sides is None else {"sides": sides},
        fields,
        torch.ones_like(valid),
        {"target": valid},
    )


def batch(x, target, valid=None, observed=None):
    ctx = context(x, target, valid, observed)
    return BatchRecord({"input": x, **ctx.fields}, ctx.structural, ctx.label_validity, (), ())


def resolved(cfg):
    return resolve_config(cfg, runtime={"output_dir": "/tmp/unused-contract-output"}).scientific


def branch_config(loss="test_aux_mse", epochs=1):
    cfg = experiment(epochs=epochs)
    cfg["model"] = {"name": "test_branch", "params": {}}
    cfg["model_output"] = {
        "name": "structured",
        "params": {"primary": "prediction", "auxiliary": {"sides": "heads"}},
    }
    cfg["loss"] = {
        "name": loss,
        "params": {"side_weight": 0.2} if loss == "first_break_hunet" else {},
    }
    cfg["outputs"]["params"]["max_figures"] = 0
    cfg["scheduler"] = {"name": "step", "params": {"step_size": 1, "gamma": 0.5}}
    return cfg


def test_structured_output_current_graph_and_failures():
    model = BranchModel()
    x = torch.ones(1, 1, 2, 3)
    raw = model(x)
    output = structured_output(
        raw, primary="prediction", auxiliary={"sides": "heads", "symmetry_residuals": "residual"}
    )
    assert output.primary is raw["prediction"]
    assert output.auxiliary["sides"][0] is raw["heads"][0]
    assert output.auxiliary["symmetry_residuals"].shape == (1,)
    (output.primary.sum() + output.auxiliary["sides"][0].sum()).backward()
    assert model.main.grad.item() == model.side.grad.item() == 6
    second = structured_output(model(2 * x), primary="prediction", auxiliary={"sides": "heads"})
    torch.testing.assert_close(
        second.auxiliary["sides"][0], 2 * output.auxiliary["sides"][0], rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="absent"):
        structured_output(raw, primary="prediction", auxiliary={"coarse": "missing"})
    with pytest.raises(ValueError, match="nonempty"):
        ForwardResult(x, {"sides": []})


def test_observed_l1_scope_gradient_nan_and_dependency():
    p = torch.tensor([[[[2.0, 3.0, float("nan"), 8.0]]]], requires_grad=True)
    t = torch.tensor([[[[0.0, 1.0, float("nan"), 2.0]]]])
    mask = torch.tensor([[[[1.0, 0.0, 0.0, 1.0]]]])
    result = OBSERVED_L1(context(p, t, observed=mask), eps=1e-6)
    assert result.objective.item() == 4
    result.objective.backward()
    torch.testing.assert_close(p.grad, torch.tensor([[[[0.5, 0.0, 0.0, 0.5]]]]), rtol=0, atol=0)
    with pytest.raises(ValueError, match="observed"):
        OBSERVED_L1.eligible(batch(p.detach(), t), {"eps": 1e-6})
    with pytest.raises(ValueError, match="0/1"):
        OBSERVED_L1.eligible(batch(p.detach(), t, observed=mask + 0.5), {"eps": 1e-6})
    all_missing = batch(p.detach(), t, observed=torch.zeros_like(mask))
    assert not OBSERVED_L1.eligible(all_missing, {"eps": 1e-6}).any()


def test_bce_dice_mixed_population_aggregation_and_invalid_nan():
    p = (
        torch.tensor([[0.3, -0.5, 1.0], [1.1, float("nan"), float("nan")]])
        .reshape(2, 1, 1, 3)
        .requires_grad_()
    )
    t = torch.tensor([[1.0, 0.0, 1.0], [0.0, float("nan"), float("nan")]]).reshape(2, 1, 1, 3)
    valid = torch.isfinite(t)
    params = dict(bce_weight=0.4, dice_weight=0.6, smooth=1.0, pos_weight=2.0)
    aggregate = LossAccumulator()
    # Different populations and a tail batch: aggregate each term independently.
    for i in range(2):
        result = BCE_DICE(context(p[i : i + 1], t[i : i + 1], valid[i : i + 1]), **params)
        aggregate.add(result)
    report = aggregate.summary()
    expected_bce = torch.nn.functional.binary_cross_entropy_with_logits(
        p[valid], t[valid], pos_weight=torch.tensor(2.0)
    ).item()
    dice_losses = []
    for i in range(2):
        prob, y = p[i][valid[i]].sigmoid(), t[i][valid[i]]
        dice_losses.append(1 - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1))
    expected_dice = torch.stack(dice_losses).mean().item()
    assert report["loss"] == pytest.approx(0.4 * expected_bce + 0.6 * expected_dice, rel=2e-7)
    assert report["terms"]["primary/bce"]["denominator"] == 4
    assert report["terms"]["primary/dice"]["denominator"] == 2
    whole = BCE_DICE(context(p, t, valid), **params)
    whole.objective.backward()
    assert torch.isfinite(p.grad).all() and (p.grad[~valid] == 0).all()
    assert whole.objective.item() == pytest.approx(report["loss"], rel=2e-7)


@pytest.mark.parametrize("weights", [(1.0, 0.0), (0.0, 1.0), (0.4, 0.6)])
def test_hunet_all_heads_receive_real_updates(weights):
    register_extensions()
    cfg = branch_config("first_break_hunet")
    cfg["loss"]["params"].update(bce_weight=weights[0], dice_weight=weights[1])
    cfg = resolved(cfg)
    model = BranchModel()
    before = deepcopy(model.state_dict())
    x = torch.arange(1, 9, dtype=torch.float32).reshape(2, 1, 2, 2) / 8
    target = (x > 0.5).float()
    b = batch(x, target)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    report = run_epoch(model, [b, b], cfg, "cpu", optimizer=optimizer)
    assert report["updates"] == 2
    assert all(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    expected = model(x)["prediction"]
    b.fields["target"].fill_(999)
    actual, _ = forward(model, b, cfg, "cpu")
    torch.testing.assert_close(actual.primary, expected, rtol=0, atol=0)
    assert all(key.startswith(("primary/", "side_0/")) for key in report["terms"])


def test_validation_dependencies_zero_weights_and_shape_errors():
    cfg = experiment()
    cfg["loss"] = {"name": "first_break_hunet", "params": {"side_weight": 1}}
    with pytest.raises(ValueError, match="auxiliary"):
        resolved(cfg)
    cfg["loss"]["params"]["side_weight"] = 0
    resolved(cfg)
    cfg["loss"]["params"].update(bce_weight=0, dice_weight=0)
    with pytest.raises(ValueError, match="positive"):
        resolved(cfg)
    p = torch.zeros(1, 1, 2, 3, requires_grad=True)
    params = dict(side_weight=1.0, bce_weight=0.5, dice_weight=0.5, smooth=1.0, pos_weight=None)
    with pytest.raises(ValueError, match="exactly"):
        HUNET(context(p, torch.ones_like(p), sides=[p[:, :, :1]]), **params)
    with pytest.raises(ValueError, match="label_validity"):
        BCE_DICE(
            context(p, -torch.ones_like(p)),
            **{k: v for k, v in params.items() if k != "side_weight"},
        )


def test_empty_supervision_skips_forward_and_independent_penalty_can_run():
    register_extensions()
    cfg = resolved(branch_config())
    x = torch.ones(1, 1, 2, 3)
    b = batch(x, x, valid=torch.zeros_like(x, dtype=torch.bool))
    model = BranchModel()
    calls = []
    hook = model.register_forward_hook(lambda *args: calls.append(True))
    with pytest.raises(ValueError, match="no valid"):
        run_epoch(model, [b], cfg, "cpu")
    assert not calls

    def residual(ctx):
        values = ctx.auxiliary["residual"].square()
        return LossResult(
            values.mean(),
            {
                "constraint": LossTerm(
                    float(values.detach().sum()), values.numel(), "residual_elements"
                )
            },
        )

    REGISTRY.register(
        "loss",
        "test_constraint",
        {"type": "object", "properties": {}, "additionalProperties": False},
        LossDefinition(
            residual, fields=(), population=lambda f, s, v, p: s, auxiliary=lambda p: ("residual",)
        ),
    )
    cfg["model_output"]["params"]["auxiliary"] = {"residual": "residual"}
    cfg["loss"] = {"name": "test_constraint", "params": {}}
    b.fields.pop("target")
    before = model.side.item()
    report = run_epoch(
        model, [b], cfg, "cpu", optimizer=torch.optim.SGD(model.parameters(), lr=0.1)
    )
    assert report["updates"] == 1 and model.side.item() != before and len(calls) == 1
    hook.remove()


@pytest.mark.parametrize("kind", ["bce", "auxiliary_waveform"])
def test_resume_history_primary_and_no_training_source(tmp_path, kind):
    register_extensions()
    source = data(tmp_path)
    cfg = branch_config("first_break_hunet" if kind == "bce" else "test_aux_mse")
    if kind == "bce":
        with open_dataset(source) as store:
            records = list(store)
        for record in records:
            record.fields["target"] = (record.fields["target"] > 0).astype("float32")
            record.specs["target"] = FieldSpec(("trace", "time"), "step_mask")
        source = write_dataset(tmp_path / "labels.h5", records)
        cfg["task"]["target_meaning"] = "step_mask"
        cfg["data_pipeline"][0]["params"]["apply_to"] = ["input"]
    rt = {"sources": {"prepared": source.path}}
    one = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "one")})
    cfg["trainer"]["params"]["epochs"] = 2
    resumed = train(
        cfg,
        runtime={
            **rt,
            "output_dir": str(tmp_path / "resumed"),
            "resume": one.artifacts["last_checkpoint"],
        },
    )
    full = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "full")})
    a, b = [load_checkpoint(run.artifacts["last_checkpoint"]) for run in (resumed, full)]
    assert resumed.execution["parent"] == {
        "sha256": sha256(Path(one.artifacts["last_checkpoint"]).read_bytes()).hexdigest(),
        "completed_epochs": 1,
    }
    assert full.execution["parent"] is None
    assert resumed.execution["validation_epochs"] == full.execution["validation_epochs"] == [1, 2]
    assert a["history"] == b["history"]
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
    assert [row["learning_rates"] for row in a["history"]] == [[0.001], [0.0005]]
    assert json.loads(Path(resumed.artifacts["history"]).read_text()) == a["history"]
    if kind == "bce":
        # Probability/pick restoration is explicitly the next milestone, not waveform inversion.
        return
    external = data(tmp_path, "external", False)
    Path(source.path).rename(tmp_path / "unavailable.h5")
    parent = predict(
        full.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "parent")}
    )
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from tests.helpers.branch_model import register_extensions
from seismic.api import predict
from seismic.training._contracts import LossDefinition
def forbidden(*args, **kwargs): raise AssertionError('Prediction called a loss')
register_extensions()
LossDefinition.__call__ = forbidden
predict(sys.argv[2], sys.argv[3], runtime={'output_dir':sys.argv[4]})
"""
    child = tmp_path / "child"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).resolve().parents[2]),
            full.artifacts["checkpoint"],
            external.path,
            str(child),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    for left, right in zip(
        read_predictions(parent.artifacts["predictions"]),
        read_predictions(child / "predictions.h5"),
        strict=True,
    ):
        np.testing.assert_array_equal(left.prediction, right.prediction)
        assert right.coverage.all()


def test_actual_observed_l1_training_external_prediction(tmp_path):
    source = ragged(tmp_path, counts=(9, 19, 12, 21))
    template = Path(__file__).resolve().parents[2] / "examples/tutorial/observed_l1.yaml"
    cfg = yaml.safe_load(template.read_text())
    run = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(run.artifacts["checkpoint"])
    assert checkpoint["history"][0]["train"]["terms"]["observed_l1"]["denominator"] > 0
    external = external_masked(source, cfg, tmp_path / "external.h5")
    Path(source.path).rename(tmp_path / "gone.h5")
    result = predict(
        run.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert result.artifacts["metrics_status"] == "not_applicable"


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"),
    reason="Set reference root for legacy formula characterization",
)
@pytest.mark.parametrize("name", ["bce_dice", "first_break_hunet", "normalized_observed_l1"])
def test_legacy_formula_and_gradient(name):
    path = Path(os.environ["SEISMIC_REFERENCE_ROOT"]) / "utils/losses.py"
    spec = importlib.util.spec_from_file_location("training_reference_losses", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    generator = torch.Generator().manual_seed(7)
    values = [torch.randn(3, 1, 3, 5, generator=generator, requires_grad=True) for _ in range(3)]
    other = [v.detach().clone().requires_grad_() for v in values]
    target = (torch.rand(3, 1, 3, 5, generator=generator) > 0.5).float()
    valid = torch.rand(3, 1, 3, 5, generator=generator) > 0.3
    # Include a wholly invalid sample, exercising per-sample Dice population.
    valid[-1] = False
    component, params = REGISTRY.resolve(
        "loss",
        {"name": name, "params": {"side_weight": 0.2} if name == "first_break_hunet" else {}},
    )
    if name == "normalized_observed_l1":
        left = component.implementation(
            context(values[0], target, observed=valid), **params
        ).objective
        right = old.NormalizedObservedL1Loss(**params)(other[0], target, mask=valid)
        used = 1
    else:
        left = component.implementation(
            context(values[0], target, valid, sides=values[1:]), **params
        ).objective
        old_target = target.masked_fill(~valid, -1)
        if name == "first_break_hunet":
            right = old.FirstBreakHUNetLoss(**params)((other[0], other[1:]), old_target)
            used = 3
        else:
            right = old.BCEDiceLoss(**params)(other[0], old_target)
            used = 1
    # Float32 mean vs sum/count may reorder reductions; same mathematical objective.
    torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-7)
    left.backward()
    right.backward()
    for a, b in zip(values[:used], other[:used]):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("adapter", ["tensor", "key"])
def test_mse_matches_original_update_and_epoch_aggregation(adapter):
    cfg = resolved(experiment("dncnn"))
    if adapter == "key":
        cfg["model_output"] = {"name": "key", "params": {"key": "value"}}

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.7))

        def forward(self, x):
            value = self.scale * x
            return {"value": value} if adapter == "key" else value

    model, reference = Scale(), Scale()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    oracle_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
    batches = []
    for n in (2, 1):
        x = torch.arange(1, n * 6 + 1, dtype=torch.float32).reshape(n, 1, 2, 3) / 12
        valid = x > 0.2
        batches.append(batch(x, (0.2 * x).masked_fill(~valid, float("nan")), valid))
    total, count = 0.0, 0
    for b in batches:
        oracle_optimizer.zero_grad(set_to_none=True)
        values = (reference.scale * b.fields["input"])[b.label_validity["target"]] - b.fields[
            "target"
        ][b.label_validity["target"]]
        numerator = values.square().sum()
        (numerator / values.numel()).backward()
        oracle_optimizer.step()
        total += float(numerator.detach().double())
        count += values.numel()
    actual = run_epoch(model, batches, cfg, "cpu", optimizer=optimizer)
    torch.testing.assert_close(model.scale, reference.scale, rtol=0, atol=0)
    assert actual["loss"] == total / count
    assert actual["valid_elements"] == count


def test_legacy_history_resume_and_epoch_history_survives_later_failure(tmp_path, monkeypatch):
    import seismic.training.runner as runner

    ref = data(tmp_path)
    cfg = experiment("dncnn")
    cfg["outputs"]["params"]["max_figures"] = 0
    rt = {"sources": {"prepared": ref.path}}
    one = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "one")})
    legacy = load_checkpoint(one.artifacts["last_checkpoint"])
    for row in legacy["history"]:
        row.pop("learning_rates")
        for stage in ("train", "validation"):
            row[stage].pop("terms")
            row[stage].pop("aggregation")
    old = tmp_path / "one/old_history.pt"
    torch.save(legacy, old)
    cfg["trainer"]["params"]["epochs"] = 2
    resumed = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "resume"), "resume": str(old)})
    history = load_checkpoint(resumed.artifacts["last_checkpoint"])["history"]
    assert history[0] == legacy["history"][0] and "learning_rates" in history[1]
    original = runner.run_epoch
    calls = 0

    def fail_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("test interruption after one complete epoch")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "run_epoch", fail_second_epoch)
    root = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="test interruption"):
        train(cfg, runtime={**rt, "output_dir": str(root)})
    saved = load_checkpoint(root / "epoch_0000.pt")
    assert json.loads((root / "history.json").read_text()) == saved["history"]
    assert json.loads((root / "artifacts.json").read_text())["status"] == "failed"
