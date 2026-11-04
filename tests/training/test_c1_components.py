"""C1 model migration equivalence and valid-element L1 semantics."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch
from seismic.models import build_model
from seismic.training.components import REGISTRY
from seismic.training._contracts import LossContext, LossAccumulator

NAMES = ("res_unet", "atten_unet", "unet_plusplus")


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def reference_model(name):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original model equivalence")
    path = Path(root) / "model/common" / (name + ".py")
    source = path.read_text().replace("from ..registry import register_model", "")
    source = source.replace(f'@register_model("{name}")', "")
    namespace = {"__name__": "c1_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["UNetPlusPlus" if name == "unet_plusplus" else "UNet"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "depth,channels,shape", [(2, 1, (16, 16)), (3, 2, (19, 27)), (4, 1, (33, 35))]
)
def test_old_new_initialization_forward_gradients_and_update(name, depth, channels, shape):
    params = {"base_channels": 2, "depth": depth, "in_channels": channels, "out_channels": 1}
    cls = reference_model(name)
    torch.manual_seed(31)
    old = cls(**params)
    torch.manual_seed(31)
    new = build_model({"name": name, "params": params})
    assert list(old.state_dict()) == list(new.state_dict())
    for key, value in old.state_dict().items():
        torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
    # Strictly consume a reference state dict, with no key conversion or missing keys.
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(2, channels, *shape)
    target = torch.randn(2, 1, *shape)
    inputs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (old, new)]
    outputs = [m(value) for m, value in zip((old, new), inputs)]
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    assert outputs[0].shape == target.shape
    for output in outputs:
        (output - target).square().mean().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
    for a, b in zip(old.parameters(), new.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for optimizer in optimizers:
        optimizer.step()
    for key, value in old.state_dict().items():
        torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
    old.eval()
    new.eval()
    with torch.no_grad():
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_native_reload_is_strict_and_preserves_odd_shape(name):
    block = {"name": name, "params": {"base_channels": 2, "depth": 2}}
    model = build_model(block).eval()
    clone = build_model(block).eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(1, 1, 19, 23)
    with torch.no_grad():
        torch.testing.assert_close(model(x), clone(x), rtol=0, atol=0)
    broken = dict(model.state_dict())
    broken.pop("head.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        clone.load_state_dict(broken, strict=True)
    with pytest.raises(ValueError):
        build_model({"name": name, "params": {"depth": 1}})


def loss_context(prediction, target, structural=None, labels=None):
    structural = torch.ones_like(target, dtype=torch.bool) if structural is None else structural
    labels = torch.ones_like(target, dtype=torch.bool) if labels is None else labels
    return LossContext(prediction, {}, {"target": target}, structural, {"target": labels})


def l1(ctx):
    component, params = REGISTRY.resolve("loss", {"name": "l1", "params": {}})
    return component.implementation(ctx, **params)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_l1_matches_original_mean_and_gradient(dtype):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original L1 equivalence")
    path = Path(root) / "utils/losses.py"
    spec = importlib.util.spec_from_file_location("c1_reference_losses", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(7)
    old = torch.randn(2, 1, 7, 9, dtype=dtype, requires_grad=True)
    new = old.detach().clone().requires_grad_()
    target = torch.randn_like(new)
    target[0, 0, 0, 0] = new.detach()[0, 0, 0, 0]
    expected = module.L1Loss(reduction="mean")(old, target)
    actual = l1(loss_context(new, target))
    torch.testing.assert_close(actual.objective, expected, rtol=0, atol=0)
    expected.backward()
    actual.objective.backward()
    torch.testing.assert_close(new.grad, old.grad, rtol=0, atol=0)
    assert actual.terms["l1"].denominator == target.numel()


def test_l1_validity_nan_empty_and_epoch_population():
    x = torch.tensor([[[[1.0, float("nan"), 3.0, 10.0]]]], requires_grad=True)
    y = torch.tensor([[[[0.0, float("nan"), 1.0, float("nan")]]]])
    structure = torch.tensor([[[[True, True, True, False]]]])
    labels = torch.tensor([[[[True, False, True, True]]]])
    result = l1(loss_context(x, y, structure, labels))
    assert result.objective.item() == 1.5
    result.objective.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[[[0.5, 0.0, 0.5, 0.0]]]]), rtol=0, atol=0)
    empty = l1(loss_context(x, y, torch.zeros_like(structure), labels))
    assert empty.objective is None and empty.terms == {}
    accumulator = LossAccumulator()
    accumulator.add(result)
    accumulator.add(l1(loss_context(torch.tensor([[[[9.0]]]]), torch.zeros(1, 1, 1, 1))))
    summary = accumulator.summary()
    assert summary["loss"] == 4.0  # (1 + 2 + 9) / 3, not mean of the two batch means.
    assert summary["terms"]["l1"]["population"] == "valid_elements"
    with pytest.raises(ValueError, match="nonfinite"):
        l1(loss_context(x, y))
    with pytest.raises(ValueError, match="exactly"):
        l1(loss_context(x, y, structure[..., :1], labels))
    with pytest.raises(ValueError):
        REGISTRY.resolve("loss", {"name": "l1", "params": {"reduction": "sum"}})


def test_l1_does_not_use_observation_mask_as_supervision():
    prediction = torch.tensor([[[[1.0, 3.0]]]], requires_grad=True)
    ctx = loss_context(prediction, torch.zeros_like(prediction))
    ctx.fields["observed"] = torch.tensor([[[[1.0, 0.0]]]])
    result = l1(ctx)
    assert result.objective.item() == 2.0
    assert result.terms["l1"].denominator == 2
