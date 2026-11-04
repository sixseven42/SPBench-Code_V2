"""First-break variants preserve historical model math and strict parameter keys."""

import os
from pathlib import Path

import pytest
import torch
from seismic.models import build_model

NAMES = ("unet", "res_unet", "atten_unet")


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
    path = Path(root) / "model/first_break_picking" / (name + ".py")
    source = path.read_text().replace("from ..registry import register_task_model", "")
    source = source.replace(f'@register_task_model("first_break_picking", "{name}")', "")
    namespace = {"__name__": "c1_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["UNet"]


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
    new = build_model({"name": "first_break_" + name, "params": params})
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
    block = {"name": "first_break_" + name, "params": {"base_channels": 2, "depth": 2}}
    model = build_model(block).eval()
    clone = build_model(block).eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(1, 1, 19, 23)
    with torch.no_grad():
        torch.testing.assert_close(model(x), clone(x), rtol=0, atol=0)
    broken = dict(model.state_dict())
    broken.pop("segmentation_head.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        clone.load_state_dict(broken, strict=True)
    with pytest.raises(ValueError):
        build_model({"name": "first_break_" + name, "params": {"depth": 1}})
