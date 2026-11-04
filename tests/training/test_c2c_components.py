"""Retained multiples topology, training state and strict weight compatibility."""

import inspect
import os
from pathlib import Path
import pytest
import torch
from seismic.models import build_model, resolve_model


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def old_class(name):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT to compare retained mathematics")
    path = Path(root) / f"model/multiples_attenuation/{name}.py"
    source = path.read_text().replace("from ..registry import register_model", "")
    source = source.replace(f'@register_model("{name}")', "")
    namespace = {"__name__": "c2c_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[name.upper()]


@pytest.mark.parametrize(
    "name,params",
    [
        ("dnndat", {}),
        (
            "dnndat",
            {
                "in_channels": 2,
                "out_channels": 2,
                "dropout": 0,
                "upsample_mode": "bilinear",
                "final_activation": "identity",
            },
        ),
        ("sagan", {"base_channels": 2}),
        (
            "sagan",
            {
                "base_channels": 2,
                "in_channels": 2,
                "out_channels": 2,
                "norm": "batch",
                "final_activation": "tanh",
            },
        ),
        ("sagan", {"base_channels": 2, "norm": "instance"}),
    ],
)
def test_old_new_forward_gradient_update_and_eval(name, params):
    cls = old_class(name)
    torch.manual_seed(19)
    old = cls(**params)
    torch.manual_seed(19)
    new = build_model({"name": name, "params": params})
    assert list(old.state_dict()) == list(new.state_dict())
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    x = torch.randn(2, params.get("in_channels", 1), 33, 35)
    inputs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    # Nonzero gamma exercises the attention query/key gradients too.
    if name == "sagan":
        for model in [old, new]:
            model.attention.gamma.data.fill_(0.2)
    outputs = []
    for model, value in zip([old, new], inputs):
        torch.manual_seed(91)
        outputs.append(model(value))
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    for value in outputs:
        value.square().mean().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
    for a, b in zip(old.parameters(), new.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for model in [old, new]:
        torch.optim.AdamW(model.parameters(), lr=1e-4).step()
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    old.eval()
    new.eval()
    with torch.no_grad():
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", ["dnndat", "sagan"])
def test_defaults_strict_state_and_minimum_shape(name):
    _, params = resolve_model({"name": name, "params": {}})
    assert params == {
        k: p.default for k, p in inspect.signature(old_class(name)).parameters.items()
    }
    model = build_model({"name": name, "params": {} if name == "dnndat" else {"base_channels": 2}})
    state = model.state_dict()
    model.load_state_dict(state, strict=True)
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(state, strict=True)
    with pytest.raises(ValueError, match=">= 16"):
        model(torch.ones(1, 1, 15, 32))


@pytest.mark.parametrize(
    "name,params",
    [
        ("dnndat", {"dropout": 1}),
        ("dnndat", {"dropout": -0.1}),
        ("dnndat", {"base_channels": 2}),
        ("dnndat", {"upsample_mode": "bicubic"}),
        ("dnndat", {"final_activation": "sigmoid"}),
        ("sagan", {"norm": "layer"}),
        ("sagan", {"base_channels": 0}),
        ("sagan", {"out_channels": 0}),
    ],
)
def test_invalid_schema(name, params):
    with pytest.raises(ValueError):
        build_model({"name": name, "params": params})


def test_instance_spatial_boundary_and_dropout_eval():
    model = build_model(
        {"name": "sagan", "params": {"base_channels": 1, "norm": "instance"}}
    ).eval()
    with pytest.raises(ValueError, match="spatial element"):
        model(torch.ones(2, 1, 16, 16))
    model = build_model({"name": "dnndat", "params": {}}).eval()
    x = torch.randn(1, 1, 16, 17)
    with torch.no_grad():
        a, b = model(x), model(x)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert a.shape == x.shape and a.abs().max() <= 1
