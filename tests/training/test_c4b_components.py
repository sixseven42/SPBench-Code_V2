"""Retained first-break math, gradients, stochastic state and output contracts."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch
from seismic.models import build_model
from seismic.training.components import REGISTRY
from seismic.training._contracts import LossContext

SMALL = {
    "dncnn_seg": {"depth": 4, "base_channels": 4},
    "dsu_net": {"channels": [2, 4, 8, 16]},
    "stunet": {
        "embed_dim": 4,
        "depths": [2, 1, 1, 1],
        "num_heads": [1, 2, 4, 8],
        "window_size": 3,
        "patch_size": 2,
        "dilations": [1, 2],
        "drop_path_rate": 0.1,
    },
    "hunet": {"base_channels": 2, "depth": 2},
}
CLASSES = {"dncnn_seg": "DnCNNSeg", "dsu_net": "DSUNet", "stunet": "STUNet", "hunet": "HUNet"}


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def reference(name):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for retained model equivalence")
    path = Path(root) / "model/first_break_picking" / (name + ".py")
    source = path.read_text().replace("from ..registry import register_model", "")
    source = source.replace('@register_model("' + name + '")', "")
    ns = {"__name__": "reference_c4b"}
    exec(compile(source, str(path), "exec"), ns)
    return ns[CLASSES[name]]


def outputs(value):
    if isinstance(value, dict):
        return [value["fused"], *value["sides"]]
    if isinstance(value, tuple):
        return [value[0], *value[1]]
    return [value]


@pytest.mark.parametrize("name", SMALL)
@pytest.mark.parametrize("shape,channels", [((16, 16), 1), ((19, 27), 2), ((33, 35), 1)])
def test_original_math_gradients_update_and_state(name, shape, channels):
    params = {**SMALL[name], "in_channels": channels, "out_channels": 1}
    torch.manual_seed(42)
    old = reference(name)(**params)
    torch.manual_seed(42)
    new = build_model({"name": name, "params": params})
    assert list(old.state_dict()) == list(new.state_dict())
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(2, channels, *shape)
    inputs = [x.clone().requires_grad_() for _ in range(2)]
    opts = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (old, new)]
    values = []
    for m, inp in zip((old, new), inputs):
        torch.manual_seed(17)
        values.append(outputs(m(inp)))
    for a, b in zip(*values):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for value in values:
        sum(v.square().mean() for v in value).backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
    for a, b in zip(old.parameters(), new.parameters()):
        if a.grad is None:
            assert b.grad is None
        else:
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for opt in opts:
        opt.step()
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    old.eval()
    new.eval()
    with torch.no_grad():
        for a, b in zip(outputs(old(x)), outputs(new(x))):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    state = dict(new.state_dict())
    state.pop(next(iter(dict(new.named_parameters()))))
    with pytest.raises(RuntimeError, match="Missing key"):
        new.load_state_dict(state, strict=True)


@pytest.mark.parametrize(
    "name,params",
    [
        ("dncnn_seg", {"kernel_size": 2}),
        ("dsu_net", {"channels": [2, 4, 8]}),
        ("dsu_net", {"pad_multiple": 9}),
        ("dsu_net", {"extension_scope": -1}),
        ("stunet", {"depths": [1, 1, 1, 1], "embed_dim": 5}),
        ("stunet", {"depths": [1, 0, 0, 0], "mlp_ratio": 0.001}),
        ("stunet", {"drop_path_rate": 1}),
        ("hunet", {"depth": 1}),
    ],
)
def test_invalid_parameters_fail_with_context(name, params):
    with pytest.raises(ValueError):
        build_model({"name": name, "params": params})


def test_valid_empty_stages_and_independent_output_channels():
    model = build_model(
        {
            "name": "stunet",
            "params": {
                "embed_dim": 2,
                "depths": [0, 1, 0, 0],
                "num_heads": [3, 1, 3, 3],
                "mlp_ratio": 0.3,
                "dilations": [],
                "drop_path_rate": 0,
            },
        }
    ).eval()
    assert model(torch.randn(1, 1, 13, 15)).shape == (1, 1, 13, 15)
    m = build_model(
        {
            "name": "dncnn_seg",
            "params": {"in_channels": 2, "out_channels": 3, "depth": 2, "base_channels": 2},
        }
    )
    assert m(torch.randn(1, 2, 7, 9)).shape == (1, 3, 7, 9)


def test_hunet_primary_only_and_deep_supervision_gradients():
    torch.manual_seed(9)
    model = build_model({"name": "hunet", "params": SMALL["hunet"]})
    clone = build_model({"name": "hunet", "params": {**SMALL["hunet"], "return_sides": False}})
    clone.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 1, 19, 23)
    target = (torch.rand(2, 1, 19, 23) > 0.5).float()
    result = model(x)
    torch.testing.assert_close(result["fused"], clone(x), rtol=0, atol=0)
    component, p = REGISTRY.resolve(
        "loss", {"name": "first_break_hunet", "params": {"side_weight": 0.2}}
    )
    valid = torch.ones_like(target, dtype=torch.bool)
    ctx = LossContext(
        result["fused"], {"sides": result["sides"]}, {"target": target}, valid, {"target": valid}
    )
    actual = component.implementation(ctx, **p)
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original deep supervision loss")
    path = Path(root) / "utils/losses.py"
    spec = importlib.util.spec_from_file_location("c4b_losses", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = module.FirstBreakHUNetLoss(side_weight=0.2)(
        (result["fused"], result["sides"]), target
    )
    # New epoch sufficient-statistic reduction changes float32 addition order only.
    torch.testing.assert_close(actual.objective, expected, rtol=1e-6, atol=1e-7)
    old_grads = torch.autograd.grad(expected, tuple(model.parameters()), retain_graph=True)
    actual.objective.backward()
    for grad, param in zip(old_grads, model.parameters()):
        torch.testing.assert_close(param.grad, grad, rtol=2e-5, atol=1e-7)
    assert len(result["sides"]) == 3
    for i in range(3):
        assert f"side_{i}/bce" in actual.terms
        assert model.side_heads[i].weight.grad.abs().sum() > 0
    assert model.fuse.weight.grad.abs().sum() > 0


def test_schema_matches_constructor_defaults():
    import inspect
    from seismic.models.first_break import DnCNNSeg, DSUNet, STUNet, HUNet
    from seismic.models.first_break.schema import (
        DNCNN_SEG_SCHEMA,
        DSU_NET_SCHEMA,
        STUNET_SCHEMA,
        HUNET_MODEL_SCHEMA,
    )

    for cls, schema in (
        (DnCNNSeg, DNCNN_SEG_SCHEMA),
        (DSUNet, DSU_NET_SCHEMA),
        (STUNet, STUNET_SCHEMA),
        (HUNet, HUNET_MODEL_SCHEMA),
    ):
        params = inspect.signature(cls.__init__).parameters
        assert set(params) - {"self"} == set(schema["properties"])
        for name, prop in schema["properties"].items():
            default = params[name].default
            if isinstance(default, tuple):
                default = list(default)
            assert prop["default"] == default
