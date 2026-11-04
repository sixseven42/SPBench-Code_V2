"""Retained ground-roll mathematics, strict state and spectral loss boundaries."""

import importlib.util
import inspect
import os
from pathlib import Path

import pytest
import torch
from seismic.models import build_model, resolve_model
from seismic.training._contracts import LossContext, LossAccumulator
from seismic.training.components import REGISTRY

PARAMS = {
    "sanet": {"base_channels": 4, "num_blocks": 2},
    "dfb_cnn": {"cnn1_depth": 3, "cnn2_depth": 3, "cnn1_base_channels": 4, "cnn2_base_channels": 4},
    "physics_dnn": {"n_channels": 4, "n_mpic_blocks": 2, "input_size": [16, 12]},
    "enhanced_atten_unet": {"base_channels": 2, "depth": 2},
}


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
    leaf = (
        "common/enhanced_unet"
        if name == "enhanced_atten_unet"
        else f"ground_roll_attenuation/{name}"
    )
    path = Path(root) / f"model/{leaf}.py"
    source = (
        path.read_text()
        .replace("from ..registry import register_model", "")
        .replace(f'@register_model("{name}")', "")
    )
    namespace = {"__name__": "c2b_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[
        {
            "sanet": "SANet",
            "dfb_cnn": "DFBCNN",
            "physics_dnn": "PhysicsConstrainedDNN",
            "enhanced_atten_unet": "EnhancedAttentionUNet",
        }[name]
    ]


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize("variant", [0, 1, 2])
def test_retained_forward_gradient_update_and_eval(name, variant):
    params = dict(PARAMS[name])
    if variant == 1:
        params.update(in_channels=2, out_channels=2)
    if variant == 2:
        params.update(
            {
                "sanet": {"num_blocks": 0, "base_channels": 1, "kernel_sizes": []},
                "dfb_cnn": {"n_velocities": 7, "v_max": 2.0},
                "physics_dnn": {"use_frequency": False, "use_hilbert": False},
                "enhanced_atten_unet": {"depth": 3},
            }[name]
        )
    cls = old_class(name)
    torch.manual_seed(31)
    old = cls(**params)
    torch.manual_seed(31)
    new = build_model({"name": name, "params": params})
    assert list(old.state_dict()) == list(new.state_dict())
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    x = torch.randn(2, params.get("in_channels", 1), 17, 19)
    inputs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    optimizers = [torch.optim.Adam(m.parameters()) for m in (old, new)]
    outputs = [m(v) for m, v in zip((old, new), inputs)]
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    for value in outputs:
        value.square().mean().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
    for a, b in zip(old.parameters(), new.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for opt in optimizers:
        opt.step()
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    old.eval()
    new.eval()
    with torch.no_grad():
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", PARAMS)
def test_defaults_and_strict_state(name):
    _, params = resolve_model({"name": name, "params": {}})
    defaults = {
        k: list(p.default) if isinstance(p.default, tuple) else p.default
        for k, p in inspect.signature(old_class(name)).parameters.items()
    }
    assert defaults == params
    model = build_model({"name": name, "params": PARAMS[name]})
    state = model.state_dict()
    model.load_state_dict(state, strict=True)
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(state, strict=True)


@pytest.mark.parametrize(
    "name,params",
    [
        ("sanet", {"kernel_sizes": []}),
        ("sanet", {"base_channels": 2}),
        ("sanet", {"kernel_sizes": [2]}),
        ("dfb_cnn", {"n_velocities": 1}),
        ("dfb_cnn", {"lowpass_sigma": 0}),
        ("dfb_cnn", {"v_max": 0}),
        ("dfb_cnn", {"cnn2_kernel_size": 2}),
        ("physics_dnn", {"freq_init_center": 0}),
        ("physics_dnn", {"spatial_kernel_size": 2}),
        ("physics_dnn", {"out_channels": 2}),
    ],
)
def test_invalid_components(name, params):
    with pytest.raises(ValueError):
        build_model({"name": name, "params": params})


def test_disabled_modalities_and_dfb_batch_dependency():
    model = build_model(
        {
            "name": "physics_dnn",
            "params": {
                "n_channels": 2,
                "n_mpic_blocks": 0,
                "freq_init_center": -1,
                "spatial_kernel_size": 2,
            },
        }
    )
    assert model(torch.ones(2, 1, 7, 9)).shape == (2, 1, 7, 9)
    model = build_model({"name": "dfb_cnn", "params": PARAMS["dfb_cnn"]}).eval()
    with pytest.raises(ValueError, match="dimensions"):
        model(torch.ones(1, 1, 1, 8))
    torch.manual_seed(21)
    x = torch.randn(1, 1, 9, 11)
    assert not torch.allclose(model(x), model(torch.cat([x, x * 100]))[:1])


def context(x, y):
    valid = torch.ones_like(y, dtype=torch.bool)
    return LossContext(x, {}, {"target": y}, valid, {"target": valid.clone()})


def afm():
    component, params = REGISTRY.resolve("loss", {"name": "hybrid_mse_afm", "params": {}})
    return component.implementation, params


@pytest.mark.parametrize("shape", [(2, 1, 8, 10), (3, 2, 7, 9)])
def test_afm_retained_scalar_and_gradient(shape):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for AFM formula comparison")
    spec = importlib.util.spec_from_file_location("c2b_losses", Path(root) / "utils/losses.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(9)
    x = torch.randn(shape, requires_grad=True)
    y = torch.randn(shape)
    y[0] = 0
    z = x.detach().clone().requires_grad_()
    loss, p = afm()
    actual = loss(context(x, y), **p).objective
    expected = module.HybridMSEAFMLoss(**p)(z, y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(x.grad, z.grad, rtol=0, atol=0)


def test_afm_rejects_incomplete_and_nonfinite_before_forward():
    loss, p = afm()
    for which in ("structural", "labels", "nan"):
        ctx = context(torch.ones(2, 1, 8, 8), torch.ones(2, 1, 8, 8))
        if which == "nan":
            ctx.fields["target"][0, 0, 0, 0] = float("nan")
        elif which == "structural":
            ctx.structural[0, 0, 0, 0] = False
        else:
            ctx.label_validity["target"][0, 0, 0, 0] = False
        with pytest.raises(ValueError, match="AFM requires"):
            loss.population(ctx.fields, ctx.structural, ctx.label_validity, p)
        with pytest.raises(ValueError, match="AFM requires"):
            loss(ctx, **p)


def test_afm_epoch_populations_tail_batch():
    loss, p = afm()
    accumulator = LossAccumulator()
    results = []
    for b in [3, 1]:
        result = loss(context(torch.full((b, 1, 8, 8), float(b)), torch.zeros(b, 1, 8, 8)), **p)
        accumulator.add(result)
        results.append(result)
    summary = accumulator.summary()
    assert summary["terms"]["mse"]["value"] == 7
    assert summary["terms"]["afm"]["denominator"] == 2
    assert summary["loss"] == pytest.approx(
        7 + p["lambda_afm"] * sum(r.terms["afm"].numerator for r in results) / 2
    )
