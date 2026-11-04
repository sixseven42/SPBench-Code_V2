"""Retained interpolation topology, composite objectives and population boundaries."""

import importlib.util
import inspect
import os
from pathlib import Path
import pytest
import torch
from seismic.models import build_model, resolve_model
from seismic.training.components import REGISTRY
from seismic.training._contracts import LossContext, LossAccumulator

PARAMS = {
    "li2022_caunet": {"base_channels": 2, "depth": 2},
    "liu2022_wrdl": {"encoder_channels": [2, 4, 8], "bottleneck_blocks": 1},
    "yu2022_anet": {"base_channels": 4, "num_residual_blocks": 2},
}
CLASSES = {
    "li2022_caunet": "Li2022CAUNet",
    "liu2022_wrdl": "Liu2022WRDL",
    "yu2022_anet": "Yu2022ANet",
}


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def original(name):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for retained mathematical comparison")
    path = Path(root) / f"model/interpolation/{name}.py"
    source = (
        path.read_text()
        .replace("from ..registry import register_model", "")
        .replace(f'@register_model("{name}")', "")
    )
    namespace = {"__name__": "c2d_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[CLASSES[name]]


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize("variant", [0, 1, 2])
def test_retained_forward_gradient_update_and_eval(name, variant):
    params = dict(PARAMS[name])
    if variant == 1:
        params.update(in_channels=2, out_channels=2)
    if variant == 2:
        params.update(
            {
                "li2022_caunet": {"kernel_size": 5, "ca_reduction_ratio": 1},
                "liu2022_wrdl": {
                    "encoder_channels": [2, 4],
                    "bottleneck_blocks": 0,
                    "output_activation": "tanh",
                },
                "yu2022_anet": {
                    "norm": "instance",
                    "activation": "leaky_relu",
                    "conv_bias": False,
                    "upsample_mode": "transposed",
                    "attention_scaling": "sqrt_channel",
                    "attention_channels": 2,
                    "attention_query_chunk_size": 3,
                    "post_add_activation": False,
                    "decoder_channels": [3, 2],
                },
            }[name]
        )
    cls = original(name)
    torch.manual_seed(19)
    old = cls(**params)
    torch.manual_seed(19)
    new = build_model({"name": name, "params": params})
    assert list(old.state_dict()) == list(new.state_dict())
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    x = torch.randn(2, params.get("in_channels", 1), 17, 19)
    inputs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    outputs = [m(v) for m, v in zip([old, new], inputs)]
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    for v in outputs:
        v.square().mean().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
    for a, b in zip(old.parameters(), new.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for m in [old, new]:
        torch.optim.Adam(m.parameters()).step()
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    old.eval()
    new.eval()
    with torch.no_grad():
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", PARAMS)
def test_defaults_and_strict_weights(name):
    _, params = resolve_model({"name": name, "params": {}})
    assert params == {
        k: list(v.default) if isinstance(v.default, tuple) else v.default
        for k, v in inspect.signature(original(name)).parameters.items()
    }
    m = build_model({"name": name, "params": PARAMS[name]})
    state = m.state_dict()
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="Missing key"):
        m.load_state_dict(state, strict=True)


@pytest.mark.parametrize(
    "name,params",
    [
        ("li2022_caunet", {"kernel_size": 2}),
        ("li2022_caunet", {"ca_reduction_ratio": 0}),
        ("liu2022_wrdl", {"encoder_channels": [2, 4], "bottleneck_channels": 8}),
        ("liu2022_wrdl", {"wavelet": "db2"}),
        ("liu2022_wrdl", {"encoder_channels": [2]}),
        ("yu2022_anet", {"base_channels": 2, "decoder_channels": [2]}),
        ("yu2022_anet", {"attention_query_chunk_size": 0}),
    ],
)
def test_invalid_components(name, params):
    with pytest.raises(ValueError):
        build_model({"name": name, "params": params})


def original_losses():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for loss equivalence")
    spec = importlib.util.spec_from_file_location(
        "c2d_loss_reference", Path(root) / "utils/losses.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(x, y):
    valid = torch.ones_like(y, dtype=torch.bool)
    return LossContext(x, {}, {"target": y}, valid, {"target": valid.clone()})


def loss(name, params=None):
    c, p = REGISTRY.resolve("loss", {"name": name, "params": params or {}})
    return c.implementation, p


@pytest.mark.parametrize("name", ["anet_ssim_l1", "wrdl_ssim_huber"])
@pytest.mark.parametrize("shape", [(3, 1, 9, 11), (2, 2, 7, 8)])
def test_loss_scalar_and_gradient(name, shape):
    old = original_losses()
    cls = old.ANetSSIML1Loss if name == "anet_ssim_l1" else old.WRDLSSIMHuberLoss
    f, p = loss(name)
    torch.manual_seed(2)
    x = torch.randn(shape, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    y = torch.randn(shape)
    y[0] = 0
    a = f(context(x, y), **p).objective
    b = cls(**p)(z, y)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.backward()
    b.backward()
    torch.testing.assert_close(x.grad, z.grad, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["anet_ssim_l1", "wrdl_ssim_huber"])
def test_complete_labels_reject_partial_nan_and_padded(name):
    f, p = loss(name)
    for which in ["structural", "label", "nan"]:
        c = context(torch.ones(2, 1, 8, 8), torch.ones(2, 1, 8, 8))
        if which == "structural":
            c.structural[0, 0, 0, 0] = False
        elif which == "label":
            c.label_validity["target"][0, 0, 0, 0] = False
        else:
            c.fields["target"][0, 0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="SSIM"):
            f.population(c.fields, c.structural, c.label_validity, p)
        with pytest.raises(ValueError, match="SSIM"):
            f(c, **p)


@pytest.mark.parametrize("name", ["anet_ssim_l1", "wrdl_ssim_huber"])
def test_tail_population_matches_whole_fixed_shape_batch(name):
    f, p = loss(name)
    torch.manual_seed(4)
    x = torch.randn(4, 2, 8, 9)
    y = torch.randn_like(x)
    acc = LossAccumulator()
    for sl in [slice(0, 3), slice(3, 4)]:
        acc.add(f(context(x[sl], y[sl]), **p))
    whole = f(context(x, y), **p)
    assert acc.summary()["loss"] == pytest.approx(float(whole.objective), rel=1e-6, abs=1e-6)
    if name == "anet_ssim_l1":
        perfect = f(context(y, y), **p)
        assert float(perfect.objective) == pytest.approx(-1.0, abs=2e-7)
        assert loss("ssim_l1") == loss(name)
        assert acc.summary()["terms"]["negative_ssim"]["denominator"] == 4
    else:
        assert acc.summary()["terms"]["ssim"]["denominator"] == x.numel()
        with pytest.raises(ValueError, match="positive"):
            f(context(x, y), **{**p, "ssim_weight": 0.0, "huber_weight": 0.0})


def test_haar_roundtrip_and_ignored_model_mask():
    from seismic.models.interpolation.liu2022_wrdl import FixedWaveletDWT2D, FixedWaveletIWT2D

    torch.manual_seed(8)
    x = torch.randn(2, 3, 16, 20)
    torch.testing.assert_close(FixedWaveletIWT2D()(FixedWaveletDWT2D()(x)), x, rtol=5e-7, atol=5e-7)
    for name in ["li2022_caunet", "yu2022_anet"]:
        m = build_model({"name": name, "params": PARAMS[name]}).eval()
        x = torch.randn(2, 1, 16, 20)
        with torch.no_grad():
            torch.testing.assert_close(
                m(x, mask=torch.zeros_like(x)), m(x, mask=torch.ones_like(x)), rtol=0, atol=0
            )
