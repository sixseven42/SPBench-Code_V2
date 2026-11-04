"""CFunet retained math and explicit mask/auxiliary contracts."""

import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from seismic.models import build_model, resolve_model
from seismic.training._contracts import LossContext, LossAccumulator
from seismic.training.components import REGISTRY, validate_training_contract
from seismic.models.interpolation.park2022_cfunet import FourierZeroPaddingUpsample2D
from tests.training.test_c2d_components import original_losses


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def original():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for retained math")
    root = Path(root)
    namespace = {"__name__": "c3a_reference"}
    exec(
        compile(
            (root / "model/common/unet.py")
            .read_text()
            .replace("from ..registry import register_model", "")
            .replace('@register_model("unet")', ""),
            str(root / "model/common/unet.py"),
            "exec",
        ),
        namespace,
    )
    source = (
        (root / "model/interpolation/park2022_cfunet.py")
        .read_text()
        .replace("from ..registry import register_model", "")
        .replace("from ..common.unet import UNet", "")
        .replace('@register_model("park2022_cfunet")', "")
    )
    exec(compile(source, str(root / "model/interpolation/park2022_cfunet.py"), "exec"), namespace)
    return namespace


def make(params=None):
    return build_model(
        {
            "name": "park2022_cfunet",
            "params": {"base_channels": 2, "num_levels": 2, **(params or {})},
        }
    )


def context(pred, coarse, target):
    valid = torch.ones_like(target, dtype=torch.bool)
    return LossContext(
        pred, {"coarse": coarse}, {"target": target}, valid, {"target": valid.clone()}
    )


def loss(name="cfunet_mse_fourier", params=None):
    c, p = REGISTRY.resolve("loss", {"name": name, "params": params or {}})
    return c.implementation, p


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"fft_norm": "ortho", "amplitude_correction": "none"},
        {"fft_norm": "forward", "use_fftshift": False},
        {"upsample_mode": "bilinear", "upsampler_scale_factor": 3},
        {"upsample_mode": "nearest", "upsampler_scale_factor": 1},
        {"upsample_mode": "nearest", "in_channels": 2, "out_channels": 2},
        {"in_channels": 1, "out_channels": 2},
    ],
)
def test_forward_auxiliary_gradients_update_and_eval(params):
    old_cls = original()["Park2022CFUNet"]
    torch.manual_seed(17)
    old = old_cls(base_channels=2, num_levels=2, **params)
    torch.manual_seed(17)
    new = make(params)
    assert list(old.state_dict()) == list(new.state_dict())
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    x = torch.randn(2, params.get("in_channels", 1), 16, 20)
    mask = torch.ones(2, 1, 16, 20)
    mask[:, :, 1::2] = 0
    x = x * mask
    x[:, :, 0, 0] = 0  # Observed zero remains observed.
    a = x.clone().requires_grad_()
    b = x.clone().requires_grad_()
    oo = old(a, mask=mask, return_intermediates=True)
    nn = new(b, mask)
    for k in oo:
        torch.testing.assert_close(oo[k], nn[k], rtol=0, atol=0)
    assert not hasattr(new, "_intermediates")
    target = torch.randn_like(nn["final"])
    f, p = loss()
    new_loss = f(context(nn["final"], nn["coarse"], target), **p).objective
    old_loss = original_losses().CFunetMSEFourierLoss(**p)
    old_loss.attach_model(old)
    ref = old_loss(oo["final"], target)
    torch.testing.assert_close(new_loss, ref, rtol=0, atol=0)
    new_loss.backward()
    ref.backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for u, v in zip(old.parameters(), new.parameters()):
        torch.testing.assert_close(u.grad, v.grad, rtol=0, atol=0)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in new.coarse_net.parameters())
    for m in [old, new]:
        torch.optim.Adam(m.parameters(), lr=5e-5).step()
        m.eval()
    for k, v in old.state_dict().items():
        torch.testing.assert_close(v, new.state_dict()[k], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(old(x, mask=mask), new(x, mask)["final"], rtol=0, atol=0)


def test_defaults_strict_loading_and_explicit_mask():
    _, p = resolve_model({"name": "park2022_cfunet", "params": {}})
    assert p == {
        k: v.default for k, v in inspect.signature(original()["Park2022CFUNet"]).parameters.items()
    }
    m = make()
    state = m.state_dict()
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="Missing key"):
        m.load_state_dict(state, strict=True)
    x = torch.randn(2, 1, 16, 16)
    with pytest.raises(TypeError):
        m(x)
    for mask in [
        torch.full_like(x, 0.5),
        torch.ones(2, 1, 15, 16),
        torch.full_like(x, float("nan")),
    ]:
        with pytest.raises(ValueError, match="mask"):
            m(x, mask)
    with pytest.raises(ValueError, match="even"):
        m(x[:, :, :15], torch.ones_like(x[:, :, :15]))
    with pytest.raises(ValueError, match="spatial"):
        m(x[:, :, :3], torch.ones_like(x[:, :, :3]))
    with pytest.raises(ValueError):
        make({"in_channels": 2, "out_channels": 1})
    with pytest.raises(ValueError):
        make({"upsampler_scale_factor": 1})


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("correction", ["scale", "none"])
def test_fourier_upsampling_retained_and_constant(norm, correction):
    old = original()["FourierZeroPaddingUpsample2D"](fft_norm=norm, amplitude_correction=correction)
    new = FourierZeroPaddingUpsample2D(fft_norm=norm, amplitude_correction=correction)
    x = torch.randn(2, 2, 8, 10, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a = old(x)
    b = new(y)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    factor = 1 if correction == "scale" else {"backward": 0.25, "ortho": 0.5, "forward": 1}[norm]
    torch.testing.assert_close(
        new(torch.ones(1, 1, 8, 10)),
        torch.full((1, 1, 16, 20), float(factor)),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("alpha", [0.0, 0.1, 1.0])
def test_loss_scalar_gradients_and_complex_phase(norm, alpha):
    f, p = loss(params={"fft_norm": norm, "alpha": alpha})
    torch.manual_seed(5)
    target = torch.randn(3, 2, 7, 8)
    pred = torch.randn_like(target, requires_grad=True)
    coarse = torch.randn_like(target, requires_grad=True)
    a = pred.detach().clone().requires_grad_()
    b = coarse.detach().clone().requires_grad_()
    old = original_losses().CFunetMSEFourierLoss(**p)
    old.attach_model(SimpleNamespace(_intermediates={"coarse": b}))
    ref = old(a, target)
    value = f(context(pred, coarse, target), **p).objective
    torch.testing.assert_close(value, ref, rtol=0, atol=0)
    value.backward()
    ref.backward()
    torch.testing.assert_close(pred.grad, a.grad, rtol=0, atol=0)
    torch.testing.assert_close(coarse.grad, b.grad, rtol=0, atol=0)
    standalone, sp = loss("fourier_l1", {"fft_norm": norm})
    actual = standalone(context(-target, target, target), **sp).objective
    expected = original_losses().FourierL1Loss(fft_norm=norm)(-target, target)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual > 0  # Equal magnitudes with opposite phase must not yield zero.


@pytest.mark.parametrize("name", ["cfunet_mse_fourier", "fourier_l1"])
def test_complete_populations_and_sample_weighted_tail(name):
    f, p = loss(name)
    for what in ["structural", "label", "nan"]:
        c = context(torch.ones(2, 1, 8, 8), torch.ones(2, 1, 8, 8), torch.ones(2, 1, 8, 8))
        if what == "structural":
            c.structural[0, 0, 0, 0] = False
        elif what == "label":
            c.label_validity["target"][0, 0, 0, 0] = False
        else:
            c.fields["target"][0, 0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="Fourier"):
            f.population(c.fields, c.structural, c.label_validity, p)
        with pytest.raises(ValueError, match="Fourier"):
            f(c, **p)
    torch.manual_seed(7)
    x, y, z = [torch.randn(4, 2, 8, 10) for _ in range(3)]
    acc = LossAccumulator()
    for sl in [slice(0, 3), slice(3, 4)]:
        acc.add(f(context(x[sl], z[sl], y[sl]), **p))
    assert acc.summary()["loss"] == pytest.approx(
        float(f(context(x, z, y), **p).objective), rel=2e-6
    )
    assert all(t["denominator"] == 4 for t in acc.summary()["terms"].values())


def test_missing_auxiliary_contract_rejected():
    with pytest.raises(ValueError, match="coarse"):
        validate_training_contract(
            {
                "loss": {"name": "cfunet_mse_fourier", "params": {}},
                "model_output": {"name": "tensor", "params": {}},
            }
        )
