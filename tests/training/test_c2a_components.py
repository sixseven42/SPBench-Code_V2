"""C2a ordinary denoisers: retained mathematics, conditioning and optional feedback."""

import inspect
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from seismic.models import build_model, resolve_model

PARAMS = {
    "fbresnet": {"num_residual_blocks": 2, "base_channels": 4, "edge_cnn_layers": 2},
    "ffcnn": {"depth": 3, "base_channels": 4},
    "SCRN": {"config": [2, 0, 1, 0, 0], "dim": 64, "drop_path_rate": 0.2},
}


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def old_class(name):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for retained model comparison")
    if name == "SCRN":
        pytest.importorskip("timm")
        pytest.importorskip("einops")
    path = Path(root) / "model/common" / (name.lower() + ".py")
    source = path.read_text().replace("from ..registry import register_model", "")
    source = source.replace(f'@register_model("{name}")', "")
    namespace = {"__name__": "c2a_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[{"fbresnet": "FBResNet", "ffcnn": "FFCNN", "SCRN": "SCRN"}[name]]


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize("variant", [0, 1, 2])
def test_old_new_forward_gradients_update_and_rng(name, variant):
    params = dict(PARAMS[name])
    if name == "fbresnet" and variant:
        params.update(use_feedback=True, training_feedback=variant == 2, max_feedback_iters=3)
    if name == "ffcnn" and variant:
        params.update(in_channels=2, out_channels=1, downscale=variant + 1, noise_level=0.3)
    if name == "SCRN" and variant == 1:
        params.update(in_nc=2, input_resolution=8)
    if name == "SCRN" and variant == 2:
        params.update(config=[0, 0, 0, 0, 0], dim=3)
    cls = old_class(name)
    torch.manual_seed(31)
    old = cls(**params)
    torch.manual_seed(31)
    new = build_model({"name": name, "params": params})
    assert list(new.state_dict()) == list(old.state_dict())
    for k, value in old.state_dict().items():
        torch.testing.assert_close(value, new.state_dict()[k], rtol=0, atol=0)
    new.load_state_dict(old.state_dict(), strict=True)
    channels = params.get("in_nc", params.get("in_channels", 1))
    x = torch.randn(2, channels, 17, 19)
    inputs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (old, new)]
    outputs = []
    for m, v in zip((old, new), inputs):
        torch.manual_seed(123)
        outputs.append(m(v))
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    for out in outputs:
        out.square().mean().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, rtol=0, atol=0)
    for a, b in zip(old.parameters(), new.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for opt in optimizers:
        opt.step()
    for k, value in old.state_dict().items():
        torch.testing.assert_close(value, new.state_dict()[k], rtol=0, atol=0)
    old.eval()
    new.eval()
    with torch.no_grad():
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", PARAMS)
def test_schema_defaults_and_strict_reload(name):
    cls = old_class(name)
    _, params = resolve_model({"name": name, "params": {}})
    defaults = {k: p.default for k, p in inspect.signature(cls).parameters.items()}
    assert params == defaults
    model = build_model({"name": name, "params": PARAMS[name]}).eval()
    copy = build_model({"name": name, "params": PARAMS[name]}).eval()
    copy.load_state_dict(model.state_dict(), strict=True)
    broken = dict(model.state_dict())
    broken.pop(next(iter(broken)))
    with pytest.raises(RuntimeError, match="Missing key"):
        copy.load_state_dict(broken, strict=True)


@pytest.mark.parametrize(
    "name,params",
    [
        ("fbresnet", {"out_channels": 2}),
        ("fbresnet", {"training_feedback": True}),
        ("fbresnet", {"kernel_size": 2}),
        ("ffcnn", {"noise_level": -1}),
        ("ffcnn", {"downscale": 0}),
        ("SCRN", {"dim": 32}),
        ("SCRN", {"config": [1, 1]}),
        ("SCRN", {"config": [1, -1, 0, 0, 0]}),
    ],
)
def test_invalid_configurations_fail(name, params):
    with pytest.raises(ValueError):
        build_model({"name": name, "params": params})


def test_ffcnn_padding_and_fixed_condition_map():
    m = build_model({"name": "ffcnn", "params": {**PARAMS["ffcnn"], "noise_level": 0.7}}).eval()
    captured = []
    hook = m.net[0].register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach())
    )
    x = torch.randn(1, 1, 7, 9)
    y = m(x)
    hook.remove()
    assert y.shape == x.shape
    torch.testing.assert_close(captured[0][:, -1], torch.full((1, 4, 5), 0.7), rtol=0, atol=0)
    m.pad_to_even = False
    with pytest.raises(ValueError, match="divisible"):
        m(x)


def test_fbresnet_internal_subtraction_and_single_feedback_iteration():
    m = build_model({"name": "fbresnet", "params": PARAMS["fbresnet"]}).eval()
    x = torch.randn(2, 1, 9, 11)
    torch.testing.assert_close(m(x), x - m.core.net(x), rtol=0, atol=0)
    m.use_feedback = True
    m.max_feedback_iters = 1
    torch.testing.assert_close(m(x), m.core(x), rtol=0, atol=0)


def test_optional_dependencies_do_not_block_other_models():
    code = """
import sys
sys.modules['timm'] = None
sys.modules['einops'] = None
from seismic.models import build_model
build_model({'name':'ffcnn','params':{'depth':2,'base_channels':2}})
try:
    build_model({'name':'SCRN','params':{}})
except ImportError as error:
    assert 'scrn extra' in str(error)
else:
    raise AssertionError('Missing dependency accepted')
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
