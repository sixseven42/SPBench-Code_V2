"""Opt-in numerical characterization; reference imports occur only in tests."""

import importlib.util
import os
from pathlib import Path
import sys
import types
import numpy as np
import pytest
from seismic.processing import _kernels


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"),
    reason="Set reference root for numerical characterization",
)
def test_retained_kernels_equal_reference():
    root = Path(os.environ["SEISMIC_REFERENCE_ROOT"]) / "tools"
    package = types.ModuleType("_characterization_reference")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        package.__name__ + ".preprocessing", root / "preprocessing.py"
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    x = np.random.default_rng(42).normal(size=(3, 5, 7)).astype("float32")
    for scope in ("global", "shot", "trace"):
        for method in ("max_abs", "minmax", "mean_std", "pan2020_symmetric"):
            old, old_state = reference.normalize(x, mode=method, per=scope, epsilon=1e-6)
            new, new_state = _kernels.normalize(x, mode=method, per=scope, epsilon=1e-6)
            np.testing.assert_array_equal(old, new)
            for key in old_state:
                np.testing.assert_array_equal(old_state[key], new_state[key])
            np.testing.assert_array_equal(
                reference.denormalize(old, old_state, mode=method, per=scope, epsilon=1e-6),
                _kernels.denormalize(new, new_state, mode=method, per=scope, epsilon=1e-6),
            )
    for kind in ("gaussian", "poisson"):
        np.testing.assert_array_equal(
            reference.add_noise(x, kind=kind, snr_db=5, rng=42)[0],
            _kernels.add_noise(x, kind=kind, snr_db=5, rng=42)[0],
        )
    for mode in ("random", "uniform", "continuous"):
        old, old_mask = reference.mask_traces(x, mode=mode, ratio=0.4, rng=42)
        new, new_mask = _kernels.mask_traces(x, mode=mode, ratio=0.4, rng=42)
        np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(old_mask, new_mask)
    np.testing.assert_array_equal(
        reference.spherical_divergence_correction(x, 0.008, t0=0.016, power=1),
        _kernels.spherical_divergence_correction(x, 0.008, t0=0.016, power=1),
    )
    np.testing.assert_array_equal(
        reference.clip_symmetric(x, percentile=90, per="shot")[0],
        _kernels.clip_symmetric(x, percentile=90, per="shot")[0],
    )


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"),
    reason="Set reference root for model characterization",
)
def test_shared_model_structure_and_forward_unchanged():
    import torch
    from seismic.models import build_model

    torch.set_num_threads(1)
    root = Path(os.environ["SEISMIC_REFERENCE_ROOT"]) / "model/common"
    for name, params, cls in [
        ("unet", {"base_channels": 2, "depth": 2}, "UNet"),
        ("dncnn", {"base_channels": 4, "depth": 3}, "DnCNN"),
    ]:
        source = (
            (root / (name + ".py")).read_text().replace("from ..registry import register_model", "")
        )
        source = source.replace('@register_model("' + name + '")', "")
        namespace = {"__name__": "reference_model"}
        exec(compile(source, str(root / (name + ".py")), "exec"), namespace)
        torch.manual_seed(42)
        old = namespace[cls](**params).eval()
        torch.manual_seed(42)
        new = build_model({"name": name, "params": params}).eval()
        assert list(old.state_dict()) == list(new.state_dict())
        for key in old.state_dict():
            torch.testing.assert_close(old.state_dict()[key], new.state_dict()[key], rtol=0, atol=0)
        x = torch.randn(2, 1, 16, 16)
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)
