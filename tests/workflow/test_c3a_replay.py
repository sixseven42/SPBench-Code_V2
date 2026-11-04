"""CFunet legacy per-patch observation derivation and shared structured forwarding."""

from copy import deepcopy
from pathlib import Path
import importlib.util
import os
import sys
import types

import numpy as np
import pytest
import torch
from seismic.compat import resolve_replay
from seismic.compat.selected_interpolation import PROTOCOLS
from seismic.inference.interpolation_replay import (
    prepare_observation_sample,
    interpolation_pipeline,
    external_sequence,
)
from seismic.inference.replay import _forward_replay_gathers
from tests.workflow.test_interpolation_replay import fixture


def original_patching():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for legacy mask comparison")
    path = Path(root) / "tools/patching.py"
    package = types.ModuleType("c3a_tools_reference")
    package.__path__ = [str(path.parent)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(package.__name__ + ".patching", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalized_patch_mask_matches_old_at_threshold_and_zero_trace():
    p = PROTOCOLS["park2022_cfunet"]
    from dataclasses import replace

    store, records, params = fixture()
    pipeline = interpolation_pipeline(params)
    # Use a real processing sample from the retained cross-gather path.
    samples = []

    class Echo(torch.nn.Module):
        def forward(self, x):
            return x

    cfg = {
        "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
        "model_output": {"name": "tensor", "params": {}},
    }
    list(
        _forward_replay_gathers(
            Echo(),
            external_sequence(store, params),
            pipeline,
            params,
            cfg,
            torch.device("cpu"),
            sample_transform=lambda s: samples.append(s) or s,
        )
    )
    sample = samples[0]
    x = np.zeros_like(sample.fields["input"])
    x[0, -1] = 1e-8
    x[1, -1] = np.nextafter(np.float32(1e-8), np.float32(np.inf))
    x[2, 0] = -0.1
    sample = replace(sample, fields={"input": x})
    prepared = prepare_observation_sample(sample, p)
    expected = original_patching().observation_mask_from_patches(x[None, None])[0, 0]
    np.testing.assert_array_equal(prepared.fields["observed"], expected)
    assert not prepared.fields["observed"][0].any()
    assert prepared.fields["observed"][1].all()
    assert prepared.fields["observed"][2, 1] == 1 and x[2, 1] == 0
    assert "observed" not in sample.fields
    assert prepare_observation_sample(sample, {}) is sample
    with pytest.raises(ValueError, match="overwrite"):
        prepare_observation_sample(prepared, p)


def test_mask_is_derived_after_normalization_before_batched_forward():
    store, records, p = fixture()
    p["observation_mask"] = deepcopy(PROTOCOLS["park2022_cfunet"]["observation_mask"])
    pipeline = interpolation_pipeline(p)
    cfg = {k: PROTOCOLS["park2022_cfunet"][k] for k in ["model_input", "model_output"]}
    seen = []

    class MaskEcho(torch.nn.Module):
        def forward(self, x, mask):
            expected = (x.abs().amax(dim=-1, keepdim=True) > 1e-8).expand_as(x)
            torch.testing.assert_close(mask, expected.float(), rtol=0, atol=0)
            seen.append(x.shape[0])
            return {"final": x, "coarse": x * 0}

    results = list(
        _forward_replay_gathers(
            MaskEcho(),
            external_sequence(store, p),
            pipeline,
            p,
            cfg,
            torch.device("cpu"),
            sample_transform=lambda s: prepare_observation_sample(s, p),
        )
    )
    assert len(results) == 2 and seen[0] == 7 and seen[-1] < 7
    for record, masked, reference, state, refs, pred, coverage in results:
        np.testing.assert_allclose(pred, masked, rtol=2e-7, atol=2e-7)
        assert coverage.all()


def test_cfunet_recipe_refuses_mask_and_output_drift():
    block = {
        "name": "selected_interpolation_park2022_cfunet",
        "params": deepcopy(PROTOCOLS["park2022_cfunet"]),
    }
    assert resolve_replay(block)["params"]["checkpoint_epoch"] == 63
    for key, value in [
        ("observation_mask", {"rule": "sample_nonzero"}),
        ("model_output", {"name": "tensor", "params": {}}),
        ("patch", {"size": [128, 256], "overlap": 0.5}),
    ]:
        wrong = deepcopy(block)
        wrong["params"][key] = value
        with pytest.raises(ValueError):
            resolve_replay(wrong)
