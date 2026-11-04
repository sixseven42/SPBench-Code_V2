"""E07: explicit independent inputs and model-owned mask interpretation."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from seismic.api import open_dataset, predict, train
from seismic.models import build_model
from seismic.models.registry import REGISTRY
from seismic.outputs import read_predictions
from seismic.training.components import mapped_input
from seismic.training.runner import load_checkpoint
from tests.helpers.data import ragged
from tests.helpers.experiments import configuration, external_masked
from tests.helpers.mask_model import register_test_model, MODEL_NAME, MaskModel


MAPPING = {"wave": "input", "observed": "observed"}


@pytest.fixture
def registered_model(monkeypatch):
    # Keep test registration and CPU threading isolated from other tests.
    monkeypatch.setattr(REGISTRY, "_entries", REGISTRY._entries.copy())
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    register_test_model()
    yield
    torch.set_num_threads(threads)


def test_separate_fields_real_zero_mask_polarity_and_no_mutation():
    wave = torch.tensor([[[[0.0, 0.0, 2.0, -2.0]]]])
    observed = torch.tensor([[[[1.0, 0.0, 1.0, 1.0]]]])
    fields = {"input": wave, "observed": observed, "target": torch.full_like(wave, 999)}
    before = {k: v.clone() for k, v in fields.items()}
    model = MaskModel()
    result = mapped_input(model, fields, fields=MAPPING)
    # Observed zero remains zero; missing zero becomes the learned missing value.
    torch.testing.assert_close(result, torch.tensor([[[[0.0, 0.25, 1.0, -1.0]]]]), rtol=0, atol=0)
    result.square().sum().backward()
    assert model.gain.grad.item() != 0 and model.missing_value.grad.item() != 0
    for name in fields:
        torch.testing.assert_close(fields[name], before[name], rtol=0, atol=0)
    with pytest.raises(KeyError, match="observed"):
        mapped_input(model, {"input": wave}, fields=MAPPING)


@pytest.mark.parametrize("scope", ["gather", "global"])
def test_multi_input_train_reload_and_fresh_process_prediction(tmp_path, registered_model, scope):
    source = ragged(tmp_path, counts=(9, 19, 12, 21))
    cfg = configuration("uniform", scope, uniform_stride=3)
    cfg["model"] = {"name": MODEL_NAME, "params": {}}
    cfg["model_input"] = {"name": "field_mapping", "params": {"fields": MAPPING}}
    trained = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    bound = load_checkpoint(trained.artifacts["checkpoint"])
    assert bound["config"]["model_input"] == cfg["model_input"]
    assert bound["history"][0]["train"]["updates"] > 0
    initial = MaskModel().state_dict()
    assert all(not torch.equal(bound["model"][k], initial[k]) for k in initial)
    reloaded = build_model(bound["config"]["model"])
    reloaded.load_state_dict(bound["model"], strict=True)
    for key, value in reloaded.state_dict().items():
        torch.testing.assert_close(value, bound["model"][key], rtol=0, atol=0)

    external = external_masked(source, cfg, tmp_path / "external.h5")
    with open_dataset(external) as store:
        assert all(set(r.fields) == {"input", "observed"} for r in store)
    input_hash = sha256(Path(external.path).read_bytes()).hexdigest()
    Path(source.path).rename(tmp_path / "training-unavailable.h5")
    parent = predict(
        trained.artifacts["checkpoint"],
        external,
        runtime={"output_dir": str(tmp_path / "parent")},
    )
    # Register the extension explicitly in a clean interpreter; no pickled model,
    # inherited registry, training source, label, or mask synthesis is available.
    script = """
import json, sys, torch
from dataclasses import asdict
sys.path.insert(0, sys.argv[1])
from tests.helpers.mask_model import register_test_model
from seismic.api import predict
from seismic.processing import _kernels
def forbidden(*args, **kwargs):
    raise AssertionError('Prediction must consume the supplied mask')
_kernels.mask_traces = forbidden
torch.set_num_threads(1)
register_test_model()
result = predict(sys.argv[2], sys.argv[3], runtime={'output_dir': sys.argv[4]})
print(json.dumps(asdict(result)))
"""
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).resolve().parents[2]),
            trained.artifacts["checkpoint"],
            external.path,
            str(tmp_path / "child"),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    child = json.loads(run.stdout)
    assert child["status"] == "success"
    assert child["artifacts"]["metrics_status"] == "not_applicable"
    a = list(read_predictions(parent.artifacts["predictions"]))
    b = list(read_predictions(child["artifacts"]["predictions"]))
    assert [p.source_key.gather_id for p in b] == [0, 1, 2, 3]
    with open_dataset(external) as store:
        for left, right, record in zip(a, b, store, strict=True):
            np.testing.assert_array_equal(left.prediction, right.prediction)
            assert right.coverage.all()
            x, observed = record.fields["input"], record.fields["observed"]
            if scope == "gather":
                scale = np.abs(x[observed]).max()
            else:
                # Independent oracle: the first two selected gathers are training.
                scales = []
                for key in store.keys[:2]:
                    training_input = store.read(key)
                    scales.append(
                        np.abs(
                            training_input.fields["input"][training_input.fields["observed"]]
                        ).max()
                    )
                scale = max(scales)
            expected = bound["model"]["gain"].item() * x + bound["model"][
                "missing_value"
            ].item() * scale * (~observed)
            # Float32 normalization/inverse and overlap averaging can round.
            np.testing.assert_allclose(right.prediction, expected, rtol=1e-5, atol=1e-6)
    assert sha256(Path(external.path).read_bytes()).hexdigest() == input_hash

    # Missing weights must fail strict loading even for a registered extension.
    bound["model"].pop("missing_value")
    bad = tmp_path / "missing-weight.pt"
    torch.save(bound, bad)
    with pytest.raises(RuntimeError, match="Missing key"):
        predict(bad, external, runtime={"output_dir": str(tmp_path / "invalid")})
