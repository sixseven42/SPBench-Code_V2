"""Isolated Pix2Pix mathematics, scientific boundaries and independent lifecycle."""

import ast
from copy import deepcopy
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from tests.helpers.experiments import check_special_results
import torch
from torch import nn
import yaml
from seismic.data.records import GatherRecord, FieldSpec
from seismic.data.storage import write_dataset, GatherStore
from seismic.data.loading import BatchRecord
from seismic.outputs import read_predictions
from seismic_special.pix2pix.models import Pix2PixGenerator, Pix2PixDiscriminator
from seismic_special.pix2pix.config import resolve_config
from seismic_special.pix2pix.alternating import alternating_step, validate_batch
from seismic_special.pix2pix.training import train, load_checkpoint
from seismic_special.pix2pix.prediction import predict, evaluate_test

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def recipe():
    return yaml.safe_load((ROOT / "configs/special/pix2pix_ground_roll.yaml").read_text())


def legacy():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original Pix2Pix mathematics")
    root = Path(root)
    path = root / "model/ground_roll_attenuation/pix2pix.py"
    source = (
        path.read_text()
        .replace("from ..registry import register_model", "")
        .replace('@register_model("pix2pix_generator")', "")
    )
    namespace = {"__name__": "special_reference"}
    exec(compile(source, str(path), "exec"), namespace)
    path = root / "engine/special_workflows/ground_roll_attenuation/pix2pix/contract.py"
    module = ast.parse(path.read_text())
    module.body = [
        n
        for n in module.body
        if isinstance(n, ast.FunctionDef) and n.name in {"discriminator_step", "generator_step"}
    ]
    namespace.update(torch=torch, nn=nn, contextlib=contextlib, Dict=dict)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


def test_original_full_network_state_forward_and_input_gradient():
    old = legacy()
    for name, cls in (
        ("Pix2PixGenerator", Pix2PixGenerator),
        ("Pix2PixDiscriminator", Pix2PixDiscriminator),
    ):
        torch.manual_seed(6)
        a = old[name]().eval()
        torch.manual_seed(6)
        b = cls().eval()
        equal(a.state_dict(), b.state_dict())
        x = torch.randn(1, 1, 128, 256)
        xs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
        y = torch.randn_like(x)
        results = [m(v) if cls is Pix2PixGenerator else m(v, y) for m, v in zip((a, b), xs)]
        equal(*results)
        for value in results:
            value.square().mean().backward()
        equal(xs[0].grad, xs[1].grad)
        for p, q in zip(a.parameters(), b.parameters()):
            equal(p.grad, q.grad)


@pytest.mark.parametrize("clip", [None, 0.5])
def test_original_alternating_gradients_bn_rng_and_adam_state(clip):
    old = legacy()

    class G(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 3, 3, padding=1),
                nn.BatchNorm2d(3),
                nn.Dropout(0.5),
                nn.Conv2d(3, 1, 1),
            )

        def forward(self, x):
            return self.net(x)

    class D(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(2, 3, 3), nn.BatchNorm2d(3), nn.LeakyReLU(0.2), nn.Conv2d(3, 1, 1)
            )

        def forward(self, x, y):
            return self.net(torch.cat([x, y], 1))

    torch.manual_seed(8)
    g, d = G(), D()
    gg, dd = deepcopy(g), deepcopy(d)
    ops = [torch.optim.Adam(m.parameters(), lr=0.0002, betas=(0.5, 0.999)) for m in (g, d, gg, dd)]
    x, y = torch.randn(2, 1, 16, 16), torch.randn(2, 1, 16, 16)
    torch.manual_seed(42)
    a = old["discriminator_step"](
        g,
        d,
        x,
        y,
        adversarial_loss=nn.BCEWithLogitsLoss(),
        d_optimizer=ops[1],
        grad_clip=clip,
        distributed=False,
    )
    a.update(
        old["generator_step"](
            g,
            d,
            x,
            y,
            adversarial_loss=nn.BCEWithLogitsLoss(),
            l1_loss=nn.L1Loss(),
            lambda_l1=100.0,
            g_optimizer=ops[0],
            grad_clip=clip,
        )
    )
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    b = alternating_step(gg, dd, x, y, ops[2], ops[3], lambda_l1=100.0, grad_clip=clip)
    equal(a, b)
    equal(rng, torch.get_rng_state())
    for u, v in ((g, gg), (d, dd)):
        equal(u.state_dict(), v.state_dict())
        for p, q in zip(u.parameters(), v.parameters()):
            equal(p.grad, q.grad)
    equal(ops[0].state_dict(), ops[2].state_dict())
    equal(ops[1].state_dict(), ops[3].state_dict())


@pytest.mark.parametrize("damage", ["structure", "label", "nan", "shape", "bn"])
def test_complete_supervision_failure(damage):
    x = torch.ones(1, 1, 128, 256)
    b = BatchRecord(
        {"input": x, "target": x.clone()},
        torch.ones_like(x, dtype=torch.bool),
        {k: torch.ones_like(x, dtype=torch.bool) for k in ("input", "target")},
        (),
        (),
    )
    if damage == "structure":
        b.structural[..., 0, 0] = False
    elif damage == "label":
        b.label_validity["target"][..., 0, 0] = False
    elif damage == "nan":
        b.fields["target"][..., 0, 0] = float("nan")
    elif damage == "shape":
        b.fields["target"] = x[..., :-1]
    else:
        b.fields = {k: v[..., :128] for k, v in b.fields.items()}
    with pytest.raises(ValueError):
        validate_batch(b, training=True)


@pytest.mark.parametrize("change", ["geometry", "resume", "channels", "unknown", "adapter"])
def test_config_rejects_invalid_execution(change):
    cfg, rt = recipe(), {"output_dir": "unused"}
    if change == "geometry":
        cfg["data_pipeline"][1]["params"]["size"] = [64, 256]
    elif change == "resume":
        rt["resume"] = "old.pt"
    elif change == "channels":
        cfg["model"]["params"]["out_channels"] = 2
    elif change == "unknown":
        cfg["trainer"]["params"]["masked_gan"] = True
    else:
        cfg["model_input"]["params"]["fields"] = {"x": "target"}
    with pytest.raises(ValueError):
        resolve_config(cfg, runtime=rt)


def test_registry_and_schema_isolation():
    from seismic.models import REGISTRY as models
    from seismic.training.components import REGISTRY as components
    from seismic.config.resolver import EXPERIMENT_SCHEMA

    before = (tuple(models._entries), tuple(components._entries), deepcopy(EXPERIMENT_SCHEMA))
    cfg = recipe()
    first = resolve_config(cfg, runtime={"output_dir": "a"})
    second = resolve_config(first.scientific, runtime={"output_dir": "b"})
    assert first.config_id == second.config_id
    assert before == (tuple(models._entries), tuple(components._entries), EXPERIMENT_SCHEMA)
    assert first.scientific["loss"]["params"]["lambda_l1"] == 100.0


def paired(tmp_path, *, labeled=True, name="data"):
    rng = np.random.default_rng(4)
    records = []
    for i in range(4 if labeled else 1):
        x = rng.normal(size=(128, 256)).astype(np.float32)
        fields = {"input": x}
        specs = {"input": FieldSpec(("trace", "time"), "observed")}
        if labeled:
            fields.update(target=x * np.float32(0.2), clean=x * np.float32(0.8))
            specs.update(
                target=FieldSpec(("trace", "time"), "noise"),
                clean=FieldSpec(("trace", "time"), "clean"),
            )
        records.append(GatherRecord(fields, specs, np.arange(128), {"dt_seconds": 0.008}))
    return write_dataset(tmp_path / (name + ".h5"), records)


def test_short_training_strict_reload_test_and_independent_unlabeled_process(tmp_path):
    source = paired(tmp_path)
    cfg = recipe()
    cfg["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    cfg["trainer"]["params"]["max_train_batches"] = 1
    cfg["outputs"]["params"]["max_figures"] = 0
    run = train(
        cfg, runtime={"output_dir": str(tmp_path / "train"), "sources": {"prepared": source.path}}
    )
    bound = load_checkpoint(run.artifacts["checkpoint"])
    assert bound["history"][0]["train"]["updates"] == 1
    assert bound["optimizer"]["state"] and bound["d_optimizer"]["state"]
    assert bound["scheduler"]["last_epoch"] == bound["d_scheduler"]["last_epoch"] == 1
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        preparation="existing",
        manifest=run.artifacts["split_manifest"],
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (output,) = read_predictions(tested.artifacts["predictions"])
    assert output.source_key.gather_id == 3 and output.coverage.all()
    with GatherStore(source) as store:
        reference = store.read(output.source_key).fields["clean"]
    metrics = json.loads(Path(tested.artifacts["metrics"]).read_text())
    assert (
        metrics["per_gather"][0]["values"]["mse"]
        == np.square(output.prediction.astype(np.float64) - reference.astype(np.float64)).mean()
    )
    # Distinct container, absent state and strict tensor keys are all rejected.
    from seismic.training.runner import load_checkpoint as ordinary_load

    with pytest.raises(ValueError):
        ordinary_load(run.artifacts["checkpoint"])
    incomplete = dict(bound)
    incomplete.pop("d_optimizer")
    torch.save(incomplete, tmp_path / "broken.pt")
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "broken.pt")
    wrong = dict(bound)
    wrong["model"] = dict(bound["model"])
    wrong["model"].pop(next(iter(wrong["model"])))
    torch.save(wrong, tmp_path / "wrong.pt")
    with pytest.raises(RuntimeError):
        predict(tmp_path / "wrong.pt", source.path, runtime={"output_dir": str(tmp_path / "bad")})
    disabled = dict(bound)
    modified_config = deepcopy(bound["config"])
    modified_config["evaluation"] = {"name": "none", "params": {}}
    modified_config["outputs"]["params"]["max_figures"] = 1
    resolved = resolve_config(modified_config, runtime={"output_dir": "identity"})
    disabled.update(config=resolved.scientific, config_id=resolved.config_id)
    torch.save(disabled, tmp_path / "disabled.pt")
    no_metrics = predict(
        tmp_path / "disabled.pt", source.path, runtime={"output_dir": str(tmp_path / "disabled")}
    )
    assert (
        json.loads(Path(no_metrics.artifacts["metrics"]).read_text())["status"] == "not_applicable"
    )
    assert len(no_metrics.artifacts["figures"]) == 1
    del disabled
    del bound, wrong, incomplete
    external = paired(tmp_path, labeled=False, name="external")
    Path(source.path).rename(tmp_path / "training_hidden.h5")
    local = predict(
        run.artifacts["checkpoint"], external.path, runtime={"output_dir": str(tmp_path / "local")}
    )
    check_special_results(tmp_path, run, tested, local)
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "process")}))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "seismic_special",
            "predict",
            "--checkpoint",
            run.artifacts["checkpoint"],
            "--source",
            external.path,
            "--runtime",
            str(runtime),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert (
        json.loads(Path(result["artifacts"]["metrics"]).read_text())["status"] == "not_applicable"
    )
    (a,) = read_predictions(local.artifacts["predictions"])
    (b,) = read_predictions(result["artifacts"]["predictions"])
    np.testing.assert_array_equal(a.prediction, b.prediction)


def test_parameter_documentation_and_package_ownership():
    from seismic_special.pix2pix.parameters import render

    assert (ROOT / "src/seismic_special/pix2pix/parameters.md").read_text() == render()
    assert (ROOT / "src/seismic_special/README.md").is_file()
    assert (ROOT / "src/seismic_special/pix2pix/README.md").is_file()


def test_target_semantics_and_no_task_name_whitelist():
    cfg = recipe()
    cfg["task"]["name"] = "my_custom_waveform_task"
    resolve_config(cfg, runtime={"output_dir": "unused"})
    cfg["task"]["target_meaning"] = "clean"
    with pytest.raises(ValueError, match="meanings"):
        resolve_config(cfg, runtime={"output_dir": "unused"})
    cfg["inference"].update(kind="signal", subtract_from_input=False)
    resolve_config(cfg, runtime={"output_dir": "unused"})


def test_selected_history_rejects_uncharacterized_bytes(tmp_path):
    from seismic_special.pix2pix.replay import load_selected, replay

    path = tmp_path / "unknown.pt"
    path.write_bytes(b"uncharacterized")
    with pytest.raises(ValueError, match="bytes differ"):
        load_selected(path)
    with pytest.raises(ValueError, match="frozen record"):
        replay(path, "unused.h5", path, runtime={"output_dir": str(tmp_path / "unused")})
    assert not (tmp_path / "unused").exists()
