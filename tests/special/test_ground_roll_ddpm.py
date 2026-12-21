"""Dual diffusion mathematics, strict state, source-free prediction and replay contracts."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from tests.helpers.experiments import check_special_results
import torch
import yaml
from seismic.data.records import FieldSpec, GatherRecord
from seismic.data.storage import write_dataset, GatherStore
from seismic.outputs import read_predictions
from seismic_special.ground_roll_ddpm.config import resolve_config, build_model
from seismic_special.ground_roll_ddpm.models import DDPMUNet, DDPMNoiseScheduler
from seismic_special.ground_roll_ddpm.sampling import build_schedule, Sampler
from seismic_special.ground_roll_ddpm.lifecycle import noise_step, validate_batch
from seismic_special.ground_roll_ddpm.training import train, load_checkpoint
from seismic_special.ground_roll_ddpm.prediction import predict, evaluate_test
from seismic_special.ground_roll_ddpm.replay import PatchResidual

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def recipe():
    c = yaml.safe_load((ROOT / "configs/special/ground_roll_ddpm.yaml").read_text())
    c["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    c["model"]["params"] = {"base_channels": 8, "channel_mults": [1, 2], "time_emb_dim": 16}
    c["diffusion"]["params"].update(num_timesteps=8, eval_sample_steps=2, inference_steps=3)
    c["data_pipeline"][1]["params"] = {"size": [16, 16], "stride": [8, 8]}
    c["outputs"]["params"]["max_figures"] = 0
    return c


def legacy():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for retained dual diffusion mathematics")
    path = Path(root) / "model/ground_roll_attenuation/ddpm.py"
    code = (
        path.read_text()
        .replace("from ..registry import register_model", "")
        .replace('@register_model("ddpm_unet")', "")
    )
    namespace = {"__name__": "dual_diffusion_reference"}
    exec(compile(code, str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("blocks,shape", [(1, (16, 24)), (2, (17, 25))])
def test_retained_forward_dual_loss_gradients_update_and_rng(blocks, shape):
    old = legacy()
    params = {
        "base_channels": 8,
        "channel_mults": [1, 2],
        "time_emb_dim": 16,
        "num_res_blocks": blocks,
    }
    torch.manual_seed(3)
    a = old["DDPMUNet"](**params)
    torch.manual_seed(3)
    b = DDPMUNet(**params)
    for k, v in a.state_dict().items():
        torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
    x, y = [torch.randn(2, 1, *shape) for _ in range(2)]
    sa, sb = old["DDPMNoiseScheduler"](8), DDPMNoiseScheduler(8)
    oa, ob = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (a, b)]
    torch.manual_seed(31)
    t = torch.randint(0, 8, (2,))
    clean = x - y
    es, eg = torch.randn_like(clean), torch.randn_like(y)
    xt, zt = sa.add_noise(clean, y, t, es, eg)
    pred = a(torch.cat([x, xt, zt], 1), t)
    expected = torch.nn.functional.l1_loss(pred[:, :1], es) + torch.nn.functional.l1_loss(
        pred[:, 1:], eg
    )
    expected.backward()
    torch.nn.utils.clip_grad_norm_(a.parameters(), 0.5)
    oa.step()
    state = torch.get_rng_state()
    torch.manual_seed(31)
    result = noise_step(
        b, sb, x, y, {"name": "l1", "params": {"reduction": "mean"}}, optimizer=ob, grad_clip=0.5
    )
    torch.testing.assert_close(result.objective, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
    assert set(result.terms) == {"signal.l1", "ground_roll.l1"}
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(p, q, rtol=2e-5, atol=2e-7)
    b.load_state_dict(a.state_dict(), strict=True)
    torch.testing.assert_close(
        a(torch.cat([x, xt, zt], 1), t), b(torch.cat([x, xt, zt], 1), t), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "steps,ddim,eta",
    [
        (None, False, 0),
        (None, True, 0),
        (1, True, 0),
        (3, True, 0),
        (3, True, 1),
        (3, True, 1.5),
        (20, True, 0),
    ],
)
def test_both_reverse_chains_match_old_arrays_and_rng(steps, ddim, eta):
    old = legacy()
    m = DDPMUNet(base_channels=8, channel_mults=[1, 2], time_emb_dim=16).eval()
    x = torch.randn(2, 1, 8, 12)
    torch.manual_seed(13)
    a = old["DDPMNoiseScheduler"](8).sample_full(m, x, num_steps=steps, use_ddim=ddim, ddim_eta=eta)
    rng = torch.get_rng_state()
    torch.manual_seed(13)
    b = DDPMNoiseScheduler(8).sample_full(m, x, num_steps=steps, use_ddim=ddim, ddim_eta=eta)
    for u, v in zip(a, b):
        torch.testing.assert_close(u, v, rtol=0, atol=0)
    torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)


def test_final_ddim_step_both_variables_and_strict_three_state():
    class Fixed(torch.nn.Module):
        def forward(self, x, t):
            return torch.full_like(x[:, :2], 0.25)

    s = DDPMNoiseScheduler(8)
    x, y, z = [torch.randn(2, 1, 8, 8) for _ in range(3)]
    a, b = s._sample_ddim_step(Fixed(), y, x, z, 7, -1, 0)
    for actual, v in [(a, x), (b, z)]:
        expected = (v - (1 - s._alphas_cumprod[7]).sqrt() * 0.25) / s._alphas_cumprod[7].sqrt()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cfg = resolve_config(recipe(), runtime={"output_dir": "unused"}).scientific
    for damage in ["missing", "extra", "dtype", "value"]:
        state = deepcopy(s.state_dict())
        if damage == "missing":
            state.pop("betas")
        elif damage == "extra":
            state["alphas_cumprod_prev"] = state["alphas_cumprod"].clone()
        elif damage == "dtype":
            state["betas"] = state["betas"].double()
        else:
            state["betas"][0] += 1e-6
        with pytest.raises(ValueError, match="schedule"):
            build_schedule(cfg["diffusion"]["params"], state)


def test_patch_residual_is_before_overlap_and_sampling_seed_is_explicit():
    cfg = resolve_config(recipe(), runtime={"output_dir": "unused"}).scientific
    model = build_model(cfg["model"]).eval()
    schedule = build_schedule(cfg["diffusion"]["params"])
    x = torch.randn(2, 1, 16, 16)
    torch.manual_seed(0)
    clean = Sampler(model, schedule, cfg["diffusion"]["params"])(x)
    torch.manual_seed(0)
    noise = PatchResidual(model, schedule, cfg["diffusion"]["params"])(x)
    torch.testing.assert_close(noise, x - clean, rtol=0, atol=0)
    from seismic_special.ground_roll_ddpm.protocol import PROTOCOL

    assert PROTOCOL["diffusion"]["seed"] == 0 and PROTOCOL["diffusion"]["inference_steps"] == 20
    assert PROTOCOL["batch_size"] == 32 and PROTOCOL["normalization"]["scope"] == "gather"


@pytest.mark.parametrize("damage", ["structure", "label", "missing", "nan", "shape"])
def test_complete_patch_and_noise_label_boundary(damage):
    from seismic.data.loading import BatchRecord

    x = torch.ones(2, 1, 16, 16)
    valid = torch.ones_like(x, dtype=torch.bool)
    b = BatchRecord(
        {"input": x, "target": x.clone()},
        valid.clone(),
        {"input": valid.clone(), "target": valid.clone()},
        [],
        [],
    )
    if damage == "structure":
        b.structural[0, 0, 0, 0] = False
    elif damage == "label":
        b.label_validity["target"][0, 0, 0, 0] = False
    elif damage == "missing":
        del b.fields["target"]
    elif damage == "nan":
        b.fields["target"][0, 0, 0, 0] = float("nan")
    else:
        b.fields["target"] = x[:, :, :8]
    with pytest.raises(ValueError):
        validate_batch(b)


@pytest.mark.parametrize("damage", ["channels", "target", "restore", "stride", "width"])
def test_invalid_scientific_bindings_fail_before_execution(damage):
    c = recipe()
    if damage == "channels":
        c["model"]["params"]["in_channels"] = 2
    elif damage == "target":
        c["task"]["target_meaning"] = "clean"
    elif damage == "restore":
        c["inference"]["subtract_from_input"] = True
    elif damage == "stride":
        c["diffusion"]["params"]["use_ddim"] = False
    else:
        c["model"]["params"]["base_channels"] = 9
    with pytest.raises(ValueError):
        resolve_config(c, runtime={"output_dir": "unused"})


def paired(tmp_path, labeled=True):
    rng = np.random.default_rng(24)
    records = []
    for i in range(4 if labeled else 1):
        x = rng.normal(size=(24, 32)).astype("float32")
        fields = {"input": x}
        specs = {"input": FieldSpec(("trace", "time"), "observed")}
        if labeled:
            fields.update(target=x * 0.5, clean=x - x * 0.5)
            specs.update(
                target=FieldSpec(("trace", "time"), "noise"),
                clean=FieldSpec(("trace", "time"), "clean"),
            )
        records.append(GatherRecord(fields, specs, np.arange(24), {"dt_seconds": 0.002}))
    return write_dataset(tmp_path / ("pair.h5" if labeled else "external.h5"), records)


def test_complete_training_test_external_and_source_free_process(tmp_path):
    source = paired(tmp_path)
    c = recipe()
    c["data_pipeline"][0]["params"]["scope"] = "global"
    run = train(
        c, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    bound = load_checkpoint(run.artifacts["checkpoint"])
    row = bound["history"][0]
    assert bound["best_loss"] == row["validation_reconstruction"]["loss"]
    assert row["train"]["updates"] == 2 and set(row["train"]["terms"]) == {
        "signal.l1",
        "ground_roll.l1",
    }
    assert bound["pipeline_states"]["scale"]["population"]["partition"] == "train"
    for damage in ["container", "schedule", "model", "fit"]:
        bad = deepcopy(bound)
        if damage == "container":
            bad["format"] = "seismic-special-ddpm-checkpoint"
        elif damage == "schedule":
            bad["diffusion_state"]["betas"][0] += 1e-6
        elif damage == "model":
            bad["model"].pop(next(iter(bad["model"])))
        else:
            bad["pipeline_states"] = {}
        path = tmp_path / f"{damage}.pt"
        torch.save(bad, path)
        with pytest.raises((ValueError, RuntimeError)):
            load_checkpoint(path)
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        manifest=run.artifacts["split_manifest"],
        preparation="existing",
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (pred,) = read_predictions(tested.artifacts["predictions"])
    with GatherStore(source) as s:
        clean = s.read(pred.source_key).fields["clean"]
    metrics = json.loads(Path(tested.artifacts["metrics"]).read_text())
    assert (
        metrics["per_gather"][0]["values"]["mse"]
        == np.square(pred.prediction - clean.astype("float64")).mean()
    )
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        source=source.path,
        preparation="existing",
        runtime={"output_dir": str(tmp_path / "external_test")},
    )
    assert json.loads(Path(tested.artifacts["metrics"]).read_text())["selected_gathers"] == 4
    external = paired(tmp_path, False)
    Path(source.path).rename(tmp_path / "hidden.h5")
    local = predict(
        run.artifacts["checkpoint"], external.path, runtime={"output_dir": str(tmp_path / "local")}
    )
    check_special_results(tmp_path, run, tested, local)
    rt = tmp_path / "runtime.yaml"
    rt.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "process")}))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "seismic_special",
            "predict",
            "--method",
            "ground_roll_ddpm",
            "--checkpoint",
            run.artifacts["checkpoint"],
            "--source",
            external.path,
            "--runtime",
            str(rt),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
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


@pytest.mark.parametrize("method", ["mean_std", "minmax"])
def test_shifted_shared_normalization_restores_clean_difference(method):
    from dataclasses import replace
    from seismic.data.records import GatherKey
    from seismic.processing import Pipeline, plan_patches

    c = recipe()
    c["data_pipeline"][0]["params"].update(scope="gather", method=method)
    resolved = resolve_config(c, runtime={"output_dir": "unused"}).scientific
    pipe = Pipeline(resolved["data_pipeline"])
    rng = np.random.default_rng(4)
    x = (20 + rng.normal(size=(24, 32)) * 3).astype("float32")
    noise = (5 + rng.normal(size=x.shape)).astype("float32")
    r = GatherRecord(
        {"input": x, "target": noise},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise"),
        },
        np.arange(24),
        key=GatherKey("fixture", 1, 0),
    )
    external = replace(r, fields={"input": x}, specs={"input": r.specs["input"]})
    prepared = pipe.prepare_gather(r, stage="train")
    unlabeled = pipe.prepare_gather(external, stage="predict")
    for ref in plan_patches(r.key, x.shape, resolved["data_pipeline"][1]["params"]):
        a = pipe.prepare_sample(prepared, ref, stage="train")
        b = pipe.prepare_sample(unlabeled, ref, stage="predict")
        output = pipe.restore(
            a.fields["input"] - a.fields["target"], b, field="input", kind="residual"
        )
        expected = (x - noise)[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
        np.testing.assert_allclose(output, expected, rtol=1e-6, atol=3e-6)
    c["inference"]["kind"] = "signal"
    with pytest.raises(ValueError, match="offsets"):
        resolve_config(c, runtime={"output_dir": "unused"})


def test_generated_schema_import_template_and_existing_method_isolation():
    from seismic_special.ground_roll_ddpm.parameters import render
    from seismic.data.importers.schema import IMPORT_SCHEMA
    from seismic.core import resolve_parameters
    from seismic_special.ddpm.config import REGISTRY as single

    assert (ROOT / "src/seismic_special/ground_roll_ddpm/parameters.md").read_text() == render()
    resolve_parameters(
        IMPORT_SCHEMA,
        yaml.safe_load((ROOT / "configs/special/import_ground_roll_ddpm.yaml").read_text()),
        location="import",
    )
    with pytest.raises(ValueError):
        single.resolve("model", {"name": "ground_roll_ddpm", "params": {}})
    c = recipe()
    c["inference"]["kind"] = "signal"
    c["diffusion"]["params"]["ddim_eta"] = 1.5
    resolve_config(c, runtime={"output_dir": "unused"})
