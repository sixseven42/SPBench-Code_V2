"""Diffusion mathematics, strict state, complete supervision and isolated lifecycle."""

from copy import deepcopy
from hashlib import sha256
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
from seismic.data.records import GatherRecord, FieldSpec
from seismic.data.storage import write_dataset, GatherStore
from seismic.data.loading import BatchRecord
from seismic.outputs import read_predictions
from seismic_special.ddpm.config import resolve_config
from seismic_special.ddpm.models import ConditionalDDPMUNet, DDPMNoiseScheduler
from seismic_special.ddpm.sampling import build_schedule
from seismic_special.ddpm.lifecycle import validate_batch, noise_step
from seismic_special.ddpm.training import train, load_checkpoint
from seismic_special.ddpm.prediction import predict, evaluate_test

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def recipe():
    c = yaml.safe_load((ROOT / "configs/special/ddpm_random_noise.yaml").read_text())
    c["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    c["model"]["params"] = {"base_channels": 8, "channel_mults": [1, 2], "time_emb_dim": 16}
    c["diffusion"]["params"].update(num_timesteps=8, eval_sample_steps=2, inference_steps=3)
    c["data_pipeline"][-1]["params"] = {"size": [16, 16], "stride": [8, 8]}
    c["outputs"]["params"]["max_figures"] = 0
    return c


def legacy():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for retained diffusion mathematics")
    path = Path(root) / "model/common/ddpm.py"
    source = (
        path.read_text()
        .replace("from ..registry import register_model", "")
        .replace('@register_model("ddpm")', "")
    )
    ns = {"__name__": "diffusion_reference"}
    exec(compile(source, str(path), "exec"), ns)
    return ns


def equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            equal(a[k], b[k])
    else:
        assert a == b


@pytest.mark.parametrize("attention,blocks,shape", [(True, 1, (16, 24)), (False, 2, (17, 19))])
def test_old_new_state_forward_gradient_and_noise_update(attention, blocks, shape):
    old = legacy()
    params = dict(
        base_channels=8,
        channel_mults=[1, 2],
        time_emb_dim=16,
        num_res_blocks=blocks,
        use_attention=attention,
    )
    torch.manual_seed(9)
    a = old["ConditionalDDPMUNet"](**params)
    torch.manual_seed(9)
    b = ConditionalDDPMUNet(**params)
    equal(a.state_dict(), b.state_dict())
    x, y = [torch.randn(2, 1, *shape) for _ in range(2)]
    sched = [old["DDPMNoiseScheduler"](8), DDPMNoiseScheduler(8)]
    equal(sched[0].state_dict(), sched[1].state_dict())
    ops = [torch.optim.Adam(m.parameters(), lr=0.0001) for m in (a, b)]
    torch.manual_seed(42)
    t = torch.randint(0, 8, (2,))
    xt, eps = sched[0].add_noise(y, t)
    result = a(torch.cat([x, xt], 1), t)
    reference = torch.nn.functional.mse_loss(result, eps)
    reference.backward()
    torch.nn.utils.clip_grad_norm_(a.parameters(), 0.5)
    ops[0].step()
    state = torch.get_rng_state()
    torch.manual_seed(42)
    actual = noise_step(
        b, sched[1], x, y, {"name": "mse", "params": {}}, optimizer=ops[1], grad_clip=0.5
    )
    equal(state, torch.get_rng_state())
    torch.testing.assert_close(actual.objective, reference, rtol=1e-6, atol=1e-7)
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(p, q, rtol=2e-5, atol=2e-7)
    # Forward on identical weights is exactly the retained network.
    b.load_state_dict(a.state_dict(), strict=True)
    equal(a(torch.cat([x, xt], 1), t), b(torch.cat([x, xt], 1), t))


@pytest.mark.parametrize(
    "steps,ddim,eta",
    [(None, False, 0), (None, True, 0), (1, True, 0), (3, True, 0), (3, True, 1), (20, True, 0)],
)
def test_sampler_matches_corrected_legacy_and_rng(steps, ddim, eta):
    old = legacy()
    model = ConditionalDDPMUNet(base_channels=8, channel_mults=[1, 2], time_emb_dim=16).eval()
    x = torch.randn(2, 1, 8, 12)
    a = old["DDPMNoiseScheduler"](8)
    b = DDPMNoiseScheduler(8)
    torch.manual_seed(7)
    expected = a.sample_full(model, x, num_steps=steps, use_ddim=ddim, ddim_eta=eta)
    rng = torch.get_rng_state()
    torch.manual_seed(7)
    actual = b.sample_full(model, x, num_steps=steps, use_ddim=ddim, ddim_eta=eta)
    equal(expected, actual)
    equal(rng, torch.get_rng_state())


def test_ddim_last_step_recovers_predicted_x0_and_schedule_rejects_drift():
    class Fixed(torch.nn.Module):
        def forward(self, x, t):
            return torch.full_like(x[:, :1], 0.25)

    s = DDPMNoiseScheduler(8)
    xt = torch.randn(2, 1, 8, 8)
    result = s._sample_ddim_step(Fixed(), xt, xt, 7, -1, 0)
    expected = (xt - (1 - s._alphas_cumprod[7]).sqrt() * 0.25) / s._alphas_cumprod[7].sqrt()
    equal(result, expected)
    params = resolve_config(recipe(), runtime={"output_dir": "unused"}).scientific["diffusion"][
        "params"
    ]
    state = s.state_dict()
    build_schedule(params, state)
    for damage in ("missing", "value", "dtype"):
        bad = {k: v.clone() for k, v in state.items()}
        if damage == "missing":
            bad.pop("betas")
        elif damage == "value":
            bad["betas"][0] += 1e-6
        else:
            bad["betas"] = bad["betas"].double()
        with pytest.raises(ValueError, match="schedule"):
            build_schedule(params, bad)


@pytest.mark.parametrize("damage", ["structure", "label", "nan", "shape", "missing"])
def test_complete_supervision_boundary(damage):
    x = torch.ones(2, 1, 16, 16)
    b = BatchRecord(
        {"input": x, "target": x.clone()},
        torch.ones_like(x, dtype=torch.bool),
        {k: torch.ones_like(x, dtype=torch.bool) for k in ("input", "target")},
        (),
        (),
    )
    validate_batch(b)
    if damage == "structure":
        b.structural[..., 0, 0] = False
    elif damage == "label":
        b.label_validity["target"][..., 0, 0] = False
    elif damage == "nan":
        b.fields["target"][..., 0, 0] = float("nan")
    elif damage == "shape":
        b.fields["target"] = x[..., :-1]
    else:
        b.fields.pop("target")
    with pytest.raises(ValueError):
        validate_batch(b)


@pytest.mark.parametrize(
    "change",
    ["width", "channels", "schedule", "strided_ddpm", "auxiliary", "observed", "target", "resume"],
)
def test_config_rejects_invalid_combinations(change):
    cfg, rt = recipe(), {"output_dir": "unused"}
    if change == "width":
        cfg["model"]["params"]["base_channels"] = 10
    elif change == "channels":
        cfg["model"]["params"]["out_channels"] = 2
    elif change == "schedule":
        cfg["diffusion"]["params"]["beta_start"] = 1.0
    elif change == "strided_ddpm":
        cfg["diffusion"]["params"]["use_ddim"] = False
    elif change == "auxiliary":
        cfg["loss"] = {"name": "cfunet_mse_fourier", "params": {}}
    elif change == "observed":
        cfg["loss"] = {"name": "normalized_observed_l1", "params": {}}
    elif change == "target":
        cfg["task"]["target_meaning"] = "noise"
    else:
        rt["resume"] = "old.pt"
    with pytest.raises(ValueError):
        resolve_config(cfg, runtime=rt)


def test_isolated_schema_and_custom_task_loss_composition():
    from seismic.models import REGISTRY as ordinary
    from seismic.config.resolver import EXPERIMENT_SCHEMA

    before = (tuple(ordinary._entries), deepcopy(EXPERIMENT_SCHEMA))
    cfg = recipe()
    cfg["task"]["name"] = "custom_denoising"
    cfg["loss"] = {"name": "l1", "params": {}}
    a = resolve_config(cfg, runtime={"output_dir": "a"})
    b = resolve_config(a.scientific, runtime={"output_dir": "b"})
    assert a.config_id == b.config_id
    assert before == (tuple(ordinary._entries), EXPERIMENT_SCHEMA)


def source(tmp_path, labeled=True):
    rng = np.random.default_rng(3)
    rows = []
    for _ in range(4 if labeled else 1):
        name = "clean" if labeled else "input"
        value = rng.normal(size=(24, 24)).astype("float32")
        rows.append(
            GatherRecord(
                {name: value},
                {name: FieldSpec(("trace", "time"), "clean" if labeled else "observed")},
                np.arange(24),
                {"dt_seconds": 0.008},
                provenance={
                    "fields": {name: {"source_sha256": sha256(value.tobytes()).hexdigest()}}
                },
            )
        )
    return write_dataset(tmp_path / ("train_source.h5" if labeled else "external.h5"), rows)


def test_training_best_reconstruction_full_test_and_source_free_repeatable_predict(tmp_path):
    src = source(tmp_path)
    cfg = recipe()
    cfg["data_pipeline"][2]["params"]["scope"] = "global"
    run = train(
        cfg, runtime={"sources": {"prepared": src.path}, "output_dir": str(tmp_path / "train")}
    )
    bound = load_checkpoint(run.artifacts["checkpoint"])
    row = bound["history"][0]
    assert row["train"]["updates"] == 2 and row["validation_noise"]["updates"] == 0
    assert bound["best_loss"] == row["validation_reconstruction"]["loss"]
    assert row["validation_noise"]["domain"] == "diffusion_noise"
    assert row["validation_reconstruction"]["domain"] == "network_clean_reconstruction"
    assert bound["optimizer"]["state"] and bound["pipeline_states"]
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        preparation="synthetic",
        manifest=run.artifacts["split_manifest"],
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (pred,) = read_predictions(tested.artifacts["predictions"])
    assert pred.source_key.gather_id == 3 and pred.coverage.all()
    with GatherStore(src) as store:
        clean = store.read(pred.source_key).fields["clean"]
    metrics = json.loads(Path(tested.artifacts["metrics"]).read_text())
    assert (
        metrics["per_gather"][0]["values"]["mse"]
        == np.square(pred.prediction.astype("float64") - clean.astype("float64")).mean()
    )
    for damage in ("container", "schedule", "tensor", "fit"):
        bad = deepcopy(bound)
        if damage == "container":
            bad.pop("diffusion_state")
        elif damage == "schedule":
            bad["diffusion_state"]["betas"][0] += 1e-6
        elif damage == "tensor":
            bad["model"].pop(next(iter(bad["model"])))
        else:
            bad["pipeline_states"] = {}
        path = tmp_path / f"{damage}.pt"
        torch.save(bad, path)
        with pytest.raises((ValueError, RuntimeError)):
            load_checkpoint(path)
    external = source(tmp_path, False)
    Path(src.path).rename(tmp_path / "training_hidden.h5")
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
            "ddpm",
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
    other = json.loads(proc.stdout)
    assert json.loads(Path(other["artifacts"]["metrics"]).read_text())["status"] == "not_applicable"
    (a,) = read_predictions(local.artifacts["predictions"])
    (b,) = read_predictions(other["artifacts"]["predictions"])
    np.testing.assert_array_equal(a.prediction, b.prediction)


def test_schema_parameter_documentation():
    from seismic_special.ddpm.parameters import render

    assert (ROOT / "src/seismic_special/ddpm/parameters.md").read_text() == render()


def test_full_topology_state_and_forward_exact():
    old = legacy()
    torch.manual_seed(5)
    a = old["ConditionalDDPMUNet"]().eval()
    torch.manual_seed(5)
    b = ConditionalDDPMUNet().eval()
    equal(a.state_dict(), b.state_dict())
    assert len(b.state_dict()) == 142
    x, t = torch.randn(1, 2, 16, 24), torch.tensor([501])
    with torch.no_grad():
        equal(a(x, t), b(x, t))


def test_clean_only_patch_split_preparation(tmp_path):
    from seismic_special.data import prepare_split

    cfg = recipe()
    cfg["data_pipeline"][-1]["params"] = {"size": [12, 12], "stride": [12, 12]}
    cfg["data"]["split"] = {
        "unit": "patch",
        "assignment": "sequential",
        "ratios": [0.5, 0.25, 0.25],
    }
    cfg = resolve_config(cfg, runtime={"output_dir": "unused"}).scientific
    _, _, manifest, _ = prepare_split(cfg, source(tmp_path))
    assert [len(manifest.members[k]) for k in ("train", "validation", "test")] == [8, 4, 4]


def test_valid_linear_endpoints_and_requested_steps_are_not_artificially_restricted():
    cfg = recipe()
    cfg["diffusion"]["params"].update(beta_start=0.02, beta_end=0.001, inference_steps=20)
    resolved = resolve_config(cfg, runtime={"output_dir": "unused"})
    schedule = build_schedule(resolved.scientific["diffusion"]["params"])
    assert schedule.num_timesteps == 8
    assert schedule.state_dict()["betas"][0] > schedule.state_dict()["betas"][-1]
