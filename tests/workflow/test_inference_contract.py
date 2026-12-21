"""Output semantics, reconstruction order, missing picks, and independent execution."""

import ast
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Optional, Tuple

import numpy as np
import pytest
import torch

from seismic.api import train, predict, resolve_config
from seismic.data import GatherKey
from seismic.data.storage import write_dataset
from seismic.inference.interpretation import (
    resolve_interpretation,
    reconstruct,
    first_positive_pick,
)
from seismic.evaluation.components import resolve_evaluation, step_target_picks
from seismic.outputs import PredictionRecord, PredictionField, write_predictions, read_predictions
from seismic.processing import Pipeline, plan_patches
from seismic.training.runner import load_checkpoint
from seismic.models import build_model
from tests.helpers.experiments import experiment

from tests.helpers.first_break import make_record

ROOT = Path(__file__).resolve().parents[2]


def first_break_config(scope="gather"):
    cfg = experiment("unet", scope)
    cfg["task"] = {
        "name": "custom_pick_task",
        "target_meaning": "first_break_step_mask",
        "output_meaning": "first_break_probability",
    }
    for step in cfg["data_pipeline"]:
        if step["name"] == "normalize":
            step["params"]["apply_to"] = ["input"]
    cfg["loss"] = {"name": "bce_dice", "params": {}}
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "first_break",
            "params": {"input_domain": "logits", "threshold": 0.5},
        },
    }
    cfg["evaluation"] = {
        "name": "first_break_picks",
        "params": {
            "metrics": [
                "coverage",
                "hit_rate",
                "mae_conditional",
                "rmse_conditional",
                "mbe_conditional",
            ],
            "tolerances": [0, 1, 3],
        },
    }
    return cfg


def resolved(cfg):
    return resolve_config(cfg, runtime={"output_dir": "/tmp/unused-contract"}).scientific


def interpret(cfg, record, arrays=None):
    pipe = Pipeline(cfg["data_pipeline"])
    view = pipe.prepare_gather(record, stage="predict")
    refs = plan_patches(
        record.key, record.fields["input"].shape, pipe.steps[pipe.patch_index]["params"]
    )
    views = [pipe.prepare_sample(view, ref, stage="predict") for ref in refs]
    if arrays is None:
        arrays = np.stack([view.fields["input"] for view in views])
    component, params = resolve_interpretation(cfg["inference"])
    return reconstruct(record, [(arrays, views)], pipe, cfg, component.implementation(params))


def test_existing_config_identity_and_explicit_waveform_agree():
    cfg = experiment()
    assert (
        resolve_config(cfg, runtime={"output_dir": "/tmp/x"}).config_id
        == "7b345b4de9585990db83f8de080689f33851cfc1851afa5638898f3ccbb34544"
    )
    record = make_record()
    legacy = interpret(resolved(cfg), record)
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "waveform",
            "params": {"restore_field": "target", "kind": "signal"},
        },
    }
    explicit = interpret(resolved(cfg), record)
    np.testing.assert_array_equal(legacy.prediction, explicit.prediction)


def test_restore_field_must_be_declared_but_can_have_no_transforms():
    cfg = experiment()
    cfg["inference"]["restore_field"] = "targte"
    with pytest.raises(ValueError, match="restore_field.*targte"):
        resolved(cfg)
    cfg["data"]["roles"]["raw_signal"] = "signal"
    cfg["inference"]["restore_field"] = "raw_signal"
    cfg["data_pipeline"].pop(0)
    record = make_record()
    np.testing.assert_array_equal(
        interpret(resolved(cfg), record).prediction, record.fields["input"]
    )


@pytest.mark.parametrize("order", ["patch_then_merge", "merge_then_restore"])
def test_restore_requires_active_state_even_without_labels(order):
    cfg = experiment()
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "waveform",
            "params": {"restore_field": "target", "kind": "signal", "restore_order": order},
        },
    }
    cfg = resolved(cfg)
    pipe = Pipeline(cfg["data_pipeline"])
    record = make_record()
    gather = pipe.prepare_gather(record, stage="predict")
    refs = plan_patches(record.key, record.fields["input"].shape, pipe.patch_params)
    views = [pipe.prepare_sample(gather, ref, stage="predict") for ref in refs]
    assert "target" not in views[0].fields
    del views[0].states["scale"]
    component, params = resolve_interpretation(cfg["inference"])
    arrays = np.stack([v.fields["input"] for v in views])
    with pytest.raises(ValueError, match="scale.*state"):
        reconstruct(record, [(arrays, views)], pipe, cfg, component.implementation(params))


@pytest.mark.parametrize("method", ["max_abs", "minmax", "mean_std", "pan2020_symmetric"])
@pytest.mark.parametrize("kind", ["signal", "residual", "direct_noise"])
def test_shared_gather_inverse_after_merge(method, kind):
    cfg = experiment()
    cfg["data_pipeline"][0]["params"]["method"] = method
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {"name": "waveform", "params": {"restore_field": "input", "kind": kind}},
    }
    record = make_record(n=19)
    a = interpret(resolved(cfg), record)
    cfg["inference"]["interpretation"]["params"]["restore_order"] = "merge_then_restore"
    b = interpret(resolved(cfg), record)
    # Float32 inverse-before-merge versus float64 accumulator-before-inverse.
    np.testing.assert_allclose(a.prediction, b.prediction, rtol=2e-6, atol=5e-7)
    if kind != "residual":
        np.testing.assert_allclose(b.prediction, record.fields["input"], rtol=2e-6, atol=5e-7)


def test_patch_inverse_after_merge_rejected():
    cfg = experiment(scope="patch")
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "waveform",
            "params": {
                "restore_field": "target",
                "kind": "signal",
                "restore_order": "merge_then_restore",
            },
        },
    }
    with pytest.raises(ValueError, match="shared normalization"):
        resolved(cfg)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda c: c["inference"].update(kind="signal"), "not both"),
        (lambda c: c["inference"]["interpretation"]["params"].pop("threshold"), "threshold"),
        (lambda c: c["inference"]["interpretation"]["params"].update(threshold=1.1), "threshold"),
        (
            lambda c: c["data_pipeline"][0]["params"].update(apply_to=["input", "target"]),
            "amplitude",
        ),
        (lambda c: c.update(evaluation={}), "original-amplitude"),
        (lambda c: c["evaluation"]["params"].update(tolerances=[]), "tolerances"),
    ],
)
def test_invalid_compositions_fail_before_execution(mutation, match):
    cfg = first_break_config()
    mutation(cfg)
    with pytest.raises(ValueError, match=match):
        resolved(cfg)


def test_sigmoid_before_merge_padding_and_no_amplitude_inverse():
    cfg = first_break_config()
    cfg["data_pipeline"] = [
        {"id": "patch", "name": "patchify", "params": {"size": [2, 4], "stride": [2, 2]}}
    ]
    cfg = resolved(cfg)
    record = make_record(n=1, width=6)
    # Two patches, overlap at time 2/3. Padding must not contribute.
    arrays = np.array(
        [[[0, 0, -2, -2], [np.nan] * 4], [[1, 1, -4, -4], [np.nan] * 4]], dtype=np.float32
    )
    output = interpret(cfg, record, arrays)
    p = torch.sigmoid(torch.tensor([-2.0, 1.0, -4.0])).numpy()
    np.testing.assert_array_equal(
        output.prediction,
        np.array([[0.5, 0.5, (p[0] + p[1]) / 2, (p[0] + p[1]) / 2, p[2], p[2]]], dtype=np.float32),
    )
    assert output.additional["pick_sample"].values[0] == 0
    assert output.additional["pick_time_seconds"].values[0] == 0.1
    arrays[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        interpret(cfg, record, arrays)


def test_probability_input_and_missing_pick_roundtrip(tmp_path):
    cfg = first_break_config()
    cfg["inference"]["interpretation"]["params"]["input_domain"] = "probability"
    cfg["data_pipeline"] = [
        {"id": "patch", "name": "patchify", "params": {"size": [3, 4], "stride": [3, 4]}}
    ]
    cfg = resolved(cfg)
    record = make_record(n=3, width=4)
    values = np.array(
        [[[0.1, 0.5, 0.8, 0.9], [0.2, 0.4, 0.3, 0.2], [0.9, 0.2, 0.7, 0.1]]], dtype=np.float32
    )
    output = interpret(cfg, record, values)
    np.testing.assert_array_equal(output.additional["pick_sample"].values, [1, np.nan, 0])
    assert output.coverage.all()
    np.testing.assert_array_equal(
        output.additional["pick_sample"].prediction_valid, [True, False, True]
    )
    path = write_predictions(tmp_path / "p.h5", [output], run={"id": "test"})
    restored = next(read_predictions(path))
    for name in output.additional:
        np.testing.assert_array_equal(
            restored.additional[name].values, output.additional[name].values
        )
        np.testing.assert_array_equal(
            restored.additional[name].prediction_valid, output.additional[name].prediction_valid
        )
        assert restored.additional[name].domain == output.additional[name].domain
    np.testing.assert_array_equal(restored.source_indices, [0, 3, 6])
    values[0, 0, 0] = 1.1
    with pytest.raises(ValueError, match="in \\[0,1\\]"):
        interpret(cfg, record, values)
    values[0, 0, 0] = 0.1
    record.sampling = {"dt_seconds": 0.004}
    assert not interpret(cfg, record, values).additional["pick_time_seconds"].prediction_valid.any()


def test_missing_coverage_rejected_and_invalid_output_not_published(tmp_path):
    with pytest.raises(ValueError, match="complete time"):
        first_positive_pick(np.ones((1, 2)), np.array([[True, False]]), threshold=0.5)
    output = interpret(resolved(first_break_config()), make_record())
    output.additional["pick_sample"].prediction_valid[:] = True
    output.additional["pick_sample"].coverage[:] = False
    with pytest.raises(ValueError, match="outside coverage"):
        write_predictions(tmp_path / "bad.h5", [output], run={})
    assert not (tmp_path / "bad.h5").exists()


def test_step_labels_and_pooled_missing_denominators():
    target = np.array(
        [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, np.nan, 1]], dtype=np.float32
    )
    valid = np.ones(target.shape, dtype=bool)
    valid[3, 2] = False
    picks, supervised, excluded = step_target_picks(target, valid)
    np.testing.assert_array_equal(picks, [1, 2, np.nan, np.nan])
    assert excluded == {"incomplete_label_traces": 1, "no_arrival_label_traces": 1}
    cfg = resolved(first_break_config())
    component, params = resolve_evaluation(cfg["evaluation"])
    evaluator = component.implementation(params)
    record = make_record(n=4, width=4)
    record.fields["target"] = target
    record.validity["target"] = valid
    output = PredictionRecord(
        record.key,
        record.source_indices,
        np.zeros((4, 4)),
        "first_break_probability",
        "probability",
        np.ones((4, 4), bool),
        np.ones((4, 4), bool),
        {},
        {},
        {
            "pick_sample": PredictionField(
                np.array([2.0, np.nan, 0.0, 0.0]),
                "first_break_pick",
                "sample_index",
                ("trace",),
                np.ones(4, bool),
                np.array([True, False, True, True]),
            )
        },
    )
    row = evaluator.evaluate(output, record, cfg)
    assert row["values"] == {
        "coverage": 0.5,
        "hit_rate_at_0_samples": 0,
        "hit_rate_at_1_samples": 0.5,
        "hit_rate_at_3_samples": 0.5,
        "mae_conditional": 1,
        "rmse_conditional": 1,
        "mbe_conditional": 1,
    }
    output.additional["pick_sample"].prediction_valid[:] = False
    row2 = evaluator.evaluate(output, record, cfg)
    assert row2["values"]["coverage"] == 0
    assert row2["values"]["mae_conditional"] is None
    # A third gather has only one supervised trace; pooling differs from gather mean.
    record.validity["target"][1, :] = False
    row3 = evaluator.evaluate(output, record, cfg)
    aggregate = evaluator.aggregate([row, row2, row3])
    assert aggregate["supervised_traces"] == 5
    assert aggregate["values"]["coverage"] == 0.2
    assert aggregate["values"]["hit_rate_at_1_samples"] == 0.2
    with pytest.raises(ValueError, match="nondecreasing"):
        step_target_picks(np.array([[0, 1, 0]], dtype=float))
    with pytest.raises(ValueError, match="binary"):
        step_target_picks(np.array([[0, -1, 1]], dtype=float))
    _, valid_none, counts = step_target_picks(np.zeros((1, 4)))
    assert not valid_none.any() and counts["no_arrival_label_traces"] == 1


@pytest.mark.parametrize("scope", ["gather", "global", "patch"])
def test_first_break_train_reload_input_only_process(tmp_path, scope):
    cfg = first_break_config(scope)
    records = [make_record(n=n) for n in (3, 9, 5, 19)]
    source = write_dataset(tmp_path / "train.h5", records)
    result = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    torch.manual_seed(cfg["experiment"]["seed"])
    initial = build_model(cfg["model"]).state_dict()
    assert any(not torch.equal(initial[k], v) for k, v in checkpoint["model"].items())
    paired = write_dataset(tmp_path / "paired.h5", records)
    external = write_dataset(
        tmp_path / "external.h5",
        [
            replace(r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]})
            for r in records
        ],
    )
    Path(source.path).rename(tmp_path / "hidden_train.h5")
    a = predict(
        result.artifacts["checkpoint"], paired, runtime={"output_dir": str(tmp_path / "paired_out")}
    )
    # Real separate-process API invocation, forbidding fit and loss execution.
    code = """
import sys, json
from dataclasses import asdict
from seismic.api import predict
from seismic.processing import Pipeline
import seismic.training.supervised as supervised
def fail(*a,**kw): raise AssertionError('prediction called training fit/loss')
Pipeline.fit = fail
supervised.run_epoch = fail
from seismic.training._contracts import LossDefinition
LossDefinition.__call__ = fail
result = predict(sys.argv[1], sys.argv[2], runtime={'output_dir':sys.argv[3]})
print(json.dumps(asdict(result)))
"""
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            result.artifacts["checkpoint"],
            external.path,
            str(tmp_path / "external_out"),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    b = json.loads(run.stdout)
    assert b["artifacts"]["metrics_status"] == "not_applicable"
    assert a.artifacts["metrics_status"] == "available"
    metrics = json.loads(Path(a.artifacts["metrics"]).read_text())
    assert (
        metrics["summary"]["supervised_traces"] == 33
    )  # last three of 19 traces have no arrival in 18 samples
    for left, right in zip(
        read_predictions(a.artifacts["predictions"]),
        read_predictions(b["artifacts"]["predictions"]),
    ):
        np.testing.assert_array_equal(left.prediction, right.prediction)
        np.testing.assert_array_equal(
            left.additional["pick_sample"].values, right.additional["pick_sample"].values
        )
    assert Path(b["artifacts"]["figures"][0]).stat().st_size > 1000


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"), reason="old source not configured"
)
def test_first_pick_matches_retained_numerical_function():
    path = Path(os.environ["SEISMIC_REFERENCE_ROOT"]) / "tools/preprocessing.py"
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "first_pick_from_mask"
    )
    namespace = {"np": np, "Optional": Optional, "Tuple": Tuple}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    p = np.random.default_rng(17).random((7, 15)).astype(np.float32)
    p[0] = 0
    p[1] = 0.5
    for threshold in (0, 0.5, 1):
        expected, valid = namespace["first_pick_from_mask"](p, threshold)
        actual, actual_valid = first_positive_pick(
            p, np.ones_like(p, dtype=bool), threshold=threshold
        )
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_valid, valid)


@pytest.mark.parametrize("scope,gain", [("trace", False), ("gather", True)])
def test_merge_then_restore_trace_and_time_states(scope, gain):
    cfg = experiment()
    cfg["data_pipeline"][0]["params"]["scope"] = scope
    if gain:
        cfg["data_pipeline"].insert(
            0,
            {
                "id": "gain",
                "name": "spherical_gain",
                "params": {"power": 1, "apply_to": ["input", "target"]},
            },
        )
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "waveform",
            "params": {
                "restore_field": "input",
                "kind": "signal",
                "restore_order": "merge_then_restore",
            },
        },
    }
    record = make_record(n=19)
    output = interpret(resolved(cfg), record)
    np.testing.assert_allclose(output.prediction, record.fields["input"], rtol=2e-6, atol=5e-7)


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"), reason="old source not configured"
)
def test_probability_reconstruction_matches_retained_segment_kernel():
    import importlib.util
    import types
    from typing import Any

    root = Path(os.environ["SEISMIC_REFERENCE_ROOT"])
    package = types.ModuleType("_inference_reference")
    package.__path__ = [str(root / "tools")]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        package.__name__ + ".patching", root / "tools/patching.py"
    )
    patching = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patching)
    path = root / "engine/pipelines/first_break_inference.py"
    tree = ast.parse(path.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_run_inference_on_segment", "_first_break_logits"}
    ]
    namespace = {
        "np": np,
        "torch": torch,
        "Any": Any,
        "sliding_window_view": np.lib.stride_tricks.sliding_window_view,
        "_gen_uniform_starts": patching._gen_uniform_starts,
        "unpatchify_uniform": patching.unpatchify_uniform,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)

    # Local patch position changes predictions: averaging order is observable.
    class PositionModel(torch.nn.Module):
        def forward(self, x):
            return x + torch.arange(x.shape[-1], dtype=x.dtype).reshape(1, 1, 1, -1) / 3

    model = PositionModel()
    cfg = first_break_config()
    cfg["data_pipeline"] = [
        {"id": "windows", "name": "patchify", "params": {"size": [4, 8], "stride": [2, 4]}}
    ]
    cfg = resolved(cfg)
    from seismic.data.loading import collate_samples
    from seismic.inference.waveform import forward_patch_batches

    for count in (1, 7):
        record = make_record(n=count, width=18)
        pipe = Pipeline(cfg["data_pipeline"])
        gather = pipe.prepare_gather(record, stage="predict")
        refs = plan_patches(record.key, record.fields["input"].shape, pipe.patch_params)
        batch = collate_samples([pipe.prepare_sample(gather, ref, stage="predict") for ref in refs])
        component, params = resolve_interpretation(cfg["inference"])
        actual = reconstruct(
            record,
            forward_patch_batches(model, [batch], cfg, torch.device("cpu")),
            pipe,
            cfg,
            component.implementation(params),
        )
        expected = namespace["_run_inference_on_segment"](
            record.fields["input"], model, torch.device("cpu"), 4, 8, 2, 4, 64
        )
        np.testing.assert_array_equal(actual.prediction, expected)


def test_new_public_configuration_cli(tmp_path):
    import yaml

    source = write_dataset(tmp_path / "data.h5", [make_record(n=n) for n in (3, 9, 5, 19)])
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        yaml.safe_dump(
            {"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
        )
    )
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train.py"),
            str(ROOT / "tests/fixtures/configs/first_break/smoke_unet.yaml"),
            "--runtime",
            str(runtime),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    checkpoint = json.loads(run.stdout)["artifacts"]["checkpoint"]
    runtime.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "predict")}))
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/infer.py"),
            checkpoint,
            source.path,
            "--runtime",
            str(runtime),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["artifacts"]["metrics_status"] == "available"


def test_mixed_sampling_and_multiple_sources_roundtrip(tmp_path):
    cfg = resolved(first_break_config())
    known = make_record()
    unknown = replace(make_record(n=5), key=GatherKey("other_source", 1, 0), sampling={})
    outputs = [interpret(cfg, record) for record in (known, unknown)]
    path = write_predictions(tmp_path / "mixed.h5", outputs, run={"sources": ["one", "two"]})
    records = list(read_predictions(path))
    assert records[0].source_key.file_id != records[1].source_key.file_id
    assert records[0].source_key.gather_id == records[1].source_key.gather_id == 0
    assert records[0].additional["pick_time_seconds"].prediction_valid.any()
    assert not records[1].additional["pick_time_seconds"].prediction_valid.any()
    assert np.isnan(records[1].additional["pick_time_seconds"].values).all()
    assert records[1].additional["pick_sample"].coverage.all()


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"), reason="old source not configured"
)
def test_corrected_pick_metric_formulas_match_old():
    path = Path(os.environ["SEISMIC_REFERENCE_ROOT"]) / "engine/evaluation/first_break.py"
    tree = ast.parse(path.read_text())
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes += [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"metric_value_key", "_metric_values"}
    ]
    namespace = {"np": np}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"
        ),
        namespace,
    )
    cfg = resolved(first_break_config())
    component, params = resolve_evaluation(cfg["evaluation"])
    evaluator = component.implementation(params)
    metrics = [
        {"name": "first_break_" + name, "params": {}}
        for name in ("coverage", "mae_conditional", "rmse_conditional", "mbe_conditional")
    ]
    metrics += [
        {"name": "first_break_hit_rate", "params": {"tolerance_samples": t}}
        for t in params["tolerances"]
    ]
    for total, produced in ((0, 0), (5, 0), (5, 2)):
        stats = {
            "supervised_traces": total,
            "produced_picks": produced,
            "absolute_error_sum": 4 if produced else 0,
            "squared_error_sum": 10 if produced else 0,
            "signed_error_sum": -2 if produced else 0,
            "hit_counts": {
                f"hit_rate_at_{t}_samples": int(produced > 0 and t >= 1)
                for t in params["tolerances"]
            },
        }
        old = namespace["_metric_values"](
            metrics,
            supervised_count=total,
            predicted_count=produced,
            absolute_error_sum=stats["absolute_error_sum"],
            squared_error_sum=stats["squared_error_sum"],
            signed_error_sum=stats["signed_error_sum"],
            hit_counts={
                t: stats["hit_counts"][f"hit_rate_at_{t}_samples"] for t in params["tolerances"]
            },
        )
        actual = evaluator.values(stats)
        for key, value in actual.items():
            assert value == old[key + "_samples" if key.endswith("conditional") else key]


@pytest.mark.parametrize("after_patch", [False, True])
def test_global_merge_first_checkpoint_state(after_patch, tmp_path):
    from tests.helpers.data import data

    cfg = experiment("dncnn", "global")
    if after_patch:
        cfg["data_pipeline"].reverse()
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "waveform",
            "params": {
                "restore_field": "target",
                "kind": "signal",
                "restore_order": "merge_then_restore",
            },
        },
    }
    source = data(tmp_path)
    result = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    external = data(tmp_path, "external", False)
    Path(source.path).rename(tmp_path / "hidden.h5")
    output = predict(
        result.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert output.artifacts["metrics_status"] == "not_applicable"
    records = list(read_predictions(output.artifacts["predictions"]))
    assert len(records) == 4 and all(record.coverage.all() for record in records)
    assert all(np.isfinite(record.prediction).all() for record in records)


def stage_specific_waveform_config(transform, *, local=True):
    cfg = experiment(scope="patch" if local else "gather")
    scale = next(s for s in cfg["data_pipeline"] if s["name"] == "normalize")
    scale["stages"] = ["test"]
    if transform == "gain":
        scale.update(name="spherical_gain", params={"apply_to": ["input", "target"], "power": 1.0})
    cfg["inference"] = {
        "batch_size": 2,
        "interpretation": {
            "name": "waveform",
            "params": {
                "restore_field": "target",
                "kind": "signal",
                "restore_order": "merge_then_restore",
            },
        },
    }
    cfg["outputs"]["params"]["max_figures"] = 0
    return cfg


@pytest.mark.parametrize("transform", ["normalize", "gain"])
def test_test_only_local_inverse_rejected_at_validation_and_reconstruction(transform):
    cfg = resolved(stage_specific_waveform_config(transform))
    pipe = Pipeline(cfg["data_pipeline"])
    component, params = resolve_interpretation(cfg["inference"])
    interpretation = component.implementation(params)
    # Default config/predict remains legal: the local transform does not execute there.
    interpretation.validate(pipe, cfg)
    with pytest.raises(ValueError, match="patch_then_merge"):
        interpretation.validate(pipe, cfg, stage="test")
    x = np.arange(1, 19 * 18 + 1, dtype=np.float32).reshape(19, 18)
    record = make_record(n=19)
    record = replace(record, fields={"input": x, "target": x.copy()})
    view, _ = pipe.prepare_test_gather(record)
    refs = plan_patches(record.key, x.shape, pipe.steps[pipe.patch_index]["params"])
    views = [pipe.prepare_sample(view, ref, stage="test") for ref in refs]
    arrays = np.stack([v.fields["target"] for v in views])
    # Bypassing runner preflight must not reproduce the previously silent amplitude error.
    with pytest.raises(ValueError, match="patch_then_merge"):
        reconstruct(record, [(arrays, views)], pipe, cfg, interpretation)
    params = {**params, "restore_order": "patch_then_merge"}
    corrected = component.implementation(params)
    corrected.validate(pipe, cfg, stage="test")
    prediction = reconstruct(record, [(arrays, views)], pipe, cfg, corrected)
    np.testing.assert_allclose(prediction.prediction, x, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("transform", ["normalize", "gain"])
@pytest.mark.parametrize("stage", ["predict", "test"])
def test_test_only_shared_inverse_allows_merge_first(transform, stage):
    cfg = resolved(stage_specific_waveform_config(transform, local=False))
    pipe = Pipeline(cfg["data_pipeline"])
    component, params = resolve_interpretation(cfg["inference"])
    interpretation = component.implementation(params)
    interpretation.validate(pipe, cfg, stage=stage)
    record = make_record(n=19)
    record = replace(
        record, fields={"input": record.fields["input"], "target": record.fields["input"].copy()}
    )
    view = pipe.prepare_gather(record, stage=stage)
    refs = plan_patches(
        record.key, record.fields["input"].shape, pipe.steps[pipe.patch_index]["params"]
    )
    views = [pipe.prepare_sample(view, ref, stage=stage) for ref in refs]
    # Input and target share the same state; predict intentionally projects target away.
    arrays = np.stack([v.fields["input"] for v in views])
    prediction = reconstruct(record, [(arrays, views)], pipe, cfg, interpretation)
    np.testing.assert_allclose(prediction.prediction, record.fields["input"], rtol=2e-6, atol=5e-7)


@pytest.mark.parametrize("transform", ["normalize", "gain"])
def test_runner_validates_actual_test_stage_before_forward(tmp_path, monkeypatch, transform):
    from seismic.api import evaluate_test
    from seismic.inference import runner
    from tests.helpers.data import data

    source = data(tmp_path)
    cfg = stage_specific_waveform_config(transform)
    trained = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = trained.artifacts["checkpoint"]
    plain = predict(checkpoint, source, runtime={"output_dir": str(tmp_path / "predict")})
    existing = evaluate_test(
        checkpoint,
        preparation="existing",
        source=source,
        runtime={"output_dir": str(tmp_path / "existing")},
    )
    for a, b in zip(
        read_predictions(plain.artifacts["predictions"]),
        read_predictions(existing.artifacts["predictions"]),
    ):
        np.testing.assert_array_equal(a.prediction, b.prediction)
    monkeypatch.setattr(
        runner,
        "forward_patch_batches",
        lambda *a, **kw: pytest.fail("Invalid restoration must fail before forward"),
    )
    with pytest.raises(ValueError, match="patch_then_merge"):
        evaluate_test(
            checkpoint,
            preparation="synthetic",
            manifest=trained.artifacts["split_manifest"],
            runtime={"output_dir": str(tmp_path / "invalid")},
        )
    assert not (tmp_path / "invalid").exists()
