"""E02: paired subtraction before/after shared normalization and output restoration."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset, train, predict, resolve_config
from seismic.data import FieldSpec, GatherKey, GatherRecord
from seismic.data.split import SplitManifest
from seismic.data.storage import write_dataset
from seismic.processing import Pipeline, OverlapAccumulator
from seismic.processing.pipeline import TargetTransform
from seismic.outputs import read_predictions
from seismic.training.runner import load_checkpoint
from tests.helpers.normalization import MemoryReader, whole, expected_stats, formula, close
from tests.helpers.experiments import experiment

CASES = [("global", "mean_std"), ("gather", "mean_std"), ("patch", "max_abs")]


def recipe(scope, method, after, size=(16, 16), stride=(8, 8)):
    target = {
        "id": "make_target",
        "name": "target",
        "stages": ["train", "validation", "test"],
        "params": {"source": "reference", "input": "input", "output": "target", "kind": "residual"},
    }
    scale = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "scope": scope,
            "method": method,
            "state_source": "input",
            "apply_to": ["input", "reference"] if after else ["input", "target"],
        },
    }
    patch = {
        "id": "windows",
        "name": "patchify",
        "params": {"size": list(size), "stride": list(stride)},
    }
    ordered = [scale, target] if after else [target, scale]
    return [patch, *ordered] if scope == "patch" else [*ordered, patch]


def recovery(after, direction):
    return {
        "restore_field": "input" if after else "target",
        "kind": "residual" if after else "direct_noise" if direction == "noise" else "signal",
    }


def pair(x, reference, direction, key=None, valid=None):
    return GatherRecord(
        {"input": x, "reference": reference},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "reference": FieldSpec(
                ("trace", "time"), "clean" if direction == "noise" else "noise", related_to="input"
            ),
        },
        np.arange(x.shape[0]),
        validity={} if valid is None else {"reference": valid},
        key=key,
    )


def audit(records, scope, method, after, direction, size=(16, 16), stride=(8, 8)):
    manifest = SplitManifest(
        (), {p: (whole(r),) for p, r in zip(("train", "validation", "test"), records)}, {}, False
    )
    pipeline = Pipeline(recipe(scope, method, after, size, stride))
    states = pipeline.fit(manifest, MemoryReader(records))
    if scope == "global":
        changed = deepcopy(records)
        for i, r in enumerate(changed):
            r.fields["reference"][:] = 1234567
            if i:
                r.fields["input"][:] = np.nan
        assert (
            pipeline.fit(manifest, MemoryReader(changed))["scale"].to_dict()
            == states["scale"].to_dict()
        )
    stats_global = expected_stats(records[0].fields["input"], method)
    expanded = pipeline.expand_manifest(manifest)
    restore = recovery(after, direction)
    count = 0
    max_error = 0.0
    for stage, r in zip(("train", "validation", "test"), records):
        x, z = r.fields["input"], r.fields["reference"]
        valid = r.validity.get("reference", np.ones_like(x, dtype=bool))
        desired = x.astype(np.float64) - z.astype(np.float64)
        prepared = pipeline.prepare_gather(r, stage=stage, states=states)
        external = replace(r, fields={"input": x}, specs={"input": r.specs["input"]}, validity={})
        unlabeled = pipeline.prepare_gather(external, stage="predict", states=states)
        fusion = OverlapAccumulator(r.key, x.shape)
        for ref in expanded.members[stage]:
            view = pipeline.prepare_sample(prepared, ref, stage=stage, states=states)
            pred = pipeline.prepare_sample(unlabeled, ref, stage="predict", states=states)
            np.testing.assert_array_equal(view.fields["input"], pred.fields["input"])
            assert set(pred.fields) == {"input"}
            sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            h, w = view.real_shape
            eligible = valid[sl]
            np.testing.assert_array_equal(
                view.validity.get("target", view.structural)[:h, :w], eligible
            )
            stats = (
                stats_global
                if scope == "global"
                else expected_stats(x[sl] if scope == "patch" else x, method)
            )
            expected = (
                formula(x[sl], stats, method) - formula(z[sl], stats, method)
                if after
                else formula(desired[sl], stats, method)
            )
            close(view.fields["target"][:h, :w][eligible], expected[eligible], x.dtype)
            # Use the input-only prediction view to recover a perfect network target:
            # reconstruction must not depend on target construction at inference.
            restored = pipeline.restore(
                view.fields["target"], pred, field=restore["restore_field"], kind=restore["kind"]
            )
            mask = view.structural & view.validity.get("target", True)
            fusion.add(restored, ref, prediction_valid=mask)
            close(restored[:h, :w][eligible], desired[sl][eligible], x.dtype)
            count += 1
        actual, coverage, _ = fusion.finish()
        np.testing.assert_array_equal(coverage, valid)
        close(actual[valid], desired[valid], x.dtype)
        if direction == "noise":
            close((x - actual)[valid], z[valid], x.dtype)
        max_error = max(max_error, float(np.abs(actual[valid] - desired[valid]).max()))
    return dict(
        status="passed",
        scope=scope,
        method=method,
        after_normalization=after,
        direction=direction,
        patches=count,
        max_restore_abs_error=max_error,
        pipeline=pipeline.steps,
        recovery=restore,
    )


@pytest.mark.parametrize("scope,method", CASES)
@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("direction", ["noise", "clean"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_e02_target_and_input_only_restoration(scope, method, after, direction, dtype):
    rng = np.random.default_rng(77)
    records = []
    for i, shape in enumerate([(9, 19), (18, 20), (3, 17)]):
        x = rng.normal(10, 3, shape).astype(dtype)
        z = rng.normal(2, 1, shape).astype(dtype)
        t, u = np.indices(shape)
        valid = (t + u) % 7 != 0
        z[~valid] = np.nan
        records.append(pair(x, z, direction, GatherKey("e02", 1, i), valid))
    audit(records, scope, method, after, direction)


@pytest.mark.parametrize("method", ["max_abs", "mean_std", "minmax", "pan2020_symmetric"])
@pytest.mark.parametrize("after", [False, True])
def test_e02_hand_calculated_affine_offset(method, after):
    x = np.array([[2.0, 4.0, 6.0, 8.0]])
    z = np.array([[1.0, 1.0, 1.0, 1.0]])
    r = pair(x, z, "noise", GatherKey("hand", 1, 0))
    pipeline = Pipeline(recipe("gather", method, after, size=(2, 4), stride=(2, 4)))
    from seismic.processing import plan_patches

    ref = plan_patches(r.key, x.shape, {"size": [2, 4], "stride": [2, 4]})[0]
    view = pipeline.prepare_sample(pipeline.prepare_gather(r, stage="train"), ref, stage="train")
    difference = np.array([1.0, 3.0, 5.0, 7.0])
    # T(v)=a*v+b, with independently enumerated statistics for [2,4,6,8].
    a, b = {
        "max_abs": (1 / 8, 0),
        "mean_std": (1 / np.sqrt(5), -5 / np.sqrt(5)),
        "minmax": (1 / 6, -2 / 6),
        "pan2020_symmetric": (1 / 16, 0.5),
    }[method]
    expected = a * difference + (0 if after else b)
    np.testing.assert_allclose(view.fields["target"][0], expected, rtol=1e-14, atol=1e-14)
    restore = recovery(after, "noise")
    actual = pipeline.restore(
        view.fields["target"], view, field=restore["restore_field"], kind=restore["kind"]
    )
    np.testing.assert_allclose(actual[0], difference, rtol=1e-14, atol=1e-14)
    if b:
        wrong = pipeline.restore(
            view.fields["target"],
            view,
            field=restore["restore_field"],
            kind="signal" if after else "residual",
        )
        assert not np.allclose(wrong[0], difference)


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("direction", ["noise", "clean"])
def test_e02_train_predict_without_reference(tmp_path, monkeypatch, after, direction):
    rng = np.random.default_rng(4)
    records = [
        pair(
            rng.normal(5, 2, (9, 19)).astype("float32"),
            rng.normal(1, 0.2, (9, 19)).astype("float32"),
            direction,
        )
        for _ in range(4)
    ]
    source = write_dataset(tmp_path / "paired.h5", records)
    cfg = experiment("unet", "gather")
    cfg["data"]["roles"] = {"input": "input", "reference": "reference"}
    cfg["data_pipeline"] = recipe("gather", "mean_std", after)
    cfg["task"].update(target_meaning=direction, output_meaning="clean")
    cfg["inference"].update(**recovery(after, direction), subtract_from_input=direction == "noise")
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    run = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    assert load_checkpoint(run.artifacts["checkpoint"])["history"][0]["train"]["updates"] == 1
    r = records[0]
    external = replace(r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]})
    dest = write_dataset(tmp_path / "external.h5", [external])
    Path(source.path).rename(tmp_path / "training-unavailable.h5")

    def no_target(*args, **kwargs):
        pytest.fail("Independent prediction must not construct targets")

    # Substitute a known constant network prediction after checking actual training.
    # This independently verifies runner recovery/subtraction, not model quality.
    import seismic.inference.runner as runner

    def zero_forward(model, batches, config, device):
        for batch in batches:
            yield np.zeros((len(batch.views), 16, 16), dtype="float32"), batch.views

    with monkeypatch.context() as guard:
        guard.setattr(TargetTransform, "apply", no_target)
        actual = predict(
            run.artifacts["checkpoint"], dest, runtime={"output_dir": str(tmp_path / "actual")}
        )
        assert np.isfinite(next(read_predictions(actual.artifacts["predictions"])).prediction).all()
        guard.setattr(runner, "forward_patch_batches", zero_forward)
        result = predict(
            run.artifacts["checkpoint"], dest, runtime={"output_dir": str(tmp_path / "oracle")}
        )
    prediction = next(read_predictions(result.artifacts["predictions"]))
    restored_zero = 0.0 if after else float(r.fields["input"].mean())
    expected = (
        r.fields["input"].astype(float) - restored_zero
        if direction == "noise"
        else np.full((9, 19), restored_zero)
    )
    close(prediction.prediction, expected, np.float32)
    assert prediction.coverage.all() and result.artifacts["metrics_status"] == "not_applicable"


def test_e02_residual_chain_limit_remains_actionable(tmp_path):
    cfg = experiment()
    cfg["data_pipeline"] = recipe("gather", "mean_std", False)
    cfg["inference"]["kind"] = "residual"
    with pytest.raises(ValueError, match="per-step affine output lineage"):
        resolve_config(cfg, runtime={"output_dir": str(tmp_path / "unused")})


@pytest.mark.parametrize("scope,method", CASES)
@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("direction", ["noise", "clean"])
def test_real_e02(scope, method, after, direction):
    path = os.environ.get("SEISMIC_GEOBRAIN_PAIR_H5")
    if not path:
        pytest.skip("Set SEISMIC_GEOBRAIN_PAIR_H5 for paired E02 validation")
    ids = [0, 201, 402]
    records = []
    with open_dataset(path) as store:
        for i in ids:
            r = store.read(store.keys[i])
            # Noise is provided by the source. The clean counterpart used only
            # to check the reverse route is a derived identity, not new truth.
            x = r.fields["input"]
            z = r.fields["target"] if direction == "clean" else x - r.fields["target"]
            records.append(pair(x, z, direction, r.key))
    result = audit(records, scope, method, after, direction, size=(128, 256), stride=(64, 128))
    result.update(
        source=path,
        selected_gathers=ids,
        evidence="provided noise; derived clean counterpart only for reverse-route consistency; no real-data model training",
    )
    directory = os.environ.get("SEISMIC_E02_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{scope}_{direction}_{'after' if after else 'before'}.json").write_text(
            json.dumps(result, indent=2)
        )
