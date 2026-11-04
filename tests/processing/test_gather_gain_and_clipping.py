"""E05: gather-first shared gain, reverse restoration and explicit clipping."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset, train, predict
from seismic.data import FieldSpec, GatherRecord, GatherKey
from seismic.data.storage import write_dataset
from seismic.data.split import SplitManifest
from seismic.processing import Pipeline, OverlapAccumulator, plan_patches
from seismic.outputs import read_predictions
from seismic.training.runner import load_checkpoint
from tests.helpers.normalization import MemoryReader, whole, expected_stats, formula, close
from tests.helpers.experiments import experiment


def gain_step(names, power=1):
    return {"id": "gain", "name": "spherical_gain", "params": {"apply_to": names, "power": power}}


def recipe(scope, names, power=1, size=(16, 16), stride=(8, 8)):
    gain = gain_step(names, power)
    norm = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "scope": scope,
            "method": "max_abs" if scope == "patch" else "mean_std",
            "state_source": "input",
            "apply_to": names,
        },
    }
    patch = {
        "id": "windows",
        "name": "patchify",
        "params": {"size": list(size), "stride": list(stride)},
    }
    return [gain, patch, norm] if scope == "patch" else [gain, norm, patch]


def gain_values(record, power):
    # Independent float64 definition on absolute gather time, including t=0 clamp.
    dt, t0 = record.sampling["dt_seconds"], record.sampling["t0_seconds"]
    return (
        np.maximum(t0 + np.arange(record.fields["input"].shape[1], dtype=float) * dt, dt) ** power
    )


def assert_gain_restore(actual, expected, dtype, gain, offset):
    # Affine roundoff in gain*x is divided by gain on restoration. Bound the
    # six elementary forward/inverse operations conservatively by 8*eps.
    # This is a new chain-specific bound, not a change to existing tolerances.
    eps = np.finfo(dtype).eps
    basic = (
        (1e-5 * np.abs(expected) + 1e-6 * max(1.0, float(np.abs(expected).max())))
        if np.dtype(dtype) == np.dtype("float32")
        else (1e-10 * np.abs(expected) + 1e-12 * max(1.0, float(np.abs(expected).max())))
    )
    bound = basic + 8 * eps * (np.abs(expected) + abs(float(offset)) / gain)
    assert np.all(np.abs(actual - expected) <= bound)


def audit(records, scope, power, size=(16, 16), stride=(8, 8)):
    names = [k for k in ("input", "target", "clean") if k in records[0].fields]
    method = "max_abs" if scope == "patch" else "mean_std"
    pipeline = Pipeline(recipe(scope, names, power, size, stride))
    n = len(records) // 3
    manifest = SplitManifest(
        (),
        {
            p: tuple(whole(r) for r in records[i * n : (i + 1) * n])
            for i, p in enumerate(("train", "validation", "test"))
        },
        {},
        False,
    )
    states = pipeline.fit(manifest, MemoryReader(records))
    gained = {
        r.key: {k: r.fields[k].astype(float) * gain_values(r, power) for k in names}
        for r in records
    }
    global_stats = expected_stats(
        np.concatenate([gained[r.key]["input"].ravel() for r in records[:n]]), method
    )
    if scope == "global":
        for k, v in global_stats.items():
            close(
                np.asarray(states["scale"].stats[k]),
                np.asarray(v),
                records[0].fields["input"].dtype,
            )
        changed = deepcopy(records)
        for i, r in enumerate(changed):
            for name in names[1:]:
                r.fields[name][:] = 1234567
            if i >= n:
                r.fields["input"][:] = np.nan
        assert (
            pipeline.fit(manifest, MemoryReader(changed))["scale"].to_dict()
            == states["scale"].to_dict()
        )
    expanded = pipeline.expand_manifest(manifest)
    by_key = {r.key: r for r in records}
    patches, padded = 0, 0
    max_error = 0.0
    for stage, refs in expanded.members.items():
        for key in dict.fromkeys(s.key for s in refs):
            r = by_key[key]
            external = replace(
                r,
                fields={"input": r.fields["input"]},
                specs={"input": r.specs["input"]},
                validity={},
            )
            prepared = pipeline.prepare_gather(r, stage=stage, states=states)
            pred_prepared = pipeline.prepare_gather(external, stage="predict", states=states)
            assert prepared.states["gain"]["view"] == "gather"
            accumulator = OverlapAccumulator(key, r.fields["input"].shape)
            for ref in [s for s in refs if s.key == key]:
                view = pipeline.prepare_sample(prepared, ref, stage=stage, states=states)
                pred = pipeline.prepare_sample(pred_prepared, ref, stage="predict", states=states)
                np.testing.assert_array_equal(view.fields["input"], pred.fields["input"])
                sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
                h, w = view.real_shape
                stats = (
                    global_stats
                    if scope == "global"
                    else expected_stats(
                        gained[key]["input"][sl] if scope == "patch" else gained[key]["input"],
                        method,
                    )
                )
                for name in names:
                    close(
                        view.fields[name][:h, :w],
                        formula(gained[key][name][sl], stats, method),
                        r.fields[name].dtype,
                    )
                    assert np.all(view.fields[name][~view.structural] == 0)
                if "mask" in r.fields:
                    np.testing.assert_array_equal(view.fields["mask"][:h, :w], r.fields["mask"][sl])
                name = "target" if "target" in names else "input"
                restored = pipeline.restore(
                    view.fields[name],
                    pred,
                    field=name,
                    kind="direct_noise" if name == "target" else "signal",
                )
                assert_gain_restore(
                    restored[:h, :w],
                    r.fields[name][sl],
                    r.fields[name].dtype,
                    gain_values(r, power)[ref.time_start : ref.time_stop],
                    stats.get("mean", 0),
                )
                accumulator.add(restored, ref)
                patches += 1
                padded += int(not view.structural.all())
            actual, coverage, _ = accumulator.finish()
            assert coverage.all()
            original = r.fields["target" if "target" in names else "input"]
            max_error = max(max_error, float(np.abs(actual - original).max()))
            offset = (
                global_stats.get("mean", 0)
                if scope == "global"
                else expected_stats(gained[key]["input"], method).get("mean", 0)
            )
            assert_gain_restore(actual, original, original.dtype, gain_values(r, power), offset)
            if "clean" in names:
                close(
                    gained[key]["input"] - gained[key]["target"],
                    gained[key]["clean"],
                    r.fields["input"].dtype,
                )
                assert_gain_restore(
                    r.fields["input"] - actual,
                    r.fields["clean"],
                    r.fields["input"].dtype,
                    gain_values(r, power),
                    offset,
                )
    return dict(
        status="passed",
        scope=scope,
        power=power,
        patches=patches,
        padded=padded,
        pipeline=pipeline.steps,
        gather_sampling=[r.sampling for r in records],
        max_restore_abs_error=max_error,
    )


def records_for(dtype="float32"):
    rng = np.random.default_rng(44)
    records = []
    for i, shape in enumerate([(9, 19), (18, 20), (3, 17)]):
        clean = rng.normal(4, 2, shape).astype(dtype)
        noise = rng.normal(1, 0.5, shape).astype(dtype)
        records.append(
            GatherRecord(
                {
                    "input": clean + noise,
                    "target": noise,
                    "clean": clean,
                    "mask": np.indices(shape)[1] % 2 == 0,
                },
                {
                    "input": FieldSpec(("trace", "time"), "observed"),
                    "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
                    "clean": FieldSpec(("trace", "time"), "clean", related_to="input"),
                    "mask": FieldSpec(("trace", "time"), "step_mask", related_to="input"),
                },
                np.arange(shape[0]),
                {"dt_seconds": 0.004, "t0_seconds": [0.0, 0.012, 0.3][i]},
                key=GatherKey("gain", 1, i),
            )
        )
    return records


@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
@pytest.mark.parametrize("power", [1.0, 2.0])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gather_gain_shared_pair_and_absolute_time_restore(scope, power, dtype):
    audit(records_for(dtype), scope, power)


@pytest.mark.parametrize("after_patch", [False, True])
@pytest.mark.parametrize("percentile", [False, True])
@pytest.mark.parametrize("clip_target", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_clipping_is_explicit_and_irreversible(after_patch, percentile, clip_target, dtype):
    r = records_for(dtype)[0]
    size = (16, 12)
    threshold = {"percentile": 60.0} if percentile else {"threshold": 0.03}
    clip = {
        "id": "clip",
        "name": "clip_symmetric",
        "params": {
            "state_source": "input",
            "apply_to": ["input", "target"] if clip_target else ["input"],
            **threshold,
        },
    }
    patch = {"id": "windows", "name": "patchify", "params": {"size": list(size), "stride": [8, 6]}}
    norm = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "scope": "patch",
            "method": "max_abs",
            "state_source": "input",
            "apply_to": ["input", "target"],
        },
    }
    steps = (
        [gain_step(["input", "target"]), patch, clip, norm]
        if after_patch
        else [gain_step(["input", "target"]), clip, patch, norm]
    )
    pipeline = Pipeline(steps)
    prepared = pipeline.prepare_gather(r, stage="train")
    refs = plan_patches(r.key, r.fields["input"].shape, patch["params"])
    gain = gain_values(r, 1)
    x = r.fields["input"].astype(float) * gain
    y = r.fields["target"].astype(float) * gain
    external = replace(
        r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]}, validity={}
    )
    pred_prepared = pipeline.prepare_gather(external, stage="predict")
    for ref in refs:
        sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
        view = pipeline.prepare_sample(prepared, ref, stage="train")
        pred = pipeline.prepare_sample(pred_prepared, ref, stage="predict")
        h, w = view.real_shape
        population = x[sl] if after_patch else x
        limit = float(np.quantile(np.abs(population), 0.6)) if percentile else 0.03
        close(
            np.asarray(view.states["clip"]["threshold"]), np.asarray(limit), r.fields["input"].dtype
        )
        clipped = np.clip(x[sl], -limit, limit)
        divisor = max(np.abs(clipped).max(), 1e-6)
        close(view.fields["input"][:h, :w], clipped / divisor, r.fields["input"].dtype)
        np.testing.assert_array_equal(view.fields["input"], pred.fields["input"])
        assert view.irreversible == ("clip",)
        expected = np.clip(y[sl], -limit, limit) if clip_target else y[sl]
        if clip_target and not percentile:
            assert np.any(expected != y[sl])
        close(view.fields["target"][:h, :w], expected / divisor, r.fields["input"].dtype)
        restored = pipeline.restore(
            view.fields["target"], pred, field="target", kind="direct_noise"
        )
        close(
            restored[:h, :w],
            expected / gain[ref.time_start : ref.time_stop],
            r.fields["input"].dtype,
        )
        # Restoring clipped input retains clipping; no hidden inverse recreates it.
        restored_x = pipeline.restore(view.fields["input"], pred, field="input")
        close(
            restored_x[:h, :w],
            clipped / gain[ref.time_start : ref.time_stop],
            r.fields["input"].dtype,
        )
        assert np.all(view.fields["input"][~view.structural] == 0)


def test_clipping_does_not_preserve_additive_identity():
    r = GatherRecord(
        {"input": np.array([[10.0]]), "clean": np.array([[8.0]]), "target": np.array([[2.0]])},
        {
            k: FieldSpec(("trace", "time"), m)
            for k, m in [("input", "observed"), ("clean", "clean"), ("target", "noise")]
        },
        np.arange(1),
        key=GatherKey("clip", 1, 0),
    )
    pipeline = Pipeline(
        [
            {
                "id": "clip",
                "name": "clip_symmetric",
                "params": {
                    "state_source": "input",
                    "apply_to": ["input", "clean", "target"],
                    "threshold": 5,
                },
            },
            {"id": "windows", "name": "patchify", "params": {"size": [1, 1], "stride": [1, 1]}},
        ]
    )
    view = pipeline.prepare_gather(r, stage="train")
    assert (
        view.fields["input"][0, 0] == 5
        and (view.fields["clean"] + view.fields["target"])[0, 0] == 7
    )


def test_gain_requires_sampling_and_respects_source_time_origin():
    r = records_for()[0]
    steps = recipe("gather", ["input", "target"])
    pipeline = Pipeline(steps)
    for sampling, message in [({}, "dt_seconds"), ({"dt_seconds": 0.004}, "time origin")]:
        with pytest.raises(ValueError, match=message):
            pipeline.prepare_gather(replace(r, sampling=sampling), stage="train")
    steps[0]["params"]["t0_seconds"] = 2.0
    fallback = Pipeline(steps)
    a = fallback.prepare_gather(replace(r, sampling={"dt_seconds": 0.004}), stage="train")
    b = fallback.prepare_gather(r, stage="train")
    assert a.states["gain"]["t0"] == 2.0 and b.states["gain"]["t0"] == 0.0


@pytest.mark.parametrize("scope", ["global", "patch"])
def test_gain_training_and_input_only_inverse_chain(tmp_path, scope):
    records = records_for()
    source = write_dataset(tmp_path / "paired.h5", records)
    cfg = experiment("unet", scope)
    cfg["data"]["split"] = {"assignment": "sequential", "counts": [1, 1, 1]}
    cfg["data_pipeline"] = recipe(scope, ["input", "target"])
    cfg["task"].update(target_meaning="noise", output_meaning="noise")
    cfg["inference"]["kind"] = "direct_noise"
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    run = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    assert load_checkpoint(run.artifacts["checkpoint"])["history"][0]["train"]["updates"] == 1
    r = records[0]
    dest = write_dataset(
        tmp_path / "external.h5",
        [replace(r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]})],
    )
    Path(source.path).rename(tmp_path / "training-unavailable.h5")
    result = predict(
        run.artifacts["checkpoint"], dest, runtime={"output_dir": str(tmp_path / "predict")}
    )
    rec = next(read_predictions(result.artifacts["predictions"]))
    assert rec.coverage.all() and np.isfinite(rec.prediction).all()
    assert result.artifacts["metrics_status"] == "not_applicable"


@pytest.mark.parametrize(
    "dataset,env,ids",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403]),
    ],
)
@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
def test_real_gain(dataset, env, ids, scope):
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for real gather gain audit")
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids]
    # Existing SEG-Y sampling must be used, never silently assign a time origin.
    assert all("t0_seconds" in r.sampling and "dt_seconds" in r.sampling for r in records)
    result = audit(records, scope, 1, size=(128, 256), stride=(64, 128))
    result.update(dataset=dataset, source=path, selected_gathers=ids)
    directory = os.environ.get("SEISMIC_E05_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{dataset}_{scope}.json").write_text(json.dumps(result, indent=2))


def test_strong_gain_affine_roundoff_has_independent_float32_oracle():
    r = records_for("float32")[0]
    pipeline = Pipeline(recipe("gather", ["input", "target"], power=2))
    ref = plan_patches(r.key, r.fields["input"].shape, {"size": [16, 16], "stride": [8, 8]})[0]
    view = pipeline.prepare_sample(pipeline.prepare_gather(r, stage="train"), ref, stage="train")
    actual = pipeline.restore(view.fields["target"], view, field="target", kind="direct_noise")[
        :9, :16
    ]
    dt = np.float32(0.004)
    g = np.maximum(np.arange(19, dtype=np.float32) * dt, dt) ** 2
    gx = r.fields["input"] * g
    mu, sd = gx.mean(), gx.std()
    gy = r.fields["target"] * g
    oracle = (((gy - mu) / sd) * sd + mu) / g
    np.testing.assert_array_equal(actual, oracle[:, :16])
    error = np.abs(actual - r.fields["target"][:, :16]).max()
    assert 1e-5 < error < 1e-4
    gd = g.astype(np.float64)
    xd = r.fields["input"].astype(np.float64) * gd
    yd = r.fields["target"].astype(np.float64) * gd
    inverse = (((yd - xd.mean()) / xd.std()) * xd.std() + xd.mean()) / gd
    np.testing.assert_allclose(inverse, r.fields["target"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("after_patch", [False, True])
def test_percentile_threshold_comes_only_from_input(after_patch):
    r = GatherRecord(
        {
            "input": np.array([[-2.0, 4.0, -6.0, 8.0]]),
            "target": np.array([[-20.0, 40.0, -60.0, 80.0]]),
        },
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
        },
        np.arange(1),
        key=GatherKey("shared-threshold", 1, 0),
    )
    clip = {
        "id": "clip",
        "name": "clip_symmetric",
        "params": {"state_source": "input", "percentile": 75.0, "apply_to": ["input", "target"]},
    }
    patch = {"id": "windows", "name": "patchify", "params": {"size": [2, 4], "stride": [2, 4]}}
    pipeline = Pipeline([patch, clip] if after_patch else [clip, patch])
    ref = plan_patches(r.key, (1, 4), patch["params"])[0]

    def prepare(record, stage):
        return pipeline.prepare_sample(
            pipeline.prepare_gather(record, stage=stage), ref, stage=stage
        )

    view = prepare(r, "train")
    # Linear 75th percentile of [2,4,6,8] is 6.5; the target's would be 65.
    assert view.states["clip"]["threshold"] == 6.5
    np.testing.assert_array_equal(
        view.fields["input"], [[-2.0, 4.0, -6.0, 6.5], [0.0, 0.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(
        view.fields["target"], [[-6.5, 6.5, -6.5, 6.5], [0.0, 0.0, 0.0, 0.0]]
    )
    changed = deepcopy(r)
    changed.fields["target"] *= 100
    other = prepare(changed, "train")
    assert other.states["clip"] == view.states["clip"]
    np.testing.assert_array_equal(other.fields["input"], view.fields["input"])
    np.testing.assert_array_equal(other.fields["target"], view.fields["target"])
    external = replace(r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]})
    pred = prepare(external, "predict")
    assert "target" not in pred.fields
    assert pred.states["clip"] == view.states["clip"]
    np.testing.assert_array_equal(pred.fields["input"], view.fields["input"])
    # Restoration cannot recover amplitudes discarded by clipping.
    np.testing.assert_array_equal(
        pipeline.restore(view.fields["target"], pred, field="target", kind="direct_noise"),
        view.fields["target"],
    )
