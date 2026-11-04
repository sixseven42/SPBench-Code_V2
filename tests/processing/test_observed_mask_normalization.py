"""Observed input statistics are distinct from target and padding validity."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset, train, predict
from seismic.data import FieldSpec, GatherKey, GatherRecord
from seismic.data.split import SplitManifest
from seismic.data.storage import write_dataset
from seismic.outputs import read_predictions
from seismic.processing import Pipeline, NormalizationState, OverlapAccumulator
from seismic.processing.schema import resolve_normalize
from seismic.training.runner import load_checkpoint
from tests.helpers.normalization import MemoryReader, whole, expected_stats, formula, close
from tests.helpers.experiments import experiment

CASES = [
    (s, m, after)
    for s in ("global", "gather")
    for m in ("max_abs", "mean_std", "minmax", "pan2020_symmetric")
    for after in ([False, True] if s == "global" else [False])
]
CASES += [("patch", "max_abs", True)]


def steps(scope, method="max_abs", after=False, fill=0):
    norm = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "scope": scope,
            "method": method,
            "state_source": "input",
            "apply_to": ["input", "target"],
            "observed_mask": "observed",
            "missing_fill": fill,
        },
    }
    patch = {"id": "patches", "name": "patchify", "params": {"size": [16, 32], "stride": [8, 16]}}
    return [patch, norm] if after else [norm, patch]


def masked_record(x, key, seed):
    rng = np.random.default_rng(seed)
    # Random full-trace missingness, but each 16-trace patch retains observations.
    observed = np.broadcast_to((rng.random((len(x), 1)) > 0.45), x.shape).copy()
    observed[::8] = True
    target = x.copy()  # Reconstruction target is the provided unmasked waveform.
    inp = np.where(observed, x, np.nan)
    return GatherRecord(
        {"input": inp, "target": target, "observed": observed},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "reconstruction", related_to="input"),
            "observed": FieldSpec(("trace", "time"), "observation_mask", related_to="input"),
        },
        np.arange(len(x)),
        key=key,
    )


def run_case(records, scope, method, after, source_refs=()):
    members = {p: (whole(records[i]),) for i, p in enumerate(("train", "validation", "test"))}
    manifest = SplitManifest(tuple(source_refs), members, {}, False)
    pipeline = Pipeline(steps(scope, method, after, fill=-0.25))
    expanded = pipeline.expand_manifest(manifest)
    reader = MemoryReader(records)
    states = pipeline.fit(manifest, reader)
    if scope == "global":
        assert reader.calls and set(reader.calls) == {records[0].key}
        refs = expanded.members["train"] if after else members["train"]
        vals = []
        for ref in refs:
            sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            vals.append(records[0].fields["input"][sl][records[0].fields["observed"][sl]])
        vals = np.concatenate(vals)
        expected = expected_stats(vals, method)
        assert states["scale"].population["count"] == len(vals)
        for k, v in expected.items():
            close(np.asarray(states["scale"].stats[k]), np.asarray(v), vals.dtype)
        poison = deepcopy(records)
        for rec in poison:
            rec.fields["target"][:] = np.nan
        for rec in poison[1:]:
            rec.fields["input"][:] = np.nan
        refit = pipeline.fit(manifest, MemoryReader(poison))
        assert refit["scale"].to_dict() == states["scale"].to_dict()
    else:
        assert not reader.calls
    states = {
        k: NormalizationState.from_dict(json.loads(json.dumps(v.to_dict())))
        for k, v in states.items()
    }
    checked = 0
    for part, rec in zip(("train", "validation", "test"), records):
        g = pipeline.prepare_gather(rec, stage=part, states=states)
        # Changing fill/labels must not affect input statistics or normalized input.
        changed = deepcopy(rec)
        changed.fields["input"][~changed.fields["observed"]] = 1e15
        changed.fields["target"][:] = 1e8
        other = pipeline.prepare_gather(changed, stage=part, states=states)
        unlabeled = replace(
            rec,
            fields={k: v for k, v in rec.fields.items() if k != "target"},
            specs={k: v for k, v in rec.specs.items() if k != "target"},
        )
        pred = pipeline.prepare_gather(unlabeled, stage="predict", states=states)
        fusion = OverlapAccumulator(rec.key, rec.fields["input"].shape)
        for ref in expanded.members[part]:
            view = pipeline.prepare_sample(g, ref, stage=part, states=states)
            variant = pipeline.prepare_sample(other, ref, stage=part, states=states)
            external = pipeline.prepare_sample(pred, ref, stage="predict", states=states)
            np.testing.assert_array_equal(view.fields["input"], variant.fields["input"])
            np.testing.assert_array_equal(view.fields["input"], external.fields["input"])
            assert view.states["scale"].to_dict() == variant.states["scale"].to_dict()
            sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            mask = rec.fields["observed"][sl]
            h, w = mask.shape
            if scope != "global":
                x = rec.fields["input"][sl] if scope == "patch" else rec.fields["input"]
                m = mask if scope == "patch" else rec.fields["observed"]
                expected = expected_stats(x[m], method)
                assert view.states["scale"].population["count"] == int(m.sum())
            actual = view.fields["input"][:h, :w]
            close(
                actual[mask], formula(rec.fields["input"][sl][mask], expected, method), actual.dtype
            )
            assert np.all(actual[~mask] == -0.25)
            # The entire target, including missing input positions, is normalized.
            close(
                view.fields["target"][:h, :w],
                formula(rec.fields["target"][sl], expected, method),
                actual.dtype,
            )
            np.testing.assert_array_equal(view.fields["observed"][:h, :w], mask)
            assert "target" not in external.fields and "observed" in external.fields
            assert np.all(view.fields["input"][~view.structural] == 0)
            assert np.all(view.fields["target"][~view.structural] == 0)
            fusion.add(pipeline.restore(view.fields["target"], view, field="target"), ref)
            checked += 1
        restored, coverage, _ = fusion.finish()
        assert coverage.all()
        close(restored, rec.fields["target"], rec.fields["target"].dtype)
    return checked


@pytest.mark.parametrize("scope,method,after", CASES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_observed_statistics_shared_target_and_unlabeled(scope, method, after, dtype):
    rng = np.random.default_rng(19)
    records = [
        masked_record(
            rng.normal(4 + i, 3, (n, 45)).astype(dtype), GatherKey("mask-fixture", 1, i), 42 + i
        )
        for i, n in enumerate((23, 1, 19))
    ]
    run_case(records, scope, method, after)


@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
def test_empty_observations_and_invalid_masks(scope):
    p = Pipeline(steps(scope, after=scope == "patch"))
    r = masked_record(np.ones((3, 45), dtype="float32"), GatherKey("mask-fixture", 1, 0), 42)
    r.fields["observed"][:] = False
    manifest = SplitManifest(
        (), {k: (whole(r),) for k in ("train", "validation", "test")}, {}, False
    )
    if scope == "global":
        with pytest.raises(ValueError, match="provide observed input"):
            p.fit(manifest, MemoryReader([r]))
    else:
        with pytest.raises(ValueError, match="provide observed input"):
            g = p.prepare_gather(r, stage="train")
            ref = p.expand_manifest(manifest).members["train"][0]
            p.prepare_sample(g, ref, stage="train")


def test_global_frozen_state_all_missing_input_and_mask_errors():
    r = masked_record(
        np.arange(135, dtype="float32").reshape(3, 45), GatherKey("fixture", 1, 0), 42
    )
    p = Pipeline(steps("global", "mean_std"))
    manifest = SplitManifest(
        (), {k: (whole(r),) for k in ("train", "validation", "test")}, {}, False
    )
    states = p.fit(manifest, MemoryReader([r]))
    empty = deepcopy(r)
    empty.fields["observed"][:] = False
    empty.fields["input"][:] = np.nan
    view = p.prepare_gather(empty, stage="predict", states=states)
    assert np.all(view.fields["input"] == 0)
    assert states["scale"].population["count"] == int(r.fields["observed"].sum())
    for invalid in [np.full((3, 45), 0.5), np.full((3, 45), np.nan), np.ones((1, 45))]:
        bad = deepcopy(r)
        bad.fields["observed"] = invalid
        with pytest.raises(ValueError):
            p.prepare_gather(bad, stage="predict", states=states)
    missing = replace(r, fields={"input": r.fields["input"]}, specs={"input": r.specs["input"]})
    with pytest.raises(ValueError, match="dependency"):
        p.prepare_gather(missing, stage="predict", states=states)
    # Bool and explicit numeric 0/1 have exactly the same meaning.
    numeric = deepcopy(r)
    numeric.fields["observed"] = numeric.fields["observed"].astype("int32")
    a = p.prepare_gather(r, stage="train", states=states)
    b = p.prepare_gather(numeric, stage="train", states=states)
    np.testing.assert_array_equal(a.fields["input"], b.fields["input"])


def test_mask_configuration_and_unmasked_compatibility():
    base = steps("gather")[0]["params"]
    for change in [
        dict(observed_mask="target"),
        dict(observed_mask="input"),
        dict(missing_fill=float("inf")),
        dict(scope="trace"),
    ]:
        with pytest.raises(ValueError):
            resolve_normalize({**base, **change})
    for remove in ["observed_mask", "missing_fill"]:
        bad = {k: v for k, v in base.items() if k != remove}
        with pytest.raises(ValueError, match="together"):
            resolve_normalize(bad)
    old = {k: v for k, v in base.items() if k not in {"observed_mask", "missing_fill"}}
    resolved = resolve_normalize(old)
    assert "observed_mask" not in resolved and "missing_fill" not in resolved
    # Old serialized states and hashes must not gain new defaults.
    from seismic.processing import Normalizer

    n = Normalizer(old, input_field="input")
    state = n.fit_local(np.ones((2, 3)))
    assert NormalizationState.from_dict(state.to_dict()).to_dict() == state.to_dict()


@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
def test_mask_normalization_train_and_input_only_predict(tmp_path, scope):
    rng = np.random.default_rng(5)
    records = [
        masked_record(rng.normal(size=(20, 35)).astype("float32"), None, 42 + i) for i in range(4)
    ]
    for r in records:
        r.specs["target"] = FieldSpec(("trace", "time"), "clean", related_to="input")
    paired = write_dataset(tmp_path / "paired.h5", records)
    cfg = experiment("unet", scope)
    cfg["data_pipeline"] = steps(scope, after=scope == "patch")
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    result = train(
        cfg, runtime={"sources": {"prepared": paired.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    assert checkpoint["history"][0]["train"]["updates"] == 1
    external = [
        replace(
            r,
            fields={k: v for k, v in r.fields.items() if k != "target"},
            specs={k: v for k, v in r.specs.items() if k != "target"},
        )
        for r in records[:1]
    ]
    source = write_dataset(tmp_path / "external.h5", external)
    Path(paired.path).rename(tmp_path / "training-unavailable.h5")
    out = predict(
        result.artifacts["checkpoint"], source, runtime={"output_dir": str(tmp_path / "predict")}
    )
    prediction = next(read_predictions(out.artifacts["predictions"]))
    assert prediction.coverage.all() and np.isfinite(prediction.prediction).all()
    assert out.artifacts["metrics_status"] == "not_applicable"


@pytest.mark.parametrize(
    "dataset,env,ids",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 34, 9420]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 201, 402]),
    ],
)
@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
def test_real_random_mask_normalization(dataset, env, ids, scope):
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for bounded real waveform mask checks")
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids]
        refs = store.refs
    # Select complete trace counts and a bounded time window; no derived HDF5.
    masked = [
        masked_record(r.fields["input"][:, :80], r.key, 42 + i) for i, r in enumerate(records)
    ]
    count = run_case(masked, scope, "max_abs", scope == "patch", refs)
    directory = os.environ.get("SEISMIC_OBSERVED_MASK_AUDIT_DIR")
    if directory:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{dataset}_{scope}.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "source": path,
                    "gather_ids": ids,
                    "time_window": [0, 80],
                    "seed_per_gather": [42, 43, 44],
                    "scope": scope,
                    "method": "max_abs",
                    "patches": count,
                    "target": "unmasked original input waveform for reconstruction testing, not a clean-signal claim",
                    "checks": "observed-only shared statistics, fill/label invariance, target inverse reconstruction, no-label prediction",
                },
                indent=2,
            )
        )
