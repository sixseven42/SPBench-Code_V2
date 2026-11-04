"""F09: frozen global statistics from allocated training patch windows only."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset, split_dataset, train, predict
from seismic.data import FieldSpec, GatherRecord
from seismic.data.loading import GatherDataset, collate_samples
from seismic.data.storage import write_dataset
from seismic.outputs import read_predictions
from seismic.processing import (
    Pipeline,
    NormalizationState,
    Normalizer,
    OverlapAccumulator,
    plan_patches,
)
from seismic.training.runner import load_checkpoint
from tests.helpers.normalization import MemoryReader, expected_stats, formula, close
from tests.helpers.patch_splits import METHODS, spec, add_mask
from tests.helpers.experiments import experiment

# Reuse the bounded real-source fixture without copying selection/split logic.


def pipeline_for(method, masked, after, size, paired=True):
    steps = spec(method, masked, paired, size=size, stride=size)
    return Pipeline(steps if after else list(reversed(steps)))


def selection(ref):
    return np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]


def audit(records, manifest, pipeline):
    method = next(s["params"]["method"] for s in pipeline.steps if s["name"] == "normalize")
    masked = "observed" in records[0].fields
    paired = "target" in records[0].fields
    reader = MemoryReader(records)
    states = pipeline.fit(manifest, reader)
    state = states["scale"]
    assert reader.calls == [s.key for s in manifest.members["train"]]
    assert pipeline.expand_manifest(manifest).members == manifest.members
    assert state.population["partition"] == "train"
    assert state.population["counting"] == "occurrences"
    assert state.population["members"] == [asdict(s) for s in manifest.members["train"]]
    values = []
    train_coverage = {r.key: np.zeros(r.fields["input"].shape, dtype=bool) for r in records}
    for ref in manifest.members["train"]:
        record = reader.records[ref.key]
        sl = selection(ref)
        x = record.fields["input"][sl]
        values.append(x[record.fields["observed"][sl]] if masked else x.ravel())
        train_coverage[ref.key][sl] = True
    population = np.concatenate(values)
    expected = expected_stats(population, method)
    assert state.population["count"] == population.size
    for name, value in expected.items():
        close(np.asarray(state.stats[name]), np.asarray(value), population.dtype)
    # Poison held-out windows even when their gather also supplies training data.
    changed = deepcopy(records)
    for r in changed:
        r.fields["input"][~train_coverage[r.key]] = np.nan
        if masked:
            r.fields["input"][train_coverage[r.key] & ~r.fields["observed"]] = 1e20
        if paired:
            r.fields["target"][:] = np.nan
    assert pipeline.fit(manifest, MemoryReader(changed))["scale"].to_dict() == state.to_dict()
    replay = {"scale": NormalizationState.from_dict(json.loads(json.dumps(state.to_dict())))}
    frozen = replay["scale"].to_dict()
    union = {r.key: np.zeros(r.fields["input"].shape, dtype=bool) for r in records}
    padded = 0
    for stage, refs in manifest.members.items():
        accumulators, expected_coverage = {}, {}
        for ref in refs:
            r = reader.records[ref.key]
            view = pipeline.prepare_sample(
                pipeline.prepare_gather(r, stage=stage, states=replay),
                ref,
                stage=stage,
                states=replay,
            )
            sl = selection(ref)
            x = r.fields["input"][sl]
            h, w = x.shape
            observed = r.fields["observed"][sl] if masked else np.ones_like(x, dtype=bool)
            for name in expected:
                np.testing.assert_array_equal(view.states["scale"].stats[name], state.stats[name])
            close(
                view.fields["input"][:h, :w][observed],
                formula(x[observed], expected, method),
                x.dtype,
            )
            if masked:
                assert np.all(view.fields["input"][:h, :w][~observed] == 0)
            if paired:
                close(
                    view.fields["target"][:h, :w],
                    formula(r.fields["target"][sl], expected, method),
                    x.dtype,
                )
            for name in ["input", "target"] if paired else ["input"]:
                assert np.all(view.fields[name][~view.structural] == 0)
            padded += int(not view.structural.all())
            unlabeled = replace(
                r,
                fields={k: v for k, v in r.fields.items() if k != "target"},
                specs={k: v for k, v in r.specs.items() if k != "target"},
                validity={},
            )
            pred = pipeline.prepare_sample(
                pipeline.prepare_gather(unlabeled, stage="predict", states=replay),
                ref,
                stage="predict",
                states=replay,
            )
            np.testing.assert_array_equal(pred.fields["input"], view.fields["input"])
            assert "target" not in pred.fields
            assert tuple(collate_samples([pred]).fields["input"].shape) == (1, 1, *ref.patch_shape)
            name = "target" if paired else "input"
            if ref.key not in accumulators:
                accumulators[ref.key] = OverlapAccumulator(ref.key, ref.original_shape)
                expected_coverage[ref.key] = np.zeros(ref.original_shape, dtype=bool)
            accumulators[ref.key].add(
                pipeline.restore(
                    view.fields[name], view, field=name, kind="direct_noise" if paired else "signal"
                ),
                ref,
            )
            expected_coverage[ref.key][sl] = True
        for key, accumulator in accumulators.items():
            restored, coverage, counts = accumulator.finish()
            np.testing.assert_array_equal(coverage, expected_coverage[key])
            assert not np.any(union[key] & coverage)
            union[key] |= coverage
            assert np.isnan(restored[~coverage]).all() and np.all(counts[~coverage] == 0)
            r = reader.records[key]
            eligible = coverage & r.fields["observed"] if masked and not paired else coverage
            close(
                restored[eligible],
                r.fields["target" if paired else "input"][eligible],
                r.fields["input"].dtype,
            )
    assert all(v.all() for v in union.values())
    assert replay["scale"].to_dict() == frozen
    return dict(
        status="passed",
        method=method,
        masked=masked,
        pipeline=pipeline.steps,
        state=state.to_dict(),
        split=manifest.to_dict(),
        padded_patches=padded,
        training_occurrences=int(population.size),
    )


def paired_record(x):
    return GatherRecord(
        {"input": x, "target": x * 20},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
        },
        np.arange(x.shape[0]),
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("after", [False, True])
def test_f09_same_gather_heldout_statistics_are_excluded(tmp_path, method, masked, after):
    x = np.array(
        [[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0]], dtype="float64"
    )
    record = paired_record(x)
    if masked:
        record.fields["observed"] = np.array([[1, 1, 1, 0] * 3], dtype=bool)
        record.specs["observed"] = FieldSpec(
            ("trace", "time"), "observation_mask", related_to="input"
        )
        record.fields["input"][~record.fields["observed"]] = np.nan
    source = write_dataset(tmp_path / "paired.h5", [record])
    with open_dataset(source) as store:
        records = list(store)
    pipeline = pipeline_for(method, masked, after, (2, 4))
    samples = plan_patches(records[0].key, (1, 12), {"size": [2, 4], "stride": [2, 4]})
    manifest = split_dataset(
        source, {"unit": "patch", "assignment": "sequential", "counts": [1, 1, 1]}, samples=samples
    )
    result = audit(records, manifest, pipeline)
    # Exact independent population: [1,2,3,4], or [1,2,3] with the last point masked.
    assert result["training_occurrences"] == (3 if masked else 4)
    expected = expected_stats(np.array([1.0, 2.0, 3.0] if masked else [1.0, 2.0, 3.0, 4.0]), method)
    for name, value in expected.items():
        np.testing.assert_allclose(result["state"]["stats"][name], value, rtol=1e-14, atol=0)


@pytest.mark.parametrize("after", [False, True])
def test_f09_overlapping_train_windows_count_occurrences(tmp_path, after):
    x = np.arange(14, dtype="float64").reshape(1, 14)
    source = write_dataset(tmp_path / "overlap.h5", [paired_record(x)])
    with open_dataset(source) as store:
        records = list(store)
    planned = plan_patches(records[0].key, x.shape, {"size": [2, 4], "stride": [2, 2]})
    samples = [planned[i] for i in [0, 1, 3, 5]]
    assert [(s.time_start, s.time_stop) for s in samples] == [(0, 4), (2, 6), (6, 10), (10, 14)]
    manifest = split_dataset(
        source, {"unit": "patch", "assignment": "sequential", "counts": [2, 1, 1]}, samples=samples
    )
    pipeline = pipeline_for("mean_std", False, after, (2, 4))
    result = audit(records, manifest, pipeline)
    expected = np.array([0.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 5.0])
    assert result["training_occurrences"] == 8
    np.testing.assert_allclose(result["state"]["stats"]["std"], expected.std(), rtol=1e-14)
    assert not np.isclose(expected.std(), np.arange(6).std())


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_f09_train_and_checkpoint_frozen_predict(tmp_path, monkeypatch, after, masked):
    x = np.random.default_rng(91).normal(1, 2, (32, 64)).astype("float32")
    record = paired_record(x)
    if masked:
        record = add_mask(record, 42)
        record.fields["observed"][::8] = True
        record.fields["input"][record.fields["observed"]] = x[record.fields["observed"]]
    source = write_dataset(tmp_path / "paired.h5", [record])
    pipeline = pipeline_for("mean_std", masked, after, (16, 16))
    cfg = experiment("unet", "global")
    cfg["data"]["split"] = dict(unit="patch", assignment="random", counts=[4, 2, 2], seed=42)
    cfg["data_pipeline"] = pipeline.steps
    cfg["task"].update(target_meaning="noise", output_meaning="noise")
    cfg["inference"]["kind"] = "direct_noise"
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    result = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    assert checkpoint["history"][0]["train"]["updates"] == 1
    saved = checkpoint["pipeline_states"]["scale"]
    order = np.random.Generator(np.random.PCG64(42)).permutation(8)[:4]
    windows = [(t, u) for t in (0, 16) for u in (0, 16, 32, 48)]
    values = []
    for i in order:
        t, u = windows[i]
        region = np.s_[t : t + 16, u : u + 16]
        part = record.fields["input"][region]
        values.append(part[record.fields["observed"][region]] if masked else part.ravel())
    values = np.concatenate(values)
    assert saved["population"]["count"] == values.size
    for k, v in expected_stats(values, "mean_std").items():
        close(np.asarray(saved["stats"][k]), np.asarray(v), values.dtype)
    # Independent prediction deliberately uses very different amplitudes.
    external = deepcopy(record)
    external.fields.pop("target")
    external.specs.pop("target")
    external.fields["input"] *= 7
    dest = write_dataset(tmp_path / "external.h5", [external])
    Path(source.path).rename(tmp_path / "training-unavailable.h5")

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Independent global prediction must not fit any new statistics")

    with monkeypatch.context() as guard:
        guard.setattr(Normalizer, "fit_training", unexpected_fit)
        guard.setattr(Normalizer, "fit_local", unexpected_fit)
        output = predict(
            result.artifacts["checkpoint"], dest, runtime={"output_dir": str(tmp_path / "predict")}
        )
    rec = next(read_predictions(output.artifacts["predictions"]))
    assert (
        rec.prediction.shape == (32, 64)
        and rec.coverage.all()
        and np.isfinite(rec.prediction).all()
    )
    assert output.artifacts["metrics_status"] == "not_applicable"
    assert load_checkpoint(result.artifacts["checkpoint"])["pipeline_states"]["scale"] == saved


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("after", [False, True])
def test_real_f09(real_split, method, masked, after):
    dataset, path, records, manifest, size = real_split
    if masked:
        records = [add_mask(r, 42 + i) for i, r in enumerate(records)]
    pipeline = pipeline_for(method, masked, after, size, paired="target" in records[0].fields)
    result = audit(records, manifest, pipeline)
    if not masked:
        state = NormalizationState.from_dict(result["state"])
        loader = GatherDataset(
            path, manifest.members["test"], pipeline, stage="test", states={"scale": state}
        )
        try:
            view = loader[0]
            assert tuple(collate_samples([view]).fields["input"].shape) == (1, 1, *size)
            for k in state.stats:
                np.testing.assert_array_equal(view.states["scale"].stats[k], state.stats[k])
        finally:
            loader.close()
    result.update(
        dataset=dataset,
        source=path,
        after_patch=after,
        selected_gathers=[r.key.gather_id for r in records],
        scope="six complete selected gathers; no real-data model training",
    )
    directory = os.environ.get("SEISMIC_F09_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (
            root
            / f"{dataset}_{method}_{'observed' if masked else 'full'}_{'after' if after else 'before'}.json"
        ).write_text(json.dumps(result, indent=2))
