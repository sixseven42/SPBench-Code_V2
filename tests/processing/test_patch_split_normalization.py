"""F08: allocate preplanned patches and normalize each from its own input."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset, split_dataset, load_manifest, train, predict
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
from tests.helpers.normalization import MemoryReader, close
from tests.helpers.patch_splits import add_mask
from tests.helpers.experiments import experiment
from tests.helpers.patch_splits import (
    samples_for,
    assert_allocation,
    steps,
)


def audit(records, manifest, pipeline):
    reader = MemoryReader(records)
    assert pipeline.fit(manifest, reader) == {} and reader.calls == []
    expanded = pipeline.expand_manifest(manifest)
    assert expanded.members == manifest.members  # preplanned IDs/windows are retained
    by_key = {r.key: r for r in records}
    paired = "target" in records[0].fields
    masked = "observed" in records[0].fields
    counts, padded, scales = {}, 0, []
    union = {r.key: np.zeros_like(r.fields["input"], dtype=bool) for r in records}
    for part, refs in manifest.members.items():
        counts[part] = len(refs)
        accumulators = {}
        expected_coverage = {}
        for ref in refs:
            record = by_key[ref.key]
            sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            raw = record.fields["input"][sl]
            valid = record.fields["observed"][sl] if masked else np.ones_like(raw, dtype=bool)
            maximum = np.abs(raw[valid]).max()
            divisor = max(float(maximum), 1e-6)
            prepared = pipeline.prepare_gather(record, stage=part)
            view = pipeline.prepare_sample(prepared, ref, stage=part)
            state = view.states["scale"]
            assert state.population["count"] == int(valid.sum())
            assert state.population["identity"] == ref.sample_id
            np.testing.assert_array_equal(np.asarray(state.stats["max_abs"]).squeeze(), maximum)
            scales.append(float(maximum))
            h, w = raw.shape
            close(view.fields["input"][:h, :w][valid], raw[valid] / divisor, raw.dtype)
            if masked:
                assert np.all(view.fields["input"][:h, :w][~valid] == 0)
                np.testing.assert_array_equal(view.fields["observed"][:h, :w], valid)
            if paired:
                close(
                    view.fields["target"][:h, :w], record.fields["target"][sl] / divisor, raw.dtype
                )
            for name in ("input", "target") if paired else ("input",):
                assert np.all(view.fields[name][~view.structural] == 0)
            padded += int(not view.structural.all())
            # Poison every input location outside this patch, including other
            # partitions of the SAME gather. Its local state must be unchanged.
            changed = deepcopy(record)
            changed.fields["input"][:] = np.nan
            changed.fields["input"][sl] = record.fields["input"][sl]
            if masked:
                changed.fields["input"][sl][~valid] = 1e20
            if paired:
                changed.fields["target"][:] = 1234567
            altered = pipeline.prepare_sample(
                pipeline.prepare_gather(changed, stage=part), ref, stage=part
            )
            assert altered.states["scale"].to_dict() == state.to_dict()
            np.testing.assert_array_equal(altered.fields["input"], view.fields["input"])
            if paired:
                close(
                    altered.fields["target"][:h, :w],
                    changed.fields["target"][sl] / divisor,
                    raw.dtype,
                )
            unlabeled = replace(
                record,
                fields={k: v for k, v in record.fields.items() if k != "target"},
                specs={k: v for k, v in record.specs.items() if k != "target"},
                validity={},
            )
            pred = pipeline.prepare_sample(
                pipeline.prepare_gather(unlabeled, stage="predict"), ref, stage="predict"
            )
            assert "target" not in pred.fields
            np.testing.assert_array_equal(pred.fields["input"], view.fields["input"])
            assert pred.states["scale"].to_dict() == state.to_dict()
            replay = NormalizationState.from_dict(json.loads(json.dumps(state.to_dict())))
            normalizer = Normalizer(replay.params, input_field="input")
            expected_input = np.zeros_like(raw)
            expected_input[valid] = raw[valid]
            close(
                normalizer.inverse(view.fields["input"], replay)[:h, :w], expected_input, raw.dtype
            )
            batch = collate_samples([view, pred] if not paired else [view, altered])
            assert tuple(batch.fields["input"].shape) == (2, 1, *ref.patch_shape)
            name = "target" if paired else "input"
            accumulator = accumulators.setdefault(
                ref.key, OverlapAccumulator(ref.key, ref.original_shape)
            )
            accumulator.add(
                pipeline.restore(
                    view.fields[name], view, field=name, kind="direct_noise" if paired else "signal"
                ),
                ref,
            )
            expected_coverage.setdefault(ref.key, np.zeros(ref.original_shape, dtype=bool))[sl] = (
                True
            )
        for key, accumulator in accumulators.items():
            restored, coverage, weights = accumulator.finish()
            np.testing.assert_array_equal(coverage, expected_coverage[key])
            assert not np.any(union[key] & coverage)
            union[key] |= coverage
            assert np.isnan(restored[~coverage]).all() and np.all(weights[~coverage] == 0)
            record = by_key[key]
            eligible = coverage & record.fields["observed"] if masked and not paired else coverage
            name = "target" if paired else "input"
            close(restored[eligible], record.fields[name][eligible], record.fields[name].dtype)
    assert all(mask.all() for mask in union.values())
    return dict(
        status="passed",
        counts=counts,
        padded_patches=padded,
        scale_range=[min(scales), max(scales)],
        masked=masked,
        pipeline=pipeline.steps,
        split=manifest.to_dict(),
    )


@pytest.mark.parametrize("allocation", ["counts", "ratios"])
@pytest.mark.parametrize("masked", [False, True])
def test_patch_split_local_state_and_isolation(tmp_path, allocation, masked):
    # Independent, hand-enumerated three-window scales, padded second trace.
    x = np.array([[1, -2, 3, 4, 10, -20, 30, 40, 100, -200, 300, 400]], dtype="float64")
    r = GatherRecord(
        {"input": x, "target": x * 20},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
        },
        np.arange(1),
    )
    if masked:
        r.fields["observed"] = np.array([[1, 1, 1, 0] * 3], dtype=bool)
        r.specs["observed"] = FieldSpec(("trace", "time"), "observation_mask", related_to="input")
        r.fields["input"][~r.fields["observed"]] = np.nan
    source = write_dataset(tmp_path / "data.h5", [r])
    with open_dataset(source) as store:
        records = list(store)
    pipeline = Pipeline(steps((2, 4), masked))
    samples = samples_for(records, pipeline)
    assert [(s.trace_start, s.trace_stop, s.time_start, s.time_stop) for s in samples] == [
        (0, 1, 0, 4),
        (0, 1, 4, 8),
        (0, 1, 8, 12),
    ]
    cfg = dict(unit="patch", assignment="random", seed=42, **{allocation: [1, 1, 1]})
    manifest = split_dataset(source, cfg, samples=samples)
    assert_allocation(manifest, samples, [1, 1, 1])
    assert manifest == split_dataset(source, cfg, samples=samples)
    manifest.save(tmp_path / "split.json")
    assert load_manifest(tmp_path / "split.json") == manifest
    result = audit(records, manifest, pipeline)
    assert result["scale_range"] == ([3.0, 300.0] if masked else [4.0, 400.0])


@pytest.mark.parametrize("width,stride", [(10, 4), (12, 2)])
def test_cross_split_overlap_is_rejected_including_edge_alignment(tmp_path, width, stride):
    r = GatherRecord(
        {"input": np.ones((1, width), dtype="float32")},
        {"input": FieldSpec(("trace", "time"), "observed")},
        np.arange(1),
    )
    source = write_dataset(tmp_path / "overlap.h5", [r])
    with open_dataset(source) as store:
        key = store.keys[0]
    samples = plan_patches(key, (1, width), {"size": [2, 4], "stride": [2, stride]})
    if width == 10:
        assert [(s.time_start, s.time_stop) for s in samples] == [(0, 4), (4, 8), (6, 10)]
    with pytest.raises(ValueError, match="Cross-split original-source windows overlap"):
        split_dataset(
            source,
            {"unit": "patch", "assignment": "sequential", "counts": [1, 1, len(samples) - 2]},
            samples=samples,
        )


@pytest.mark.parametrize("masked", [False, True])
def test_f08_train_and_independent_input_only_predict(tmp_path, masked):
    rng = np.random.default_rng(91)
    x = rng.normal(1, 2, (32, 64)).astype("float32")
    record = GatherRecord(
        {"input": x, "target": x * 0.3},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
        },
        np.arange(32),
    )
    if masked:
        record = add_mask(record, 42)
        record.fields["observed"][::8] = True
        record.fields["input"][record.fields["observed"]] = x[record.fields["observed"]]
    source = write_dataset(tmp_path / "paired.h5", [record])
    cfg = experiment("unet", "patch")
    cfg["data"]["split"] = dict(unit="patch", assignment="random", counts=[4, 2, 2], seed=42)
    cfg["data_pipeline"] = steps((16, 16), masked)
    cfg["task"].update(target_meaning="noise", output_meaning="noise")
    cfg["inference"]["kind"] = "direct_noise"
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    result = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    assert checkpoint["history"][0]["train"]["updates"] == 1
    assert checkpoint["pipeline_states"] == {}
    manifest = load_manifest(result.artifacts["split_manifest"])
    assert [len(manifest.members[p]) for p in ("train", "validation", "test")] == [4, 2, 2]
    external = replace(
        record,
        fields={k: v for k, v in record.fields.items() if k != "target"},
        specs={k: v for k, v in record.specs.items() if k != "target"},
    )
    dest = write_dataset(tmp_path / "external.h5", [external])
    Path(source.path).rename(tmp_path / "training-unavailable.h5")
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


@pytest.mark.parametrize("masked", [False, True])
def test_real_f08(real_split, masked):
    dataset, path, records, manifest, size = real_split
    if masked:
        records = [add_mask(r, 42 + i) for i, r in enumerate(records)]
    pipeline = Pipeline(steps(size, masked, paired="target" in records[0].fields))
    result = audit(records, manifest, pipeline)
    if not masked:
        loader = GatherDataset(path, manifest.members["train"], pipeline, stage="train")
        try:
            batch = collate_samples([loader[0], loader[1]])
            assert tuple(batch.fields["input"].shape) == (2, 1, *size)
        finally:
            loader.close()
    result.update(
        dataset=dataset,
        source=path,
        selected_gathers=[r.key.gather_id for r in records],
        scope="six complete gathers; masks in memory; no real-data model training",
    )
    directory = os.environ.get("SEISMIC_F08_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{dataset}_{'observed' if masked else 'full'}.json").write_text(
            json.dumps(result, indent=2)
        )
