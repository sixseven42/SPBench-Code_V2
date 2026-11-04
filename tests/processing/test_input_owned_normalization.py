"""Independent input-owned normalization oracles on synthetic and real gathers."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset
from seismic.data import FieldSpec, GatherKey, GatherRecord
from seismic.data.loading import GatherDataset, collate_samples
from seismic.data.split import SplitManifest
from seismic.processing import NormalizationState, OverlapAccumulator, Pipeline
from tests.helpers.normalization import MemoryReader, whole, expected_stats, formula, close

CASES = [
    (scope, method)
    for scope in ("global", "gather")
    for method in ("max_abs", "mean_std", "minmax", "pan2020_symmetric")
]
CASES += [("patch", "max_abs")]


def pipeline_steps(scope, method, paired):
    norm = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "scope": scope,
            "method": method,
            "state_source": "input",
            "apply_to": ["input", "target"] if paired else ["input"],
            "epsilon": 1e-6,
        },
    }
    patch = {
        "id": "windows",
        "name": "patchify",
        "params": {"size": [128, 256], "stride": [64, 128]},
    }
    return [patch, norm] if scope == "patch" else [norm, patch]


def check_contract(records, source_refs, scope, method):
    paired = "target" in records[0].fields
    members = {
        p: tuple(whole(r) for r in records[i : i + 2])
        for p, i in [("train", 0), ("validation", 2), ("test", 4)]
    }
    manifest = SplitManifest(
        tuple(source_refs), members, {"audit": "bounded explicit whole-gather selection"}, False
    )
    steps = pipeline_steps(scope, method, paired)
    pipeline = Pipeline(steps)
    reader = MemoryReader(records)
    states = pipeline.fit(manifest, reader)
    train_keys = {s.key for s in members["train"]}
    assert set(reader.calls) <= train_keys
    global_values = np.concatenate([r.fields["input"].ravel() for r in records[:2]])
    training_stats = expected_stats(global_values, method)
    if scope == "global":
        assert set(reader.calls) == train_keys
        assert states["scale"].population["count"] == global_values.size
        for k, v in training_stats.items():
            close(np.asarray(states["scale"].stats[k]), np.asarray(v), global_values.dtype)
        # Change every target and all held-out inputs; training fitted state is identical.
        changed = deepcopy(records)
        for i, rec in enumerate(changed):
            if paired:
                rec.fields["target"][:] = np.nan
            if i >= 2:
                rec.fields["input"][:] = np.nan
        poisoned_reader = MemoryReader(changed)
        again = pipeline.fit(manifest, poisoned_reader)
        assert again["scale"].to_dict() == states["scale"].to_dict()
        assert set(poisoned_reader.calls) == train_keys
    replay = {
        k: NormalizationState.from_dict(json.loads(json.dumps(v.to_dict())))
        for k, v in states.items()
    }
    frozen_states = {k: v.to_dict() for k, v in states.items()}
    expanded = pipeline.expand_manifest(manifest)
    by_key = {}
    for refs in expanded.members.values():
        for ref in refs:
            by_key.setdefault(ref.key, []).append(ref)
    patch_count, padded_count, saved_views = 0, 0, []
    for ri, record in enumerate(records):
        stage = "train" if ri < 2 else "validation" if ri < 4 else "test"
        view = pipeline.prepare_gather(record, stage=stage, states=states)
        unlabeled = replace(
            record,
            fields={"input": record.fields["input"]},
            specs={"input": record.specs["input"]},
            validity={},
        )
        predicted = pipeline.prepare_gather(unlabeled, stage="predict", states=replay)
        modified = deepcopy(record)
        if paired:
            modified.fields["target"] = np.full_like(record.fields["target"], 1234567)
        modified_view = pipeline.prepare_gather(modified, stage=stage, states=states)
        accumulators = {
            name: OverlapAccumulator(record.key, record.fields[name].shape)
            for name in record.fields
        }
        for ref in by_key[record.key]:
            sample = pipeline.prepare_sample(view, ref, stage=stage, states=states)
            prediction_sample = pipeline.prepare_sample(
                predicted, ref, stage="predict", states=replay
            )
            modified_sample = pipeline.prepare_sample(
                modified_view, ref, stage=stage, states=states
            )
            np.testing.assert_array_equal(sample.fields["input"], prediction_sample.fields["input"])
            np.testing.assert_array_equal(sample.fields["input"], modified_sample.fields["input"])
            assert sample.states["scale"].to_dict() == modified_sample.states["scale"].to_dict()
            assert "target" not in prediction_sample.fields
            sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
            real_input = record.fields["input"][sl]
            population = real_input if scope == "patch" else record.fields["input"]
            stats = training_stats if scope == "global" else expected_stats(population, method)
            for k, value in stats.items():
                close(
                    np.asarray(sample.states["scale"].stats[k]), np.asarray(value), population.dtype
                )
            h, w = real_input.shape
            for name, raw in record.fields.items():
                expected = formula(raw[sl], stats, method)
                close(sample.fields[name][:h, :w], expected, raw.dtype)
                assert np.all(sample.fields[name][~sample.structural] == 0)
                restored = pipeline.restore(
                    sample.fields[name],
                    sample,
                    field=name,
                    kind="direct_noise" if name == "target" else "signal",
                )
                accumulators[name].add(restored, ref)
                if name == "target":
                    # Deliberately enlarged labels must still use input statistics.
                    close(
                        modified_sample.fields[name][:h, :w],
                        formula(modified.fields[name][sl], stats, method),
                        raw.dtype,
                    )
            patch_count += 1
            padded_count += int(not sample.structural.all())
            if len(saved_views) < 2:
                saved_views.append(sample)
        for name, acc in accumulators.items():
            reconstructed, coverage, counts = acc.finish()
            assert coverage.all() and np.all(counts > 0)
            close(reconstructed, record.fields[name], record.fields[name].dtype)
    batch = collate_samples(saved_views)
    assert tuple(batch.fields["input"].shape) == (2, 1, 128, 256)
    if paired:
        assert tuple(batch.fields["target"].shape) == (2, 1, 128, 256)
    assert {k: v.to_dict() for k, v in states.items()} == frozen_states
    return {
        "scope": scope,
        "method": method,
        "gathers": len(records),
        "patches": patch_count,
        "padded_patches": padded_count,
        "paired_noise_target": paired,
        "train_gather_ids": [r.key.gather_id for r in records[:2]],
        "validation_gather_ids": [r.key.gather_id for r in records[2:4]],
        "test_gather_ids": [r.key.gather_id for r in records[4:]],
        "pipeline": steps,
        "states": frozen_states,
        "checks": "independent input-stat formulas, label perturbation, train-only fit, "
        "unlabeled projection, serialized state, inverse before overlap, zero padding, batch",
    }


@pytest.mark.parametrize("scope,method", CASES)
def test_input_owned_pair_contract(scope, method):
    records = []
    rng = np.random.default_rng(42)
    for i, shape in enumerate([(6, 260), (8, 280), (1, 270), (4, 260), (155, 300), (2, 280)]):
        x = rng.normal(5 + i, 2, shape).astype("float32")
        target = rng.normal(100 + i, 20, shape).astype("float32")
        records.append(
            GatherRecord(
                {"input": x, "target": target},
                {
                    "input": FieldSpec(("trace", "time"), "observed"),
                    "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
                },
                np.arange(shape[0]),
                key=GatherKey("audit-fixture", 1, i),
            )
        )
    check_contract(records, (), scope, method)


@pytest.mark.parametrize(
    "dataset,env,ids",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403]),
    ],
)
@pytest.mark.parametrize("scope,method", CASES)
def test_real_input_owned_normalization(dataset, env, ids, scope, method):
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for bounded existing-HDF5 checks")
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids]
        refs = store.refs
    if dataset == "segc3":
        ffids = [int(r.headers["ffid"][0]) for r in records]
        assert ffids == [1, 1, 2, 2, 3, 3]
        assert all(np.all(r.headers["ffid"] == ffids[i]) for i, r in enumerate(records))
    else:
        assert [r.fields["input"].shape[0] for r in records] == [6, 68, 1, 80, 155, 2]
        assert all(set(r.fields) == {"input"} for r in records)
    result = check_contract(records, refs, scope, method)
    # The real lazy HDF5 Dataset must use the same state and sample preparation.
    pipeline = Pipeline(result["pipeline"])
    states = {k: NormalizationState.from_dict(v) for k, v in result["states"].items()}
    manifest = SplitManifest(
        tuple(refs),
        {
            "train": (whole(records[0]),),
            "validation": (whole(records[2]),),
            "test": (whole(records[4]),),
        },
        {},
        False,
    )
    samples = pipeline.expand_manifest(manifest).members["test"][:2]
    loader = GatherDataset(path, samples, pipeline, stage="test", states=states)
    try:
        views = [loader[i] for i in range(len(samples))]
        assert collate_samples(views).fields["input"].shape == (2, 1, 128, 256)
    finally:
        loader.close()
    directory = os.environ.get("SEISMIC_NORMALIZATION_AUDIT_DIR")
    if directory:
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        result.update(
            dataset=dataset,
            source=str(Path(path).resolve()),
            file_id=refs[0].file_id,
            revision=refs[0].revision,
            status="passed",
            scope_note="Six selected complete gathers; no model training",
        )
        (output / f"{dataset}_{scope}_{method}.json").write_text(json.dumps(result, indent=2))
