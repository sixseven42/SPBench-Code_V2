"""F05: global statistics over occurrences in training patches."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seismic.api import open_dataset, train, predict
from seismic.data import GatherKey, GatherRecord, FieldSpec
from seismic.data.split import SplitManifest
from seismic.data.storage import write_dataset
from seismic.outputs import read_predictions
from seismic.processing import Pipeline, NormalizationState, OverlapAccumulator
from seismic.training.runner import load_checkpoint
from tests.helpers.normalization import MemoryReader, whole, expected_stats, formula, close
from tests.helpers.experiments import experiment
from tests.helpers.patch_splits import METHODS, spec, add_mask


def audit(records, refs, method, masked):
    paired = "target" in records[0].fields
    steps = spec(method, masked, paired)
    pipeline = Pipeline(steps)
    members = {
        p: tuple(whole(r) for r in records[i : i + 2])
        for p, i in [("train", 0), ("validation", 2), ("test", 4)]
    }
    manifest = SplitManifest(tuple(refs), members, {"purpose": "bounded F05 audit"}, False)
    expanded = pipeline.expand_manifest(manifest)
    reader = MemoryReader(records)
    states = pipeline.fit(manifest, reader)
    state = states["scale"]
    train_keys = {r.key for r in records[:2]}
    assert set(reader.calls) == train_keys
    assert state.population["counting"] == "occurrences"
    populations = []
    unique_count = 0
    weights = {r.key: np.zeros(r.fields["input"].shape, dtype="int64") for r in records[:2]}
    for ref in expanded.members["train"]:
        record = reader.records[ref.key]
        sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
        weights[ref.key][sl] += 1
        x = record.fields["input"][sl]
        populations.append(x[record.fields["observed"][sl]] if masked else x.ravel())
    values = np.concatenate(populations)
    expected = expected_stats(values, method)
    for record in records[:2]:
        valid = (
            record.fields["observed"]
            if masked
            else np.ones_like(record.fields["input"], dtype=bool)
        )
        unique_count += int(np.count_nonzero((weights[record.key] > 0) & valid))
    assert state.population["count"] == len(values) > unique_count
    assert state.population["count"] == sum(
        int((weights[r.key] * (r.fields["observed"] if masked else 1)).sum()) for r in records[:2]
    )
    for k, v in expected.items():
        close(np.asarray(state.stats[k]), np.asarray(v), values.dtype)
    changed = deepcopy(records)
    for i, r in enumerate(changed):
        if paired:
            r.fields["target"][:] = np.nan
        if i >= 2:
            r.fields["input"][:] = np.nan
        elif masked:
            r.fields["input"][~r.fields["observed"]] = 1e20
    assert pipeline.fit(manifest, MemoryReader(changed))["scale"].to_dict() == state.to_dict()
    replay = {"scale": NormalizationState.from_dict(json.loads(json.dumps(state.to_dict())))}
    before = replay["scale"].to_dict()
    patches = 0
    padded = 0
    max_restore_error = 0.0
    for part, rs in [("train", records[:2]), ("validation", records[2:4]), ("test", records[4:])]:
        for record in rs:
            prepared = pipeline.prepare_gather(record, stage=part, states=states)
            unlabeled = replace(
                record,
                fields={k: v for k, v in record.fields.items() if k != "target"},
                specs={k: v for k, v in record.specs.items() if k != "target"},
                validity={},
            )
            external = pipeline.prepare_gather(unlabeled, stage="predict", states=replay)
            # Restore a complete wavefield: real label where provided, otherwise
            # input. Masked input-only cases compare observed positions only.
            name = "target" if paired else "input"
            fusion = OverlapAccumulator(record.key, record.fields[name].shape)
            for ref in [r for r in expanded.members[part] if r.key == record.key]:
                view = pipeline.prepare_sample(prepared, ref, stage=part, states=states)
                pred = pipeline.prepare_sample(external, ref, stage="predict", states=replay)
                np.testing.assert_array_equal(view.fields["input"], pred.fields["input"])
                assert "target" not in pred.fields
                assert view.states["scale"].stats.keys() == state.stats.keys()
                for k in state.stats:
                    np.testing.assert_array_equal(view.states["scale"].stats[k], state.stats[k])
                sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
                x = record.fields["input"][sl]
                h, w = x.shape
                observed = record.fields["observed"][sl] if masked else np.ones_like(x, dtype=bool)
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
                        formula(record.fields["target"][sl], expected, method),
                        x.dtype,
                    )
                assert np.all(view.fields["input"][~view.structural] == 0)
                if paired:
                    assert np.all(view.fields["target"][~view.structural] == 0)
                fusion.add(
                    pipeline.restore(
                        view.fields[name],
                        view,
                        field=name,
                        kind="direct_noise" if paired else "signal",
                    ),
                    ref,
                )
                patches += 1
                padded += int(not view.structural.all())
            restored, coverage, _ = fusion.finish()
            assert coverage.all()
            eligible = (
                record.fields["observed"]
                if masked and not paired
                else np.ones_like(restored, dtype=bool)
            )
            close(restored[eligible], record.fields[name][eligible], record.fields[name].dtype)
            max_restore_error = max(
                max_restore_error,
                float(np.abs(restored[eligible] - record.fields[name][eligible]).max()),
            )
    assert replay["scale"].to_dict() == before
    return {
        "status": "passed",
        "method": method,
        "masked": masked,
        "pipeline": steps,
        "gather_ids": {p: [r.key.gather_id for r in members[p]] for p in members},
        "train_patch_count": len(expanded.members["train"]),
        "train_observed_occurrences": len(values),
        "train_unique_covered_observed_points": unique_count,
        "patches_checked": patches,
        "padded_patches": padded,
        "max_restore_abs_error": max_restore_error,
        "state": state.to_dict(),
    }


def test_overlap_statistics_use_occurrences_not_unique_points():
    x = np.array([[0.0, 0.0, 10.0, 0.0, 0.0]], dtype="float64")
    r = GatherRecord(
        {"input": x},
        {"input": FieldSpec(("trace", "time"), "observed")},
        np.arange(1),
        key=GatherKey("f05", 1, 0),
    )
    manifest = SplitManifest(
        (), {p: (whole(r),) for p in ["train", "validation", "test"]}, {}, False
    )
    # Hand-enumerated windows [0:3] and [2:5], middle value occurs twice.
    p = Pipeline(spec("mean_std", False, False, size=(2, 3), stride=(1, 2)))
    state = p.fit(manifest, MemoryReader([r]))["scale"]
    expected = np.array([0, 0, 10, 10, 0, 0], dtype="float64")
    assert state.population["count"] == 6  # excludes the padded second trace
    np.testing.assert_allclose(state.stats["mean"], expected.mean(), rtol=1e-14)
    np.testing.assert_allclose(state.stats["std"], expected.std(), rtol=1e-14)
    assert not np.isclose(state.stats["mean"], x.mean())
    before = Pipeline(list(reversed(spec("mean_std", False, False, size=(2, 3), stride=(1, 2)))))
    base = before.fit(manifest, MemoryReader([r]))["scale"]
    assert base.population["count"] == 5 and float(base.stats["mean"]) == 2.0


@pytest.mark.parametrize("masked", [False, True])
def test_f05_train_checkpoint_and_frozen_input_only_predict(tmp_path, masked):
    rng = np.random.default_rng(72)
    records = []
    for i in range(4):
        x = rng.normal(2 + i, 1, (19, 37)).astype("float32")
        rec = GatherRecord(
            {"input": x, "target": x * 0.4},
            {
                "input": FieldSpec(("trace", "time"), "observed"),
                "target": FieldSpec(("trace", "time"), "noise", related_to="input"),
            },
            np.arange(19),
        )
        records.append(add_mask(rec, 42 + i) if masked else rec)
    source = write_dataset(tmp_path / "paired.h5", records)
    cfg = experiment("unet", "global")
    cfg["data_pipeline"] = spec("mean_std", masked, size=(16, 32), stride=(8, 16))
    cfg["task"].update(target_meaning="noise", output_meaning="noise")
    cfg["inference"]["kind"] = "direct_noise"
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    result = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    ckpt = load_checkpoint(result.artifacts["checkpoint"])
    assert ckpt["history"][0]["train"]["updates"] == 1
    assert ckpt["pipeline_states"]["scale"]["population"]["counting"] == "occurrences"
    external = [
        replace(
            r,
            fields={k: v for k, v in r.fields.items() if k != "target"},
            specs={k: v for k, v in r.specs.items() if k != "target"},
        )
        for r in records[:1]
    ]
    dest = write_dataset(tmp_path / "external.h5", external)
    Path(source.path).rename(tmp_path / "training-unavailable.h5")
    output = predict(
        result.artifacts["checkpoint"], dest, runtime={"output_dir": str(tmp_path / "predict")}
    )
    rec = next(read_predictions(output.artifacts["predictions"]))
    assert rec.coverage.all() and np.isfinite(rec.prediction).all()
    assert output.artifacts["metrics_status"] == "not_applicable"


@pytest.mark.parametrize(
    "dataset,env,ids",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403]),
    ],
)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("masked", [False, True])
def test_real_f05(dataset, env, ids, method, masked):
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} to verify F05 on existing HDF5")
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids]
        refs = store.refs
    if dataset == "segc3":
        assert [int(r.headers["ffid"][0]) for r in records] == [1, 1, 2, 2, 3, 3]
    if masked:
        records = [add_mask(r, 42 + i) for i, r in enumerate(records)]
    result = audit(records, refs, method, masked)
    result.update(
        dataset=dataset,
        source=path,
        scope="six complete selected gathers; no real-data model training",
    )
    directory = os.environ.get("SEISMIC_F05_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{dataset}_{method}_{'observed' if masked else 'full'}.json").write_text(
            json.dumps(result, indent=2)
        )
