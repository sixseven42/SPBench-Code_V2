"""E01: explicit field roles, unchanged discrete labels and distinct masks."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seismic.api import open_dataset, split_dataset, train, predict
from seismic.data import FieldSpec, GatherRecord
from seismic.data.loading import GatherDataset, collate_samples
from seismic.data.split import SplitManifest
from seismic.data.storage import write_dataset
from seismic.evaluation import evaluate_prediction
from seismic.processing import Pipeline, OverlapAccumulator
from seismic.training import masked_mse
from seismic.training.runner import load_checkpoint
from seismic.outputs import read_predictions
from tests.helpers.normalization import MemoryReader, whole, expected_stats, formula, close
from tests.helpers.experiments import experiment

ROLES = {"input": "seismic", "target": "supervision"}


def enrich(record, kind):
    """Test-only masks; step labels are alignment fixtures, never picked truth."""
    x = record.fields["input"].copy()
    h, w = x.shape
    t, u = np.indices(x.shape)
    observed = t % 3 != 1
    valid = (t + u) % 5 != 0
    if kind == "step_mask":
        y = u >= ((t * 7 + 2) % w)
    elif "target" in record.fields:
        y = record.fields["target"].copy()
    else:
        y = (x * 20 + 5).astype(x.dtype)
    if kind != "step_mask":
        y[~valid] = np.nan
    x[~observed] = np.nan
    return replace(
        record,
        fields={"seismic": x, "supervision": y, "observed": observed},
        specs={
            "seismic": FieldSpec(("trace", "time"), "observed"),
            "supervision": FieldSpec(("trace", "time"), kind, related_to="seismic"),
            "observed": FieldSpec(("trace", "time"), "observation_mask", related_to="seismic"),
        },
        validity={"supervision": valid},
    )


def pipeline_for(scope, kind, size=(8, 8), stride=(4, 4)):
    norm = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "scope": scope,
            "method": "max_abs" if scope == "patch" else "mean_std",
            "state_source": "input",
            "apply_to": ["input"] if kind == "step_mask" else ["input", "target"],
            "observed_mask": "observed",
            "missing_fill": 0.0,
        },
    }
    patch = {
        "id": "windows",
        "name": "patchify",
        "params": {"size": list(size), "stride": list(stride)},
    }
    return Pipeline([patch, norm] if scope == "patch" else [norm, patch])


def mapped_records(records, pipeline):
    # Exercise the same role mapper that public training and prediction consume.
    mapper = GatherDataset((), (), pipeline, stage="train", field_mapping=ROLES)
    return [mapper._map(r) for r in records]


def audit(records, manifest, pipeline, kind):
    mapped = mapped_records(records, pipeline)
    reader = MemoryReader(mapped)
    states = pipeline.fit(manifest, reader)
    params = next(s["params"] for s in pipeline.steps if s["name"] == "normalize")
    scope, method = params["scope"], params["method"]
    train_values = np.concatenate(
        [
            reader.records[s.key].fields["input"][reader.records[s.key].fields["observed"]]
            for s in manifest.members["train"]
        ]
    )
    global_stats = expected_stats(train_values, method)
    if scope == "global":
        assert states["scale"].population["count"] == train_values.size
        changed = deepcopy(mapped)
        train_keys = {s.key for s in manifest.members["train"]}
        for r in changed:
            r.validity["target"][:] = False
            r.fields["target"][:] = True if kind == "step_mask" else np.nan
            if r.key not in train_keys:
                r.fields["input"][:] = np.nan
        assert (
            pipeline.fit(manifest, MemoryReader(changed))["scale"].to_dict()
            == states["scale"].to_dict()
        )
    expanded = pipeline.expand_manifest(manifest)
    patches, padded, missing_supervised = 0, 0, 0
    for stage, refs in expanded.members.items():
        for key in dict.fromkeys(s.key for s in refs):
            r = reader.records[key]
            prepared = pipeline.prepare_gather(r, stage=stage, states=states)
            unlabeled = replace(
                r,
                fields={k: v for k, v in r.fields.items() if k not in {"target", "supervision"}},
                specs={k: v for k, v in r.specs.items() if k not in {"target", "supervision"}},
                validity={},
            )
            prediction = pipeline.prepare_gather(unlabeled, stage="predict", states=states)
            fusion = OverlapAccumulator(key, r.fields["input"].shape)
            for ref in [s for s in refs if s.key == key]:
                view = pipeline.prepare_sample(prepared, ref, stage=stage, states=states)
                pred = pipeline.prepare_sample(prediction, ref, stage="predict", states=states)
                np.testing.assert_array_equal(view.fields["input"], pred.fields["input"])
                assert set(pred.fields) == {"input", "observed"}
                sl = np.s_[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop]
                raw = r.fields["input"][sl]
                h, w = raw.shape
                obs = r.fields["observed"][sl]
                valid = r.validity["target"][sl]
                y = r.fields["target"][sl]
                values = raw[obs] if scope == "patch" else r.fields["input"][r.fields["observed"]]
                stats = global_stats if scope == "global" else expected_stats(values, method)
                for k, v in stats.items():
                    close(np.asarray(view.states["scale"].stats[k]), np.asarray(v), raw.dtype)
                close(
                    view.fields["input"][:h, :w][obs], formula(raw[obs], stats, method), raw.dtype
                )
                np.testing.assert_array_equal(view.fields["observed"][:h, :w], obs)
                np.testing.assert_array_equal(view.validity["target"][:h, :w], valid)
                np.testing.assert_array_equal(view.fields["supervision"][:h, :w], y)
                assert np.all(view.fields["input"][:h, :w][~obs] == 0)
                expected_target = np.zeros(ref.patch_shape, dtype=np.float64)
                if kind == "step_mask":
                    np.testing.assert_array_equal(view.fields["target"][:h, :w], y)
                    assert view.fields["target"].dtype == np.dtype(bool)
                    expected_target[:h, :w] = y
                else:
                    expected_target[:h, :w][valid] = formula(y[valid], stats, method)
                    close(view.fields["target"], expected_target, raw.dtype)
                assert not view.structural[h:].any() and not view.structural[:, w:].any()
                assert (
                    not view.validity["target"][h:].any()
                    and not view.validity["target"][:, w:].any()
                )
                assert np.all(view.fields["target"][~view.structural] == 0)
                batch = collate_samples([view])
                assert batch.fields["target"].dtype == torch.float32
                assert batch.label_validity["target"].dtype == batch.structural.dtype == torch.bool
                eligible = batch.structural & batch.label_validity["target"]
                count_expected = int(valid.sum())
                # Observation gaps must remain supervised when their labels exist.
                missing_supervised += int((valid & ~obs).sum())
                output = torch.zeros_like(batch.fields["target"], requires_grad=True)
                loss, count, numerator = masked_mse(
                    output, batch.fields["target"], batch.structural, batch.label_validity["target"]
                )
                assert count == count_expected
                gold = expected_target[:h, :w][valid].astype(np.float32)
                close(
                    np.asarray(numerator),
                    np.asarray(np.square(gold.astype(np.float64)).sum()),
                    np.float32,
                )
                loss.backward()
                assert torch.all(output.grad[~eligible] == 0)
                restored = pipeline.restore(
                    view.fields["target"],
                    view,
                    field="target",
                    kind="direct_noise" if kind == "noise" else "signal",
                )
                fusion.add(
                    restored, ref, prediction_valid=view.structural & view.validity["target"]
                )
                patches += 1
                padded += int(not view.structural.all())
            restored, coverage, _ = fusion.finish()
            valid = r.validity["target"]
            np.testing.assert_array_equal(coverage, valid)
            close(restored[valid], r.fields["target"][valid], r.fields["input"].dtype)
            # A known +0.5 error gives MSE .25 only over valid labels, including
            # missing-input positions. This is a generic mask check, not a pick metric.
            metric = evaluate_prediction(
                r.fields["target"].astype(float) + 0.5,
                r.fields["target"],
                coverage=np.ones_like(valid),
                prediction_valid=np.ones_like(valid),
                label_valid=valid,
                metrics=["mse"],
            )
            assert metric["eligible_elements"] == int(valid.sum())
            assert metric["values"]["mse"] == 0.25
    assert missing_supervised > 0
    return dict(
        status="passed",
        scope=scope,
        kind=kind,
        patches=patches,
        padded=padded,
        missing_input_supervised_occurrences=missing_supervised,
        pipeline=pipeline.steps,
    )


@pytest.mark.parametrize("kind", ["clean", "noise", "step_mask"])
@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_e01_field_mapping_and_masks(tmp_path, kind, scope, dtype):
    rng = np.random.default_rng(81)
    records = [
        enrich(
            GatherRecord(
                {"input": rng.normal(2, 3, shape).astype(dtype)},
                {"input": FieldSpec(("trace", "time"), "observed")},
                np.arange(shape[0]),
            ),
            kind,
        )
        for shape in [(3, 11), (11, 10), (2, 7)]
    ]
    source = write_dataset(tmp_path / "fields.h5", records)
    pipeline = pipeline_for(scope, kind)
    manifest = split_dataset(source, {"assignment": "sequential", "counts": [1, 1, 1]})
    with open_dataset(source) as store:
        records = list(store)
    result = audit(records, manifest, pipeline, kind)
    assert result["padded"] > 0
    mapper = GatherDataset(source, (), pipeline, stage="train", field_mapping=ROLES)
    try:
        states = pipeline.fit(manifest, SimpleNamespace(read=mapper.read_record))
        samples = pipeline.expand_manifest(manifest).members["train"]
        loader = GatherDataset(
            source, samples, pipeline, stage="train", states=states, field_mapping=ROLES
        )
        try:
            view = loader[0]
            np.testing.assert_array_equal(
                view.record.validity["target"], records[0].validity["supervision"]
            )
            assert view.record.specs["target"].meaning == kind
            assert tuple(collate_samples([view]).fields["input"].shape) == (1, 1, 8, 8)
        finally:
            loader.close()
    finally:
        mapper.close()


@pytest.mark.parametrize("kind", ["clean", "noise"])
def test_e01_waveform_role_training_and_unlabeled_prediction(tmp_path, kind):
    rng = np.random.default_rng(93)
    records = [
        enrich(
            GatherRecord(
                {"input": rng.normal(2, 1, (9, 18)).astype("float32")},
                {"input": FieldSpec(("trace", "time"), "observed")},
                np.arange(9),
            ),
            kind,
        )
        for _ in range(4)
    ]
    source = write_dataset(tmp_path / "paired.h5", records)
    cfg = experiment("unet", "gather")
    cfg["data"]["roles"] = ROLES
    cfg["data_pipeline"] = pipeline_for("gather", kind, (16, 16), (8, 8)).steps
    cfg["task"].update(target_meaning=kind, output_meaning=kind)
    cfg["inference"]["kind"] = "direct_noise" if kind == "noise" else "signal"
    cfg["trainer"]["params"].update(max_train_batches=1, max_validation_batches=1)
    run = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    assert load_checkpoint(run.artifacts["checkpoint"])["history"][0]["train"]["updates"] == 1
    external = deepcopy(records[0])
    external.fields.pop("supervision")
    external.specs.pop("supervision")
    external.validity = {}
    dest = write_dataset(tmp_path / "external.h5", [external])
    Path(source.path).rename(tmp_path / "training-unavailable.h5")
    result = predict(
        run.artifacts["checkpoint"], dest, runtime={"output_dir": str(tmp_path / "predict")}
    )
    prediction = next(read_predictions(result.artifacts["predictions"]))
    assert prediction.coverage.all() and np.isfinite(prediction.prediction).all()
    assert result.artifacts["metrics_status"] == "not_applicable"


@pytest.mark.parametrize(
    "dataset,env,ids,kind",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306], "step_mask"),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403], "noise"),
    ],
)
@pytest.mark.parametrize("scope", ["global", "gather", "patch"])
def test_real_e01(dataset, env, ids, kind, scope):
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for bounded E01 checks")
    with open_dataset(path) as store:
        originals = [store.read(store.keys[i]) for i in ids]
        records = [enrich(r, kind) for r in originals]
        refs = store.refs
    manifest = SplitManifest(
        refs,
        {
            p: tuple(whole(r) for r in originals[i : i + 2])
            for p, i in [("train", 0), ("validation", 2), ("test", 4)]
        },
        {"purpose": "bounded E01 field audit"},
        False,
    )
    result = audit(records, manifest, pipeline_for(scope, kind, (128, 256), (64, 128)), kind)
    result.update(
        source=path,
        dataset=dataset,
        selected_gathers=ids,
        label_evidence="synthetic step labels for alignment only"
        if kind == "step_mask"
        else "existing noise waveform; synthetic validity mask",
    )
    directory = os.environ.get("SEISMIC_E01_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{dataset}_{scope}.json").write_text(json.dumps(result, indent=2))
