from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
from seismic.api import open_dataset, split_dataset
from seismic.data import FieldSpec, GatherRecord, GatherKey
from seismic.processing import Pipeline, OverlapAccumulator, source_rng
from tests.helpers.data import dataset


def steps(scope="gather", method="max_abs", after=False):
    norm = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "method": method,
            "scope": scope,
            "state_source": "input",
            "apply_to": ["input", "target"],
        },
    }
    patch = {"id": "windows", "name": "patchify", "params": {"size": [4, 3], "overlap": 0.5}}
    return [patch, norm] if after else [norm, patch]


def paired_record():
    x = (np.arange(15, dtype="float32").reshape(3, 5) + 10) / 4
    return GatherRecord(
        {"input": x, "target": x * 0.75},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "clean"),
        },
        np.arange(3),
        {"dt_seconds": 0.004, "t0_seconds": 0.008},
        key=GatherKey("fixture", 1, 0),
    )


@pytest.mark.parametrize("scope,after", [("gather", False), ("patch", True), ("trace", False)])
def test_pipeline_prediction_without_labels_and_restore(scope, after):
    pipeline = Pipeline(steps(scope, after=after))
    record = paired_record()
    train = pipeline.prepare_gather(record, stage="train")
    unlabeled = replace(
        record, fields={"input": record.fields["input"]}, specs={"input": record.specs["input"]}
    )
    predict = pipeline.prepare_gather(unlabeled, stage="predict")
    refs = __import__("seismic.processing", fromlist=["plan_patches"]).plan_patches(
        record.key, (3, 5), pipeline.steps[pipeline.patch_index]["params"]
    )
    fusion = OverlapAccumulator(record.key, (3, 5))
    for ref in refs:
        a = pipeline.prepare_sample(train, ref, stage="train")
        b = pipeline.prepare_sample(predict, ref, stage="predict")
        np.testing.assert_array_equal(a.fields["input"], b.fields["input"])
        assert "target" not in b.fields
        restored = pipeline.restore(b.fields["input"], b, field="target")
        fusion.add(restored, ref)
    actual, coverage, _ = fusion.finish()
    assert coverage.all()
    np.testing.assert_allclose(actual, record.fields["input"], rtol=1e-5, atol=1e-6 * 14)


@pytest.mark.parametrize("after", [False, True])
def test_ordered_global_fit_population_and_state_identity(tmp_path, after):
    ref = dataset(tmp_path, n=5)
    manifest = split_dataset(ref, {"assignment": "sequential", "counts": [3, 1, 1]})
    spec = steps("global", method="mean_std", after=after)
    spec[1 if after else 0]["params"]["apply_to"] = ["input"]
    pipeline = Pipeline(spec)
    with open_dataset(ref) as store:
        states = pipeline.fit(manifest, store)
        expected = 3 * 4 * 5 if not after else 3 * 2 * 4 * 3
        assert states["scale"].population["count"] == expected
        record = store.read(store.keys[-1])
        view = pipeline.prepare_gather(record, stage="predict", states=states)
        sample = pipeline.expand_manifest(manifest).members["test"][0]
        view = pipeline.prepare_sample(view, sample, stage="predict", states=states)
        assert np.isfinite(view.fields["input"]).all()
        modified = [
            {
                "id": "gain",
                "name": "spherical_gain",
                "params": {"apply_to": ["input"], "t0_seconds": 0.0},
            }
        ] + spec
        other = Pipeline(modified)
        record.sampling = {"dt_seconds": 0.004}
        with pytest.raises(ValueError, match="different preceding"):
            prepared = other.prepare_gather(record, stage="predict", states=states)
            other.prepare_sample(prepared, sample, stage="predict", states=states)


def test_time_gain_keeps_patch_time_origin():
    record = paired_record()
    base = [
        {"id": "windows", "name": "patchify", "params": {"size": [2, 3], "stride": [1, 2]}},
        {
            "id": "gain",
            "name": "spherical_gain",
            "params": {"apply_to": ["input", "target"], "power": 1},
        },
    ]
    pipeline = Pipeline(base)
    from seismic.processing import plan_patches

    ref = plan_patches(record.key, (3, 5), base[0]["params"])[1]
    view = pipeline.prepare_sample(
        pipeline.prepare_gather(record, stage="train"), ref, stage="train"
    )
    expected = record.fields["input"][:2, 2:5] * (0.008 + np.arange(2, 5, dtype="float32") * 0.004)
    np.testing.assert_allclose(view.fields["input"], expected, rtol=1e-6, atol=1e-7)
    restored = pipeline.restore(view.fields["input"], view, field="input")
    np.testing.assert_allclose(restored, record.fields["input"][:2, 2:5], rtol=1e-5, atol=1e-6)


def test_synthetic_and_target_stages_and_local_rng(tmp_path):
    ref = dataset(tmp_path, n=3)
    with open_dataset(ref) as store:
        record = store.read(store.keys[0])
    record.fields["clean"] = record.fields.pop("input")
    record.specs = {"clean": FieldSpec(("trace", "time"), "clean")}
    record.provenance["fields"]["clean"] = record.provenance["fields"].pop("input")
    spec = [
        {
            "id": "noise",
            "name": "add_noise",
            "stages": ["train", "validation", "test"],
            "params": {
                "source": "clean",
                "output": "input",
                "kind": "gaussian",
                "snr_db": 5,
                "seed": 42,
            },
        },
        {
            "id": "target",
            "name": "target",
            "stages": ["train", "validation", "test"],
            "params": {"source": "clean", "output": "target", "kind": "copy"},
        },
    ] + steps()
    pipeline = Pipeline(spec)
    a = pipeline.prepare_gather(record, stage="train")
    b = pipeline.prepare_gather(record, stage="train")
    np.testing.assert_array_equal(a.fields["input"], b.fields["input"])
    # A different held-out member changes file hash but not this gather's RNG.
    changed = deepcopy(record)
    changed.provenance["fields"]["clean"]["source_sha256"] = "changed-file"
    args = {"input_field": "clean", "seed": 42, "stage": "train", "step_id": "noise"}
    np.testing.assert_array_equal(
        source_rng(record, **args).normal(size=10), source_rng(changed, **args).normal(size=10)
    )
    external = paired_record()
    assert set(pipeline.prepare_gather(external, stage="predict").fields) == {"input"}
    invalid = deepcopy(spec)
    invalid[0].pop("stages")
    with pytest.raises(ValueError, match="exclude predict"):
        Pipeline(invalid)


def test_patch_rng_does_not_read_other_windows(tmp_path):
    ref = dataset(tmp_path, n=1)
    with open_dataset(ref) as store:
        record = store.read(store.keys[0])
    from seismic.data import SampleRef

    sample = SampleRef(record.key, "first", 0, 1, 0, 5, (4, 5), (1, 5))
    changed = deepcopy(record)
    changed.fields["input"][1:] = 99999
    args = {
        "input_field": "input",
        "seed": 42,
        "stage": "train",
        "step_id": "noise",
        "sample": sample,
    }
    np.testing.assert_array_equal(
        source_rng(record, **args).normal(size=10), source_rng(changed, **args).normal(size=10)
    )


def test_residual_rejects_mismatched_input_domains():
    record = paired_record()
    spec = [
        {
            "id": "scale",
            "name": "normalize",
            "params": {
                "scope": "gather",
                "method": "mean_std",
                "state_source": "input",
                "apply_to": ["input"],
            },
        },
        {
            "id": "residual",
            "name": "target",
            "stages": ["train"],
            "params": {"source": "target", "input": "input", "output": "noise", "kind": "residual"},
        },
        {"id": "patch", "name": "patchify", "params": {"size": [4, 3], "stride": [2, 2]}},
    ]
    with pytest.raises(ValueError, match="different transform domains"):
        Pipeline(spec).prepare_gather(record, stage="train")
