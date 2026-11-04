"""Shared test-only patch splits helpers; no production registration."""

from copy import deepcopy
import os
import numpy as np
import pytest
from seismic.api import open_dataset
from seismic.data import FieldSpec
from seismic.processing import Pipeline
from seismic.api import split_dataset, load_manifest
from seismic.processing import (
    plan_patches,
)


METHODS = ["max_abs", "mean_std", "minmax", "pan2020_symmetric"]


def spec(method, masked, paired=True, size=(128, 256), stride=(64, 128)):
    params = {
        "method": method,
        "scope": "global",
        "state_source": "input",
        "apply_to": ["input", "target"] if paired else ["input"],
    }
    if masked:
        params.update(observed_mask="observed", missing_fill=0.0)
    return [
        {
            "id": "windows",
            "name": "patchify",
            "params": {"size": list(size), "stride": list(stride)},
        },
        {"id": "scale", "name": "normalize", "params": params},
    ]


def add_mask(record, seed):
    record = deepcopy(record)
    rng = np.random.default_rng(seed)
    observed = np.broadcast_to(
        rng.random((len(record.source_indices), 1)) > 0.4, record.fields["input"].shape
    ).copy()
    observed[::32] = True
    record.fields["observed"] = observed
    record.specs["observed"] = FieldSpec(("trace", "time"), "observation_mask", related_to="input")
    record.fields["input"][~observed] = np.nan
    return record


def steps(size, masked=False, paired=True):
    params = dict(
        method="max_abs",
        scope="patch",
        state_source="input",
        apply_to=["input", "target"] if paired else ["input"],
    )
    if masked:
        params.update(observed_mask="observed", missing_fill=0.0)
    return [
        {"id": "windows", "name": "patchify", "params": {"size": list(size), "stride": list(size)}},
        {"id": "scale", "name": "normalize", "params": params},
    ]


def samples_for(records, pipeline):
    return tuple(
        s
        for r in records
        for s in plan_patches(r.key, r.fields["input"].shape, pipeline.steps[0]["params"])
    )


def assert_allocation(manifest, samples, expected_counts):
    assert [len(manifest.members[p]) for p in ("train", "validation", "test")] == expected_counts
    order = np.random.Generator(np.random.PCG64(42)).permutation(len(samples))
    actual = [s for p in ("train", "validation", "test") for s in manifest.members[p]]
    assert actual == [samples[i] for i in order]
    assert len({s.sample_id for s in actual}) == len(samples)
    assert manifest.config["overlap_policy"] == "error"
    # Independently mark each original point with its partition; do not rely on
    # the splitter's interval implementation to assert isolation.
    owners = {s.key: np.full(s.original_shape, -1, dtype=np.int8) for s in samples}
    for i, part in enumerate(("train", "validation", "test")):
        for s in manifest.members[part]:
            region = owners[s.key][s.trace_start : s.trace_stop, s.time_start : s.time_stop]
            assert np.all((region == -1) | (region == i))
            region[:] = i
    assert all(np.all(v >= 0) for v in owners.values())
    assert any(len(np.unique(v)) > 1 for v in owners.values())


@pytest.fixture(
    scope="module",
    params=[
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306], 417, [11, 4, 3]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403], 125, [18, 6, 6]),
    ],
)
def real_split(request, tmp_path_factory):
    dataset, env, ids, width, counts = request.param
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} to audit F08 on existing HDF5")
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids]
    pipeline = Pipeline(steps((256, width), paired="target" in records[0].fields))
    samples = samples_for(records, pipeline)
    cfg = dict(unit="patch", assignment="random", ratios=[0.6, 0.2, 0.2], seed=42)
    manifest = split_dataset(path, cfg, samples=samples)
    assert_allocation(manifest, samples, counts)
    assert manifest.source_overlap_checked
    saved = tmp_path_factory.mktemp(dataset) / "split.json"
    manifest.save(saved)
    assert load_manifest(saved) == manifest
    return dataset, path, records, manifest, (256, width)
