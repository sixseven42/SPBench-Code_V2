from dataclasses import replace
import numpy as np
import pytest
from seismic.api import (
    import_data,
    open_dataset,
    split_dataset,
    split_sources,
    load_manifest,
    update_metadata,
)
from seismic.data.records import SampleRef
from seismic.data.storage import write_dataset
from tests.helpers.data import config
from tests.helpers.data import record
from tests.helpers.data import dataset


def test_ratio_random_exact_and_manifest(tmp_path):
    ref = dataset(tmp_path, n=8)
    c = {"assignment": "sequential", "ratios": [1, 1, 1]}
    split = split_dataset(ref, c)
    assert [len(v) for v in split.members.values()] == [3, 3, 2]
    c = {"assignment": "random", "counts": [4, 2, 2], "seed": 42}
    a = split_dataset(ref, c)
    b = split_dataset(ref, c)
    assert a == b and a.source_overlap_checked
    order = np.random.Generator(np.random.PCG64(42)).permutation(8)
    assert [s.key.gather_id for s in a.members["train"]] == order[:4].tolist()
    path = tmp_path / "split.json"
    a.save(path)
    assert load_manifest(path) == a
    with pytest.raises(FileExistsError):
        a.save(path)
    update_metadata(
        ref, {"gathers": {"0": {"sampling": {"dt_seconds": 0.004}}}}, expected_revision=1
    )
    with pytest.raises(ValueError, match="revision changed"):
        load_manifest(path)


def test_field_groups_source_local_and_constant(tmp_path):
    records = [record(2) for _ in range(6)]
    for i, r in enumerate(records):
        r.headers["ffid"][:] = i // 2
    ref = write_dataset(tmp_path / "a.h5", records)
    split = split_dataset(
        ref,
        {
            "unit": "field_group",
            "group_fields": ["ffid"],
            "assignment": "sequential",
            "counts": [1, 1, 1],
        },
    )
    assert [[s.key.gather_id for s in part] for part in split.members.values()] == [
        [0, 1],
        [2, 3],
        [4, 5],
    ]
    # No imported provenance exists in this low-level writer fixture.
    assert not split.source_overlap_checked
    records[0].headers["ffid"][1] = 9
    bad = write_dataset(tmp_path / "bad.h5", records)
    with pytest.raises(ValueError, match="not constant"):
        split_dataset(
            bad,
            {
                "unit": "field_group",
                "group_fields": ["ffid"],
                "assignment": "sequential",
                "counts": [1, 1, 1],
            },
        )


def test_explicit_independent_sources_and_reimport_overlap(tmp_path):
    ref = dataset(tmp_path, n=3)
    # Byte-identical reimports have different UUIDs but known original overlap.
    duplicate = import_data(config(tmp_path / "a.npy", tmp_path / "dup.h5")).dataset
    third = dataset(tmp_path, "third", n=4)
    with pytest.raises(ValueError, match="overlap"):
        split_sources({"train": ref, "validation": duplicate, "test": third})
    second = dataset(tmp_path, "second", n=5)
    split = split_sources({"train": ref, "validation": second, "test": third})
    assert [len(v) for v in split.members.values()] == [3, 5, 4]
    assert split.config["assignment"] == "explicit"


def test_patch_split_disjoint_and_overlap(tmp_path):
    ref = dataset(tmp_path, n=1)
    with open_dataset(ref) as store:
        key = store.keys[0]
    samples = [SampleRef(key, str(i), i, i + 1, 0, 5, (4, 5), (2, 6)) for i in range(3)]
    split = split_dataset(
        ref, {"unit": "patch", "assignment": "sequential", "counts": [1, 1, 1]}, samples=samples
    )
    assert split.source_overlap_checked
    samples[1] = replace(samples[1], trace_start=0)
    with pytest.raises(ValueError, match="overlap"):
        split_dataset(
            ref, {"unit": "patch", "assignment": "sequential", "counts": [1, 1, 1]}, samples=samples
        )


@pytest.mark.parametrize(
    "bad,reason",
    [
        ({"assignment": "sequential", "ratios": [0.9, 0.05, 0.05]}, "empty"),
        ({"assignment": "sequential", "counts": [1, 1, 1]}, "sum"),
        ({"assignment": "random", "counts": [4, 2, 2]}, "seed"),
        (
            {"assignment": "explicit", "members": {"train": [0], "validation": [1], "test": [1]}},
            "exactly once",
        ),
        ({"assignment": "sequential", "ratios": [1, 1, 1], "counts": [4, 2, 2]}, "exactly one"),
    ],
)
def test_bad_assignment_actionable(tmp_path, bad, reason):
    ref = dataset(tmp_path, n=8)
    with pytest.raises(ValueError, match=reason):
        split_dataset(ref, bad)
