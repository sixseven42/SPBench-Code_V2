from dataclasses import replace
import shutil
import h5py
import numpy as np
import pytest
from seismic.api import open_dataset, update_metadata
from seismic.data.records import FieldSpec
from seismic.data.storage import write_dataset
from tests.helpers.data import record


@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "int8", "int16", "int32", "uint64", "complex128"]
)
def test_ragged_roundtrip(tmp_path, dtype):
    expected = [record(n, dtype) for n in (2, 4, 1)]
    ref = write_dataset(tmp_path / "x.h5", expected)
    with open_dataset(ref) as store:
        assert len(store) == 3
        for i, (actual, source) in enumerate(zip(store, expected)):
            assert actual.key.gather_id == i
            for group in ("fields", "headers", "geometry", "validity"):
                for name, array in getattr(source, group).items():
                    np.testing.assert_array_equal(getattr(actual, group)[name], array)
                    assert getattr(actual, group)[name].dtype == array.dtype
            assert actual.sampling == source.sampling
    with pytest.raises(RuntimeError, match="closed"):
        store.read(store.keys[0])
    with h5py.File(ref.path) as handle:
        assert handle["gathers/0/fields/input"].compression is None


def test_atomic_failure_and_no_overwrite(tmp_path):
    path = tmp_path / "x.h5"

    def bad():
        yield record()
        raise RuntimeError("injected read failure")

    with pytest.raises(RuntimeError, match="injected"):
        write_dataset(path, bad())
    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="No gathers"):
        write_dataset(path, [])
    write_dataset(path, [record()])
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_dataset(path, [record(4)])
    assert path.read_bytes() == before
    # Atomic publication must also survive a noncooperating creator racing us.
    other = tmp_path / "race.h5"

    def racing():
        yield record()
        other.write_bytes(b"owned by another writer")

    with pytest.raises(FileExistsError):
        write_dataset(other, racing())
    assert other.read_bytes() == b"owned by another writer"


def test_metadata_transaction_lock_revision(tmp_path):
    ref = write_dataset(tmp_path / "x.h5", [record()])
    patch = {"gathers": {"0": {"sampling": {"dt_seconds": 0.002}, "headers": {"line": [2, 2, 2]}}}}
    with open_dataset(ref) as store:
        with pytest.raises(RuntimeError, match="in use"):
            update_metadata(ref, patch, expected_revision=1)
    updated = update_metadata(ref, patch, expected_revision=1)
    assert updated.file_id == ref.file_id and updated.revision == 2
    with pytest.raises(ValueError, match="revision changed"):
        with open_dataset(ref):
            pass
    with open_dataset(updated) as store:
        actual = next(iter(store))
        np.testing.assert_array_equal(actual.fields["input"], record().fields["input"])
        assert actual.sampling["dt_seconds"] == 0.002
        np.testing.assert_array_equal(actual.headers["line"], [2, 2, 2])
    before = (tmp_path / "x.h5").read_bytes()
    with pytest.raises(ValueError, match="Revision"):
        update_metadata(updated.path, patch, expected_revision=1)
    with pytest.raises(ValueError):
        update_metadata(
            updated, {"gathers": {"0": {"sampling": {"dt_seconds": -1}}}}, expected_revision=2
        )
    assert (tmp_path / "x.h5").read_bytes() == before
    with pytest.raises(ValueError, match="identity"):
        update_metadata(replace(updated, file_id="wrong"), patch, expected_revision=2)


def test_union_duplicate_and_invalid_file(tmp_path):
    a = write_dataset(tmp_path / "a.h5", [record(1)])
    b = write_dataset(tmp_path / "b.h5", [record(2), record(3)])
    with open_dataset([b, a]) as store:
        assert [x.key.file_id for x in store] == [b.file_id, b.file_id, a.file_id]
    shutil.copyfile(a.path, tmp_path / "copy.h5")
    with pytest.raises(ValueError, match="Duplicate"):
        with open_dataset([a, tmp_path / "copy.h5"]):
            pass
    with h5py.File(a.path, "r+") as handle:
        handle.attrs["complete"] = False
    with pytest.raises(ValueError, match="Incomplete"):
        with open_dataset(a):
            pass


def test_record_rejects_implicit_alignment():
    rec = record()
    rec.validity["input"] = np.ones(3, dtype=bool)
    with pytest.raises(ValueError, match="exactly"):
        rec.validate()
    rec.validity.clear()
    rec.specs["input"] = FieldSpec(("trace", "time"), "noise", related_to="absent")
    with pytest.raises(ValueError, match="absent"):
        rec.validate()
