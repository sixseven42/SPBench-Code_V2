import json
import subprocess
import sys
import numpy as np
import pytest
import yaml
from seismic.api import import_data, open_dataset
from seismic.data.importers.segy import SegySource
from tests.helpers.data import config
from tests.helpers.segy import make_segy


def test_arrays_pairing_provenance_cli(tmp_path):
    x = np.arange(3 * 4 * 5, dtype="float64").reshape(3, 4, 5)
    np.savez(tmp_path / "a.npz", input=x, target=x + 1, valid=np.ones_like(x, dtype=bool))
    c = config("a.npz", "out.h5", "npz")
    c["sources"]["input"]["key"] = "input"
    c["sources"]["target"] = {
        "path": "a.npz",
        "format": "npz",
        "key": "target",
        "meaning": "clean",
        "related_to": "input",
    }
    c["sources"]["valid"] = {
        "path": "a.npz",
        "format": "npz",
        "key": "valid",
        "meaning": "label_validity",
        "validity_of": "target",
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(c))
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from seismic.cli import import_main;import_main()",
            str(tmp_path / "config.yaml"),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    with open_dataset(result["dataset"]["path"]) as store:
        for i, rec in enumerate(store):
            np.testing.assert_array_equal(rec.fields["input"], x[i])
            np.testing.assert_array_equal(rec.fields["target"], x[i] + 1)
            assert rec.fields["input"].dtype == x.dtype
            assert rec.provenance["fields"]["input"]["source_gather"] == i
            assert rec.provenance["fields"]["input"]["key"] == "input"
            assert rec.validity["target"].all()
    # Reimport changes storage UUID but keeps stable physical source provenance.
    c["output"] = str(tmp_path / "again.h5")
    for source in c["sources"].values():
        source["path"] = str(tmp_path / "a.npz")
    result2 = import_data(c)
    with open_dataset([result2.dataset, result["dataset"]["path"]]) as store:
        assert store.keys[0].file_id != store.keys[3].file_id
        assert store.read(store.keys[0]).provenance == store.read(store.keys[3]).provenance


@pytest.mark.parametrize("shape", [(3, 5), (2, 3, 5)])
def test_npy_preserves_integer_precision(tmp_path, shape):
    x = np.full(shape, 2**60 + 3, dtype="int64")
    np.save(tmp_path / "a.npy", x)
    result = import_data(config(tmp_path / "a.npy", tmp_path / "a.h5"))
    with open_dataset(result.dataset) as store:
        np.testing.assert_array_equal(next(iter(store)).fields["input"], x if x.ndim == 2 else x[0])


@pytest.mark.parametrize("endian", ["big", "little"])
@pytest.mark.parametrize("fmt,dtype", [(2, "int32"), (3, "int16"), (5, "float32"), (8, "int8")])
def test_segy_encoding_and_order(tmp_path, endian, fmt, dtype):
    x = np.arange(4 * 5, dtype=dtype).reshape(4, 5)
    if fmt == 2:
        x[0, 0] = 2**30 + 1
    make_segy(tmp_path / "a.sgy", x, endian=endian, fmt=fmt, ffids=[2, 1, 2, 1], extended=1)
    c = config(
        tmp_path / "a.sgy",
        tmp_path / "a.h5",
        "segy",
        {
            "name": "header_groups",
            "params": {"keys": [{"name": "ffid", "byte": 9, "dtype": "int32"}]},
        },
        trace_order=[{"name": "sequence", "byte": 1, "dtype": "int32"}],
        geometry=True,
        metadata={"dt_seconds": 0.002},
    )
    result = import_data(c)
    assert result.summary["endian"]["input"] == endian
    assert len(result.summary["metadata_conflicts"]) == 2
    with open_dataset(result.dataset) as store:
        records = list(store)
        for rec, indices in zip(records, ([3, 1], [2, 0])):
            np.testing.assert_array_equal(rec.source_indices, indices)
            np.testing.assert_array_equal(rec.fields["input"], x[indices])
            assert rec.fields["input"].dtype == np.dtype(dtype)
            assert rec.sampling["dt_seconds"] == 0.008
            np.testing.assert_allclose(
                rec.geometry["source_x"], (100 + np.array(indices)) / 10, rtol=1e-15, atol=0
            )


@pytest.mark.parametrize("endian", ["big", "little"])
def test_ibm_exact_full_range(tmp_path, endian):
    words = np.array(
        [[0, 0x41100000, 0xC1200000, 0x7FFFFFFF, 0x00100000, 0x80100000]], dtype="uint32"
    )
    make_segy(tmp_path / "a.sgy", words, endian=endian, fmt=1)
    source = SegySource(tmp_path / "a.sgy")
    try:
        expected = np.array(
            [[0.0, 1.0, -2.0, float((2**24 - 1) * 2**228), 2.0**-260, -(2.0**-260)]],
            dtype="float64",
        )
        np.testing.assert_array_equal(source.read([0]), expected)
        assert source.read([0]).dtype == np.dtype("float64")
    finally:
        source.close()


def test_fixed_tail_pair_endian_and_ragged(tmp_path):
    x = np.arange(35, dtype="float32").reshape(7, 5)
    make_segy(tmp_path / "x.sgy", x, ffids=[2, 1, 2, 3, 1, 3, 3])
    make_segy(tmp_path / "y.sgy", x + 100, endian="little", ffids=[0] * 7)
    c = config(
        tmp_path / "x.sgy",
        tmp_path / "x.h5",
        "segy",
        {
            "name": "header_groups",
            "params": {"keys": [{"name": "ffid", "byte": 9, "dtype": "int32"}]},
        },
    )
    c["sources"]["target"] = {"path": str(tmp_path / "y.sgy"), "format": "segy", "meaning": "clean"}
    result = import_data(c)
    with open_dataset(result.dataset) as store:
        assert [rec.fields["input"].shape[0] for rec in store] == [2, 2, 3]
        for rec in store:
            np.testing.assert_array_equal(rec.fields["target"], rec.fields["input"] + 100)
    c["output"] = str(tmp_path / "fixed.h5")
    c["organization"] = {"name": "fixed_traces", "params": {"traces_per_gather": 3}}
    result = import_data(c)
    assert result.dataset.count == 2 and result.summary["discarded_traces"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "object",
        "rank",
        "missing_key",
        "pair_shape",
        "unknown",
        "format",
        "revision",
        "trace_ns",
        "truncated",
    ],
)
def test_invalid_sources_do_not_publish(tmp_path, case):
    np.save(tmp_path / "x.npy", np.ones((2, 3)))
    c = config(tmp_path / "x.npy", tmp_path / "out.h5")
    if case == "object":
        np.save(tmp_path / "x.npy", np.array([[{}]], dtype=object))
    elif case == "rank":
        np.save(tmp_path / "x.npy", np.ones((1, 2, 3, 4)))
    elif case == "missing_key":
        np.savez(tmp_path / "x.npz", x=np.ones((2, 3)))
        c["sources"]["input"].update(path=str(tmp_path / "x.npz"), format="npz", key="absent")
    elif case == "pair_shape":
        np.save(tmp_path / "y.npy", np.ones((3, 3)))
        c["sources"]["target"] = {
            "path": str(tmp_path / "y.npy"),
            "format": "npy",
            "meaning": "clean",
        }
    elif case == "unknown":
        c["surprise"] = True
    else:
        path = tmp_path / "x.sgy"
        make_segy(path, np.ones((2, 3), dtype="float32"))
        c = config(
            path,
            tmp_path / "out.h5",
            "segy",
            {"name": "fixed_traces", "params": {"traces_per_gather": 1}},
        )
        data = bytearray(path.read_bytes())
        if case == "format":
            data[3224:3226] = (6).to_bytes(2, "big")
        if case == "revision":
            data[3500:3502] = (512).to_bytes(2, "big")
        if case == "trace_ns":
            data[3714:3716] = (4).to_bytes(2, "big")
        if case == "truncated":
            data = data[:-1]
        path.write_bytes(data)
    with pytest.raises((ValueError, TypeError)):
        import_data(c)
    assert not (tmp_path / "out.h5").exists()


def test_composite_groups_ties_labels_and_header_bounds(tmp_path):
    x = np.arange(25, dtype="float32").reshape(5, 5)
    make_segy(tmp_path / "a.sgy", x, ffids=[30, 20, 30, 10, 10], lines=[2, 1, 2, 1, 2])
    mask = np.zeros_like(x)
    mask[:, 2:] = 1
    mask[0] = 0
    make_segy(tmp_path / "mask.sgy", mask, ffids=[0] * 5)
    c = config(
        tmp_path / "a.sgy",
        tmp_path / "a.h5",
        "segy",
        {
            "name": "header_groups",
            "params": {
                "keys": [
                    {"name": "line", "byte": 13, "dtype": "int32"},
                    {"name": "point", "byte": 9, "dtype": "int32"},
                ]
            },
        },
        trace_order=[{"name": "point", "byte": 9, "dtype": "int32"}],
    )
    c["sources"]["target"] = {
        "path": str(tmp_path / "mask.sgy"),
        "format": "segy",
        "meaning": "first_break_step_mask",
    }
    result = import_data(c)
    with open_dataset(result.dataset) as store:
        for rec, indices in zip(store, ([3], [1], [4], [0, 2])):
            np.testing.assert_array_equal(rec.source_indices, indices)
            np.testing.assert_array_equal(rec.fields["target"], mask[indices])
            assert not rec.validity
    c["output"] = str(tmp_path / "invalid.h5")
    c["headers"] = [{"name": "bad", "byte": 239, "dtype": "int32"}]
    with pytest.raises(ValueError, match="240-byte"):
        import_data(c)


def test_nonfinite_signed_zero_big_endian_array(tmp_path):
    x = np.array([[0.0, -0.0, np.nan, np.inf, -np.inf]], dtype=">f8")
    np.save(tmp_path / "x.npy", x)
    result = import_data(config(tmp_path / "x.npy", tmp_path / "x.h5"))
    with open_dataset(result.dataset) as store:
        actual = next(iter(store)).fields["input"]
        np.testing.assert_array_equal(actual, x)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(x))
        assert actual.dtype == x.dtype


def test_compressed_npz_and_metadata_absence(tmp_path):
    x = np.ones((3, 4), dtype="float32")
    np.savez_compressed(tmp_path / "x.npz", data=x)
    c = config(tmp_path / "x.npz", tmp_path / "x.h5", "npz")
    c["sources"]["input"]["key"] = "data"
    result = import_data(c)
    with open_dataset(result.dataset) as store:
        rec = next(iter(store))
        assert rec.sampling == {} and rec.geometry == {}
    c["output"] = str(tmp_path / "metadata.h5")
    c["metadata"] = {"dt_seconds": 0.004}
    result = import_data(c)
    with open_dataset(result.dataset) as store:
        assert next(iter(store)).sampling == {"dt_seconds": 0.004}


def test_empty_group_and_time_mismatch(tmp_path):
    make_segy(tmp_path / "a.sgy", np.ones((2, 3), dtype="float32"))
    c = config(
        tmp_path / "a.sgy",
        tmp_path / "empty.h5",
        "segy",
        {"name": "fixed_traces", "params": {"traces_per_gather": 3}},
    )
    with pytest.raises(ValueError, match="No gathers"):
        import_data(c)
    c["organization"]["params"]["traces_per_gather"] = 1
    make_segy(tmp_path / "b.sgy", np.ones((2, 3), dtype="float32"), dt=4000)
    c["sources"]["target"] = {"path": str(tmp_path / "b.sgy"), "format": "segy", "meaning": "clean"}
    with pytest.raises(ValueError, match="intervals disagree"):
        import_data(c)
    assert not (tmp_path / "empty.h5").exists()


def test_multikey_sort_keeps_pair_validity_geometry_and_stable_ties(tmp_path):
    """Hand-enumerated order checks all aligned fields, including tied sort keys."""
    x = np.arange(35, dtype="float32").reshape(7, 5)
    target = 1 - 2 * x
    valid = np.ones_like(x, dtype=bool)
    valid[::2, 1::2] = False
    make_segy(
        tmp_path / "input.sgy",
        x,
        ffids=[20, 10, 20, 10, 10, 30, 20],
        lines=[2, 1, 2, 1, 1, 2, 2],
    )
    make_segy(tmp_path / "target.sgy", target, endian="little", ffids=[0] * 7)
    make_segy(tmp_path / "valid.sgy", valid, ffids=[0] * 7)
    rank_a = np.array([1, 1, 0, 0, 0, 0, 1], dtype="int32")
    rank_b = np.array([2, 0, 0, 1, 1, 0, 1], dtype="int32")
    path = tmp_path / "input.sgy"
    data = bytearray(path.read_bytes())
    for i in range(7):
        start = 3600 + i * (240 + 5 * 4)
        for offset, value in ((16, rank_a[i]), (20, rank_b[i])):
            data[start + offset : start + offset + 4] = int(value).to_bytes(4, "big", signed=True)
    path.write_bytes(data)
    c = config(
        path,
        tmp_path / "paired.h5",
        "segy",
        {
            "name": "header_groups",
            "params": {
                "keys": [
                    {"name": "line", "byte": 13, "dtype": "int32"},
                    {"name": "ffid", "byte": 9, "dtype": "int32"},
                ]
            },
        },
        trace_order=[
            {"name": "rank_a", "byte": 17, "dtype": "int32"},
            {"name": "rank_b", "byte": 21, "dtype": "int32"},
        ],
        geometry=True,
    )
    c["sources"]["target"] = {
        "path": str(tmp_path / "target.sgy"),
        "format": "segy",
        "meaning": "noise",
        "related_to": "input",
    }
    c["sources"]["valid"] = {
        "path": str(tmp_path / "valid.sgy"),
        "format": "segy",
        "meaning": "label_validity",
        "validity_of": "target",
    }
    result = import_data(c)
    assert result.dataset.count == 3 and result.summary["discarded_traces"] == 0
    expected = ([3, 4, 1], [2, 6, 0], [5])
    with open_dataset(result.dataset) as store:
        for rec, indices, key in zip(store, expected, ((1, 10), (2, 20), (2, 30))):
            np.testing.assert_array_equal(rec.source_indices, indices)
            np.testing.assert_array_equal(rec.fields["input"], x[indices])
            np.testing.assert_array_equal(rec.fields["target"], target[indices])
            np.testing.assert_array_equal(rec.validity["target"], valid[indices])
            assert rec.validity["target"].dtype == np.dtype(bool)
            assert rec.specs["target"].meaning == "noise"
            assert rec.specs["target"].related_to == "input"
            for name, value in zip(("line", "ffid"), key):
                np.testing.assert_array_equal(rec.headers[name], np.full(len(indices), value))
            np.testing.assert_array_equal(rec.headers["rank_a"], rank_a[indices])
            np.testing.assert_array_equal(rec.headers["rank_b"], rank_b[indices])
            for name in ("source_x", "source_y", "receiver_x", "receiver_y"):
                np.testing.assert_allclose(
                    rec.geometry[name],
                    (100 + np.array(indices)) / 10,
                    rtol=1e-15,
                    atol=0,
                )
