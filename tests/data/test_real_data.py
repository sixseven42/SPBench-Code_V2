"""Opt-in bounded real SEG-Y validation; no model or reproduction claim."""

import math
import os
from pathlib import Path
import struct
import numpy as np
import pytest
from seismic.api import import_data, open_dataset, split_dataset
from tests.helpers.data import config


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REAL_SEGY"),
    reason="Set SEISMIC_REAL_SEGY for the bounded real-data check",
)
def test_seg45_bounded_import(tmp_path):
    source = Path(os.environ["SEISMIC_REAL_SEGY"])
    with source.open("rb") as handle:
        header = handle.read(3600)
        assert int.from_bytes(header[3224:3226], "big") == 1
        ns = int.from_bytes(header[3220:3222], "big")
        assert int.from_bytes(header[3504:3506], "big", signed=True) == 0
        trace_bytes = 240 + ns * 4
        payload = handle.read(603 * trace_bytes)
    assert len(payload) == 603 * trace_bytes
    bounded = tmp_path / "real_prefix.sgy"
    bounded.write_bytes(header + payload)
    result = import_data(
        config(
            bounded,
            tmp_path / "real.h5",
            "segy",
            {"name": "fixed_traces", "params": {"traces_per_gather": 201}},
        )
    )
    assert result.dataset.count == 3
    with open_dataset(result.dataset) as store:
        for gather, rec in enumerate(store):
            assert rec.fields["input"].shape == (201, ns)
            assert rec.sampling["dt_seconds"] == 0.008
            for local in (0, 100, 200):
                original = gather * 201 + local
                raw = payload[original * trace_bytes + 240 : (original + 1) * trace_bytes]
                expected = []
                for (word,) in struct.iter_unpack(">I", raw):
                    sign = -1 if word >> 31 else 1
                    expected.append(
                        sign
                        * math.ldexp(float(word & 0xFFFFFF), 4 * ((word >> 24 & 127) - 64) - 24)
                    )
                np.testing.assert_array_equal(rec.fields["input"][local], expected)
    split = split_dataset(result.dataset, {"assignment": "sequential", "counts": [1, 1, 1]})
    assert split.source_overlap_checked


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_C3NA_SEGY"),
    reason="Set SEISMIC_C3NA_SEGY for the real ragged header-181 check",
)
def test_c3na_header181_ragged_import(tmp_path):
    """Retain three complete real groups with distinct trace counts.

    Expected grouping and waveform values come directly from raw bytes,
    independently of the production header and IBM decoder implementations.
    """
    source = Path(os.environ["SEISMIC_C3NA_SEGY"])
    with source.open("rb") as handle:
        header = handle.read(3600)
    assert int.from_bytes(header[3224:3226], "big") == 1
    assert int.from_bytes(header[3504:3506], "big", signed=True) == 0
    ns = int.from_bytes(header[3220:3222], "big")
    record_bytes = 240 + ns * 4
    count, remainder = divmod(source.stat().st_size - 3600, record_bytes)
    assert remainder == 0
    raw = np.memmap(source, mode="r", dtype="uint8")
    try:
        group_values = np.ndarray(
            (count,),
            dtype=">i4",
            buffer=raw,
            offset=3600 + 180,
            strides=(record_bytes,),
        ).astype("int32")
        values, counts = np.unique(group_values, return_counts=True)
        distinct_counts, representatives = np.unique(counts, return_index=True)
        assert len(distinct_counts) >= 3, "This check needs three different gather sizes"
        selected_values = np.sort(values[representatives[:3]])
        original_indices = np.flatnonzero(np.isin(group_values, selected_values))
        raw_records = np.ndarray(
            (count, record_bytes),
            dtype="uint8",
            buffer=raw,
            offset=3600,
            strides=(record_bytes, 1),
        )
        bounded = tmp_path / "c3na_three_groups.sgy"
        with bounded.open("wb") as handle:
            handle.write(header)
            for start in range(0, len(original_indices), 512):
                handle.write(raw_records[original_indices[start : start + 512]].tobytes())
        result = import_data(
            {
                "sources": {
                    "input": {"path": str(bounded), "format": "segy", "meaning": "observed"}
                },
                "primary_source": "input",
                "organization": {
                    "name": "header_groups",
                    "params": {
                        "keys": [{"name": "group_181", "byte": 181, "dtype": "int32"}],
                    },
                },
                "output": str(tmp_path / "ragged.h5"),
            }
        )
        assert result.dataset.count == 3
        assert result.summary["discarded_traces"] == 0
        assert result.summary["retained_traces"] == len(original_indices)
        source_words = np.ndarray(
            (count, ns),
            dtype=">u4",
            buffer=raw,
            offset=3600 + 240,
            strides=(record_bytes, 4),
        )
        seen = np.zeros(len(original_indices), dtype=bool)
        with open_dataset(result.dataset) as store:
            for i, record in enumerate(store):
                positions = np.flatnonzero(group_values[original_indices] == selected_values[i])
                np.testing.assert_array_equal(record.source_indices, positions)
                assert not seen[positions].any()
                seen[positions] = True
                np.testing.assert_array_equal(
                    record.headers["group_181"], np.full(len(positions), selected_values[i])
                )
                assert record.fields["input"].shape == (len(positions), ns)
                assert record.fields["input"].dtype == np.dtype("float64")
                assert record.sampling == {"dt_seconds": 0.008, "t0_seconds": 0.0}
                for start in range(0, len(positions), 512):
                    words = source_words[original_indices[positions[start : start + 512]]].astype(
                        "uint32"
                    )
                    expected = (
                        np.where(words >> 31, -1.0, 1.0)
                        * ((words & 0xFFFFFF).astype("float64") / 2.0**24)
                        * np.power(16.0, ((words >> 24) & 127).astype("int32") - 64)
                    )
                    actual = record.fields["input"][start : start + 512]
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
        assert seen.all()
    finally:
        raw._mmap.close()
