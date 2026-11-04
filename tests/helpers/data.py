"""Shared test-only data helpers; no production registration."""

import numpy as np
from seismic.data.storage import write_dataset
from seismic.data.records import FieldSpec, GatherRecord
from seismic.api import import_data
from hashlib import sha256


def config(path, output, fmt="npy", organization=None, **kwargs):
    return {
        "sources": {"input": {"path": str(path), "format": fmt, "meaning": "observed"}},
        "primary_source": "input",
        "organization": organization or {"name": "array", "params": {}},
        "output": str(output),
        **kwargs,
    }


def ragged(tmp_path, name="ragged", counts=(1, 2, 3, 4, 5, 6), field="reference"):
    records = []
    for i, n in enumerate(counts):
        x = np.random.default_rng(100 + i).normal(size=(n, 18)).astype("float32")
        records.append(
            GatherRecord(
                {field: x},
                {field: FieldSpec(("trace", "time"), "complete")},
                np.arange(n),
                headers={"ffid": np.full(n, i % 3)},
                provenance={
                    "fields": {
                        field: {
                            "source_sha256": sha256(x.tobytes()).hexdigest(),
                            "source_gather": i,
                        }
                    }
                },
            )
        )
    return write_dataset(tmp_path / (name + ".h5"), records)


def rule(minimum=3):
    return {"name": "min_traces", "params": {"minimum": minimum}}


def dataset(tmp_path, name="a", n=12):
    x = np.arange(n * 4 * 5, dtype="float32").reshape(n, 4, 5)
    np.save(tmp_path / (name + ".npy"), x)
    return import_data(config(tmp_path / (name + ".npy"), tmp_path / (name + ".h5"))).dataset


def record(n=3, dtype="float64"):
    x = np.arange(n * 5, dtype=dtype).reshape(n, 5)
    return GatherRecord(
        {"input": x},
        {"input": FieldSpec(("trace", "time"), "observed")},
        np.arange(n),
        {"dt_seconds": 0.004},
        {"ffid": np.ones(n, dtype="int32")},
        {"source_x": np.arange(n, dtype=float)},
        {"input": np.ones_like(x, dtype=bool)},
    )


def data(tmp_path, name="paired", labeled=True):
    generator = np.random.default_rng(7)
    records = []
    for n in (9, 19, 12, 21):
        target = generator.normal(size=(n, 18)).astype("float32")
        x = target + generator.normal(scale=0.1, size=target.shape).astype("float32")
        fields = {"input": x}
        specs = {"input": FieldSpec(("trace", "time"), "observed")}
        if labeled:
            fields["target"] = target
            specs["target"] = FieldSpec(("trace", "time"), "clean")
        records.append(
            GatherRecord(fields, specs, np.arange(n), {"dt_seconds": 0.004, "t0_seconds": 0.0})
        )
    return write_dataset(tmp_path / (name + ".h5"), records)
