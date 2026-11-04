"""Receiver-line organization keeps raw coordinates, source order and shot identity."""

import importlib.util
import os
from pathlib import Path
import numpy as np
import pytest
import yaml
from seismic.api import import_data, open_dataset, split_dataset
from seismic.data.importers.receiver_lines import receiver_line_groups
from tests.helpers.segy import make_segy

ROOT = Path(__file__).resolve().parents[2]


def config():
    return yaml.safe_load((ROOT / "configs/first_break/import_halfmile.yaml").read_text())


def test_segments_raw_geometry_and_line_precedence():
    params = config()["organization"]["params"]
    headers = {
        "ffid": np.array([1] * 6 + [2] * 4 + [1] * 2),
        "receiver_line": np.array([0] * 6 + [1, 1, 2, 2] + [0] * 2),
        "raw_receiver_x": np.array([0, 10, 20, 10000, 10010, 10020, 0, 10000, 10001, 10002, 0, 10]),
        "raw_receiver_y": np.zeros(12),
    }
    groups = list(receiver_line_groups(headers, params))
    assert [g.tolist() for g in groups] == [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9], [10, 11]]
    np.testing.assert_array_equal(np.concatenate(groups), np.arange(12))
    headers["raw_receiver_x"][:6] = 0
    assert list(receiver_line_groups(headers, params))[0].tolist() == list(range(6))


def test_geometry_matches_retained_reference():
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for geometry equivalence")
    path = Path(root) / "engine/pipelines/first_break_geometry.py"
    spec = importlib.util.spec_from_file_location("reference_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(42)
    params = config()["organization"]["params"]
    for n in (1, 2, 20, 100):
        x = np.cumsum(rng.choice([0, 10, 2000], n)).astype(float)
        y = np.arange(n) * 2.0
        for line in (np.zeros(n), rng.integers(0, 3, n)):
            headers = dict(ffid=np.ones(n), receiver_line=line, raw_receiver_x=x, raw_receiver_y=y)
            expected = module.receiver_line_segments(
                block_start=0,
                block_stop=n,
                line_ids=line,
                line_id_header="INLINE_3D",
                group_x=x,
                group_y=y,
                segment_cfg=params,
            )
            actual = list(receiver_line_groups(headers, params))
            assert [g[0] for g in actual] == expected[0].tolist()
            assert [g[-1] + 1 for g in actual] == expected[1].tolist()


def test_import_pairing_and_whole_shot_split(tmp_path):
    c = config()
    x = np.arange(12 * 20, dtype=np.float32).reshape(12, 20)
    for field, values in [("input", x), ("target", x + 1)]:
        p = tmp_path / (field + ".sgy")
        make_segy(p, values, ffids=np.repeat([4, 2, 9], 4), scalar=-100)
        # Set raw X jumps inside each shot; scalar conversion would suppress jumps.
        with p.open("r+b") as f:
            for i in range(12):
                f.seek(3600 + i * (240 + 80) + 80)
                f.write(int((i % 4 // 2) * 10000 + i % 2 * 10).to_bytes(4, "big", signed=True))
        c["sources"][field]["path"] = str(p)
    c["output"] = str(tmp_path / "paired.h5")
    c["geometry"] = True
    result = import_data(c)
    with open_dataset(result.dataset) as store:
        assert len(store.keys) == 6
        for i, rec in enumerate(store):
            np.testing.assert_array_equal(rec.source_indices, np.arange(i * 2, i * 2 + 2))
            np.testing.assert_array_equal(rec.fields["target"], rec.fields["input"] + 1)
            np.testing.assert_array_equal(
                rec.geometry["receiver_x"], rec.headers["raw_receiver_x"] * 0.01
            )
    split = split_dataset(
        result.dataset,
        {
            "unit": "field_group",
            "group_fields": ["ffid"],
            "assignment": "sequential",
            "counts": [1, 1, 1],
        },
    )
    assert [len(split.members[k]) for k in ("train", "validation", "test")] == [2, 2, 2]
