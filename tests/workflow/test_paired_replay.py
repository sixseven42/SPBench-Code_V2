"""Pinned paired replay, exact identities and pooled metric boundaries."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from seismic.compat import resolve_replay
from seismic.compat.selected_ground_roll import PROTOCOLS, SOURCE_FILES
from seismic.data.records import GatherRecord, FieldSpec, GatherKey
from seismic.inference.paired_replay import validate_paired_record, paired_sequence
from seismic.evaluation.paired_replay import evaluate_paired_replay, compare_paired_frozen
from seismic.evaluation._legacy_metrics import compute_shot_metrics, compute_binned_metrics


@pytest.mark.parametrize("name", PROTOCOLS)
def test_paired_pins_and_rejection(name):
    p = deepcopy(PROTOCOLS[name])
    recipe = {"name": "selected_ground_roll_" + name, "params": p}
    assert resolve_replay(recipe)["params"]["batch_size"] == p.get("batch_size", 32)
    for key, value in [
        ("batch_size", 16),
        ("legacy_evaluation_dt", 0.008),
        ("test_ffid", 37),
        ("checkpoint_epoch", 0),
    ]:
        broken = deepcopy(recipe)
        broken["params"][key] = value
        with pytest.raises(ValueError):
            resolve_replay(broken)


@pytest.mark.parametrize("name", PROTOCOLS)
def test_readable_files_preserve_canonical_protocol_and_hash_checks(name):
    legacy = {"name": "selected_ground_roll_" + name, "params": deepcopy(PROTOCOLS[name])}
    path = (
        Path(__file__).resolve().parents[2]
        / f"configs/reproduction/ground_roll/segc3_{name}_level1.yaml"
    )
    assert resolve_replay(path) == resolve_replay(legacy)
    readable = deepcopy(legacy)
    readable["params"].pop("source_hashes")
    readable["params"]["source_files"] = deepcopy(SOURCE_FILES)
    original = deepcopy(readable)
    assert resolve_replay(readable) == resolve_replay(legacy)
    assert readable == original
    readable["params"]["source_hashes"] = {"input": "wrong", "target": "wrong"}
    with pytest.raises(ValueError, match="source_hashes"):
        resolve_replay(readable)
    readable["params"].pop("source_hashes")
    readable["params"]["source_files"]["input"] = "other.sgy"
    with pytest.raises(ValueError, match="source_files"):
        resolve_replay(readable)


def fixture():
    p = deepcopy(PROTOCOLS["sanet"])
    p["gather_shape"] = [5, 7]
    x = np.arange(35, dtype=np.float32).reshape(5, 7)
    r = GatherRecord(
        {"input": x, "target": x * 0.2},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise"),
        },
        np.arange(5),
        {"dt_seconds": 0.008},
        {"ffid": np.full(5, 13)},
        provenance={
            "fields": {
                f: {"format": "segy", "source_sha256": digest}
                for f, digest in p["source_hashes"].items()
            }
        },
        key=GatherKey("fixture", 1, 0),
    )
    return r, p


def test_paired_preparation_preserves_axes_and_subtraction_order():
    r, p = fixture()
    validate_paired_record(r, p)
    store = SimpleNamespace(read=lambda key: r)
    ((_, x, clean, stats),) = paired_sequence(store, [SimpleNamespace(key=r.key)], p, 3.0)
    expected_x = r.fields["input"] / np.float32(3)
    expected_clean = expected_x - r.fields["target"] / np.float32(3)
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(clean, expected_clean)
    assert stats == {"max_abs": 3.0}


@pytest.mark.parametrize("mutation", ["hash", "validity", "meaning", "order", "dt", "axes", "ffid"])
def test_paired_input_contract_rejects_drift(mutation):
    r, p = fixture()
    if mutation == "hash":
        r.provenance["fields"]["target"]["source_sha256"] = "wrong"
    elif mutation == "validity":
        r.validity["target"] = np.zeros((5, 7), bool)
    elif mutation == "meaning":
        r.specs["target"] = replace(r.specs["target"], meaning="clean")
    elif mutation == "order":
        r.source_indices = r.source_indices[::-1]
    elif mutation == "dt":
        r.sampling["dt_seconds"] = 0.002
    elif mutation == "axes":
        r.specs["target"] = replace(r.specs["target"], axes=("time", "trace"))
    else:
        r.headers["ffid"][:] = 37
    with pytest.raises(ValueError):
        list(
            paired_sequence(
                SimpleNamespace(read=lambda key: r), [SimpleNamespace(key=r.key)], p, 3.0
            )
        )


def test_pooled_metrics_and_frozen_budget(tmp_path):
    p = PROTOCOLS["sanet"]
    rng = np.random.default_rng(4)
    clean = rng.normal(size=(2, 12, 25)).astype(np.float32)
    noisy = clean + rng.normal(scale=0.3, size=clean.shape).astype(np.float32)
    predicted = clean + rng.normal(scale=0.1, size=clean.shape).astype(np.float32)
    actual = evaluate_paired_replay(
        noisy,
        clean,
        predicted,
        metrics=p["metrics"],
        metric_params=p["metric_params"],
        binned_params=p["binned_params"],
        dt=0.002,
    )
    expected = {}
    for key, array in [("before", noisy), ("after", predicted)]:
        expected[key] = compute_shot_metrics(
            array.reshape(1, -1, 25), clean.reshape(1, -1, 25), p["metrics"], **p["metric_params"]
        )[1]
    expected["after_binned"] = compute_binned_metrics(
        predicted.reshape(1, -1, 25), clean.reshape(1, -1, 25), 0.002, **p["binned_params"]
    )
    assert actual == expected
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(expected))
    digest = sha256(path.read_bytes()).hexdigest()
    assert compare_paired_frozen(actual, path, digest)["status"] == "passed"
    actual["after"]["mse"] *= 1.001
    assert compare_paired_frozen(actual, path, digest)["status"] == "failed"
    with pytest.raises(ValueError, match="identity"):
        compare_paired_frozen(actual, path, "wrong")
