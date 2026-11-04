"""Eligibility is metadata-only, precedes allocation and preserves source IDs."""

from dataclasses import replace
from hashlib import sha256
import json
import pytest
from seismic.api import select_gathers, split_dataset, split_sources, load_manifest, open_dataset
from seismic.data.storage import GatherStore, write_dataset
from seismic.processing import plan_patches
from tests.helpers.data import ragged, rule


def test_metadata_only_original_ids_counts_and_manifest(tmp_path, monkeypatch):
    source = ragged(tmp_path)
    before = sha256(__import__("pathlib").Path(source.path).read_bytes()).hexdigest()

    def forbidden(*args, **kwargs):
        raise AssertionError("Selection must not read waveforms")

    monkeypatch.setattr(GatherStore, "read", forbidden)
    selected = select_gathers(source, rule())
    assert [k.gather_id for k in selected.keys] == [2, 3, 4, 5]
    report = selected.to_dict()
    assert [e["trace_count"] for e in report["excluded"]] == [1, 2]
    assert all(e["reason"] == "below_minimum_traces" for e in report["excluded"])
    manifest = split_dataset(selected, {"assignment": "sequential", "counts": [2, 1, 1]})
    assert [[s.key.gather_id for s in v] for v in manifest.members.values()] == [[2, 3], [4], [5]]
    assert manifest.config["selection"] == report
    path = tmp_path / "split.json"
    manifest.save(path)
    assert load_manifest(path) == manifest
    value = json.loads(path.read_text())
    value["config"]["selection"]["excluded"][0]["trace_count"] = 999
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Selection report"):
        load_manifest(path)
    assert sha256(__import__("pathlib").Path(source.path).read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="selected unit count 4"):
        split_dataset(selected, {"assignment": "sequential", "counts": [4, 1, 1]})


def test_field_groups_and_patch_units_after_selection(tmp_path):
    source = ragged(tmp_path)
    selected = select_gathers(source, rule(2))
    manifest = split_dataset(
        selected,
        {
            "unit": "field_group",
            "group_fields": ["ffid"],
            "assignment": "sequential",
            "counts": [1, 1, 1],
        },
    )
    assert [[s.key.gather_id for s in v] for v in manifest.members.values()] == [
        [1, 4],
        [2, 5],
        [3],
    ]
    selected = select_gathers(source, rule(3))
    samples = [
        s
        for k in selected.keys
        for s in plan_patches(
            k, selected.infos[k]["shapes"]["reference"], {"size": [8, 18], "stride": [8, 18]}
        )
    ]
    manifest = split_dataset(
        selected,
        {"unit": "patch", "assignment": "random", "seed": 7, "counts": [2, 1, 1]},
        samples=samples,
    )
    assert {s.key.gather_id for v in manifest.members.values() for s in v} == {2, 3, 4, 5}
    assert all(s.patch_shape == (8, 18) for v in manifest.members.values() for s in v)
    # Filter uses original trace count, never padded patch width.
    assert len(selected.keys) == 4


def test_invalid_empty_independent_sources_and_legacy(tmp_path):
    source = ragged(tmp_path)
    for minimum in (0, -1, True, 1.2):
        with pytest.raises(ValueError):
            select_gathers(source, rule(minimum))
    with pytest.raises(ValueError, match="excludes all"):
        select_gathers(source, rule(7))
    legacy = split_dataset(source, {"assignment": "sequential", "counts": [4, 1, 1]})
    assert "selection" not in legacy.config
    assert [s.key.gather_id for v in legacy.members.values() for s in v] == list(range(6))
    # Distinct provenance avoids mistaking copied data for independent datasets.
    refs = {}
    for i, part in enumerate(("train", "validation", "test")):
        with open_dataset(source) as store:
            records = [replace(r, provenance={}) for r in store]
        refs[part] = write_dataset(tmp_path / f"independent_{i}.h5", records)
    result = split_sources(refs, selection=rule())
    assert [len(v) for v in result.members.values()] == [4, 4, 4]
    assert all(s.key.gather_id >= 2 for v in result.members.values() for s in v)


def test_selection_applies_without_synthetic_degradation(tmp_path):
    from seismic.api import train, predict
    from seismic.outputs import read_predictions
    from tests.helpers.data import data
    from tests.helpers.experiments import experiment

    source = data(tmp_path)
    cfg = experiment()
    cfg["data"]["selection"] = rule(12)
    cfg["data"]["split"]["counts"] = [1, 1, 1]
    cfg["outputs"]["params"]["max_figures"] = 0
    trained = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    external = data(tmp_path, "external", False)
    output = predict(
        trained.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert [p.source_key.gather_id for p in read_predictions(output.artifacts["predictions"])] == [
        1,
        2,
        3,
    ]
