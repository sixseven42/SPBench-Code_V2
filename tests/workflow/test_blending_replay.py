"""Direct-clean paired replay, fixed receiver identity and B1 historical metrics."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from seismic.compat import resolve_replay
from seismic.compat.selected_blending import PROTOCOL, VARIANT_PROTOCOLS
from seismic.compat.selected_unet import PROTOCOL as NOISE_PROTOCOL
from seismic.data.records import FieldSpec, GatherRecord, GatherKey
from seismic.data.storage import write_dataset
from seismic.evaluation.blending_replay import evaluate_blending_replay, compare_blending_frozen
from seismic.inference.paired_replay import fit_paired_state, paired_sequence, replay_paired
from seismic.models import build_model
from seismic.outputs import read_predictions


@pytest.mark.parametrize(
    "key,value",
    [
        ("batch_size", 1),
        ("prediction_kind", "noise"),
        ("source_dt_seconds", 0.008),
        ("snr_min_signal_energy", 0),
        ("frozen_hashes", {}),
    ],
)
@pytest.mark.parametrize("name", ["unet", *VARIANT_PROTOCOLS])
def test_protocol_rejects_scientific_drift(key, value, name):
    protocol = PROTOCOL if name == "unet" else VARIANT_PROTOCOLS[name]
    root = Path(__file__).resolve().parents[2] / "configs/reproduction"
    recipe = root / f"blending/t02_mod_{name}.yaml"
    assert "sha256" not in recipe.read_text()
    assert resolve_replay(recipe)["params"] == protocol
    assert resolve_replay({"name": "selected_blending_" + name, "params": {}})["params"] == protocol
    with pytest.raises(ValueError):
        resolve_replay({"name": "selected_blending_" + name, "params": {key: value}})


def test_gpu_unet_identity_preserves_original_cpu_recipe():
    root = Path(__file__).resolve().parents[2] / "configs/reproduction"
    cpu = resolve_replay(root / "random_noise/segc3_unet_microbatch4.yaml")["params"]
    gpu = resolve_replay(root / "random_noise/segc3_unet.yaml")["params"]
    assert cpu["batch_size"] == 4 and "batch_population" not in cpu
    assert gpu["batch_size"] == 192 and gpu["batch_population"] == "ordered_test_patches"
    for k, v in NOISE_PROTOCOL.items():
        assert cpu[k] == gpu[k] == v


def fixture(tmp_path):
    p = deepcopy(PROTOCOL)
    p.update(
        source_gathers=4,
        gather_shape=[16, 32],
        source_ffid_range=[1, 17],
        test_gathers=1,
        test_start_gather=3,
        batch_size=3,
        split={"unit": "gather", "assignment": "sequential", "counts": [2, 1, 1]},
        patch={"size": [16, 16], "stride": [8, 8]},
        model={"name": "unet", "params": {"base_channels": 2, "depth": 2}},
    )
    coordinates = np.array([[i * 10, 100] for i in range(4)], dtype="<i8")
    p["receiver_coordinates_sha256"] = sha256(coordinates.tobytes()).hexdigest()
    rng = np.random.default_rng(72)
    records = []
    for i in range(4):
        x = rng.normal(size=(16, 32)).astype(np.float32)
        records.append(
            GatherRecord(
                {"input": x, "target": x * 0.7},
                {
                    "input": FieldSpec(("trace", "time"), "observed"),
                    "target": FieldSpec(("trace", "time"), "clean"),
                },
                np.arange(i * 16, (i + 1) * 16),
                {"dt_seconds": 0.002},
                {
                    "ffid": np.arange(1, 17),
                    "receiver_x": np.full(16, i * 10),
                    "receiver_y": np.full(16, 100),
                },
                provenance={
                    "fields": {
                        f: {"format": "segy", "source_sha256": v}
                        for f, v in p["source_hashes"].items()
                    }
                },
                key=GatherKey("fixture", 1, i),
            )
        )
    return records, p


def test_local_input_scales_and_direct_clean_reference(tmp_path):
    records, p = fixture(tmp_path)
    store = SimpleNamespace(keys=[r.key for r in records], read=lambda k: records[k.gather_id])
    states = fit_paired_state(store, p)
    for r in records:
        r.fields["target"] *= 100
    assert states == fit_paired_state(store, p)
    selected = [SimpleNamespace(key=records[3].key)]
    ((_, x, clean, state),) = paired_sequence(store, selected, p, states)
    np.testing.assert_array_equal(
        x, records[3].fields["input"] / np.max(abs(records[3].fields["input"]))
    )
    np.testing.assert_array_equal(
        clean, records[3].fields["target"] / np.max(abs(records[3].fields["input"]))
    )
    assert state == states[3]


@pytest.mark.parametrize("mutation", ["receiver", "ffid", "coordinates", "meaning"])
def test_receiver_and_field_identity_rejected(tmp_path, mutation):
    records, p = fixture(tmp_path)
    if mutation == "receiver":
        records[0].headers["receiver_x"][1] = 99
    elif mutation == "ffid":
        records[0].headers["ffid"] = records[0].headers["ffid"][::-1]
    elif mutation == "coordinates":
        p["receiver_coordinates_sha256"] = "wrong"
    else:
        records[0].specs["target"] = FieldSpec(("trace", "time"), "noise")
    store = SimpleNamespace(keys=[r.key for r in records], read=lambda k: records[k.gather_id])
    with pytest.raises(ValueError):
        fit_paired_state(store, p)


def test_direct_clean_replay_does_not_subtract_model_output(tmp_path, monkeypatch):
    records, p = fixture(tmp_path)
    source = write_dataset(tmp_path / "source.h5", records)
    weights = build_model(p["model"]).state_dict()
    for v in weights.values():
        v.zero_()
    monkeypatch.setattr(
        "seismic.inference.paired_replay.load_selected_checkpoint", lambda *args: (weights, {})
    )
    run = replay_paired(
        "fixture.pt",
        source,
        {"name": "fixture", "params": p},
        runtime={"output_dir": str(tmp_path / "run")},
    )
    (out,) = read_predictions(run.artifacts["predictions"])
    assert out.coverage.all() and out.prediction_valid.all()
    np.testing.assert_array_equal(out.prediction, np.zeros((16, 32), np.float32))
    summary = json.loads(Path(run.artifacts["metrics"]).read_text())
    assert summary["n_gathers"] == 1 and summary["snr_valid_gathers"] == {
        "input": 1,
        "denoised": 1,
        "total": 1,
    }


def arrays():
    rng = np.random.default_rng(49)
    ref = rng.normal(size=(3, 16, 32)).astype(np.float32)
    return ref + rng.normal(scale=0.3, size=ref.shape).astype(np.float32), ref * 0.9, ref


def test_snr_zero_energy_exclusion_and_empty_population():
    x, p, y = arrays()
    y[0] = 0
    s, rows = evaluate_blending_replay(x, p, y, PROTOCOL)
    assert s["snr_valid_gathers"] == {"input": 2, "denoised": 2, "total": 3}
    assert np.isnan(rows[0]["input_snr"]) and np.isnan(rows[0]["delta_snr"])
    y[:] = 0
    with pytest.raises(ValueError, match="SafeSNR"):
        evaluate_blending_replay(x, p, y, PROTOCOL)


def test_complete_comparison_rejects_identity_order_and_metric_changes(tmp_path):
    s, rows = evaluate_blending_replay(*arrays(), PROTOCOL)
    path = tmp_path / "metrics_summary.json"
    path.write_text(json.dumps({**s, "runtime": {"inference_time_seconds": 100}}))
    path = tmp_path / "metrics_per_shot.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hashes = {
        n: sha256((tmp_path / n).read_bytes()).hexdigest()
        for n in ["metrics_summary.json", "metrics_per_shot.csv"]
    }
    assert compare_blending_frozen(s, rows, tmp_path, hashes)["status"] == "passed"
    for changed in [list(reversed(rows)), rows[:-1]]:
        assert compare_blending_frozen(s, changed, tmp_path, hashes)["status"] == "failed"
    for k in ["n_gathers", "roles"]:
        changed = deepcopy(s)
        if k == "n_gathers":
            changed[k] = 99
        else:
            changed[k]["input"]["metrics"]["mse"] *= 1.01
        assert compare_blending_frozen(changed, rows, tmp_path, hashes)["status"] == "failed"
    with pytest.raises(ValueError, match="identity"):
        compare_blending_frozen(s, rows, tmp_path, {**hashes, "metrics_summary.json": "wrong"})


def test_b1_metrics_match_independent_legacy_evaluator(tmp_path):
    root = os.environ.get("SEISMIC_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set SEISMIC_REFERENCE_ROOT for original B1 evaluation")
    x, p, y = arrays()
    np.savez(tmp_path / "arrays.npz", x=x, p=p, y=y)
    script = """
import json,sys,types,numpy as np,yaml
from pathlib import Path
root=Path(sys.argv[1]);dest=Path(sys.argv[2])
for name,folder in [("engine","engine"),("engine.evaluation","engine/evaluation")]:
    module=types.ModuleType(name);module.__path__=[str(root/folder)];sys.modules[name]=module
from engine.evaluation.blending import evaluate_blending_roles
cfg=yaml.safe_load((root/'configs/blending_noise_suppression/_base/common_receiver_v2.yaml').read_text())
a=np.load(dest/'arrays.npz');r=evaluate_blending_roles(a['x'],a['p'],a['y'],cfg)
(dest/'old.json').write_text(json.dumps({'roles':{k:{'metrics':r.mean[k],'binned':r.binned[k]} for k in r.mean},'snr_valid_gathers':r.snr_valid_gathers}))
np.savez(dest/'old.npz',**{f'{role}_{k}':v for role,d in r.per_gather.items() for k,v in d.items()})
"""
    root = str(Path(root).resolve())
    result = subprocess.run(
        [sys.executable, "-c", script, root, str(tmp_path)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": root},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    s, rows = evaluate_blending_replay(x, p, y, PROTOCOL)
    old = json.loads((tmp_path / "old.json").read_text())
    assert {k: s[k] for k in old} == old
    with np.load(tmp_path / "old.npz") as data:
        for k, v in data.items():
            np.testing.assert_array_equal(v, np.asarray([row[k] for row in rows]))
