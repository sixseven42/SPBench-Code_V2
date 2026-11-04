"""Selected protocol boundaries and retained numerical contracts."""

from copy import deepcopy
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import numpy as np
import pytest
import torch
from seismic.compat.selected_unet import PROTOCOL, resolve_replay, load_selected_checkpoint
from seismic.data.records import GatherRecord, FieldSpec, GatherKey
from seismic.processing.synthetic import normalized_gaussian_sequence
from seismic.processing import _kernels, plan_patches, extract_patch, OverlapAccumulator
from seismic.evaluation.replay import evaluate_replay, compare_frozen
from seismic.compat.selected_unet import VARIANT_PROTOCOLS, file_hash
from seismic.compat.selected_noise import PROTOCOLS as NOISE_PROTOCOLS
from seismic.compat.selected_ground_roll import PROTOCOLS as PAIRED_PROTOCOLS
from seismic.inference.replay import _forward_replay_gathers
from seismic.processing import Pipeline


@pytest.mark.parametrize(
    "filename,protocol",
    [("random_noise/segc3_unet_microbatch4", PROTOCOL)]
    + [
        (f"random_noise/segc3_{name.lower()}", p)
        for name, p in {**VARIANT_PROTOCOLS, **NOISE_PROTOCOLS}.items()
    ]
    + [(f"ground_roll/segc3_{name}_level1", p) for name, p in PAIRED_PROTOCOLS.items()],
)
def test_public_replay_recipes_need_no_authored_hashes(filename, protocol):
    import yaml

    path = Path(__file__).resolve().parents[2] / "configs/reproduction" / (filename + ".yaml")
    authored = yaml.safe_load(path.read_text())
    assert not any(key.endswith("_sha256") or key == "source_hashes" for key in authored["params"])
    assert authored["params"]["source_files"]
    resolved = resolve_replay(authored)
    expected = {**protocol, **{k: v for k, v in resolved["params"].items() if k not in protocol}}
    assert resolved["params"] == expected
    explicit = deepcopy(authored)
    for key, value in protocol.items():
        if key.endswith("_sha256") or key == "source_hashes":
            explicit["params"][key] = value
            bad = deepcopy(explicit)
            bad["params"][key] = "wrong"
            with pytest.raises(ValueError, match=key):
                resolve_replay(bad)
    assert resolve_replay(explicit) == resolved
    bad = deepcopy(authored)
    field = next(iter(bad["params"]["source_files"]))
    bad["params"]["source_files"][field] = "other.sgy"
    with pytest.raises(ValueError, match="source_files"):
        resolve_replay(bad)


@pytest.mark.parametrize("cross_gather", [False, True])
def test_replay_batch_boundaries_preserve_order_states_and_fusion(cross_gather):
    sizes, consumed = [], []

    class Identity(torch.nn.Module):
        def forward(self, x):
            sizes.append(len(x))
            # The forward iterator must not materialize the whole source.
            assert len(consumed) <= sum(sizes) // 6 + 2
            return x

    arrays = np.arange(10 * 5 * 7, dtype="float32").reshape(10, 5, 7)
    source = records(arrays)
    patch = {"size": [4, 4], "overlap": 0.5}
    params = {"patch": patch, "batch_size": 8, "accumulator_dtype": "float32"}
    if cross_gather:
        params["batch_population"] = "ordered_test_patches"

    def sequence():
        for i, record in enumerate(source):
            consumed.append(i)
            yield record, arrays[i], arrays[i] * 2, {"index": i}

    config = {
        "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
        "model_output": {"name": "tensor", "params": {}},
    }
    pipeline = Pipeline([{"id": "patches", "name": "patchify", "params": patch}])
    result = list(
        _forward_replay_gathers(
            Identity(), sequence(), pipeline, params, config, torch.device("cpu")
        )
    )
    assert sizes == ([8] * 7 + [4] if cross_gather else [6] * 10)
    assert len(result) == 10
    for i, (record, noisy, reference, state, refs, predicted, coverage) in enumerate(result):
        assert record.key == source[i].key and state == {"index": i}
        assert len(refs) == 6 and coverage.all()
        np.testing.assert_array_equal(predicted, arrays[i])
        np.testing.assert_array_equal(noisy, arrays[i])
        np.testing.assert_array_equal(reference, arrays[i] * 2)


@pytest.mark.parametrize(
    "name", ["res_unet", "atten_unet", "unet_plusplus", "SCRN", "fbresnet", "ffcnn"]
)
def test_variant_protocols_pin_independent_artifacts(name):
    recipe = resolve_replay(f"configs/reproduction/random_noise/segc3_{name.lower()}.yaml")
    assert recipe["params"]["model"]["name"] == name
    assert (
        recipe["params"]["checkpoint_epoch"]
        == {**VARIANT_PROTOCOLS, **NOISE_PROTOCOLS}[name]["checkpoint_epoch"]
    )
    for key in ("checkpoint_sha256", "embedded_config_sha256", "model"):
        wrong = deepcopy(recipe)
        wrong["params"][key] = PROTOCOL[key]
        with pytest.raises(ValueError):
            resolve_replay(wrong)
    wrong = deepcopy(recipe)
    wrong["name"] = "selected_seg45_unet"
    with pytest.raises(ValueError):
        resolve_replay(wrong)


def test_selected_loader_preserves_parameters_and_rejects_metadata(tmp_path):
    from hashlib import sha256

    config = {"model": {"type": "res_unet"}}
    value = {
        "model": {"weight": torch.arange(4.0)},
        "optimizer": {},
        "scheduler": {},
        "epoch": 198,
        "extras": {"config": config},
    }
    path = tmp_path / "original.pt"
    torch.save(value, path)
    params = {
        "checkpoint_sha256": file_hash(path),
        "checkpoint_epoch": 198,
        "embedded_config_sha256": sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    state, embedded = load_selected_checkpoint(path, params)
    assert torch.equal(state["weight"], value["model"]["weight"])
    assert embedded == config
    for changed, message in (
        ({"checkpoint_epoch": 199}, "epoch differs"),
        ({"embedded_config_sha256": "wrong"}, "configuration identity"),
    ):
        with pytest.raises(ValueError, match=message):
            load_selected_checkpoint(path, {**params, **changed})


def records(x):
    return [
        GatherRecord(
            {"clean": a},
            {"clean": FieldSpec(("trace", "time"), "clean")},
            np.arange(len(a)),
            key=GatherKey("test", 1, i),
        )
        for i, a in enumerate(x)
    ]


def test_ordered_preparation_equals_one_volume_call():
    x = np.random.default_rng(3).normal(size=(4, 15, 19)).astype("float32")
    reference, stats = _kernels.normalize(x, mode="max_abs", per="shot", epsilon=1e-6)
    expected, _ = _kernels.add_noise(reference, kind="gaussian", snr_db=5, rng=42)
    result = list(
        normalized_gaussian_sequence(
            records(x), field="clean", method="max_abs", epsilon=1e-6, snr_db=5, seed=42
        )
    )
    np.testing.assert_array_equal(np.stack([v[1] for v in result]), expected)
    np.testing.assert_array_equal(np.stack([v[2] for v in result]), reference)
    np.testing.assert_array_equal([v[3]["max_abs"] for v in result], stats["max_abs"])


def test_selected_recipe_fails_closed(tmp_path):
    recipe = {"name": "selected_seg45_unet", "params": deepcopy(PROTOCOL)}
    assert resolve_replay(recipe)["params"]["batch_size"] == 4
    for key, value in (
        ("test_ffid", 36),
        ("legacy_evaluation_dt", 0.008),
        ("source_field", "input"),
    ):
        changed = deepcopy(recipe)
        changed["params"][key] = value
        with pytest.raises(ValueError):
            resolve_replay(changed)
    path = tmp_path / "unknown.pt"
    torch.save({"model": {}}, path)
    with pytest.raises(ValueError, match="hash differs"):
        load_selected_checkpoint(path, PROTOCOL)


def test_frozen_comparison_checks_all_cells_rows_and_rounding(tmp_path):
    summary = {role: {"snr": 10.0, "mse": 0.01} for role in ("noisy", "denoised", "delta")}
    summary.update(noise_kind="gaussian", snr_db=5.0, input_source="volume_with_synthetic_noise")
    (tmp_path / "metrics_summary.json").write_text(json.dumps(summary))
    row = {"shot_idx": 0, "noisy_snr": 10.0, "denoised_snr": 10.0, "delta_snr": 10.0}
    with (tmp_path / "metrics_per_shot.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row)
        w.writeheader()
        w.writerow({"shot_idx": 0, **{k: "10.00" for k in row if k != "shot_idx"}})
    assert compare_frozen(summary, [row], tmp_path)["status"] == "passed"
    changed = deepcopy(summary)
    changed["denoised"]["mse"] *= 1.1
    assert compare_frozen(changed, [row], tmp_path)["status"] == "failed"
    assert compare_frozen(summary, [], tmp_path)["status"] == "failed"
    assert compare_frozen(summary, [{**row, "shot_idx": 1}], tmp_path)["status"] == "failed"
    assert compare_frozen(summary, [{**row, "noisy_snr": 10.006}], tmp_path)["status"] == "passed"
    assert compare_frozen(summary, [{**row, "noisy_snr": 10.02}], tmp_path)["status"] == "failed"


def test_metric_wrapper_and_required_complete_population():
    pytest.importorskip("scipy")
    x = np.random.default_rng(5).normal(size=(3, 15, 19)).astype("float32")
    summary, rows = evaluate_replay(
        x + 0.1,
        x * 0.99,
        x,
        metrics=PROTOCOL["metrics"],
        metric_params=PROTOCOL["metric_params"],
        binned_params=PROTOCOL["binned_params"],
        dt=0.002,
    )
    assert len(rows) == 3 and summary["denoised"]["mse"] < summary["noisy"]["mse"]
    bad = x.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_replay(bad, x, x, metrics=[], metric_params={}, binned_params={}, dt=0.002)


@pytest.mark.skipif(
    not os.environ.get("SEISMIC_REFERENCE_ROOT"),
    reason="Explicit reference root for characterization",
)
def test_replay_metrics_and_fusion_equal_old_kernels():
    pytest.importorskip("scipy")
    root = Path(os.environ["SEISMIC_REFERENCE_ROOT"])
    name = "_replay_reference"
    for suffix, path in (("", root / "utils"), (".inference", root / "utils/inference")):
        m = types.ModuleType(name + suffix)
        m.__path__ = [str(path)]
        sys.modules[m.__name__] = m

    def load(module, path):
        spec = importlib.util.spec_from_file_location(module, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[module] = m
        spec.loader.exec_module(m)
        return m

    old = load(name + ".inference.metrics", root / "utils/inference/metrics.py")
    package = types.ModuleType("_replay_tools")
    package.__path__ = [str(root / "tools")]
    sys.modules[package.__name__] = package
    patch = load("_replay_tools.patching", root / "tools/patching.py")
    x = np.random.default_rng(3).normal(size=(3, 15, 19)).astype("float32")
    pred = x + 0.02
    from seismic.evaluation import _legacy_metrics as migrated

    for fn in ("compute_shot_metrics", "compute_binned_metrics"):
        args = (pred, x, PROTOCOL["metrics"]) if fn == "compute_shot_metrics" else (pred, x, 0.002)
        kwargs = (
            PROTOCOL["metric_params"] if fn == "compute_shot_metrics" else PROTOCOL["binned_params"]
        )
        before = getattr(old, fn)(*args, **kwargs)
        after = getattr(migrated, fn)(*args, **kwargs)
        if isinstance(before, tuple):
            for k in before[0]:
                np.testing.assert_array_equal(before[0][k], after[0][k])
            assert before[1] == after[1]
        else:
            assert before == after
    key = GatherKey("test", 1, 0)
    refs = plan_patches(key, x[0].shape, {"size": [8, 9], "overlap": 0.5})
    arrays = np.stack([extract_patch(x[0], ref)[0] for ref in refs])
    arrays += np.arange(len(arrays), dtype="float32")[:, None, None] * 0.001
    _, info = patch.patchify_uniform(x[0], patch_size=(8, 9), overlap=0.5)
    expected = patch.unpatchify_uniform(arrays, info)
    acc = OverlapAccumulator(key, x[0].shape, dtype="float32")
    for a, ref in zip(arrays, refs):
        acc.add(a, ref)
    np.testing.assert_array_equal(acc.finish()[0], expected)
