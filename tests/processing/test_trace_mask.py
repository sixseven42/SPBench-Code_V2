"""Whole-gather degradation and shared observation-aware workflow contracts."""

from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from seismic.api import open_dataset, split_dataset, select_gathers, train, predict, resolve_config
from seismic.data.loading import GatherDataset, collate_samples
from seismic.processing import Pipeline, plan_patches, OverlapAccumulator
from seismic.processing import _kernels
from seismic.training.runner import load_checkpoint
from seismic.outputs import read_predictions
from tests.helpers.data import ragged, rule
from tests.helpers.experiments import configuration, external_masked, mask_step


def source_and_record(tmp_path, n=12):
    source = ragged(tmp_path, counts=(n,))
    with open_dataset(source) as store:
        return source, store.read(store.keys[0])


def bare(step):
    return Pipeline(
        [step, {"id": "patch", "name": "patchify", "params": {"size": [4, 18], "stride": [4, 18]}}]
    )


@pytest.mark.parametrize(
    "mode,params,expected",
    [
        ("uniform", {"uniform_stride": 3}, [0, 3, 6, 9]),
        ("uniform", {"uniform_stride": 3, "offset": 1}, [1, 4, 7, 10]),
        ("continuous", {"missing_traces": 4, "start": 3}, [0, 1, 2, 7, 8, 9, 10, 11]),
    ],
)
def test_explicit_positions_mask_polarity_and_source_preservation(tmp_path, mode, params, expected):
    _, record = source_and_record(tmp_path)
    original = record.fields["reference"].copy()
    pipe = bare(mask_step(mode, **params))
    a = pipe.prepare_gather(record, stage="train", epoch=0)
    b = pipe.prepare_gather(record, stage="validation", epoch=12)
    observed = a.fields["observed"]
    assert observed.dtype == bool and observed.shape == original.shape
    assert np.flatnonzero(observed[:, 0]).tolist() == expected
    np.testing.assert_array_equal(observed, np.broadcast_to(observed[:, :1], original.shape))
    np.testing.assert_array_equal(a.fields["input"], np.where(observed, original, 0))
    np.testing.assert_array_equal(record.fields["reference"], original)
    np.testing.assert_array_equal(a.fields["input"], b.fields["input"])


@pytest.mark.parametrize("mode", ["random", "uniform", "continuous"])
@pytest.mark.parametrize("scope", ["patch", "gather", "global"])
def test_mask_with_eight_ms_gain_restores_original_reference(tmp_path, mode, scope):
    from tests.helpers.normalization import MemoryReader

    source = ragged(tmp_path, counts=(24, 24, 24))
    with open_dataset(source) as store:
        records = [replace(r, sampling={"dt_seconds": 0.008, "t0_seconds": 0.0}) for r in store]
    params = {"uniform_stride": 2} if mode == "uniform" else {"missing_traces": 6}
    steps = configuration(mode, scope, **params)["data_pipeline"]
    steps.insert(
        2,
        {
            "id": "gain",
            "name": "spherical_gain",
            "params": {
                "apply_to": ["input", "target"],
                "power": 1.2,
            },
        },
    )
    pipe = Pipeline(steps)
    manifest = split_dataset(source, {"assignment": "sequential", "counts": [1, 1, 1]})
    states = pipe.fit(manifest, MemoryReader(records))
    for record in records:
        clean = record.fields["reference"].copy()
        view = pipe.prepare_gather(record, stage="validation", states=states)
        np.testing.assert_array_equal(view.fields["reference"], clean)
        fusion = OverlapAccumulator(record.key, clean.shape)
        for ref in plan_patches(record.key, clean.shape, pipe.steps[pipe.patch_index]["params"]):
            patch = pipe.prepare_sample(view, ref, stage="validation", states=states)
            assert not patch.fields["input"][~patch.fields["observed"]].any()
            fusion.add(pipe.restore(patch.fields["target"], patch, field="target"), ref)
        restored, coverage, _ = fusion.finish()
        assert coverage.all()
        np.testing.assert_allclose(restored, clean, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("mode", ["random", "continuous"])
@pytest.mark.parametrize("n,ratio,count", [(5, 0.5, 3), (2, 0.9, 1), (6, 0.01, 1), (6, 0.99, 5)])
def test_half_up_ratio_and_minimum_observed(tmp_path, mode, n, ratio, count):
    _, record = source_and_record(tmp_path, n)
    view = bare(mask_step(mode, missing_ratio=ratio)).prepare_gather(record, stage="train")
    assert (~view.fields["observed"][:, 0]).sum() == count


@pytest.mark.parametrize("mode", ["random", "continuous"])
@pytest.mark.parametrize("refresh", ["fixed", "per_epoch"])
def test_rng_epoch_validation_workers_and_cache(tmp_path, mode, refresh):
    torch.set_num_threads(1)
    source = ragged(tmp_path, counts=(20, 24, 25))
    pipe = Pipeline(configuration(mode, refresh=refresh)["data_pipeline"])
    manifest = pipe.expand_manifest(
        split_dataset(source, {"assignment": "sequential", "counts": [1, 1, 1]})
    )
    for stage in ("train", "validation", "test"):
        dataset = GatherDataset(source, manifest.members[stage], pipe, stage=stage)
        try:
            previous = None
            for epoch in (0, 1):
                dataset.set_epoch(epoch)
                x = dataset[0]
                count = dataset.read_count
                dataset.set_epoch(epoch)
                np.testing.assert_array_equal(dataset[0].fields["input"], x.fields["input"])
                assert dataset.read_count == count
                if previous is not None:
                    if stage == "train" and refresh == "per_epoch":
                        assert not np.array_equal(previous, x.fields["observed"])
                    else:
                        np.testing.assert_array_equal(previous, x.fields["observed"])
                previous = x.fields["observed"].copy()
                expected = list(
                    DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=collate_samples)
                )
                actual = list(
                    DataLoader(dataset, batch_size=2, num_workers=2, collate_fn=collate_samples)
                )
                for a, b in zip(expected, actual):
                    assert a.sample_refs == b.sample_refs
                    for name in a.fields:
                        torch.testing.assert_close(a.fields[name], b.fields[name], rtol=0, atol=0)
                dataset.close()
                np.testing.assert_array_equal(dataset[0].fields["observed"], previous)
        finally:
            dataset.close()


@pytest.mark.parametrize("scope", ["gather", "global"])
def test_all_missing_patch_kept_shared_observed_statistics_and_restore(tmp_path, scope):
    source = ragged(tmp_path, counts=(20, 24, 25))
    pipe = Pipeline(configuration("continuous", scope, start=0, missing_traces=16)["data_pipeline"])
    manifest = split_dataset(source, {"assignment": "sequential", "counts": [1, 1, 1]})
    with open_dataset(source) as store:
        states = pipe.fit(manifest, store)
        record = store.read(store.keys[0])
    view = pipe.prepare_gather(record, stage="train", states=states)
    expected_scale = np.abs(record.fields["reference"][16:]).max()
    assert view.states["scale"].stats["max_abs"] == expected_scale
    refs = plan_patches(
        record.key, record.fields["reference"].shape, pipe.steps[pipe.patch_index]["params"]
    )
    first = pipe.prepare_sample(view, refs[0], stage="train", states=states)
    assert not first.fields["observed"].any() and not first.fields["input"].any()
    assert first.structural.any() and np.any(first.fields["target"])
    np.testing.assert_allclose(
        first.fields["target"][:16, :16],
        record.fields["reference"][:16, :16] / expected_scale,
        rtol=1e-6,
        atol=1e-7,
    )
    fusion = OverlapAccumulator(record.key, record.fields["reference"].shape)
    for ref in refs:
        patch = pipe.prepare_sample(view, ref, stage="train", states=states)
        fusion.add(pipe.restore(patch.fields["target"], patch, field="target"), ref)
    actual, coverage, _ = fusion.finish()
    assert coverage.all()
    np.testing.assert_allclose(actual, record.fields["reference"], rtol=1e-5, atol=1e-6)


def test_errors_and_no_fallback_for_empty_patch(tmp_path):
    _, record = source_and_record(tmp_path, 20)
    for kwargs in ({"missing_traces": 20}, {"missing_traces": 4, "start": 18}):
        with pytest.raises(ValueError, match="missing_traces|bounds"):
            bare(mask_step("continuous", **kwargs)).prepare_gather(record, stage="train")
    single = replace(
        record,
        fields={"reference": record.fields["reference"][:1]},
        source_indices=record.source_indices[:1],
    )
    with pytest.raises(ValueError, match="at least 2"):
        bare(mask_step()).prepare_gather(single, stage="train")
    with pytest.raises(ValueError, match="epoch"):
        bare(mask_step(refresh="per_epoch")).prepare_gather(record, stage="train")
    pipe = Pipeline(
        configuration("continuous", "patch", start=0, missing_traces=16)["data_pipeline"]
    )
    view = pipe.prepare_gather(record, stage="train")
    ref = plan_patches(
        record.key, record.fields["reference"].shape, pipe.steps[pipe.patch_index]["params"]
    )[0]
    with pytest.raises(ValueError, match="no observed input"):
        pipe.prepare_sample(view, ref, stage="train")
    invalid = mask_step("uniform")
    invalid["stages"].append("predict")
    with pytest.raises(ValueError, match="exclude predict"):
        bare(invalid)
    step = mask_step("uniform", refresh="per_epoch")
    with pytest.raises(ValueError, match="do not refresh"):
        bare(step)
    with pytest.raises(ValueError, match="whole-gather"):
        Pipeline([pipe.steps[pipe.patch_index], mask_step()])


@pytest.mark.parametrize(
    "mode,scope,refresh,params",
    [
        ("random", "gather", "fixed", {}),
        ("random", "global", "per_epoch", {}),
        ("uniform", "patch", "fixed", {"offset": 1}),
        ("continuous", "gather", "fixed", {"start": 0, "missing_traces": 16}),
        ("continuous", "global", "per_epoch", {}),
    ],
)
def test_selected_train_resume_input_only_predict(
    tmp_path, monkeypatch, mode, scope, refresh, params
):
    torch.set_num_threads(1)
    source = ragged(tmp_path, counts=(1, 20, 24, 25, 18))
    cfg = configuration(mode, scope, refresh, **params)
    # A non-published two-channel composition consumes the real observed mask.
    cfg["model"] = {"name": "unet", "params": {"in_channels": 2, "base_channels": 2, "depth": 2}}
    cfg["model_input"] = {"name": "channel_concat", "params": {"fields": ["input", "observed"]}}
    rt = {"sources": {"prepared": source.path}}
    one = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "one")})
    cfg["trainer"]["params"]["epochs"] = 2
    resumed = train(
        cfg,
        runtime={
            **rt,
            "output_dir": str(tmp_path / "resume"),
            "resume": one.artifacts["last_checkpoint"],
        },
    )
    full = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "full")})
    a, b = [load_checkpoint(r.artifacts["last_checkpoint"]) for r in (resumed, full)]
    assert a["history"] == b["history"]
    assert a["pipeline_states"] == b["pipeline_states"]
    assert all(h["train"]["updates"] > 0 for h in a["history"])
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
    report = json.loads(Path(full.artifacts["selection"]).read_text())
    assert [r["key"]["gather_id"] for r in report["included"]] == [1, 2, 3, 4]
    assert report["excluded"][0]["key"]["gather_id"] == 0
    if scope == "global":
        state = a["pipeline_states"]["scale"]
        assert state["population"]["fit_epoch"] == 0
        assert [r["key"]["gather_id"] for r in state["population"]["members"]] == [1, 2]
    external = external_masked(source, cfg, tmp_path / "external.h5")
    Path(source.path).rename(tmp_path / "training-unavailable.h5")

    def forbidden(*args, **kwargs):
        raise AssertionError("Prediction must not synthesize missing traces")

    monkeypatch.setattr(_kernels, "mask_traces", forbidden)
    output = predict(
        full.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "predict")}
    )
    assert output.artifacts["metrics_status"] == "not_applicable"
    results = list(read_predictions(output.artifacts["predictions"]))
    assert [p.source_key.gather_id for p in results] == [1, 2, 3, 4]
    assert all(p.coverage.all() and np.isfinite(p.prediction).all() for p in results)
    assert len(json.loads(Path(output.artifacts["selection"]).read_text())["excluded"]) == 1
    assert "selection" in resolve_config(cfg, runtime={"output_dir": "unused"}).scientific["data"]


@pytest.fixture(
    scope="module",
    params=[
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403]),
    ],
)
def real_records(request):
    import os

    label, env, ids = request.param
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for bounded real waveform checks")
    selected = select_gathers(path, rule(2))
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids if store.keys[i] in selected.infos]
    if label == "dongfang":
        assert [r.key.gather_id for r in records] == [0, 1, 2, 9420, 10306]
        assert any(e["key"]["gather_id"] == 34 for e in selected.excluded)
    # Existing observed waveforms are complete references only for mechanics checks.
    records = [
        replace(
            r,
            fields={"reference": r.fields["input"]},
            specs={"reference": r.specs["input"]},
            validity={},
            provenance={**r.provenance, "fields": {"reference": r.provenance["fields"]["input"]}},
        )
        for r in records
    ]
    return label, selected.sources, records, len(selected.keys), len(selected.excluded)


@pytest.mark.parametrize("mode", ["random", "uniform", "continuous"])
@pytest.mark.parametrize("scope", ["gather", "global"])
def test_real_mask_normalize_restore(real_records, mode, scope):
    import os
    from seismic.data import SampleRef
    from seismic.data.split import SplitManifest
    from tests.helpers.normalization import MemoryReader, close

    label, sources, records, included, excluded = real_records
    refs = [
        SampleRef(
            r.key,
            f"e04-{i}",
            0,
            r.fields["reference"].shape[0],
            0,
            r.fields["reference"].shape[1],
            r.fields["reference"].shape,
            r.fields["reference"].shape,
        )
        for i, r in enumerate(records)
    ]
    manifest = SplitManifest(
        sources,
        {"train": tuple(refs[:2]), "validation": tuple(refs[2:3]), "test": tuple(refs[3:])},
        {},
        False,
    )
    params = {"uniform_stride": 3} if mode == "uniform" else {"missing_ratio": 0.5}
    spec = configuration(mode, scope, **params)["data_pipeline"]
    spec[-1]["params"] = {"size": [64, 256], "stride": [32, 128]}
    pipe = Pipeline(spec)
    states = pipe.fit(manifest, MemoryReader(records))
    if scope == "global":
        values = []
        for r in records[:2]:
            masked = pipe.prepare_gather(r, stage="train", stop=1)
            values.append(np.abs(masked.fields["input"][masked.fields["observed"]]).max())
        assert states["scale"].stats["max_abs"] == max(values)
    empty = 0
    for r in records:
        view = pipe.prepare_gather(r, stage="validation", states=states)
        mask = view.fields["observed"]
        assert mask.any() and not mask.all()
        if scope == "gather":
            assert (
                view.states["scale"].stats["max_abs"] == np.abs(r.fields["reference"][mask]).max()
            )
        fusion = OverlapAccumulator(r.key, r.fields["reference"].shape)
        for ref in plan_patches(r.key, r.fields["reference"].shape, spec[-1]["params"]):
            patch = pipe.prepare_sample(view, ref, stage="validation", states=states)
            empty += int(not patch.fields["observed"].any())
            assert np.isfinite(patch.fields["input"]).all()
            assert not patch.fields["input"][~patch.fields["observed"]].any()
            fusion.add(pipe.restore(patch.fields["target"], patch, field="target"), ref)
        actual, coverage, _ = fusion.finish()
        assert coverage.all()
        close(actual, r.fields["reference"], r.fields["reference"].dtype)
    out = os.environ.get("SEISMIC_E04_AUDIT_DIR")
    if out:
        root = Path(out)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{label}_{mode}_{scope}.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "gather_ids": [r.key.gather_id for r in records],
                    "selection_included": included,
                    "selection_excluded": excluded,
                    "fully_missing_patches_retained": empty,
                    "scope_note": "Existing observed waveforms used only as mechanics references, not clean truth",
                },
                indent=2,
            )
        )


def test_public_recipe_cli_and_external_prediction(tmp_path):
    import subprocess
    import sys
    import yaml

    root = Path(__file__).resolve().parents[2]
    config_path = root / "tests/fixtures/configs/interpolation/synthetic_gather.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    source = ragged(tmp_path, counts=(1, 20, 24, 25, 18))
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        yaml.safe_dump(
            {"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "cli-train")}
        )
    )
    run = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/train.py"),
            str(config_path),
            "--runtime",
            str(runtime),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    external = external_masked(source, cfg, tmp_path / "external.h5")
    runtime.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "cli-predict")}))
    prediction = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/infer.py"),
            result["artifacts"]["checkpoint"],
            external.path,
            "--runtime",
            str(runtime),
        ],
        capture_output=True,
        text=True,
    )
    assert prediction.returncode == 0, prediction.stderr
    assert json.loads(prediction.stdout)["artifacts"]["metrics_status"] == "not_applicable"


@pytest.mark.parametrize(
    "updates",
    [
        {"missing_ratio": 0.5, "missing_traces": 2},
        {"mode": "unknown"},
        {"missing_traces": 0},
        {"missing_ratio": 1.0},
        {"offset": 1},
        {"source": "input"},
        {"start": 0},
    ],
)
def test_invalid_mask_parameters_fail_actionably(updates):
    step = mask_step()
    step["params"].update(updates)
    with pytest.raises(ValueError):
        bare(step)
