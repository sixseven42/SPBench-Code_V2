"""Gather noise lifecycle: exact random identity, shared input scales, and resume."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from seismic.api import import_data, open_dataset, split_dataset, train, predict
from seismic.data.loading import GatherDataset, collate_samples
from seismic.processing import Pipeline, source_rng, plan_patches, OverlapAccumulator
from seismic.processing import _kernels
from seismic.outputs import read_predictions
from seismic.training.runner import load_checkpoint
from tests.helpers.experiments import experiment
from tests.helpers.data import data


def clean_data(tmp_path):
    x = np.random.default_rng(91).normal(size=(4, 19, 18)).astype("float32")
    np.save(tmp_path / "clean.npy", x)
    return import_data(
        {
            "sources": {
                "clean": {"path": str(tmp_path / "clean.npy"), "format": "npy", "meaning": "clean"}
            },
            "primary_source": "clean",
            "organization": {"name": "array", "params": {}},
            "output": str(tmp_path / "clean.h5"),
        }
    ).dataset


def configuration(kind="gaussian", refresh="per_epoch", scope="gather", target="clean"):
    cfg = experiment("dncnn", scope)
    cfg["data"]["roles"] = {"clean": "clean"}
    cfg["task"].update(target_meaning=target, output_meaning=target)
    cfg["inference"]["kind"] = "signal" if target == "clean" else "direct_noise"
    cfg["outputs"]["params"]["max_figures"] = 0
    cfg["data_pipeline"][:0] = [
        {
            "id": "noise",
            "name": "add_noise",
            "stages": ["train", "validation", "test"],
            "params": {
                "source": "clean",
                "output": "input",
                "kind": kind,
                "snr_db": 5,
                "seed": 42,
                "refresh": refresh,
            },
        },
        {
            "id": "target",
            "name": "target",
            "stages": ["train", "validation", "test"],
            "params": {"source": "clean", "output": "target", "kind": "copy"}
            if target == "clean"
            else {"source": "clean", "input": "input", "output": "target", "kind": "residual"},
        },
    ]
    return cfg


def raw_noisy(record, kind, *, stage="train", epoch=None):
    rng = source_rng(
        record, input_field="clean", seed=42, stage=stage, step_id="noise", epoch=epoch
    )
    return _kernels.add_noise(record.fields["clean"], kind=kind, snr_db=5, rng=rng)[0]


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize(
    "refresh,scope",
    [
        ("fixed", "global"),
        ("fixed", "gather"),
        ("fixed", "patch"),
        ("per_epoch", "gather"),
        ("per_epoch", "patch"),
    ],
)
@pytest.mark.parametrize("target", ["clean", "noise"])
def test_gather_noise_then_shared_input_scale_and_patch_restore(
    tmp_path, kind, refresh, scope, target
):
    ref = clean_data(tmp_path)
    manifest = split_dataset(ref, {"assignment": "sequential", "counts": [2, 1, 1]})
    pipe = Pipeline(configuration(kind, refresh, scope, target)["data_pipeline"])
    with open_dataset(ref) as store:
        states = pipe.fit(manifest, store)
        record = store.read(store.keys[0])
        if scope == "global":
            # Only the two TRAINING noisy inputs determine the frozen scale.
            expected_global = max(
                np.abs(raw_noisy(store.read(s.key), kind)).max() for s in manifest.members["train"]
            )
            assert states["scale"].stats["max_abs"] == expected_global
        # Ragged/undersized gather without inventing a new data source.
        record = replace(
            record,
            fields={k: v[:9] for k, v in record.fields.items()},
            source_indices=record.source_indices[:9],
        )
        epoch = 3
        noisy = raw_noisy(record, kind, epoch=epoch if refresh == "per_epoch" else None)
        expected_target = (
            record.fields["clean"] if target == "clean" else noisy - record.fields["clean"]
        )
        view = pipe.prepare_gather(record, stage="train", states=states, epoch=epoch)
        refs = plan_patches(record.key, noisy.shape, pipe.steps[pipe.patch_index]["params"])
        fusion = OverlapAccumulator(record.key, noisy.shape)
        for sample in reversed(refs):
            prepared = pipe.prepare_sample(view, sample, stage="train", states=states)
            selected = np.s_[
                sample.trace_start : sample.trace_stop, sample.time_start : sample.time_stop
            ]
            h, w = prepared.real_shape
            scale = (
                expected_global
                if scope == "global"
                else np.abs(noisy if scope == "gather" else noisy[selected]).max()
            )
            # Float32 division oracle, not Normalizer.apply; both use noisy INPUT scale.
            np.testing.assert_allclose(
                prepared.fields["input"][:h, :w], noisy[selected] / scale, rtol=1e-6, atol=1e-7
            )
            np.testing.assert_allclose(
                prepared.fields["target"][:h, :w],
                expected_target[selected] / scale,
                rtol=1e-6,
                atol=1e-7,
            )
            assert not prepared.fields["input"][~prepared.structural].any()
            assert prepared.epoch == epoch
            restored = pipe.restore(
                prepared.fields["target"],
                prepared,
                field="target",
                kind="signal" if target == "clean" else "direct_noise",
            )
            fusion.add(restored, sample)
        actual, coverage, _ = fusion.finish()
        assert coverage.all()
        np.testing.assert_allclose(actual, expected_target, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize("refresh", ["fixed", "per_epoch"])
def test_cache_workers_epochs_and_fixed_validation(tmp_path, kind, refresh):
    torch.set_num_threads(1)
    source = clean_data(tmp_path)
    manifest = split_dataset(source, {"assignment": "sequential", "counts": [2, 1, 1]})
    pipe = Pipeline(configuration(kind, refresh)["data_pipeline"])
    members = pipe.expand_manifest(manifest).members
    datasets = []
    try:
        for stage in ("train", "validation", "test"):
            dataset = GatherDataset(source, members[stage], pipe, stage=stage)
            datasets.append(dataset)
            previous = None
            for epoch in (0, 1):
                dataset.set_epoch(epoch)
                a = dataset[0]
                count = dataset.read_count
                dataset.set_epoch(epoch)
                np.testing.assert_array_equal(a.fields["input"], dataset[0].fields["input"])
                assert dataset.read_count == count  # Same-epoch cache survives.
                expected = list(
                    DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=collate_samples)
                )
                actual = list(
                    DataLoader(dataset, batch_size=2, num_workers=2, collate_fn=collate_samples)
                )
                for x, y in zip(expected, actual):
                    assert x.sample_refs == y.sample_refs
                    for name in x.fields:
                        torch.testing.assert_close(x.fields[name], y.fields[name], rtol=0, atol=0)
                if previous is not None:
                    if stage == "train" and refresh == "per_epoch":
                        assert not np.array_equal(previous, a.fields["input"])
                    else:
                        np.testing.assert_array_equal(previous, a.fields["input"])
                previous = a.fields["input"].copy()
                dataset.close()  # Reopen/no-cache retains identity.
                np.testing.assert_array_equal(previous, dataset[0].fields["input"])
            dataset.set_epoch(0)
            rebuilt = dataset[0]
            uncached = GatherDataset(source, members[stage], pipe, stage=stage, cache_bytes=0)
            datasets.append(uncached)
            uncached.set_epoch(0)
            for i in reversed(range(len(uncached))):
                np.testing.assert_array_equal(
                    uncached[i].fields["input"], dataset[i].fields["input"]
                )
            np.testing.assert_array_equal(rebuilt.fields["input"], dataset[0].fields["input"])
    finally:
        for dataset in datasets:
            dataset.close()


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
def test_fixed_legacy_identity_and_source_only_randomness(tmp_path, kind):
    source = clean_data(tmp_path)
    with open_dataset(source) as store:
        record = store.read(store.keys[0])
    spec = configuration(kind, "fixed")["data_pipeline"]
    explicit = Pipeline(spec)
    old_spec = deepcopy(spec)
    del old_spec[0]["params"]["refresh"]
    old = Pipeline(old_spec)
    assert "refresh" not in old.steps[0]["params"]
    a = explicit.prepare_gather(record, stage="train", epoch=27)
    b = old.prepare_gather(record, stage="train")
    np.testing.assert_array_equal(a.fields["input"], b.fields["input"])
    changed = deepcopy(record)
    changed.fields["target"] = np.full_like(record.fields["clean"], np.nan)
    changed.provenance["fields"]["clean"]["source_sha256"] = "other-held-out-data"
    c = explicit.prepare_gather(changed, stage="train", epoch=99)
    np.testing.assert_array_equal(a.fields["input"], c.fields["input"])
    np.testing.assert_array_equal(record.fields["clean"], b.record.fields["clean"])


def test_epoch_errors(tmp_path):
    source = clean_data(tmp_path)
    pipe = Pipeline(configuration()["data_pipeline"])
    with open_dataset(source) as store:
        record = store.read(store.keys[0])
        with pytest.raises(ValueError, match="explicit nonnegative epoch"):
            pipe.prepare_gather(record, stage="train")
        for epoch in (-1, True, 1.5):
            with pytest.raises(ValueError, match="epoch"):
                pipe.prepare_gather(record, stage="train", epoch=epoch)
            dataset = GatherDataset(source, (), pipe, stage="train")
            with pytest.raises(ValueError, match="epoch"):
                dataset.set_epoch(epoch)
            with pytest.raises(ValueError, match="epoch"):
                source_rng(
                    record,
                    input_field="clean",
                    seed=42,
                    stage="train",
                    step_id="noise",
                    epoch=epoch,
                )
    spec = configuration()["data_pipeline"]
    spec[0]["params"]["refresh"] = "per_batch"
    with pytest.raises(ValueError):
        Pipeline(spec)


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize("refresh", ["fixed", "per_epoch"])
@pytest.mark.parametrize("scope", ["patch", "global"])
def test_training_resume_and_external_prediction(tmp_path, monkeypatch, kind, refresh, scope):
    torch.set_num_threads(1)
    source = clean_data(tmp_path)
    cfg = configuration(kind, refresh, scope, "noise")
    rt = {"sources": {"prepared": source.path}}
    consumed = {}
    original = GatherDataset.__getitem__

    def observed(dataset, index):
        result = original(dataset, index)
        if dataset.stage == "train":
            consumed.setdefault(dataset.epoch, {})[result.ref.sample_id] = result.fields[
                "input"
            ].copy()
        return result

    monkeypatch.setattr(GatherDataset, "__getitem__", observed)
    one = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "one")})
    cfg["trainer"]["params"]["epochs"] = 2
    resumed = train(
        cfg,
        runtime={
            **rt,
            "output_dir": str(tmp_path / "resumed"),
            "resume": one.artifacts["last_checkpoint"],
        },
    )
    full = train(cfg, runtime={**rt, "output_dir": str(tmp_path / "full")})
    a = load_checkpoint(resumed.artifacts["last_checkpoint"])
    b = load_checkpoint(full.artifacts["last_checkpoint"])
    assert a["history"] == b["history"]
    initial = load_checkpoint(one.artifacts["last_checkpoint"])
    assert a["pipeline_states"] == b["pipeline_states"] == initial["pipeline_states"]
    if scope == "global":
        population = a["pipeline_states"]["scale"]["population"]
        if refresh == "per_epoch":
            assert population["fit_epoch"] == 0
        else:
            assert "fit_epoch" not in population
    assert all(h["train"]["updates"] > 0 for h in b["history"])
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    if refresh == "per_epoch":
        assert set(consumed) == {0, 1}
        common = set(consumed[0]) & set(consumed[1])
        assert common and all(not np.array_equal(consumed[0][s], consumed[1][s]) for s in common)
    else:
        assert set(consumed) == {None}
    external = data(tmp_path, "external", labeled=False)
    Path(source.path).rename(tmp_path / "unavailable-training.h5")

    def forbidden(*args, **kwargs):
        raise AssertionError("Resume/inference must not generate noise or refit global statistics")

    from seismic.processing import Normalizer

    monkeypatch.setattr(Normalizer, "fit_training", forbidden)
    monkeypatch.setattr(_kernels, "add_noise", forbidden)
    output = predict(
        full.artifacts["checkpoint"], external, runtime={"output_dir": str(tmp_path / "prediction")}
    )
    predictions = list(read_predictions(output.artifacts["predictions"]))
    assert [p.prediction.shape for p in predictions] == [(9, 18), (19, 18), (12, 18), (21, 18)]
    assert all(p.coverage.all() and np.isfinite(p.prediction).all() for p in predictions)


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize("scope", ["gather", "patch"])
@pytest.mark.parametrize(
    "label,env,ids",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403]),
    ],
)
def test_real_gather_noise_lifecycle(label, env, ids, kind, scope):
    import json
    import os

    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for bounded waveform mechanics checks")
    with open_dataset(path) as store:
        records = [store.read(store.keys[i]) for i in ids]
    shapes = []
    for record in records:
        # Raw observed waveforms are experimental references for mechanics only,
        # not an assertion that either field is independently clean ground truth.
        reference = record.fields["input"]
        shapes.append(list(reference.shape))
        record = replace(
            record,
            fields={"reference": reference},
            specs={"reference": record.specs["input"]},
            validity={},
            provenance={
                **record.provenance,
                "fields": {"reference": record.provenance["fields"]["input"]},
            },
        )
        for refresh in ("fixed", "per_epoch"):
            spec = configuration(kind, refresh, scope)["data_pipeline"]
            spec[0]["params"]["source"] = "reference"
            spec[1]["params"]["source"] = "reference"
            patch = next(s for s in spec if s["name"] == "patchify")
            patch["params"] = {"size": [128, 256], "stride": [64, 128]}
            pipe = Pipeline(spec)
            samples = plan_patches(record.key, reference.shape, patch["params"])
            for stage in ("train", "validation"):
                views = [pipe.prepare_gather(record, stage=stage, epoch=e) for e in (0, 1)]
                first = [pipe.prepare_sample(v, samples[0], stage=stage) for v in views]
                if stage == "train" and refresh == "per_epoch":
                    assert not np.array_equal(first[0].fields["input"], first[1].fields["input"])
                else:
                    np.testing.assert_array_equal(
                        first[0].fields["input"], first[1].fields["input"]
                    )
                fusion = OverlapAccumulator(record.key, reference.shape)
                for sample in samples:
                    prepared = pipe.prepare_sample(views[0], sample, stage=stage)
                    assert np.isfinite(prepared.fields["input"]).all()
                    fusion.add(
                        pipe.restore(prepared.fields["target"], prepared, field="target"), sample
                    )
                actual, coverage, _ = fusion.finish()
                assert coverage.all()
                # Float32/64 scale division and inverse plus float64 overlap sum.
                rtol, atol = (1e-5, 1e-6) if reference.dtype == np.float32 else (1e-10, 1e-12)
                np.testing.assert_allclose(
                    actual, reference, rtol=rtol, atol=atol * max(1, np.abs(reference).max())
                )
    directory = os.environ.get("SEISMIC_E03_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{label}_{kind}_{scope}.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "source": path,
                    "gather_ids": ids,
                    "shapes": shapes,
                    "kind": kind,
                    "scope": scope,
                    "refresh": ["fixed", "per_epoch"],
                    "stages": ["train", "validation"],
                    "reference_meaning": "observed waveform as experimental mechanics reference; not clean truth",
                    "checks": "epoch identity, fixed validation, finite patches, inverse before full overlap reconstruction",
                },
                indent=2,
            )
        )


@pytest.mark.parametrize("recipe", ["public_example", "gaussian_global", "poisson_global"])
def test_runnable_recipe_and_fixed_global_prediction(tmp_path, recipe):
    import yaml

    torch.set_num_threads(1)
    source = clean_data(tmp_path)
    if recipe == "public_example":
        path = (
            Path(__file__).resolve().parents[2]
            / "tests/fixtures/configs/random_noise/synthetic_gather.yaml"
        )
        cfg = yaml.safe_load(path.read_text())
    else:
        cfg = configuration(recipe.split("_")[0], "fixed", "global")
    result = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    checkpoint = load_checkpoint(result.artifacts["checkpoint"])
    assert checkpoint["history"][0]["train"]["updates"] > 0
    assert bool(checkpoint["pipeline_states"]) == (recipe != "public_example")
    external = data(tmp_path, "external", labeled=False)
    Path(source.path).rename(tmp_path / "unavailable-training.h5")
    output = predict(
        result.artifacts["checkpoint"],
        external,
        runtime={"output_dir": str(tmp_path / "prediction")},
    )
    assert output.artifacts["metrics_status"] == "not_applicable"
    assert all(
        p.coverage.all() and np.isfinite(p.prediction).all()
        for p in read_predictions(output.artifacts["predictions"])
    )


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("method", ["max_abs", "mean_std", "minmax", "pan2020_symmetric"])
def test_global_fit_uses_epoch_zero_train_population_and_freezes(tmp_path, kind, after, method):
    from seismic.processing import NormalizationState
    from tests.helpers.normalization import expected_stats, formula, close

    source = clean_data(tmp_path)
    manifest = split_dataset(source, {"assignment": "sequential", "counts": [2, 1, 1]})
    spec = configuration(kind, "per_epoch", "global")["data_pipeline"]
    spec[2]["params"]["method"] = method
    if after:
        spec[2], spec[3] = spec[3], spec[2]
    pipe = Pipeline(spec)
    with open_dataset(source) as store:
        records = {k: store.read(k) for k in store.keys}
    training = {s.key for s in manifest.members["train"]}
    for key in records.keys() - training:
        records[key].fields["clean"][:] = np.nan

    class TrainingOnlyReader:
        def read(self, key):
            assert key in training, "Fit must never access held-out data"
            return records[key]

    states = pipe.fit(manifest, TrainingOnlyReader())
    state = states["scale"]
    assert state.population["fit_epoch"] == 0
    assert state.population["partition"] == "train"
    population = pipe.expand_manifest(manifest) if after else manifest
    chunks = []
    for ref in population.members["train"]:
        noisy = raw_noisy(records[ref.key], kind, epoch=0)
        chunks.append(
            noisy[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop].ravel()
        )
    expected = expected_stats(np.concatenate(chunks), method)
    assert state.population["count"] == sum(c.size for c in chunks)
    for key in expected:
        # Float64 streaming reductions vs direct reduction; same float32 noise samples.
        np.testing.assert_allclose(state.stats[key], expected[key], rtol=1e-13, atol=1e-14)
    frozen = state.to_dict()
    states = {"scale": NormalizationState.from_dict(frozen)}
    record = records[manifest.members["train"][0].key]
    sample = pipe.expand_manifest(manifest).members["train"][0]
    for stage, epoch in (("train", 0), ("train", 1), ("validation", None), ("test", None)):
        view = pipe.prepare_gather(record, stage=stage, epoch=epoch, states=states)
        prepared = pipe.prepare_sample(view, sample, stage=stage, states=states)
        noisy = raw_noisy(record, kind, stage=stage, epoch=epoch)
        selected = np.s_[
            sample.trace_start : sample.trace_stop, sample.time_start : sample.time_stop
        ]
        h, w = prepared.real_shape
        close(
            prepared.fields["input"][:h, :w], formula(noisy[selected], expected, method), np.float32
        )
        close(
            prepared.fields["target"][:h, :w],
            formula(record.fields["clean"][selected], expected, method),
            np.float32,
        )
        assert prepared.states["scale"].population["fit_epoch"] == 0
    assert states["scale"].to_dict() == frozen


@pytest.mark.parametrize("after", [False, True])
def test_global_fit_epoch_provenance_is_required_and_strict(tmp_path, after):
    source = clean_data(tmp_path)
    manifest = split_dataset(source, {"assignment": "sequential", "counts": [2, 1, 1]})
    spec = configuration(scope="global")["data_pipeline"]
    if after:
        spec[2], spec[3] = spec[3], spec[2]
    pipe = Pipeline(spec)
    with open_dataset(source) as store:
        states = pipe.fit(manifest, store)
        record = store.read(store.keys[0])
    sample = pipe.expand_manifest(manifest).members["train"][0]
    for value in (None, 1, False, 0.0):
        population = dict(states["scale"].population)
        if value is None:
            population.pop("fit_epoch")
        else:
            population["fit_epoch"] = value
        invalid = {"scale": replace(states["scale"], population=population)}
        with pytest.raises(ValueError, match="fit_epoch"):
            view = pipe.prepare_gather(record, stage="train", epoch=1, states=invalid)
            pipe.prepare_sample(view, sample, stage="train", states=invalid)


@pytest.mark.parametrize("kind", ["gaussian", "poisson"])
@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize(
    "label,env,ids",
    [
        ("dongfang", "SEISMIC_DONGFANG_H5", [0, 1, 34, 2, 9420, 10306]),
        ("segc3", "SEISMIC_GEOBRAIN_PAIR_H5", [0, 1, 201, 202, 402, 403]),
    ],
)
def test_real_epoch_zero_global_fit(tmp_path, label, env, ids, kind, after):
    import json
    import os
    from seismic.data.split import SplitManifest
    from tests.helpers.normalization import whole, MemoryReader, expected_stats, close

    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} for bounded frozen-global checks")
    with open_dataset(path) as store:
        originals = [store.read(store.keys[i]) for i in ids]
        sources = store.refs
    members = [whole(record) for record in originals]
    manifest = SplitManifest(
        tuple(sources),
        {
            "train": tuple(members[:2]),
            "validation": tuple(members[2:4]),
            "test": tuple(members[4:]),
        },
        {},
        False,
    )
    records = [
        replace(
            r,
            fields={"clean": r.fields["input"]},
            specs={"clean": r.specs["input"]},
            validity={},
            provenance={**r.provenance, "fields": {"clean": r.provenance["fields"]["input"]}},
        )
        for r in originals
    ]
    # Observed data is a mechanics reference only, not a clean-ground-truth claim.
    spec = configuration(kind, "per_epoch", "global")["data_pipeline"]
    spec[2]["params"]["method"] = "mean_std"
    spec[3]["params"] = {"size": [128, 256], "stride": [64, 128]}
    if after:
        spec[2], spec[3] = spec[3], spec[2]
    pipe = Pipeline(spec)
    reader = MemoryReader(records[:2])  # Any held-out read fails.
    states = pipe.fit(manifest, reader)
    saved = states["scale"].to_dict()
    assert saved["population"]["fit_epoch"] == 0
    expanded = pipe.expand_manifest(manifest)
    selected = expanded if after else manifest
    by_key = {r.key: r for r in records}
    chunks = []
    for ref in selected.members["train"]:
        noisy = raw_noisy(by_key[ref.key], kind, epoch=0)
        chunks.append(
            noisy[ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop].ravel()
        )
    expected = expected_stats(np.concatenate(chunks), "mean_std")
    for key in expected:
        np.testing.assert_allclose(
            states["scale"].stats[key],
            expected[key],
            rtol=1e-12,
            atol=1e-12 * max(1, abs(expected[key])),
        )
    for stage, epoch in (("train", 1), ("validation", None), ("test", None)):
        for ref in expanded.members[stage]:
            record = by_key[ref.key]
            view = pipe.prepare_gather(record, stage=stage, epoch=epoch, states=states)
            patch = pipe.prepare_sample(view, ref, stage=stage, states=states)
            restored = pipe.restore(patch.fields["target"], patch, field="target")
            h, w = patch.real_shape
            close(
                restored[:h, :w],
                record.fields["clean"][
                    ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop
                ],
                record.fields["clean"].dtype,
            )
    assert states["scale"].to_dict() == saved
    directory = os.environ.get("SEISMIC_E03_AUDIT_DIR")
    if directory:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{label}_{kind}_global_after{after}.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "source": path,
                    "ids": ids,
                    "kind": kind,
                    "global_after_patch": after,
                    "state": saved,
                    "reference_meaning": "observed waveform for mechanics only; not clean truth",
                },
                indent=2,
            )
        )
