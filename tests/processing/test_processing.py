import json
import numpy as np
import pytest
from seismic.api import split_dataset, open_dataset, import_data
from seismic.data import GatherKey, SampleRef
from seismic.processing import (
    Normalizer,
    NormalizationState,
    plan_patches,
    extract_patch,
    OverlapAccumulator,
    source_rng,
    validate_statistical_isolation,
)
from seismic.processing.schema import resolve_patch
from tests.helpers.data import config
from tests.helpers.data import dataset


def normalizer(scope="gather", method="max_abs", epsilon=1e-6):
    return Normalizer(
        {
            "method": method,
            "scope": scope,
            "epsilon": epsilon,
            "state_source": "input",
            "apply_to": ["input", "target"],
        },
        input_field="input",
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("method", ["max_abs", "minmax", "mean_std", "pan2020_symmetric"])
@pytest.mark.parametrize("constant", [False, True])
def test_local_roundtrip(dtype, method, constant):
    x = (
        np.full((5, 7), 3.0, dtype=dtype)
        if constant
        else np.random.default_rng(1).normal(size=(5, 7)).astype(dtype)
    )
    n = normalizer(method=method)
    state = n.fit_local(x)
    scaled = n.apply(x, state)
    actual = n.inverse(scaled, state)
    scale = max(float(np.abs(x).max()), 1)
    if dtype == "float32":
        np.testing.assert_allclose(actual, x, atol=1e-6 * scale, rtol=1e-5)
    else:
        np.testing.assert_allclose(actual, x, atol=1e-12 * scale, rtol=1e-10)
    replay = NormalizationState.from_dict(json.loads(json.dumps(state.to_dict())))
    np.testing.assert_array_equal(n.apply(x, replay), scaled)


def test_global_fit_only_train_and_frozen_external(tmp_path):
    ref = dataset(tmp_path, n=5)
    manifest = split_dataset(ref, {"assignment": "sequential", "counts": [3, 1, 1]})
    n = normalizer(scope="global", method="mean_std")
    calls = []
    with open_dataset(ref) as store:

        def read(ref):
            calls.append(ref.key.gather_id)
            return store.read(ref.key).fields["input"], None

        state = n.fit_training(manifest, read, prefix_identity="input-v1")
        train = np.concatenate(
            [store.read(s.key).fields["input"].ravel() for s in manifest.members["train"]]
        )
    assert calls == [0, 1, 2] and state.population["count"] == 60
    assert state.stats["mean"] == float(train.astype("float64").mean())
    np.testing.assert_allclose(
        state.stats["std"], train.astype("float64").std(), rtol=1e-14, atol=0
    )
    external = np.full((2, 3), 10000, dtype="float32")
    before = state.to_dict()
    output = n.apply(external, state)
    assert float(output.min()) > 100 and state.to_dict() == before
    with pytest.raises(ValueError, match="Missing"):
        n.apply(external, None)


def test_padding_excluded_zero_network_domain_and_patch_inverse_fusion():
    key = GatherKey("fixture", 1, 0)
    x = np.arange(15, dtype="float32").reshape(3, 5) + 10
    refs = plan_patches(key, x.shape, {"size": [4, 3], "overlap": 0.5})
    acc = OverlapAccumulator(key, x.shape)
    n = normalizer(scope="patch")
    for ref in reversed(refs):
        patch, valid = extract_patch(x, ref)
        patch[~valid] = np.nan
        state = n.fit_local(patch, valid=valid, identity=ref.sample_id)
        scaled = n.apply(patch, state, valid=valid)
        assert np.all(scaled[~valid] == 0)
        restored = n.inverse(scaled, state, valid=valid)
        acc.add(restored, ref)
    actual, coverage, count = acc.finish()
    assert coverage.all() and (count > 0).all()
    np.testing.assert_allclose(actual, x, rtol=1e-5, atol=1e-6 * float(x.max()))
    # Inverting after averaging different patch scales is numerically wrong.
    assert (
        len(
            {
                float(
                    n.fit_local(extract_patch(x, ref)[0], valid=extract_patch(x, ref)[1]).stats[
                        "max_abs"
                    ]
                )
                for ref in refs
            }
        )
        > 1
    )


def test_tail_anchor_and_partial_coverage():
    key = GatherKey("fixture", 1, 0)
    refs = plan_patches(key, (8, 9), {"size": [3, 4], "stride": [3, 4]})
    assert sorted({r.trace_start for r in refs}) == [0, 3, 5]
    assert sorted({r.time_start for r in refs}) == [0, 4, 5]
    gap_refs = plan_patches(key, (9, 9), {"size": [2, 2], "stride": [4, 4]})
    acc = OverlapAccumulator(key, (9, 9))
    for ref in gap_refs:
        acc.add(np.ones(ref.patch_shape), ref)
    output, coverage, count = acc.finish()
    assert not coverage.all() and np.isnan(output[~coverage]).all()
    assert np.array_equal(count > 0, coverage)
    with pytest.raises(ValueError, match="Duplicate"):
        acc.add(np.ones(gap_refs[0].patch_shape), gap_refs[0])


def test_affine_residual_and_direct_noise_differ_without_cancellation():
    x = np.array([[100000000.0, 100000016.0]], dtype="float32")
    n = normalizer(method="mean_std")
    state = n.fit_local(x)
    residual = np.ones_like(x) * 0.125
    np.testing.assert_array_equal(n.inverse(residual, state, kind="residual"), np.ones_like(x))
    assert np.all(n.inverse(residual, state, kind="direct_noise") > 1000000)
    with pytest.raises(ValueError, match="declared prediction input"):
        Normalizer(
            {
                "method": "max_abs",
                "scope": "gather",
                "state_source": "target",
                "apply_to": ["input"],
            },
            input_field="input",
        )


def test_patch_partition_stats_isolation_and_rng_reimport(tmp_path):
    ref = dataset(tmp_path, n=1)
    with open_dataset(ref) as store:
        rec = next(iter(store))
        key = rec.key
    refs = [SampleRef(key, str(i), i, i + 1, 0, 5, (4, 5), (1, 5)) for i in range(3)]
    manifest = split_dataset(
        ref, {"unit": "patch", "assignment": "sequential", "counts": [1, 1, 1]}, samples=refs
    )
    with pytest.raises(ValueError, match="cross split"):
        validate_statistical_isolation(manifest, uses_gather_statistics=True)
    validate_statistical_isolation(manifest, uses_gather_statistics=False)
    duplicate = import_data(config(tmp_path / "a.npy", tmp_path / "copy.h5")).dataset
    with open_dataset(duplicate) as store:
        copy = next(iter(store))
    kwargs = {"input_field": "input", "seed": 42, "stage": "train", "step_id": "noise"}
    np.testing.assert_array_equal(
        source_rng(rec, **kwargs).normal(size=10), source_rng(copy, **kwargs).normal(size=10)
    )
    a = source_rng(rec, **kwargs, epoch=0).normal(size=10)
    b = source_rng(rec, **kwargs, epoch=1).normal(size=10)
    assert not np.array_equal(a, b)


def test_invalid_parameters():
    for params in ({"size": [2, 2]}, {"size": [2, 2], "stride": [1, 1], "overlap": 0.5}):
        with pytest.raises(ValueError, match="exactly one"):
            resolve_patch(params)
    with pytest.raises(ValueError, match="only max_abs"):
        normalizer(scope="patch", method="mean_std")
    n = normalizer()
    with pytest.raises(ValueError, match="exactly match"):
        n.fit_local(np.ones((2, 3)), valid=np.ones(2, dtype=bool))
