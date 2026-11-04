import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from seismic.api import open_dataset, split_dataset, update_metadata
from seismic.data import FieldSpec, GatherRecord
from seismic.data.storage import write_dataset
from seismic.data.loading import GatherDataset, collate_samples
from seismic.models import build_model
from seismic.processing import Pipeline
from seismic.training import masked_mse


def paired(tmp_path):
    records = []
    for n in (9, 12, 10):
        x = np.arange(n * 13, dtype="float32").reshape(n, 13) / 100
        records.append(
            GatherRecord(
                {"input": x, "target": x * 0.8},
                {
                    "input": FieldSpec(("trace", "time"), "observed"),
                    "target": FieldSpec(("trace", "time"), "clean"),
                },
                np.arange(n),
            )
        )
    return write_dataset(tmp_path / "paired.h5", records)


def pipeline():
    return Pipeline(
        [
            {
                "id": "scale",
                "name": "normalize",
                "params": {
                    "scope": "gather",
                    "method": "max_abs",
                    "state_source": "input",
                    "apply_to": ["input", "target"],
                },
            },
            {"id": "patch", "name": "patchify", "params": {"size": [16, 16], "stride": [8, 8]}},
        ]
    )


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_worker_consistency_and_cache_bound(tmp_path, context):
    torch.set_num_threads(1)
    ref = paired(tmp_path)
    manifest = split_dataset(ref, {"assignment": "sequential", "counts": [1, 1, 1]})
    pipe = pipeline()
    expanded = pipe.expand_manifest(manifest)
    samples = tuple(s for v in expanded.members.values() for s in v)
    dataset = GatherDataset([ref], samples, pipe, stage="train", cache_bytes=1 << 20)
    dataset[0]
    assert dataset.read_count == 1
    dataset[0]
    assert dataset.read_count == 1 and dataset.cache_peak_bytes <= dataset.cache_bytes
    expected = list(DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=collate_samples))
    patch = {"gathers": {"0": {"sampling": {"dt_seconds": 0.004}}}}
    try:
        with pytest.raises(RuntimeError, match="in use"):
            update_metadata(ref, patch, expected_revision=1)
        actual = list(
            DataLoader(
                dataset,
                batch_size=2,
                num_workers=2,
                collate_fn=collate_samples,
                multiprocessing_context=context,
            )
        )
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert a.sample_refs == b.sample_refs
            torch.testing.assert_close(a.fields["input"], b.fields["input"], rtol=0, atol=0)
            torch.testing.assert_close(a.structural, b.structural, rtol=0, atol=0)
        # Worker cleanup must not unlock the parent's still-open reader.
        with pytest.raises(RuntimeError, match="in use"):
            update_metadata(ref, patch, expected_revision=1)
        assert dataset.read_record(samples[0].key).sampling == {}
    finally:
        dataset.close()
    assert dataset._store is None
    updated = update_metadata(ref, patch, expected_revision=1)
    assert updated.revision == 2
    with open_dataset(updated) as store:
        assert store.read(store.keys[0]).sampling == {"dt_seconds": 0.004}


@pytest.mark.parametrize("source_metadata", [False, True])
@pytest.mark.parametrize("reverse_mapping", [False, True])
def test_equal_role_mapping_preserves_source_metadata(tmp_path, source_metadata, reverse_mapping):
    x = np.arange(16 * 16, dtype="float32").reshape(16, 16)
    valid = np.indices(x.shape)[0] % 2 == 0
    record = GatherRecord(
        {"input": x, "target": x.copy(), "clean": x.copy()},
        {
            "input": FieldSpec(("trace", "time"), "observed"),
            "target": FieldSpec(("trace", "time"), "noise"),
            "clean": FieldSpec(("trace", "time"), "clean"),
        },
        np.arange(16),
        validity={
            "target": np.zeros_like(x, dtype=bool),
            **({"clean": valid} if source_metadata else {}),
        },
        provenance={
            "fields": {
                "target": {"source": "old-target"},
                **({"clean": {"source": "clean-source"}} if source_metadata else {}),
            }
        },
    )
    ref = write_dataset(tmp_path / "roles.h5", [record])
    # Both aliases read the original record, regardless of mapping order.
    mapping = {"target": "clean", "clean": "target"}
    if reverse_mapping:
        mapping = dict(reversed(list(mapping.items())))
    dataset = GatherDataset(ref, (), pipeline(), stage="train", field_mapping=mapping)
    try:
        with open_dataset(ref) as store:
            key = store.keys[0]
        mapped = dataset.read_record(key)
        assert mapped.specs["target"].meaning == "clean"
        assert mapped.specs["clean"].meaning == "noise"
        np.testing.assert_array_equal(mapped.validity["clean"], record.validity["target"])
        assert mapped.provenance["fields"]["clean"] == {"source": "old-target"}
        if source_metadata:
            np.testing.assert_array_equal(mapped.validity["target"], valid)
            assert mapped.provenance["fields"]["target"] == {"source": "clean-source"}
        else:
            assert "target" not in mapped.validity
            assert "target" not in mapped.provenance["fields"]
        with open_dataset(ref) as store:
            original = store.read(key)
            assert original.provenance == record.provenance
            np.testing.assert_array_equal(original.validity["target"], record.validity["target"])
    finally:
        dataset.close()


@pytest.mark.parametrize(
    "name,params",
    [("unet", {"base_channels": 2, "depth": 2}), ("dncnn", {"base_channels": 4, "depth": 3})],
)
def test_real_optimizer_update_reload_and_label_mask(tmp_path, name, params):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    ref = paired(tmp_path)
    split = split_dataset(ref, {"assignment": "sequential", "counts": [1, 1, 1]})
    pipe = pipeline()
    samples = pipe.expand_manifest(split).members["train"]
    dataset = GatherDataset(ref, samples, pipe, stage="train")
    batch = collate_samples([dataset[0]])
    model = build_model({"name": name, "params": params})
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    prediction = model(batch.fields["input"])
    loss, count, total = masked_mse(
        prediction, batch.fields["target"], batch.structural, batch.label_validity["target"]
    )
    assert count == 9 * 13 and np.isfinite(total)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    model.eval()
    restored = build_model({"name": name, "params": params})
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    torch.testing.assert_close(
        model(batch.fields["input"]), restored(batch.fields["input"]), rtol=0, atol=0
    )
    dataset.close()


def test_masked_loss_ignores_invalid_nan_before_arithmetic():
    prediction = torch.tensor([[[[1.0, 2.0, 3.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, float("nan"), 1.0]]]])
    structure = torch.tensor([[[[True, True, False]]]])
    labels = torch.tensor([[[[True, False, True]]]])
    loss, count, total = masked_mse(prediction, target, structure, labels)
    assert count == 1 and total == 1
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[[[2.0, 0.0, 0.0]]]]), rtol=0, atol=0)
    assert masked_mse(prediction, target, torch.zeros_like(structure), labels) == (None, 0, 0.0)
    with pytest.raises(ValueError, match="exactly"):
        masked_mse(prediction, target, torch.tensor(True), labels)
