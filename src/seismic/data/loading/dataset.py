"""Worker-local whole-gather loading with a bounded prepared-view cache."""

from collections import OrderedDict
from dataclasses import dataclass, replace
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from ..storage import GatherStore


@dataclass
class BatchRecord:
    fields: dict
    structural: torch.Tensor
    label_validity: dict
    sample_refs: tuple
    views: tuple


def collate_samples(views):
    if not views:
        raise ValueError("Cannot collate an empty batch")
    names = set(views[0].fields)
    if any(set(v.fields) != names for v in views):
        raise ValueError("Batch fields differ; keep paired and input-only sources separate")
    shapes = {v.structural.shape for v in views}
    if len(shapes) != 1:
        raise ValueError("Batch patch shapes differ; use a common sample builder")
    if any(array.dtype.kind not in "biuf" for view in views for array in view.fields.values()):
        raise ValueError(
            "Float32 waveform batches require real numeric fields; add an explicit complex-valued layout adapter"
        )
    fields = {
        name: torch.from_numpy(
            np.stack([v.fields[name] for v in views])[:, None].astype(np.float32)
        )
        for name in names
    }
    structural = torch.from_numpy(np.stack([v.structural for v in views])[:, None])
    validity = {
        name: torch.from_numpy(
            np.stack([v.validity.get(name, np.ones_like(v.structural)) for v in views])[:, None]
        )
        for name in names
    }
    return BatchRecord(fields, structural, validity, tuple(v.ref for v in views), tuple(views))


class GatherDataset(Dataset):
    def __init__(
        self,
        sources,
        samples,
        pipeline,
        *,
        stage,
        states=None,
        field_mapping=None,
        cache_bytes=64 * 1024 * 1024,
    ):
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        self.sources = sources
        self.samples = tuple(samples)
        self.pipeline = pipeline
        self.stage = stage
        self.states = states or {}
        self.field_mapping = field_mapping or {}
        self.cache_bytes = cache_bytes
        self.epoch = None
        self._cache = OrderedDict()
        self._cache_size = 0
        self._store = None
        self._pid = None
        self.read_count = 0
        self.cache_peak_bytes = 0

    def set_epoch(self, epoch):
        """Set the zero-based epoch before creating nonpersistent loader workers."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if epoch != self.epoch:
            self._cache.clear()
            self._cache_size = 0
            self.epoch = epoch

    def __len__(self):
        return len(self.samples)

    def _ensure_store(self):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        if self._store is None:
            self._store = GatherStore(self.sources).__enter__()

    def _map(self, record):
        if not self.field_mapping:
            return record
        fields = dict(record.fields)
        specs = dict(record.specs)
        validity = dict(record.validity)
        source_provenance = record.provenance.get("fields", {})
        provenance = {**record.provenance, "fields": dict(source_provenance)}
        for role, source in self.field_mapping.items():
            if source not in record.fields:
                if self.stage == "predict" and role != self.pipeline.input_field:
                    continue
                raise ValueError(f"Field mapping {role} requires missing source {source!r}")
            if (
                role in fields
                and role != source
                and not np.array_equal(fields[role], record.fields[source], equal_nan=True)
            ):
                raise ValueError(
                    f"Field mapping would overwrite existing {role!r}; use unambiguous role names"
                )
            fields[role] = record.fields[source]
            specs[role] = record.specs[source]
            if source in record.validity:
                validity[role] = record.validity[source]
            else:
                validity.pop(role, None)
            if source in source_provenance:
                provenance["fields"][role] = source_provenance[source]
            else:
                provenance["fields"].pop(role, None)
        return replace(record, fields=fields, specs=specs, validity=validity, provenance=provenance)

    def read_record(self, key):
        self._ensure_store()
        self.read_count += 1
        return self._map(self._store.read(key))

    def __getitem__(self, index):
        self._ensure_store()
        ref = self.samples[index]
        if ref.key in self._cache:
            view, size = self._cache.pop(ref.key)
            self._cache[ref.key] = (view, size)
        else:
            record = self.read_record(ref.key)
            view = self.pipeline.prepare_gather(
                record, stage=self.stage, states=self.states, epoch=self.epoch
            )
            arrays = [
                *record.fields.values(),
                *record.validity.values(),
                *view.fields.values(),
                *view.validity.values(),
                view.structural,
            ]
            size = sum(a.nbytes for a in {id(a): a for a in arrays}.values())
            if size <= self.cache_bytes:
                while self._cache and self._cache_size + size > self.cache_bytes:
                    _, (_, old_size) = self._cache.popitem(last=False)
                    self._cache_size -= old_size
                self._cache[ref.key] = (view, size)
                self._cache_size += size
                self.cache_peak_bytes = max(self.cache_peak_bytes, self._cache_size)
        return self.pipeline.prepare_sample(view, ref, stage=self.stage, states=self.states)

    def close(self):
        if self._store is not None:
            self._store.close()
        self._store = None
        self._cache.clear()
        self._cache_size = 0

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_store=None, _pid=None, _cache=OrderedDict(), _cache_size=0)
        return state

    def __del__(self):
        if hasattr(self, "_store"):
            self.close()


class PreparedGatherDataset(Dataset):
    """Slice a single prepared gather without reopening or regenerating its observation."""

    def __init__(self, view, samples, pipeline, *, stage, states=None):
        self.view = view
        self.samples = tuple(samples)
        self.pipeline = pipeline
        self.stage = stage
        self.states = states or {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.pipeline.prepare_sample(
            self.view, self.samples[index], stage=self.stage, states=self.states
        )

    def close(self):
        pass
