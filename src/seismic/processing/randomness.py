"""Deterministic random identity independent of UUID, batch and worker order."""

from hashlib import sha256
import numpy as np
from ..data.records import json_text


def source_rng(record, *, input_field, seed, stage, step_id, sample=None, epoch=None):
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Random components require an explicit nonnegative integer seed")
    if epoch is not None and (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0):
        raise ValueError("Random epoch must be a nonnegative integer or None")
    source = record.provenance.get("fields", {}).get(input_field)
    if not source or not source.get("source_sha256"):
        raise ValueError(
            "Reproducible randomness needs stable input source provenance; import the source or supply its content identity"
        )
    if not stage or not step_id:
        raise ValueError("Random identity requires explicit stage and step_id")
    selected = record.fields[input_field]
    indices = record.source_indices
    if sample is not None:
        selected = selected[
            sample.trace_start : sample.trace_stop, sample.time_start : sample.time_stop
        ]
        indices = indices[sample.trace_start : sample.trace_stop]
    values = np.ascontiguousarray(selected)
    local_hash = sha256(memoryview(values).cast("B")).hexdigest()
    local_source = {
        "values_sha256": local_hash,
        "shape": values.shape,
        "dtype": str(values.dtype),
        "key": source.get("key"),
        "source_gather": source.get("source_gather"),
    }
    identity = {
        "seed": seed,
        "stage": stage,
        "step_id": step_id,
        "source": local_source,
        "trace_indices": indices.tolist(),
        "epoch": epoch,
    }
    if sample is not None:
        identity["window"] = [
            sample.trace_start,
            sample.trace_stop,
            sample.time_start,
            sample.time_stop,
        ]
    digest = sha256(json_text(identity).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))
