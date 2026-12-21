"""Explicit test membership and fixed observation preparation; no training orchestration."""

from dataclasses import asdict, replace
from hashlib import sha256
import numpy as np
from ..core import resolve_parameters
from ..data.records import FieldSpec, json_text
from ..data.split import load_manifest
from ..data.loading.dataset import PreparedGatherDataset
from ..processing.schema import obj
from ..training.runner import manifest_identity, atomic_save
from ..outputs.metrics import write_metrics_csv

TEST_SCHEMA = obj(
    {
        "preparation": {
            "enum": ["existing", "synthetic"],
            "description": "existing consumes observed inputs; synthetic executes fixed test-stage construction before normalization.",
        },
    },
    ("preparation",),
)


def resolve_test(preparation, manifest, source, bound):
    request = resolve_parameters(TEST_SCHEMA, {"preparation": preparation}, location="test")
    request.update(format="seismic-next-test", schema_version=1)
    if (manifest is None) == (source is None):
        raise ValueError("Choose exactly one saved manifest or external source")
    keys = None
    if manifest is not None:
        saved = load_manifest(manifest)
        identity = manifest_identity(saved)
        if identity != bound["split_identity"]:
            raise ValueError("Test manifest differs from the checkpoint training split")
        members = saved.members["test"]
        for ref in members:
            if (
                (ref.trace_start, ref.time_start) != (0, 0)
                or (ref.trace_stop, ref.time_stop) != ref.original_shape
                or ref.patch_shape != ref.original_shape
            ):
                raise ValueError(
                    "Test entry currently requires whole-gather members; patch splits need an explicit window evaluation protocol"
                )
        keys = tuple(dict.fromkeys(ref.key for ref in members))
        source = saved.sources
        request.update(origin="saved_test_split", split_identity=identity)
    else:
        request.update(origin="external_all_eligible")
    return source, keys, request


def array_digest(array):
    array = np.ascontiguousarray(array)
    digest = sha256(json_text({"shape": array.shape, "dtype": array.dtype.str}).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def prepare_test(record, refs, pipeline, states, request, *, roles=None):
    observations = {}
    stage = "test" if request["preparation"] == "synthetic" else "predict"
    if stage == "test":
        view, observations = pipeline.prepare_test_gather(record, states=states)
        fields = {**record.fields, **observations}
        specs = dict(record.specs)
        for name in observations:
            specs[name] = specs.get(
                name,
                FieldSpec(
                    ("trace", "time"),
                    "observed" if name == pipeline.input_field else "observation_mask",
                ),
            )
        record = replace(record, fields=fields, specs=specs)
    else:
        view = pipeline.prepare_gather(record, stage=stage, states=states)
    receipt = {
        "source_key": asdict(record.key),
        "shape": list(record.fields[pipeline.input_field].shape),
        "stage": stage,
        "patches": len(refs),
        "source_fields": {
            name: (roles or {}).get(name, name)
            if name in record.fields and name not in observations
            else None
            for name in pipeline.input_fields
        },
        "auxiliary_sha256": {
            name: array_digest(record.fields[name])
            for name in pipeline.input_fields
            if name in record.fields
            and name != pipeline.input_field
            and name not in pipeline.observation_fields
        },
        "observation_sha256": array_digest(record.fields[pipeline.input_field]),
        "mask_sha256": {
            name: array_digest(record.fields[name])
            for name in pipeline.observation_fields
            if name in record.fields
        },
    }
    return record, PreparedGatherDataset(view, refs, pipeline, stage=stage, states=states), receipt


def save_evaluation(
    root,
    rows,
    evaluator,
    *,
    run_id,
    checkpoint_hash,
    evaluation,
    interpretation,
    selected_gathers,
    observations,
):
    """Persist prediction metrics and optional labeled test evidence for any trainer."""
    metrics = (
        {
            "status": "available"
            if any(row["status"] == "available" for row in rows)
            else "unavailable",
            "per_gather": rows,
            "summary": evaluator.aggregate(rows),
        }
        if rows
        else {
            "status": "not_applicable",
            "reason": "Evaluation disabled or no matching reference label for the declared output",
        }
    )
    metrics.update(
        run_id=run_id,
        evaluation=evaluation,
        interpretation=interpretation,
        checkpoint_sha256=checkpoint_hash,
        selected_gathers=selected_gathers,
        reference_gathers=len(rows),
    )
    if observations:
        atomic_save(
            root / "test_observations.json",
            json_text(
                {
                    "format": "seismic-next-test-observations",
                    "schema_version": 1,
                    "run_id": run_id,
                    "gathers": observations,
                }
            ),
        )
    atomic_save(root / "metrics.json", json_text(metrics))
    write_metrics_csv(root / "metrics.csv", rows, evaluator)
    artifacts = {"metrics": str(root / "metrics.json"), "metrics_status": metrics["status"]}
    if observations:
        artifacts.update(
            test_request=str(root / "test_request.json"),
            test_observations=str(root / "test_observations.json"),
        )
    return artifacts
