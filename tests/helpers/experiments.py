"""Shared test-only experiments helpers; no production registration."""

import csv
import numpy as np
from seismic.data.storage import write_dataset
from seismic.data import FieldSpec
from dataclasses import replace
from seismic.api import open_dataset, collect_results
from seismic.processing import Pipeline
from tests.helpers.data import rule


def mask_step(mode="random", refresh="fixed", **params):
    defaults = {"uniform_stride": 3} if mode == "uniform" else {"missing_traces": 4, "seed": 42}
    if "missing_ratio" in params:
        defaults.pop("missing_traces", None)
    if "start" in params:
        defaults.pop("seed", None)
    return {
        "id": "mask",
        "name": "trace_mask",
        "stages": ["train", "validation", "test"],
        "params": {
            "source": "reference",
            "output": "input",
            "observed_mask": "observed",
            "mode": mode,
            "refresh": refresh,
            **defaults,
            **params,
        },
    }


def configuration(mode="random", scope="gather", refresh="fixed", **params):
    cfg = experiment("dncnn", scope)
    cfg["task"] = {
        "name": "interpolation",
        "target_meaning": "complete",
        "output_meaning": "complete",
    }
    cfg["data"]["roles"] = {"reference": "reference"}
    cfg["data"]["selection"] = rule(2)
    cfg["outputs"]["params"]["max_figures"] = 0
    norm = next(s for s in cfg["data_pipeline"] if s["name"] == "normalize")
    norm["params"].update(observed_mask="observed", missing_fill=0.0)
    cfg["data_pipeline"][:0] = [
        mask_step(mode, refresh, **params),
        {
            "id": "target",
            "name": "target",
            "stages": ["train", "validation", "test"],
            "params": {"source": "reference", "output": "target", "kind": "copy"},
        },
    ]
    return cfg


def external_masked(source, cfg, destination):
    pipe = Pipeline(cfg["data_pipeline"])
    records = []
    with open_dataset(source) as store:
        for record in store:
            if record.fields["reference"].shape[0] < 2:
                input_array = record.fields["reference"]
                observed = np.ones_like(input_array, dtype=bool)
            else:
                view = pipe.prepare_gather(record, stage="validation", stop=1)
                input_array, observed = view.fields["input"], view.fields["observed"]
            records.append(
                replace(
                    record,
                    fields={"input": input_array, "observed": observed},
                    specs={
                        "input": FieldSpec(("trace", "time"), "incomplete"),
                        "observed": FieldSpec(("trace", "time"), "observation_mask"),
                    },
                    provenance={},
                )
            )
    return write_dataset(destination, records)


def experiment(model="unet", scope="gather", epochs=1):
    normalize = {
        "id": "scale",
        "name": "normalize",
        "params": {
            "method": "max_abs",
            "scope": scope,
            "state_source": "input",
            "apply_to": ["input", "target"],
        },
    }
    patch = {"id": "windows", "name": "patchify", "params": {"size": [16, 16], "stride": [8, 8]}}
    return {
        "format": "seismic-next-experiment",
        "schema_version": 1,
        "experiment": {"name": "bounded_clean", "seed": 42},
        "task": {"name": "random_noise", "target_meaning": "clean", "output_meaning": "clean"},
        "data": {
            "source_alias": "prepared",
            "roles": {"input": "input", "target": "target"},
            "split": {"assignment": "sequential", "counts": [2, 1, 1]},
        },
        "data_pipeline": [patch, normalize] if scope == "patch" else [normalize, patch],
        "model": {
            "name": model,
            "params": {
                "base_channels": 2 if model == "unet" else 4,
                "depth": 2 if model == "unet" else 3,
            },
        },
        "model_input": {"name": "field_mapping", "params": {"fields": {"x": "input"}}},
        "model_output": {"name": "tensor", "params": {}},
        "loss": {"name": "mse", "params": {}},
        "optimizer": {"name": "adamw", "params": {"lr": 0.001}},
        "scheduler": {"name": "none", "params": {}},
        "trainer": {
            "name": "supervised",
            "params": {
                "epochs": epochs,
                "batch_size": 2,
                "max_train_batches": 2,
                "max_validation_batches": 1,
            },
        },
        "inference": {"batch_size": 2, "restore_field": "target", "kind": "signal"},
        "evaluation": {"metrics": ["mse", "mae", "snr"]},
        "outputs": {"name": "hdf5", "params": {}},
    }


def check_special_results(root, trained, tested, predicted):
    result = collect_results(
        [run.output_dir for run in (trained, tested, predicted)], output_dir=root / "report"
    )
    train, test, predict = result["rows"]
    assert all(row["integrity"] == "metadata_snapshot" for row in result["rows"])
    assert train["training"]["epochs"] and test["metrics"] and not predict["metrics"]
    assert test["evidence"]["evaluation"]["run_id"] == tested.run_id
    assert (
        test["evidence"]["evaluation"]["checkpoint_sha256"]
        == test["evidence"]["prediction_run"]["checkpoint_sha256"]
    )
    with open(result["artifacts"]["csv"], encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert row["training.last_validation_loss"]
    last = train["training"]["epochs"][-1]
    if "validation_reconstruction" in last:
        assert (
            float(row["training.last_validation_loss"]) == last["validation_reconstruction"]["loss"]
        )
        assert float(row["training.last_train_loss"]) == last["train"]["loss"]
    else:
        assert float(row["training.last_validation_loss"]) == last["validation"]["values"]["loss"]
        assert "g_total" in last["train"]["values"] and not row["training.last_train_loss"]
