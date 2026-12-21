"""Existing T02 DDPM material routing, paired flow and legacy metric layouts."""

from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from tests.helpers.experiments import check_special_results
import torch
import yaml
from seismic.compat.selected_unet import file_hash
from seismic.data.records import FieldSpec, GatherRecord
from seismic.data.storage import write_dataset, GatherStore
from seismic.outputs import read_predictions
from seismic_special.ddpm import blending
from seismic_special.ddpm.blending_protocol import PROTOCOL
from seismic_special.ddpm.replay import resolve_protocol, load_selected, replay
from seismic_special.ddpm.config import resolve_config
from seismic_special.ddpm.training import train, load_checkpoint
from seismic_special.ddpm.prediction import evaluate_test, predict

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_explicit_material_selection_and_default_preserved(tmp_path):
    from seismic_special.ddpm.protocol import PROTOCOL as seg45

    assert resolve_protocol("seg45") is seg45
    assert resolve_protocol("t02_comp") is PROTOCOL
    assert PROTOCOL["model"] == seg45["model"] and PROTOCOL["diffusion"] == seg45["diffusion"]
    assert PROTOCOL["source_hashes"]["input"] != seg45["source_sha256"]
    bad = tmp_path / "best.pt"
    bad.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="protocol"):
        replay(bad, "unused.h5", bad, protocol="uncharacterized", runtime={"output_dir": "unused"})
    with pytest.raises(ValueError, match="checkpoint"):
        load_selected(bad, protocol="t02_comp")


def fixture_metrics(tmp_path):
    p = deepcopy(PROTOCOL)
    p.update(test_gathers=2, test_start_gather=343)
    p["binned_params"].update(eb_enabled=False, fb_enabled=False)
    rng = np.random.default_rng(31)
    reference = rng.normal(size=(2, 16, 24)).astype("float32")
    inputs = reference + rng.normal(size=reference.shape).astype("float32")
    predicted = reference + rng.normal(scale=0.1, size=reference.shape).astype("float32")
    summary, rows = blending.evaluate(inputs, predicted, reference, p)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "metrics_summary.json").write_text(
        json.dumps({**summary, "inference_time_seconds": 1.25})
    )
    for name in ["metrics_per_gather.csv", "metrics_per_sample.csv"]:
        values = []
        for i, row in enumerate(rows):
            identity = (
                {"gather_idx": 343 + i}
                if name == "metrics_per_gather.csv"
                else {"sample_idx": i, "sample_kind": "gather", "sample_id": 343 + i}
            )
            values.append(
                {**identity, **{k: format(v, ".6g") for k, v in row.items() if k != "shot_idx"}}
            )
        with (frozen / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    p["frozen_hashes"] = {name: file_hash(frozen / name) for name in p["frozen_hashes"]}
    return p, summary, rows, frozen / "metrics_summary.json"


def test_full_summary_and_both_csv_layouts_use_existing_rounding_budget(tmp_path):
    p, s, rows, f = fixture_metrics(tmp_path)
    result = blending.compare(s, rows, f, p, tmp_path / "out")
    assert result["status"] == "passed" and not result["failures"]
    paths = [v["path"] for v in result["comparisons"]]
    assert any("sample_kind" in v for v in paths)
    assert any("gather_idx" in v for v in paths)
    assert any("restored" in v for v in paths)
    assert not any("inference_time_seconds" in v for v in paths)
    assert s["restored"] == s["denoised"]
    assert any(v.get("limit", 0) > 0 for v in result["comparisons"])


@pytest.mark.parametrize(
    "damage", ["hash", "identity", "sample_kind", "metric", "summary", "columns", "population"]
)
def test_comparison_rejects_drift_without_relaxing_tolerances(tmp_path, damage):
    p, s, rows, f = fixture_metrics(tmp_path)
    if damage == "hash":
        f.write_text(f.read_text() + " ")
        with pytest.raises(ValueError, match="artifact"):
            blending.compare(s, rows, f, p, tmp_path / "out")
        return
    if damage == "summary":
        s["denoised"]["mse"] += 0.01
    else:
        name = "metrics_per_gather.csv" if damage == "identity" else "metrics_per_sample.csv"
        path = f.parent / name
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            values = list(reader)
        if damage == "identity":
            values[0]["gather_idx"] = "999"
        elif damage == "sample_kind":
            values[0]["sample_kind"] = "shot"
        elif damage == "metric":
            values[0]["denoised_mse"] = "100"
        elif damage == "columns":
            fields = [k for k in fields if k != "input_snr"]
            values = [{k: v for k, v in x.items() if k != "input_snr"} for x in values]
        else:
            values.pop()
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
        p["frozen_hashes"][name] = file_hash(path)
    if damage in {"columns", "population"}:
        with pytest.raises(ValueError):
            blending.compare(s, rows, f, p, tmp_path / "out")
    else:
        result = blending.compare(s, rows, f, p, tmp_path / "out")
        assert result["status"] == "failed" and result["failures"]


def test_retained_safe_snr_and_raw_reference_metric_point():
    p = deepcopy(PROTOCOL)
    p["binned_params"].update(eb_enabled=False, fb_enabled=False)
    y = np.ones((3, 12, 24), dtype="float32")
    y[0] = 0
    x = y + np.float32(0.3)
    pred = y + np.float32(0.01)
    s, rows = blending.evaluate(x, pred, y, p)
    valid = (y * y).mean((1, 2)) >= 1e-8
    snr = 10 * np.log10(
        (y[valid] * y[valid]).mean((1, 2)) / ((pred[valid] - y[valid]) ** 2).mean((1, 2))
    )
    assert s["denoised"]["snr"] == round(float(snr.mean()), 4)
    assert s["denoised_snr_valid_count"] == 2 and s["snr_total_count"] == 3
    assert np.isnan(rows[0]["denoised_snr"])
    with pytest.raises(ValueError, match="SafeSNR"):
        blending.evaluate(x, pred, np.zeros_like(y), p)


def paired(tmp_path, labeled=True):
    rng = np.random.default_rng(24)
    records = []
    for i in range(4 if labeled else 1):
        x = rng.normal(size=(24, 32)).astype("float32")
        fields = {"input": x}
        specs = {"input": FieldSpec(("trace", "time"), "observed")}
        if labeled:
            fields["target"] = x * 0.5
            specs["target"] = FieldSpec(("trace", "time"), "clean")
        records.append(GatherRecord(fields, specs, np.arange(24), {"dt_seconds": 0.002}))
    return write_dataset(tmp_path / ("paired.h5" if labeled else "external.h5"), records)


def test_paired_training_existing_test_external_and_unlabeled_cli(tmp_path):
    source = paired(tmp_path)
    cfg = yaml.safe_load((ROOT / "configs/special/ddpm_blending.yaml").read_text())
    cfg["data"]["split"] = {"assignment": "sequential", "counts": [2, 1, 1]}
    cfg["model"]["params"] = {"base_channels": 8, "channel_mults": [1, 2], "time_emb_dim": 16}
    cfg["diffusion"]["params"].update(num_timesteps=8, eval_sample_steps=2, inference_steps=2)
    cfg["data_pipeline"][1]["params"] = {"size": [16, 16], "stride": [8, 8]}
    cfg["outputs"]["params"]["max_figures"] = 0
    run = train(
        cfg, runtime={"sources": {"prepared": source.path}, "output_dir": str(tmp_path / "train")}
    )
    b = load_checkpoint(run.artifacts["checkpoint"])
    assert b["history"][0]["train"]["updates"] == 2 and b["scheduler"]["last_epoch"] == 1
    tested = evaluate_test(
        run.artifacts["checkpoint"],
        manifest=run.artifacts["split_manifest"],
        preparation="existing",
        runtime={"output_dir": str(tmp_path / "test")},
    )
    (out,) = read_predictions(tested.artifacts["predictions"])
    with GatherStore(source) as store:
        clean = store.read(out.source_key).fields["target"]
    metrics = json.loads(Path(tested.artifacts["metrics"]).read_text())
    assert (
        metrics["per_gather"][0]["values"]["mse"]
        == np.square(out.prediction.astype("float64") - clean.astype("float64")).mean()
    )
    # The same checkpoint accepts a complete external paired population without splitting.
    external_test = evaluate_test(
        run.artifacts["checkpoint"],
        source=source.path,
        preparation="existing",
        runtime={"output_dir": str(tmp_path / "external_test")},
    )
    assert json.loads(Path(external_test.artifacts["metrics"]).read_text())["selected_gathers"] == 4
    external = paired(tmp_path, False)
    Path(source.path).rename(tmp_path / "hidden_training.h5")
    local = predict(
        run.artifacts["checkpoint"], external.path, runtime={"output_dir": str(tmp_path / "local")}
    )
    check_special_results(tmp_path, run, tested, local)
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(yaml.safe_dump({"output_dir": str(tmp_path / "process")}))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "seismic_special",
            "predict",
            "--method",
            "ddpm",
            "--checkpoint",
            run.artifacts["checkpoint"],
            "--source",
            external.path,
            "--runtime",
            str(runtime),
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert (
        json.loads(Path(result["artifacts"]["metrics"]).read_text())["status"] == "not_applicable"
    )
    (a,) = read_predictions(local.artifacts["predictions"])
    (b,) = read_predictions(result["artifacts"]["predictions"])
    np.testing.assert_array_equal(a.prediction, b.prediction)


def test_blending_recipe_keeps_same_model_lifecycle_and_no_observation_synthesis():
    c = resolve_config(
        ROOT / "configs/special/ddpm_blending.yaml", runtime={"output_dir": "unused"}
    ).scientific
    assert c["trainer"]["name"] == "ddpm" and c["model"]["name"] == "ddpm"
    assert c["data"]["split"]["counts"] == [300, 43, 43]
    assert not any(s["name"] == "add_noise" for s in c["data_pipeline"])
    assert c["data"]["roles"]["clean"] == c["data"]["roles"]["target"]
