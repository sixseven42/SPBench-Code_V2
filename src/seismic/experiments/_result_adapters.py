"""Explicit ordinary/historical metrics and conservative comparison identities."""

from hashlib import sha256
from ..data.records import json_text as _json

SCALAR_METRICS = {"snr", "psnr", "mse", "rmse", "mae", "ssim"}
LEGACY_PICK_METRICS = {
    "GatherCoverage",
    "HitRate1px",
    "HitRate3px",
    "HitRate5px",
    "HitRate7px",
    "HitRate9px",
    "MeanAbsoluteError",
    "MeanBiasError",
    "RootMeanSquaredError",
    "dice",
    "f1",
    "iou",
    "loss",
}


def _metric_values(values, prefix=""):
    result = {}
    for name, value in values.items():
        if name in SCALAR_METRICS or (
            name.startswith(("eb_wse_", "fb_fre_"))
            and name.endswith(("_snr", "_ne", "_energy_ratio"))
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"Metric {prefix}{name} must be numeric or null")
            result[prefix + name] = value
    return result


def _group(row, identity):
    row.update(
        comparability="recorded_identity",
        comparison_identity=identity,
        comparison_group="group-" + sha256(_json(identity).encode()).hexdigest()[:16],
    )


def _describe(row, cfg):
    row.update(
        task=cfg.get("task", {}).get("name"),
        model=cfg.get("model"),
        seed=cfg.get("experiment", {}).get("seed"),
        target=cfg.get("task", {}).get("target_meaning"),
        loss=cfg.get("loss"),
        normalization=[s for s in cfg.get("data_pipeline", []) if s["name"] == "normalize"],
    )


def _ordinary(row, documents):
    cfg = documents.get("resolved_config.yaml") or {}
    _describe(row, cfg)
    history = documents.get("history.json")
    if history is not None:
        if not isinstance(history, list):
            raise ValueError("Training history must be an epoch list")
        row.update(
            action="train",
            training={"epochs": history},
            evaluation_status="not_applicable",
            comparability="not_applicable",
        )
        manifest = documents.get("split_manifest.json") or {}
        row["sources"] = manifest.get("sources", [])
        return
    row["action"] = "test" if documents.get("test_request.json") else "predict"
    metrics = documents.get("metrics.json")
    if metrics is None:
        raise ValueError("Prediction is missing metrics.json, including its no-label status")
    row["evaluation_status"] = metrics["status"]
    if metrics["status"] not in {"available", "unavailable", "not_applicable"}:
        raise ValueError("Unsupported ordinary evaluation status")
    summary = metrics.get("summary", {})
    row["metrics"] = summary.get("values", {})
    if metrics["status"] != "not_applicable" and (
        not isinstance(summary.get("values"), dict) or not metrics.get("per_gather")
    ):
        raise ValueError("Evaluated result lacks summary values or per-gather evidence")
    if any(
        v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)))
        for v in row["metrics"].values()
    ):
        raise ValueError("Summary metric values must be numeric or null")
    row["counts"] = {
        k: v
        for k, v in summary.items()
        if k not in {"values", "protocol", "weighting", "domain", "input", "delta"}
    }
    for name in ("selected_gathers", "reference_gathers"):
        if name in metrics:
            row["counts"][name] = metrics[name]
    for key in ("eligible_elements", "missing_predictions"):
        if any(key in r for r in metrics.get("per_gather", [])):
            row["counts"][key] = sum(r.get(key, 0) for r in metrics["per_gather"])
    row["evidence"]["evaluation"] = metrics
    if "evaluation" in metrics and metrics["evaluation"] != cfg.get("evaluation"):
        raise ValueError("Saved evaluation differs from resolved configuration")
    evaluation = metrics.get("evaluation", cfg.get("evaluation", {}))
    if "name" not in evaluation:
        evaluation = {"name": "waveform", "params": evaluation}
    name = evaluation["name"]
    row["protocol"] = summary.get(
        "protocol", "original_amplitude_equal_gather_v1" if name == "waveform" else name
    )
    request = documents.get("test_request.json") or {}
    row["sources"] = request.get("sources", [])
    if metrics["status"] == "not_applicable":
        row["comparability"] = "not_applicable"
        return
    per_gather = metrics["per_gather"]
    if metrics.get("reference_gathers", len(per_gather)) != len(per_gather):
        raise ValueError("Reference gather count differs from saved evaluation rows")
    # Earlier snapshots may lack the evaluator parameters needed to reproduce a reduction.
    if "evaluation" in metrics and name in {"waveform", "waveform_full", "first_break_picks"}:
        from ..evaluation.components import resolve_evaluation

        component, params = resolve_evaluation(evaluation)
        if component.implementation(params).aggregate(per_gather) != summary:
            raise ValueError("Saved summary differs from the per-gather evaluation")
    observations = documents.get("test_observations.json") or {}
    if not request or not observations:
        row["issues"].append(
            "Comparison identity unavailable: no saved test membership/observations"
        )
        return
    if request.get("format") != "seismic-next-test" or request.get("schema_version") != 1:
        raise ValueError("Unsupported saved test request")
    if (
        observations.get("format") != "seismic-next-test-observations"
        or observations.get("schema_version") != 1
    ):
        raise ValueError("Unsupported saved test observations")
    members = request["members"]
    if not members or len({_json(m) for m in members}) != len(members):
        raise ValueError("Saved test membership is empty or duplicated")
    source_ids = {(r["file_id"], r["revision"]) for r in row["sources"]}
    if any((m["file_id"], m["revision"]) not in source_ids for m in members):
        raise ValueError("Saved test member has no matching source revision")
    observed = observations["gathers"]
    if members != [r["source_key"] for r in observed]:
        raise ValueError("Test members and observation identities differ")
    if observations.get("run_id") != row["run_id"]:
        raise ValueError("Test observations belong to another run")
    if metrics.get("selected_gathers", len(members)) != len(members):
        raise ValueError("Selected gather count differs from test membership")
    if [r["source_key"] for r in per_gather] != members:
        raise ValueError("Evaluated gathers differ from the ordered test membership")
    if name not in {"waveform", "waveform_full", "first_break_picks"}:
        row["issues"].append("Comparison identity unavailable: unsupported evaluation protocol")
        return
    # Dataset revision binds reference arrays and validity. Patch geometry binds coverage;
    # observed bytes precede normalization, so model and input scaling are not group keys.
    reference_field = evaluation.get("params", {}).get("reference_field", "target")
    identity = {
        "protocol": row["protocol"],
        "evaluation": evaluation,
        "members": members,
        "sources": [{k: v for k, v in s.items() if k != "path"} for s in row["sources"]],
        "observations": [
            {k: r[k] for k in ("source_key", "shape", "observation_sha256", "mask_sha256")}
            for r in observed
        ],
        "reference_field": cfg.get("data", {}).get("roles", {}).get(reference_field),
        "meaning": cfg.get("task", {}).get("output_meaning"),
        "domain": sorted({r["domain"] for r in per_gather}),
        "validity": "coverage_and_label_valid_v1"
        if name == "waveform"
        else "coverage_label_valid_scalar_complete_gather_bands_v1"
        if name == "waveform_full"
        else "complete_binary_step_pooled_trace_v1",
        "weighting": summary.get("weighting"),
        "interpretation": metrics.get(
            "interpretation", cfg.get("inference", {}).get("interpretation")
        ),
        "coverage_geometry": [
            s["params"] for s in cfg.get("data_pipeline", []) if s["name"] == "patchify"
        ],
        "reference_population": [
            {
                k: r[k]
                for k in (
                    "source_key",
                    "eligible_elements",
                    "supervised_traces",
                    "no_arrival_label_traces",
                    "incomplete_label_traces",
                )
                if k in r
            }
            for r in per_gather
        ],
    }
    if name == "waveform_full":
        identity["reference_band_definitions"] = [
            {
                k: r[k]
                for k in (
                    "source_key",
                    "psnr_peak",
                    "dt_seconds",
                    "frequency_bands_hz",
                    "energy_bin_counts",
                )
                if k in r
            }
            for r in per_gather
        ]
    if (
        not identity["reference_field"]
        or not identity["sources"]
        or not identity["coverage_geometry"]
    ):
        row["issues"].append(
            "Comparison identity unavailable: incomplete reference/source/coverage metadata"
        )
        return
    _group(row, identity)


def _historical(row, documents):
    receipt = documents.get("receipt.json")
    cfg = documents.get("resolved_config.yaml") or {}
    recipe = cfg["compatibility"]
    if not receipt or receipt.get("recipe") != recipe or receipt.get("run_id") != row["run_id"]:
        raise ValueError("Historical recipe or run identity differs from receipt")
    p, name = recipe["params"], recipe["name"]
    summary = documents.get("metrics_summary.json")
    if not summary:
        raise ValueError("Historical metrics_summary.json is missing or empty")
    row.update(
        action="predict",
        model=p.get("model"),
        seed=summary.get("seed"),
        normalization=[
            p[k] for k in ("normalization", "patch_normalization", "metric_normalization") if k in p
        ],
        evaluation_status="available",
        protocol=p.get("metric_protocol", p.get("metric_domain")),
    )
    row["sources"] = {
        k: p[k]
        for k in ("source_field", "source_fields", "source_sha256", "source_hashes")
        if k in p
    }
    row["counts"] = {
        k: receipt[k] for k in ("gathers", "patches", "metric_elements") if k in receipt
    }
    if name.startswith("selected_halfmile_"):
        row.update(task="first_break_picking", target="first_break_step_mask")
        values = summary["test"]
        if set(values) != LEGACY_PICK_METRICS:
            raise ValueError("Unknown historical first-break metric fields")
        row["metrics"] = {"test." + k: v for k, v in values.items()}
        row["counts"]["n_test_patches"] = summary["n_test_patches"]
    elif name.startswith("selected_interpolation_"):
        row.update(task="interpolation", target="clean", metrics=_metric_values(summary))
    elif name == "selected_t02_comp_ddpm_corrected":
        row.update(task="blending", target="clean")
        # "restored" is a historical alias of denoised in the normalized domain.
        for role in ("input", "denoised", "delta"):
            row["metrics"].update(_metric_values(summary[role], role + "."))
        for key in ("input_snr_valid_count", "denoised_snr_valid_count", "snr_total_count"):
            row["counts"][key] = summary[key]
    elif name.startswith("selected_blending_"):
        row.update(task="blending", target="clean")
        for role, value in summary["roles"].items():
            for kind in ("metrics", "binned"):
                row["metrics"].update(_metric_values(value[kind], role + "."))
        row["counts"].update(
            {k: summary[k] for k in ("n_gathers", "sample_counts", "snr_valid_gathers")}
        )
    elif name.startswith(("selected_ground_roll_", "selected_multiples_")):
        row.update(
            task="ground_roll" if name.startswith("selected_ground_roll_") else "multiples",
            target="noise",
        )
        for role in ("before", "after", "after_binned"):
            row["metrics"].update(_metric_values(summary[role], role + "."))
    elif name.startswith("selected_seg45_"):
        row.update(task="random_noise", target="clean")
        for role in ("noisy", "denoised", "delta"):
            row["metrics"].update(_metric_values(summary[role], role + "."))
    else:
        raise ValueError(f"Unsupported historical result recipe: {name}")
    if not row["metrics"]:
        raise ValueError("Historical summary has no recognized metrics")
    row["evidence"]["historical_summary"] = summary
    row["evidence"]["historical_recipe"] = recipe
    row["evidence"]["receipt"] = receipt
    # Retain all scientific preparation/evaluation parameters conservatively. Historical
    # normalization often defines the metric domain; it must not be removed like a model.
    excluded = {
        "model",
        "model_input",
        "model_output",
        "checkpoint_epoch",
        "checkpoint_sha256",
        "embedded_config_sha256",
        "experiment_id",
        "max_figures",
        "legacy_side_weight",
    }
    if row["task"] != "first_break_picking":
        excluded.update({"batch_size", "batch_population"})
    conditions = {k: v for k, v in p.items() if k not in excluded and not k.startswith("frozen_")}
    if row["task"] == "first_break_picking":
        # Historical test loss can include auxiliary outputs; retain its definition.
        conditions["legacy_side_weight"] = p.get("legacy_side_weight", 0.0)
    if (
        not row["protocol"]
        or not (p.get("source_sha256") or p.get("source_hashes"))
        or not (receipt.get("test_keys") or p.get("test_gather_ids"))
    ):
        row["issues"].append(
            "Comparison identity unavailable: incomplete historical membership/source/protocol"
        )
        return
    _group(
        row,
        {
            "family": row["task"],
            "protocol": row["protocol"],
            "conditions": conditions,
            "members": receipt.get("test_keys", p.get("test_gather_ids")),
        },
    )
