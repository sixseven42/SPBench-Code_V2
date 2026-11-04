"""Result evaluation components with explicit domains and populations."""

import numpy as np
from ..core.schema import Registry
from ..processing.schema import obj
from ..processing.first_break_labels import step_target_picks
from .metrics import evaluate_prediction, aggregate_gathers
from .full_waveform import FULL_WAVEFORM_SCHEMA, FullWaveformEvaluation

WAVEFORM_EVALUATION_SCHEMA = obj(
    {
        "reference_field": {
            "type": "string",
            "minLength": 1,
            "description": "Original-amplitude mapped reference; omission retains target without changing legacy identity.",
        },
        "metrics": {
            "type": "array",
            "items": {"enum": ["mse", "mae", "snr"]},
            "uniqueItems": True,
            "default": ["mse", "mae", "snr"],
            "description": "Original-amplitude metrics with equal-gather aggregation.",
        },
    }
)
FIRST_BREAK_EVALUATION_SCHEMA = obj(
    {
        "metrics": {
            "type": "array",
            "items": {
                "enum": [
                    "coverage",
                    "hit_rate",
                    "mae_conditional",
                    "rmse_conditional",
                    "mbe_conditional",
                ]
            },
            "minItems": 1,
            "uniqueItems": True,
            "description": "Pick metrics; errors are conditional on a produced supervised pick.",
        },
        "tolerances": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "uniqueItems": True,
            "default": [],
            "description": "Inclusive hit tolerances in samples; nonempty when hit_rate is selected.",
        },
    },
    ("metrics",),
)
REGISTRY = Registry()
FIRST_BREAK_PROTOCOL = "complete_gather_binary_step_pooled_trace_v1"


class WaveformEvaluation:
    domains = {"original_amplitude"}
    count_columns = ("eligible_elements", "missing_predictions")

    def __init__(self, params):
        self.params = params
        self.metric_names = params["metrics"]
        self.reference_field = params.get("reference_field", "target")

    def validate(self, interpretation, config):
        if interpretation.domain not in self.domains:
            raise ValueError(
                "Waveform metrics require original-amplitude predictions; choose a matching evaluator"
            )

    def evaluate(self, result, record, config):
        name = self.reference_field
        if name not in record.fields or record.specs[name].meaning != result.meaning:
            return None
        return evaluate_prediction(
            result.prediction,
            record.fields[name],
            coverage=result.coverage,
            prediction_valid=result.prediction_valid,
            label_valid=record.validity.get(name),
            metrics=self.metric_names,
        )

    def aggregate(self, rows):
        return aggregate_gathers(rows)


class NoEvaluation:
    count_columns = ()
    metric_names = ()

    def __init__(self, params):
        self.params = params

    def validate(self, interpretation, config):
        pass

    def evaluate(self, result, record, config):
        return None

    def aggregate(self, rows):
        return {}


class FirstBreakEvaluation:
    domains = {"probability"}
    count_columns = (
        "supervised_traces",
        "produced_picks",
        "missing_predictions",
        "incomplete_label_traces",
        "no_arrival_label_traces",
    )

    def __init__(self, params):
        self.params = params
        if "hit_rate" in params["metrics"] and not params["tolerances"]:
            raise ValueError("Hit rates require explicit nonempty sample tolerances")
        if "hit_rate" not in params["metrics"] and params["tolerances"]:
            raise ValueError("Tolerances require hit_rate in metrics")
        self.metric_names = []
        for name in params["metrics"]:
            self.metric_names.extend(
                [f"hit_rate_at_{t}_samples" for t in params["tolerances"]]
                if name == "hit_rate"
                else [name]
            )

    def validate(self, interpretation, config):
        if (
            interpretation.domain not in self.domains
            or config["task"]["output_meaning"] != "first_break_probability"
        ):
            raise ValueError(
                "Pick evaluation requires reconstructed first-break probabilities and picks"
            )
        if config["task"]["target_meaning"] != "first_break_step_mask":
            raise ValueError("Pick evaluation requires target_meaning=first_break_step_mask")

    def values(self, stats):
        n, m = stats["supervised_traces"], stats["produced_picks"]
        values = {}
        for name in self.metric_names:
            if name == "coverage":
                value = m / n if n else None
            elif name.startswith("hit_rate_at_"):
                value = stats["hit_counts"][name] / n if n else None
            elif not m:
                value = None
            elif name == "mae_conditional":
                value = stats["absolute_error_sum"] / m
            elif name == "rmse_conditional":
                value = float(np.sqrt(stats["squared_error_sum"] / m))
            else:
                value = stats["signed_error_sum"] / m
            values[name] = value
        return values

    def evaluate(self, result, record, config):
        if "target" not in record.fields:
            return None
        if record.specs["target"].meaning != "first_break_step_mask":
            raise ValueError(
                "Pick reference meaning differs; explicitly map a first_break_step_mask target"
            )
        target, supervised, excluded = step_target_picks(
            record.fields["target"], record.validity.get("target")
        )
        if "pick_sample" not in result.additional:
            raise ValueError("Pick evaluation requires an explicit pick_sample result")
        prediction = result.additional["pick_sample"]
        if (
            record.fields["target"].shape != result.prediction.shape
            or prediction.values.shape != target.shape
        ):
            raise ValueError("First-break prediction and reference axes differ")
        prediction.validate()
        if prediction.domain != "sample_index" or not prediction.coverage.all():
            raise ValueError("Pick evaluation requires fully covered sample-index results")
        matched = supervised & prediction.prediction_valid
        errors = prediction.values[matched] - target[matched]
        n, m = int(supervised.sum()), int(matched.sum())
        stats = {
            "supervised_traces": n,
            "produced_picks": m,
            "missing_predictions": n - m,
            **excluded,
            "absolute_error_sum": float(np.abs(errors).sum(dtype=np.float64)),
            "squared_error_sum": float(np.square(errors).sum(dtype=np.float64)),
            "signed_error_sum": float(errors.sum(dtype=np.float64)),
            "hit_counts": {
                f"hit_rate_at_{t}_samples": int((np.abs(errors) <= t).sum())
                for t in self.params["tolerances"]
            },
        }
        return {
            "protocol": FIRST_BREAK_PROTOCOL,
            "domain": "sample_index",
            "status": "available" if n else "unavailable",
            **stats,
            "values": self.values(stats),
        }

    def aggregate(self, rows):
        keys = (*self.count_columns, "absolute_error_sum", "squared_error_sum", "signed_error_sum")
        stats = {key: sum(row[key] for row in rows) for key in keys}
        stats["hit_counts"] = {
            f"hit_rate_at_{t}_samples": sum(
                row["hit_counts"][f"hit_rate_at_{t}_samples"] for row in rows
            )
            for t in self.params["tolerances"]
        }
        return {
            "protocol": FIRST_BREAK_PROTOCOL,
            "weighting": "pooled_supervised_trace",
            "gathers": len(rows),
            "unavailable_gathers": sum(row["status"] != "available" for row in rows),
            **stats,
            "values": self.values(stats),
        }


REGISTRY.register("evaluation", "waveform", WAVEFORM_EVALUATION_SCHEMA, WaveformEvaluation)
REGISTRY.register("evaluation", "waveform_full", FULL_WAVEFORM_SCHEMA, FullWaveformEvaluation)
REGISTRY.register(
    "evaluation", "first_break_picks", FIRST_BREAK_EVALUATION_SCHEMA, FirstBreakEvaluation
)
REGISTRY.register("evaluation", "none", obj({}), NoEvaluation)


def resolve_evaluation(block):
    if "name" not in block:
        block = {"name": "waveform", "params": block}
    return REGISTRY.resolve("evaluation", block)
