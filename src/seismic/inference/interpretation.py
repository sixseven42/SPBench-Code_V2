"""Registered interpretation of scalar patch outputs, independent of task names."""

from dataclasses import replace
import numpy as np
import torch
from ..core.schema import Registry
from ..processing import OverlapAccumulator
from ..processing.schema import obj
from ..data.records import SampleRef
from ..outputs import PredictionRecord, PredictionField

RESTORE_PROPERTIES = {
    "restore_field": {
        "type": "string",
        "minLength": 1,
        "description": "Field whose saved transform chain is inverted.",
    },
    "kind": {
        "enum": ["signal", "residual", "direct_noise"],
        "description": "Residual reverses slopes only; signal/direct_noise also restore offsets.",
    },
    "subtract_from_input": {
        "type": "boolean",
        "default": False,
        "description": "Subtract restored noise from the original input.",
    },
}
WAVEFORM_SCHEMA = obj(
    {
        **RESTORE_PROPERTIES,
        "restore_order": {
            "enum": ["patch_then_merge", "merge_then_restore"],
            "default": "patch_then_merge",
            "description": "Merge first only when the inverse state is shared across patches.",
        },
    },
    ("restore_field", "kind"),
)
FIRST_BREAK_SCHEMA = obj(
    {
        "accumulation_dtype": {
            "enum": ["float32", "float64"],
            "default": "float32",
            "description": "Probability overlap sum precision; float32 matches the retained first-break kernel.",
        },
        "input_domain": {
            "enum": ["logits", "probability"],
            "description": "Apply sigmoid only to logits, before overlap averaging.",
        },
        "threshold": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "First reconstructed probability >= this explicit threshold is the pick.",
        },
    },
    ("input_domain", "threshold"),
)
REGISTRY = Registry()


def first_positive_pick(probability, coverage, *, threshold):
    """Return zero-based sample indices; NaN means a covered trace without a pick."""
    probability = np.asarray(probability)
    coverage = np.asarray(coverage)
    if (
        probability.ndim != 2
        or 0 in probability.shape
        or coverage.shape != probability.shape
        or coverage.dtype != bool
    ):
        raise ValueError("Probability and boolean coverage must have matching trace/time axes")
    if (
        isinstance(threshold, (bool, np.bool_))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Pick threshold must be finite and in [0,1]")
    if not coverage.all():
        raise ValueError(
            "First-positive picking requires complete time coverage; correct the patch grid"
        )
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Covered probabilities must be finite and in [0,1]")
    above = probability >= threshold
    valid = above.any(axis=1)
    picks = np.where(valid, above.argmax(axis=1), np.nan).astype(np.float64)
    return picks, valid


class WaveformInterpretation:
    domain = "original_amplitude"

    def __init__(self, params):
        self.params = params

    def validate(self, pipeline, config, *, stage="predict"):
        field = self.params["restore_field"]
        declared = {*config["data"]["roles"], *pipeline.input_fields, "target"}
        for step in pipeline.steps:
            declared.update(step["params"].get("apply_to", []))
        if field not in declared:
            raise ValueError(
                f"Unknown restore_field {field!r}; use a declared role or transform field"
            )
        self._validate_merge_steps(
            pipeline, {step["id"] for step in pipeline.steps if stage in step["stages"]}
        )

    def _validate_merge_steps(self, pipeline, active_steps):
        if self.params["restore_order"] != "merge_then_restore":
            return
        for index, step in enumerate(pipeline.steps):
            if self.params["restore_field"] not in step["params"].get("apply_to", []):
                continue
            if step["id"] not in active_steps:
                continue
            # Only inverse operations with proven gather-wide state can commute.
            if step["name"] == "normalize":
                scope = step["params"]["scope"]
                if scope == "patch" or (index > pipeline.patch_index and scope != "global"):
                    raise ValueError(
                        "Merge-first restoration needs shared normalization state; use patch_then_merge"
                    )
            elif step["name"] == "spherical_gain":
                if index > pipeline.patch_index:
                    raise ValueError("Patch-local gain state requires patch_then_merge restoration")
            elif step["name"] != "clip_symmetric":
                raise ValueError(
                    "Inverse commutation is not declared for this transform; use patch_then_merge"
                )

    def patch(self, array, view, pipeline):
        if self.params["restore_order"] == "patch_then_merge":
            return pipeline.restore(
                array, view, field=self.params["restore_field"], kind=self.params["kind"]
            )
        # Direct reconstruction callers must obey the actual saved inverse states too.
        self._validate_merge_steps(pipeline, view.states)
        return array

    def finish(self, array, coverage, record, pipeline, first_view):
        if self.params["restore_order"] == "merge_then_restore":
            if not coverage.all():
                raise ValueError(
                    "Merge-first restoration requires complete coverage; correct the patch grid"
                )
            h, w = array.shape
            ref = SampleRef(record.key, "complete_gather", 0, h, 0, w, (h, w), (h, w))
            view = replace(first_view, ref=ref, structural=np.ones((h, w), dtype=bool))
            array = pipeline.restore(
                array, view, field=self.params["restore_field"], kind=self.params["kind"]
            )
        if self.params["subtract_from_input"]:
            array = record.fields["input"] - array
        return array, {}


class FirstBreakInterpretation:
    domain = "probability"

    def __init__(self, params):
        self.params = params

    def validate(self, pipeline, config, *, stage="predict"):
        # Step labels are not continuous-amplitude fields, independently of task name.
        if config["task"]["output_meaning"] != "first_break_probability":
            raise ValueError(
                "First-break interpretation requires output_meaning=first_break_probability"
            )
        for step in pipeline.steps:
            if "target" in step["params"].get("apply_to", []):
                raise ValueError(
                    "First-break labels cannot receive amplitude transforms; remove target from apply_to"
                )

    def patch(self, array, view, pipeline):
        h, w = view.real_shape
        real = array[:h, :w]
        if not np.isfinite(real).all():
            raise ValueError(
                "First-break model output must be finite; invalid output is not a missing pick"
            )
        safe = np.zeros_like(array)
        safe[:h, :w] = real
        if self.params["input_domain"] == "logits":
            # Match the retained CPU float32 torch sigmoid before probability fusion.
            safe = torch.sigmoid(torch.from_numpy(safe)).numpy()
        elif np.any((real < 0) | (real > 1)):
            raise ValueError(
                "Declared probabilities must be in [0,1]; declare logits if sigmoid is needed"
            )
        return safe

    def finish(self, array, coverage, record, pipeline, first_view):
        picks, valid = first_positive_pick(array, coverage, threshold=self.params["threshold"])
        covered = coverage.all(axis=1)
        fields = {
            "pick_sample": PredictionField(
                picks, "first_break_pick", "sample_index", ("trace",), covered, valid, "sample"
            )
        }
        seconds = np.full(picks.shape, np.nan, dtype=np.float64)
        seconds_valid = np.zeros(picks.shape, dtype=bool)
        if {"dt_seconds", "t0_seconds"} <= record.sampling.keys():
            seconds = record.sampling["t0_seconds"] + picks * record.sampling["dt_seconds"]
            seconds_valid = valid.copy()
        # A consistent field set permits mixed known/unknown sampling in one run.
        fields["pick_time_seconds"] = PredictionField(
            seconds,
            "first_break_pick",
            "physical_time",
            ("trace",),
            covered.copy(),
            seconds_valid,
            "s",
        )
        return array, fields


REGISTRY.register("interpretation", "waveform", WAVEFORM_SCHEMA, WaveformInterpretation)
REGISTRY.register("interpretation", "first_break", FIRST_BREAK_SCHEMA, FirstBreakInterpretation)


def resolve_interpretation(inference):
    """Resolve new components or adapt the existing explicit waveform configuration."""
    block = inference.get("interpretation")
    if block is None:
        block = {
            "name": "waveform",
            "params": {key: inference[key] for key in RESTORE_PROPERTIES if key in inference},
        }
    component, params = REGISTRY.resolve("interpretation", block)
    return component, params


def reconstruct(record, batches, pipeline, config, interpretation):
    """Consume shared forward batches once, retaining only one gather accumulator."""
    fusion = OverlapAccumulator(
        record.key,
        record.fields["input"].shape,
        dtype=interpretation.params.get("accumulation_dtype", "float64"),
    )
    first_view = None
    for arrays, views in batches:
        for array, view in zip(arrays, views):
            if first_view is None:
                first_view = view
            fusion.add(interpretation.patch(array, view, pipeline), view.ref)
    array, coverage, _ = fusion.finish()
    if first_view is None:
        raise ValueError("Prediction produced no patches")
    array, additional = interpretation.finish(array, coverage, record, pipeline, first_view)
    return PredictionRecord(
        record.key,
        record.source_indices,
        array,
        config["task"]["output_meaning"],
        interpretation.domain,
        coverage,
        coverage.copy(),
        record.sampling,
        {
            "source_fields": record.provenance.get("fields", {}),
            "irreversible_steps": [
                step["id"] for step in pipeline.steps if step["name"] == "clip_symmetric"
            ],
            "interpretation": {
                "name": config["inference"].get("interpretation", {"name": "waveform"})["name"],
                "params": interpretation.params,
            },
        },
        additional,
    )
