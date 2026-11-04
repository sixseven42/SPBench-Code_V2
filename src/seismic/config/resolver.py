"""Canonical experiment resolution with separate machine resources."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import yaml
from ..core import resolve_parameters
from ..inference.interpretation import RESTORE_PROPERTIES, resolve_interpretation
from ..evaluation.components import resolve_evaluation, WAVEFORM_EVALUATION_SCHEMA
from ..data.records import json_text
from ..data.split.schema import SPLIT_SCHEMA, resolve_split
from ..data.selection import resolve_selection
from ..processing import Pipeline
from ..processing.schema import obj
from ..models import resolve_model
from ..training.components import REGISTRY, required_inputs, validate_training_contract

BLOCK = obj({"name": {"type": "string"}, "params": {"type": "object"}}, ("name", "params"))
TRAINER_SCHEMA = obj(
    {
        "validation_interval": {
            "type": "integer",
            "minimum": 1,
            "description": "Validate every N completed epochs and at the final epoch; omission preserves every-epoch validation. Only validated epochs can update best.",
        },
        "checkpoint_interval": {
            "type": "integer",
            "minimum": 1,
            "description": "Save every N completed epochs and the final epoch; omission preserves every-epoch snapshots. Best updates immediately.",
        },
        "epochs": {"type": "integer", "minimum": 1, "description": "Total completed epoch target."},
        "batch_size": {
            "type": "integer",
            "minimum": 1,
            "description": "Training and validation batch size.",
        },
        "shuffle": {
            "type": "boolean",
            "default": True,
            "description": "Deterministic epoch-seeded training shuffle.",
        },
        "grad_clip": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "default": None,
            "description": "Optional gradient norm clipping.",
        },
        "max_train_batches": {
            "type": ["integer", "null"],
            "minimum": 1,
            "default": None,
            "description": "Explicit bounded smoke limit, not a full epoch when set.",
        },
        "max_validation_batches": {
            "type": ["integer", "null"],
            "minimum": 1,
            "default": None,
            "description": "Explicit validation limit recorded in the protocol.",
        },
    },
    ("epochs", "batch_size"),
)
OUTPUT_SCHEMA = obj(
    {
        "comparison_layout": {
            "enum": ["standard", "residual"],
            "description": "Optional four-panel waveform comparison including prediction minus reference; unlabeled prediction keeps two panels.",
        },
        "training_monitor": obj(
            {
                "sample_interval": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 5,
                    "description": "Completed-epoch interval for a validation waveform sample figure; zero disables.",
                },
                "curve_interval": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 5,
                    "description": "Refresh training curves every N epochs and at completion; zero disables.",
                },
                "metric_interval": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 5,
                    "description": "Reconstruct training and validation gathers for original-amplitude monitoring every N epochs; zero disables.",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 42,
                    "description": "Independent monitoring sample and sampling seed; training RNG is restored afterward.",
                },
                "max_gathers": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "default": None,
                    "description": "Optional explicit per-split monitoring gather cap; null covers all split gathers.",
                },
            }
        ),
        "max_figures": {
            "type": "integer",
            "minimum": 0,
            "default": 1,
            "description": "Maximum per-run gather figures; zero disables plotting.",
        },
        "percentile": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 100,
            "default": 99.0,
            "description": "Input-only absolute percentile for shared figure display range.",
        },
    }
)
EXPERIMENT_SCHEMA = obj(
    {
        "format": {
            "const": "seismic-next-experiment",
            "description": "Independent canonical experiment format.",
        },
        "schema_version": {"const": 1, "description": "New experiment schema version."},
        "experiment": obj(
            {"name": {"type": "string", "minLength": 1}, "seed": {"type": "integer", "minimum": 0}},
            ("name", "seed"),
        ),
        "task": obj(
            {
                "name": {"type": "string", "minLength": 1},
                "target_meaning": {"type": "string", "minLength": 1},
                "output_meaning": {"type": "string", "minLength": 1},
            },
            ("name", "target_meaning", "output_meaning"),
        ),
        "data": obj(
            {
                "source_alias": {"type": "string", "minLength": 1},
                "roles": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": {"type": "string"},
                },
                "split": SPLIT_SCHEMA,
                "selection": {
                    **BLOCK,
                    "description": "Optional registered gather eligibility before allocation; reused at prediction.",
                },
            },
            ("source_alias", "roles", "split"),
        ),
        "data_pipeline": {"type": "array", "minItems": 1, "items": {"type": "object"}},
        "model": BLOCK,
        "model_input": BLOCK,
        "model_output": BLOCK,
        "loss": BLOCK,
        "optimizer": BLOCK,
        "scheduler": BLOCK,
        "trainer": BLOCK,
        "inference": obj(
            {
                "batch_size": {"type": "integer", "minimum": 1},
                **{
                    key: {k: v for k, v in definition.items() if k != "default"}
                    for key, definition in RESTORE_PROPERTIES.items()
                },
                "interpretation": {
                    **BLOCK,
                    "description": "Explicit registered output interpretation; mutually exclusive with legacy restoration keys.",
                },
            },
            ("batch_size",),
        ),
        "evaluation": obj(
            {
                "metrics": {
                    k: v
                    for k, v in WAVEFORM_EVALUATION_SCHEMA["properties"]["metrics"].items()
                    if k != "default"
                },
                "name": {
                    "type": "string",
                    "description": "Registered evaluator; omit only for the existing waveform metrics form.",
                },
                "params": {
                    "type": "object",
                    "description": "Parameters of the selected evaluator.",
                },
            },
        ),
        "outputs": obj({"name": {"const": "hdf5"}, "params": OUTPUT_SCHEMA}, ("name", "params")),
    },
    (
        "format",
        "schema_version",
        "experiment",
        "task",
        "data",
        "data_pipeline",
        "model",
        "model_input",
        "model_output",
        "loss",
        "optimizer",
        "scheduler",
        "trainer",
        "inference",
        "evaluation",
        "outputs",
    ),
)
RUNTIME_SCHEMA = obj(
    {
        "sources": {
            "type": "object",
            "additionalProperties": {"type": ["string", "array"], "items": {"type": "string"}},
            "default": {},
            "description": "Source alias to paths; excluded from scientific configuration.",
        },
        "output_dir": {
            "type": "string",
            "minLength": 1,
            "description": "New run directory; never overwrite another run.",
        },
        "device": {
            "enum": ["cpu", "cuda"],
            "default": "cpu",
            "description": "Execution device; CUDA uses the explicitly visible runtime device.",
        },
        "num_workers": {
            "type": "integer",
            "minimum": 0,
            "default": 0,
            "description": "DataLoader subprocess count.",
        },
        "cache_bytes": {
            "type": "integer",
            "minimum": 0,
            "default": 67108864,
            "description": "Per-worker prepared-gather ndarray cache budget.",
        },
        "num_threads": {
            "type": "integer",
            "minimum": 1,
            "default": 1,
            "description": "PyTorch CPU threads.",
        },
        "resume": {
            "type": "string",
            "description": "Epoch-boundary checkpoint to resume; output goes to a new directory.",
        },
    },
    ("output_dir",),
)


for name, description in {
    "experiment": "Experiment name and explicit model/shuffle seed.",
    "task": "Scientific target and output meaning, independent of model name.",
    "data": "Source alias, explicit role mapping and unit assignment.",
    "data_pipeline": "Ordered registered steps including stages and actual patch stride.",
    "model": "Registered network constructor and parameters.",
    "model_input": "Explicit model argument or channel composition.",
    "model_output": "Explicit primary model output selection.",
    "loss": "Registered valid-element loss.",
    "optimizer": "Registered parameter update rule.",
    "scheduler": "Registered epoch learning rate rule.",
    "trainer": "Shared supervised lifecycle parameters.",
    "inference": "Batching and explicitly matched restoration semantics.",
    "evaluation": "Explicit result evaluator or existing original-amplitude metrics selection.",
    "outputs": "HDF5 result writer and display-only figure parameters.",
}.items():
    EXPERIMENT_SCHEMA["properties"][name] = {
        **EXPERIMENT_SCHEMA["properties"][name],
        "description": description,
    }
for parent, descriptions in {
    "experiment": {
        "name": "Human-readable run name.",
        "seed": "Nonnegative model initialization and epoch-shuffle seed; processing steps keep explicit seeds.",
    },
    "task": {
        "name": "Task label; not a per-task component whitelist.",
        "target_meaning": "Must agree with existing stored target FieldSpec.",
        "output_meaning": "Meaning of restored output; a matching reference is needed for metrics.",
    },
    "data": {
        "source_alias": "Runtime source binding key; no machine path in scientific configuration.",
        "roles": "Runtime role to existing source field mapping; target is supervision-only.",
        "split": "Task-independent allocation; patch units are planned before assignment.",
    },
    "inference": {
        "batch_size": "Bounded prediction batch size.",
        "restore_field": "Field whose recorded transformations the output reverses.",
        "kind": "signal/direct_noise include affine offsets; residual reverses slopes only.",
        "subtract_from_input": "Subtract restored noise from the original input when explicitly selected.",
    },
    "evaluation": {"metrics": "Metrics in the restored original-amplitude domain."},
}.items():
    for name, description in descriptions.items():
        EXPERIMENT_SCHEMA["properties"][parent]["properties"][name]["description"] = description


@dataclass(frozen=True)
class ResolvedConfig:
    scientific: dict
    runtime: dict
    config_id: str


def resolve_config(config, *, runtime=None, overrides=None):
    if isinstance(config, ResolvedConfig):
        if runtime is None and not overrides:
            return config
        config = config.scientific
    if isinstance(config, (str, Path)):
        with open(config, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    if overrides:
        raise ValueError(
            "Scientific overrides are not yet implemented; supply a complete explicit experiment configuration"
        )
    scientific = resolve_parameters(EXPERIMENT_SCHEMA, config, location="experiment")
    runtime = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    scientific["data"]["split"] = resolve_split(scientific["data"]["split"])
    if "selection" in scientific["data"]:
        scientific["data"]["selection"] = resolve_selection(scientific["data"]["selection"])
    pipeline = Pipeline(
        scientific["data_pipeline"], input_fields=required_inputs(scientific["model_input"])
    )
    scientific["data_pipeline"] = pipeline.steps
    inference = scientific["inference"]
    if "interpretation" in inference and any(key in inference for key in RESTORE_PROPERTIES):
        raise ValueError("Choose interpretation or legacy waveform restoration keys, not both")
    interpretation_component, interpretation_params = resolve_interpretation(inference)
    if "interpretation" in inference:
        inference["interpretation"] = {
            "name": interpretation_component.name,
            "params": interpretation_params,
        }
    else:
        # Preserve the exact pre-extension scientific identity for existing checkpoints.
        inference.update({key: interpretation_params[key] for key in RESTORE_PROPERTIES})
    interpretation = interpretation_component.implementation(interpretation_params)
    interpretation.validate(pipeline, scientific)
    evaluator_component, evaluator_params = resolve_evaluation(scientific["evaluation"])
    evaluator_component.implementation(evaluator_params).validate(interpretation, scientific)
    if "name" in scientific["evaluation"]:
        scientific["evaluation"] = {"name": evaluator_component.name, "params": evaluator_params}
    else:
        scientific["evaluation"] = evaluator_params
    if interpretation_params.get("kind") == "residual":
        residual_positions = [
            i
            for i, step in enumerate(pipeline.steps)
            if step["name"] == "target" and step["params"]["kind"] == "residual"
        ]
        if any(step["name"] == "clip_symmetric" for step in pipeline.steps):
            raise ValueError(
                "Original-domain residual restoration cannot invert clipping; remove clipping or implement an explicit transformed-domain output contract"
            )
        if residual_positions and any(
            step["name"] == "normalize" for step in pipeline.steps[min(residual_positions) + 1 :]
        ):
            raise ValueError(
                "Residual followed by another normalization needs per-step affine output lineage, not yet implemented; construct residual after final shared normalization"
            )

    model, params = resolve_model(scientific["model"])
    scientific["model"] = {"name": model.name, "params": params}
    for family in ("model_input", "model_output", "loss", "optimizer", "scheduler"):
        component, params = REGISTRY.resolve(family, scientific[family])
        scientific[family] = {"name": component.name, "params": params}
    from ..training.monitor import validate_monitor

    validate_monitor(scientific, pipeline, interpretation)
    validate_training_contract(scientific)
    if scientific["trainer"]["name"] != "supervised":
        raise ValueError(
            "Only the shared supervised trainer is implemented; register a different strategy before selecting it"
        )
    scientific["trainer"]["params"] = resolve_parameters(
        TRAINER_SCHEMA, scientific["trainer"]["params"], location="trainer"
    )
    identity = {
        **scientific,
        "data": {k: v for k, v in scientific["data"].items() if k != "source_alias"},
    }
    config_id = sha256(json_text(identity).encode()).hexdigest()
    return ResolvedConfig(scientific, runtime, config_id)
