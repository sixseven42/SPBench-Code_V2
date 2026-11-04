"""Independent special experiment schema composed from immutable ordinary contracts."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import yaml
from seismic.core import Registry, resolve_parameters
from seismic.config.resolver import (
    EXPERIMENT_SCHEMA,
    RUNTIME_SCHEMA,
    TRAINER_SCHEMA,
    BLOCK,
    ResolvedConfig,
)
from seismic.data.records import json_text
from seismic.data.split.schema import resolve_split
from seismic.data.selection import resolve_selection
from seismic.processing import Pipeline
from seismic.processing.schema import obj
from seismic.training.components import REGISTRY as COMMON, required_inputs
from seismic.inference.interpretation import resolve_interpretation, RESTORE_PROPERTIES
from seismic.evaluation.components import resolve_evaluation
from .models import Pix2PixGenerator, Pix2PixDiscriminator

REGISTRY = Registry()
CHANNEL = {
    "type": "integer",
    "minimum": 1,
    "default": 1,
    "description": "Waveform channels; scalar gather adapters supply one channel.",
}
GENERATOR_SCHEMA = obj({"in_channels": CHANNEL, "out_channels": CHANNEL})
DISCRIMINATOR_SCHEMA = obj({"in_channels": CHANNEL})
LOSS_SCHEMA = obj(
    {
        "lambda_l1": {
            "type": "number",
            "minimum": 0,
            "default": 100.0,
            "description": "Generator L1 coefficient; adversarial BCE has unit weight.",
        }
    }
)
REGISTRY.register("model", "pix2pix_generator", GENERATOR_SCHEMA, Pix2PixGenerator)
REGISTRY.register(
    "discriminator", "pix2pix_discriminator", DISCRIMINATOR_SCHEMA, Pix2PixDiscriminator
)
SCHEMA = deepcopy(EXPERIMENT_SCHEMA)
SCHEMA["properties"]["format"]["const"] = "seismic-special-experiment"
for key in ("discriminator", "d_optimizer", "d_scheduler"):
    SCHEMA["properties"][key] = deepcopy(BLOCK)
    SCHEMA["required"].append(key)
SCHEMA["properties"]["loss"] = obj(
    {"name": {"const": "pix2pix_adversarial"}, "params": LOSS_SCHEMA}, ("name", "params")
)
SCHEMA["properties"]["trainer"] = obj(
    {"name": {"const": "pix2pix_alternating"}, "params": TRAINER_SCHEMA}, ("name", "params")
)


for _key, _description in {
    "discriminator": "Conditioned adversarial discriminator in the isolated registry.",
    "d_optimizer": "Independent discriminator optimizer, resolved by the shared optimizer schema.",
    "d_scheduler": "Independent discriminator epoch scheduler, resolved by the shared scheduler schema.",
    "loss": "Retained half-weight discriminator BCE and generator BCE plus weighted L1.",
    "trainer": "Single-process alternating optimization with explicit bounded batch limits.",
}.items():
    SCHEMA["properties"][_key]["description"] = _description


# Only expose output lifecycle controls consumed by this method.
SCHEMA["properties"]["trainer"]["properties"]["params"] = deepcopy(TRAINER_SCHEMA)
SCHEMA["properties"]["trainer"]["properties"]["params"]["properties"].pop("checkpoint_interval")
SCHEMA["properties"]["outputs"]["properties"]["params"]["properties"].pop("training_monitor")


def build_model(block, *, family="model"):
    component, params = REGISTRY.resolve(family, block)
    return component.implementation(**params)


def resolve_config(config, *, runtime=None):
    if isinstance(config, (str, Path)):
        config = yaml.safe_load(Path(config).read_text())
    cfg = resolve_parameters(SCHEMA, config, location="special")
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    if "resume" in rt:
        raise ValueError("Special S1 does not support resume; start a new run without resume")
    cfg["data"]["split"] = resolve_split(cfg["data"]["split"])
    if "selection" in cfg["data"]:
        cfg["data"]["selection"] = resolve_selection(cfg["data"]["selection"])
    for family in ("model", "discriminator"):
        component, params = REGISTRY.resolve(family, cfg[family])
        cfg[family] = {"name": component.name, "params": params}
    for key in (
        "model_input",
        "model_output",
        "optimizer",
        "scheduler",
        "d_optimizer",
        "d_scheduler",
    ):
        family = key.removeprefix("d_")
        component, params = COMMON.resolve(family, cfg[key])
        cfg[key] = {"name": component.name, "params": params}
    if (
        cfg["model_input"] != {"name": "field_mapping", "params": {"fields": {"x": "input"}}}
        or cfg["model_output"] != {"name": "tensor", "params": {}}
        or any(v != 1 for v in cfg["model"]["params"].values())
        or cfg["discriminator"]["params"]["in_channels"] != 1
    ):
        raise ValueError("S1 paired waveform adapter requires scalar x=input and Tensor output")
    pipeline = Pipeline(cfg["data_pipeline"], input_fields=required_inputs(cfg["model_input"]))
    cfg["data_pipeline"] = pipeline.steps
    h, w = pipeline.steps[pipeline.patch_index]["params"]["size"]
    if min(h, w) < 128 or h % 2 or w % 2:
        raise ValueError(
            "Seven-level Pix2Pix requires even patch dimensions >=128 for aligned output"
        )
    inference = cfg["inference"]
    if "interpretation" in inference and any(k in inference for k in RESTORE_PROPERTIES):
        raise ValueError("Choose interpretation or legacy restoration keys, not both")
    component, params = resolve_interpretation(inference)
    if component.name != "waveform" or params["kind"] not in {"direct_noise", "signal"}:
        raise ValueError("S1 requires direct_noise or signal waveform interpretation")
    expected_target = "noise" if params["kind"] == "direct_noise" else "clean"
    expected_output = "clean" if params["subtract_from_input"] else expected_target
    if (
        cfg["task"]["target_meaning"] != expected_target
        or cfg["task"]["output_meaning"] != expected_output
        or (params["kind"] == "signal" and params["subtract_from_input"])
    ):
        raise ValueError(
            "Target/output meanings must match direct noise subtraction or direct clean restoration"
        )
    if "interpretation" in inference:
        inference["interpretation"] = {"name": component.name, "params": params}
    else:
        inference.update({k: params[k] for k in RESTORE_PROPERTIES})
    interpretation = component.implementation(params)
    interpretation.validate(pipeline, cfg)
    evaluator, ep = resolve_evaluation(cfg["evaluation"])
    evaluator.implementation(ep).validate(interpretation, cfg)
    cfg["evaluation"] = {"name": evaluator.name, "params": ep}
    identity = {**cfg, "data": {k: v for k, v in cfg["data"].items() if k != "source_alias"}}
    return ResolvedConfig(cfg, rt, sha256(json_text(identity).encode()).hexdigest())
