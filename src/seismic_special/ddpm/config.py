"""Independent conditional diffusion schema; shared components keep their owners."""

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
from seismic.training._contracts import LossDefinition
from seismic.inference.interpretation import resolve_interpretation, RESTORE_PROPERTIES
from seismic.evaluation.components import resolve_evaluation
from .models import ConditionalDDPMUNet


def integer(default, description):
    return dict(type="integer", minimum=1, default=default, description=description)


MODEL_SCHEMA = obj(
    {
        "in_channels": integer(
            2, "Concatenated condition and diffusion variable channels; first adapter requires two."
        ),
        "out_channels": integer(
            1, "Predicted diffusion noise channels; first adapter requires one."
        ),
        "base_channels": integer(64, "Initial U-Net width; must satisfy GroupNorm divisibility."),
        "channel_mults": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "integer", "minimum": 1},
            "default": [1, 2, 4, 8],
            "description": "Encoder widths relative to base_channels.",
        },
        "time_emb_dim": integer(256, "Projected sinusoidal timestep embedding width."),
        "num_res_blocks": integer(1, "Residual blocks in each encoder/decoder level."),
        "use_attention": {
            "type": "boolean",
            "default": True,
            "description": "Four-head bottleneck self-attention.",
        },
    }
)
DIFFUSION_SCHEMA = obj(
    {
        "num_timesteps": integer(1000, "Forward diffusion schedule length."),
        "beta_start": {
            "type": "number",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.0001,
            "description": "First beta of the linear schedule.",
        },
        "beta_end": {
            "type": "number",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.02,
            "description": "Last beta of the linear schedule; both endpoints must lie in (0,1).",
        },
        "eval_sample_steps": {
            "type": ["integer", "null"],
            "minimum": 1,
            "default": 10,
            "description": "Validation requested DDIM steps; null executes full posterior chain.",
        },
        "inference_steps": {
            "type": ["integer", "null"],
            "minimum": 1,
            "default": 100,
            "description": "Prediction requested DDIM steps; stride=max(1,T//steps), so actual count may differ.",
        },
        "use_ddim": {
            "type": "boolean",
            "default": True,
            "description": "Enable strided DDIM; false requires both step fields null.",
        },
        "ddim_eta": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "default": 0.0,
            "description": "DDIM stochasticity; zero still has random initial x_T.",
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "default": 42,
            "description": "Independent prediction sampling seed; batch composition also affects random draws.",
        },
    }
)
REGISTRY = Registry()
REGISTRY.register("model", "ddpm", MODEL_SCHEMA, ConditionalDDPMUNet)
SCHEMA = deepcopy(EXPERIMENT_SCHEMA)
SCHEMA["properties"]["format"]["const"] = "seismic-special-ddpm-experiment"
SCHEMA["properties"]["trainer"] = obj(
    {"name": {"const": "ddpm"}, "params": TRAINER_SCHEMA}, ("name", "params")
)
SCHEMA["properties"]["diffusion"] = obj(
    {"name": {"const": "linear_ddpm"}, "params": DIFFUSION_SCHEMA}, ("name", "params")
)
SCHEMA["properties"]["diffusion"]["description"] = (
    "Forward schedule and corrected reverse sampling contract."
)
SCHEMA["properties"]["reconstruction_loss"] = deepcopy(BLOCK)
SCHEMA["properties"]["reconstruction_loss"]["description"] = (
    "Independent clean reconstruction objective for best checkpoint selection."
)
SCHEMA["properties"]["loss"]["description"] = (
    "Objective on predicted versus sampled diffusion noise, distinct from observed degradation."
)
SCHEMA["required"].extend(["diffusion", "reconstruction_loss"])


def build_model(block):
    component, params = REGISTRY.resolve("model", block)
    return component.implementation(**params)


def resolve_config(config, *, runtime=None):
    if isinstance(config, (str, Path)):
        config = yaml.safe_load(Path(config).read_text())
    cfg = resolve_parameters(SCHEMA, config, location="ddpm")
    rt = resolve_parameters(RUNTIME_SCHEMA, runtime or {}, location="runtime")
    if "resume" in rt:
        raise ValueError("DDPM resume is outside the first lifecycle; start a new run")
    cfg["data"]["split"] = resolve_split(cfg["data"]["split"])
    if "selection" in cfg["data"]:
        cfg["data"]["selection"] = resolve_selection(cfg["data"]["selection"])
    comp, params = REGISTRY.resolve("model", cfg["model"])
    cfg["model"] = {"name": comp.name, "params": params}
    for key in (
        "model_input",
        "model_output",
        "loss",
        "reconstruction_loss",
        "optimizer",
        "scheduler",
    ):
        comp, params = COMMON.resolve("loss" if key == "reconstruction_loss" else key, cfg[key])
        cfg[key] = {"name": comp.name, "params": params}
        if key in ("loss", "reconstruction_loss"):
            definition = comp.implementation
            if (
                not isinstance(definition, LossDefinition)
                or set(definition.fields) != {"target"}
                or definition.auxiliary(params)
            ):
                raise ValueError(
                    "DDPM objectives require target-only scalar outputs without auxiliary dependencies"
                )
            definition.validate(params)
    mp = cfg["model"]["params"]
    if (
        mp["in_channels"] != 2
        or mp["out_channels"] != 1
        or cfg["model_input"] != {"name": "field_mapping", "params": {"fields": {"x": "input"}}}
        or cfg["model_output"] != {"name": "tensor", "params": {}}
    ):
        raise ValueError(
            "DDPM first adapter requires scalar condition x=input, clean variable and Tensor output"
        )
    widths = [mp["base_channels"] * n for n in mp["channel_mults"]]
    norm_widths = widths + [2 * widths[-1]] + [a + b for a, b in zip(widths, widths[1:])]
    if any(c % min(8, c) for c in norm_widths) or (mp["use_attention"] and widths[-1] % 4):
        raise ValueError("DDPM widths must divide GroupNorm groups and bottleneck attention heads")
    dp = cfg["diffusion"]["params"]
    if not dp["use_ddim"] and any(
        dp[k] is not None for k in ("eval_sample_steps", "inference_steps")
    ):
        raise ValueError(
            "Strided sampling requires use_ddim=true; otherwise set both step fields null"
        )
    pipeline = Pipeline(cfg["data_pipeline"], input_fields=required_inputs(cfg["model_input"]))
    cfg["data_pipeline"] = pipeline.steps
    h, w = pipeline.steps[pipeline.patch_index]["params"]["size"]
    divisor = 2 ** (len(widths) - 1)
    if ((h + divisor - 1) // divisor) * ((w + divisor - 1) // divisor) * (
        widths[-1] // min(8, widths[-1])
    ) <= 1:
        raise ValueError(
            "DDPM GroupNorm requires more than one value per bottleneck group for batch one"
        )
    inference = cfg["inference"]
    if "interpretation" in inference and any(k in inference for k in RESTORE_PROPERTIES):
        raise ValueError("Choose interpretation or legacy restoration keys, not both")
    comp, params = resolve_interpretation(inference)
    if (
        comp.name != "waveform"
        or params["kind"] != "signal"
        or params["subtract_from_input"]
        or cfg["task"]["target_meaning"] != "clean"
        or cfg["task"]["output_meaning"] != "clean"
    ):
        raise ValueError(
            "DDPM samples clean signals; require clean target/output and signal restoration"
        )
    if "interpretation" in inference:
        inference["interpretation"] = {"name": comp.name, "params": params}
    else:
        inference.update({k: params[k] for k in RESTORE_PROPERTIES})
    interpretation = comp.implementation(params)
    interpretation.validate(pipeline, cfg)
    from seismic.training.monitor import validate_monitor

    validate_monitor(cfg, pipeline, interpretation)
    evaluator, ep = resolve_evaluation(cfg["evaluation"])
    evaluator.implementation(ep).validate(interpretation, cfg)
    cfg["evaluation"] = {"name": evaluator.name, "params": ep}
    identity = {**cfg, "data": {k: v for k, v in cfg["data"].items() if k != "source_alias"}}
    return ResolvedConfig(cfg, rt, sha256(json_text(identity).encode()).hexdigest())
