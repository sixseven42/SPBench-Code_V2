"""Ordered registered transforms around an explicit sample-construction step."""

from dataclasses import dataclass, field, replace
from hashlib import sha256
import numpy as np
from ..core import Registry, resolve_parameters
from ..data.records import json_text
from ..data.split import SplitManifest
from .schema import obj, NORMALIZE_SCHEMA, PATCH_SCHEMA, resolve_patch
from .normalization import Normalizer, validate_statistical_isolation
from .patches import plan_patches, extract_patch
from .randomness import source_rng
from . import _kernels
from .first_break_labels import FIRST_BREAK_LABEL_VALIDITY_SCHEMA, first_break_loss_validity

STAGES = ["train", "validation", "test", "predict"]
STEP_SCHEMA = obj(
    {
        "id": {"type": "string", "minLength": 1, "description": "Unique state and step identity."},
        "name": {
            "type": "string",
            "minLength": 1,
            "description": "Registered processing component.",
        },
        "params": {"type": "object", "description": "Component-owned parameter mapping."},
        "resolved_stride": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 2,
            "maxItems": 2,
            "description": "Recorded computed stride; must agree with builder parameters.",
        },
        "stages": {
            "type": "array",
            "items": {"enum": STAGES},
            "minItems": 1,
            "uniqueItems": True,
            "default": STAGES,
            "description": "Explicit executing stages; scientific transforms used for prediction must include predict.",
        },
    },
    ("id", "name", "params"),
)
FIELD_LIST = {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True}
GAIN_SCHEMA = obj(
    {
        "apply_to": {**FIELD_LIST, "description": "Aligned fields receiving time gain."},
        "power": {
            "type": "number",
            "default": 1.0,
            "description": "Exponent of max(t,dt)**power, inherited from the reference.",
        },
        "t0_seconds": {
            "type": "number",
            "description": "Explicit fallback when source time origin is absent.",
        },
    },
    ("apply_to",),
)
CLIP_SCHEMA = obj(
    {
        "state_source": {
            "type": "string",
            "description": "Prediction input used for local percentile fitting.",
        },
        "apply_to": {
            **FIELD_LIST,
            "description": "Aligned fields clipped with the input threshold.",
        },
        "threshold": {
            "type": "number",
            "minimum": 0,
            "description": "Fixed absolute threshold; exclusive with percentile.",
        },
        "percentile": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 100,
            "description": "Current input absolute percentile; per current gather or real patch.",
        },
    },
    ("state_source", "apply_to"),
)
NOISE_SCHEMA = obj(
    {
        "source": {"type": "string", "description": "Explicit clean experimental source."},
        "output": {"type": "string", "description": "Constructed observed input field."},
        "kind": {"enum": ["gaussian", "poisson"], "description": "Reference noise formula."},
        "snr_db": {"type": "number", "description": "Per-current-view variance SNR in dB."},
        "refresh": {
            "enum": ["fixed", "per_epoch"],
            "description": "Omitted means fixed (legacy identity unchanged). per_epoch refreshes training noise only; validation/test remain fixed.",
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "description": "Explicit source-identity RNG seed.",
        },
    },
    ("source", "output", "kind", "snr_db", "seed"),
)
TRACE_MASK_SCHEMA = obj(
    {
        "source": {
            "type": "string",
            "minLength": 1,
            "description": "Stored or mapped complete experimental reference field.",
        },
        "output": {
            "type": "string",
            "minLength": 1,
            "description": "Constructed incomplete waveform input.",
        },
        "observed_mask": {
            "type": "string",
            "minLength": 1,
            "description": "Constructed bool trace/time field; True means observed.",
        },
        "mode": {
            "enum": ["random", "uniform", "continuous"],
            "description": "Whole-gather trace removal rule.",
        },
        "missing_ratio": {
            "type": "number",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "description": "Random/continuous fraction; half-up rounding then clamp to [1,n-1]; exclusive with missing_traces.",
        },
        "missing_traces": {
            "type": "integer",
            "minimum": 1,
            "description": "Exact random/continuous missing count; must be below each gather size.",
        },
        "uniform_stride": {
            "type": "integer",
            "minimum": 2,
            "description": "Uniform mode keeps every kth trace; required only for uniform.",
        },
        "offset": {
            "type": "integer",
            "minimum": 0,
            "description": "Uniform first retained trace, zero-based; omitted means 0; below stride and gather size.",
        },
        "start": {
            "type": "integer",
            "minimum": 0,
            "description": "Fixed continuous start, zero-based; omit for a seeded random start.",
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "description": "Required only for stochastic positions; stable source identity RNG.",
        },
        "refresh": {
            "enum": ["fixed", "per_epoch"],
            "default": "fixed",
            "description": "Default fixed mask; per_epoch refreshes stochastic training positions only; validation/test stay fixed.",
        },
    },
    ("source", "output", "observed_mask", "mode"),
)


TARGET_SCHEMA = obj(
    {
        "source": {"type": "string", "description": "Explicit reference field."},
        "output": {"type": "string", "description": "Target field to construct."},
        "kind": {
            "enum": ["copy", "residual"],
            "description": "copy(source) or input-source in the current domain.",
        },
        "input": {
            "type": "string",
            "description": "Observed input required for residual construction.",
        },
    },
    ("source", "output", "kind"),
)


@dataclass
class ProcessingView:
    fields: dict
    validity: dict
    record: object
    structural: np.ndarray
    states: dict = field(default_factory=dict)
    ref: object = None
    irreversible: tuple = ()
    domains: dict = field(default_factory=dict)
    epoch: int | None = None

    @property
    def real_shape(self):
        if self.ref is None:
            return self.structural.shape
        return self.ref.trace_stop - self.ref.trace_start, self.ref.time_stop - self.ref.time_start


class Transform:
    """Extension contract: validate, apply, and optional inverse for one ordered step."""

    sample_builder = False
    constructs_supervision = False
    requires_full_gather = False

    def __init__(self, params):
        self.params = params

    def validate(self, pipeline, step):
        pass

    def uses_gather_context(self):
        return False

    def uses_epoch(self, stage):
        return False

    def apply(self, view, *, pipeline, step, stage, state):
        raise NotImplementedError

    def inverse(self, array, saved, *, ref, kind):
        return array

    def selected_fields(self, view, stage):
        names = self.params.get("apply_to", [])
        missing = [n for n in names if n not in view.fields]
        if missing and stage != "predict":
            raise ValueError(
                f"Missing transform fields {missing}; construct/map them before this step"
            )
        return [n for n in names if n in view.fields]


class NormalizeTransform(Transform):
    def validate(self, pipeline, step):
        self.normalizer = Normalizer(self.params, input_field=pipeline.input_field)

    def uses_gather_context(self):
        return self.params["scope"] in {"gather", "trace"}

    def fit_validity(self, view):
        """Observation eligibility selects input statistics, never target supervision."""
        name = self.params.get("observed_mask")
        if name is None:
            return view.structural
        if name not in view.fields:
            raise ValueError(
                f"Missing observation mask {name!r}; supply it as an aligned input field"
            )
        mask = np.asarray(view.fields[name])
        if mask.shape != view.structural.shape or mask.dtype.kind not in "biuf":
            raise ValueError(
                f"Observation mask {name!r} must match input trace/time shape without broadcasting"
            )
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError(f"Observation mask {name!r} must contain only 0/1 (1 means observed)")
        return view.structural & mask.astype(bool, copy=False)

    def apply(self, view, *, pipeline, step, stage, state):
        p = self.params
        fit_valid = self.fit_validity(view)
        if p["state_source"] not in view.fields:
            raise ValueError(f"{step['id']}: missing input {p['state_source']}")
        if p["scope"] == "global":
            if state is None:
                raise ValueError(
                    f"{step['id']}: missing fitted training state; fit or load it before execution"
                )
        else:
            if p["scope"] == "patch" and not fit_valid.any():
                raise ValueError(
                    "Patch normalization has no observed input; provide observed input or use gather/global normalization before patchify or adjust windows; labels cannot supply statistics"
                )
            state = self.normalizer.fit_local(
                view.fields[p["state_source"]],
                valid=fit_valid,
                identity=view.ref.sample_id if view.ref else str(view.record.key),
            )
        for name in self.selected_fields(view, stage):
            valid = view.structural & view.validity.get(name, True)
            if name == p["state_source"] and "observed_mask" in p:
                # Missing input placeholders (even NaN) never enter arithmetic.
                view.fields[name] = self.normalizer.apply(
                    view.fields[name], state, valid=valid & fit_valid
                )
                missing = view.structural & ~fit_valid
                view.fields[name][missing] = p["missing_fill"]
            else:
                view.fields[name] = self.normalizer.apply(view.fields[name], state, valid=valid)
        view.states[step["id"]] = state

    def inverse(self, array, saved, *, ref, kind):
        if self.params["scope"] == "trace" and saved.population.get("view") == "gather":
            saved = replace(
                saved,
                stats={
                    k: np.atleast_1d(v)[ref.trace_start : ref.trace_stop]
                    for k, v in saved.stats.items()
                },
            )
        return self.normalizer.inverse(array, saved, kind=kind)


class GainTransform(Transform):
    def apply(self, view, *, pipeline, step, stage, state):
        sampling = view.record.sampling
        if "dt_seconds" not in sampling:
            raise ValueError("Time gain requires dt_seconds; supply known source metadata")
        dt = sampling["dt_seconds"]
        t0 = sampling.get("t0_seconds", self.params.get("t0_seconds"))
        if t0 is None:
            raise ValueError(
                "Time gain requires a known time origin or explicit t0_seconds fallback"
            )
        if view.ref is not None:
            t0 += view.ref.time_start * dt
        h, w = view.real_shape
        gain = np.maximum(np.arange(w, dtype=np.float64) * dt + t0, dt) ** self.params["power"]
        if not np.isfinite(gain).all() or np.any(gain == 0):
            raise ValueError("Time gain is not finite/nonzero; correct sampling/power")
        for name in self.selected_fields(view, stage):
            x = view.fields[name]
            result = np.zeros_like(x, dtype=np.result_type(x.dtype, np.float32))
            result[:h, :w] = _kernels.spherical_divergence_correction(
                x[:h, :w], dt, t0=t0, power=self.params["power"]
            )
            view.fields[name] = result
        view.states[step["id"]] = {
            "dt": dt,
            "t0": t0,
            "power": self.params["power"],
            "view": "patch" if view.ref else "gather",
        }

    def inverse(self, array, saved, *, ref, kind):
        t0 = saved["t0"] + (ref.time_start * saved["dt"] if saved["view"] == "gather" else 0)
        return _kernels.inverse_spherical_divergence_correction(
            array, saved["dt"], t0=t0, power=saved["power"]
        )


class ClipTransform(Transform):
    def validate(self, pipeline, step):
        if self.params["state_source"] != pipeline.input_field:
            raise ValueError("Clipping statistics must come from the declared input")
        if ("threshold" in self.params) == ("percentile" in self.params):
            raise ValueError("Clipping requires exactly one of threshold/percentile")

    def uses_gather_context(self):
        return "percentile" in self.params

    def apply(self, view, *, pipeline, step, stage, state):
        values = view.fields[self.params["state_source"]][view.structural]
        if not np.isfinite(values).all():
            raise ValueError("Clipping input must be finite")
        threshold = self.params.get("threshold")
        if threshold is None:
            threshold = float(np.quantile(np.abs(values), self.params["percentile"] / 100))
        for name in self.selected_fields(view, stage):
            view.fields[name] = np.where(
                view.structural, np.clip(view.fields[name], -threshold, threshold), 0
            )
        view.states[step["id"]] = {"threshold": threshold}
        view.irreversible += (step["id"],)


class NoiseTransform(Transform):
    constructs_supervision = True

    def validate(self, pipeline, step):
        if "predict" in step["stages"]:
            raise ValueError(
                "Synthetic source construction must explicitly exclude predict; external prediction consumes existing input"
            )

    def uses_gather_context(self):
        return True

    def uses_epoch(self, stage):
        return stage == "train" and self.params.get("refresh", "fixed") == "per_epoch"

    def apply(self, view, *, pipeline, step, stage, state):
        p = self.params
        h, w = view.real_shape
        if p["source"] not in view.fields:
            raise ValueError("Synthetic noise needs its explicit source field")
        if self.uses_epoch(stage) and view.epoch is None:
            raise ValueError(
                "per_epoch training noise requires an explicit nonnegative epoch; "
                "call GatherDataset.set_epoch(epoch) or prepare_gather(..., epoch=epoch)"
            )
        rng = source_rng(
            view.record,
            input_field=p["source"],
            seed=p["seed"],
            stage=stage,
            step_id=step["id"],
            sample=view.ref,
            epoch=view.epoch if self.uses_epoch(stage) else None,
        )
        result, _ = _kernels.add_noise(
            view.fields[p["source"]][:h, :w], kind=p["kind"], snr_db=p["snr_db"], rng=rng
        )
        out = np.zeros(view.structural.shape, dtype=result.dtype)
        out[:h, :w] = result
        view.fields[p["output"]] = out
        view.domains[p["output"]] = view.domains.get(p["source"], ())


class TraceMaskTransform(Transform):
    constructs_supervision = True
    requires_full_gather = True

    def stochastic(self):
        return self.params["mode"] == "random" or (
            self.params["mode"] == "continuous" and "start" not in self.params
        )

    def validate(self, pipeline, step):
        p = self.params
        for key in ("missing_traces", "uniform_stride", "offset", "start", "seed"):
            if key in p:
                p[key] = int(p[key])
        if "predict" in step["stages"]:
            raise ValueError(
                "Synthetic trace_mask must exclude predict; supply existing input and observed mask"
            )
        if len({p["source"], p["output"], p["observed_mask"]}) != 3:
            raise ValueError("trace_mask source, output and observed_mask must be distinct fields")
        if p["mode"] == "uniform":
            if "uniform_stride" not in p or any(
                k in p for k in ("missing_ratio", "missing_traces", "start")
            ):
                raise ValueError(
                    "Uniform masking requires uniform_stride; omit missing_ratio, missing_traces and start"
                )
            if p.get("offset", 0) >= p["uniform_stride"]:
                raise ValueError("Uniform offset must be below uniform_stride")
        else:
            if ("missing_ratio" in p) == ("missing_traces" in p):
                raise ValueError(
                    "Random/continuous masking requires exactly one of missing_ratio or missing_traces"
                )
            if "uniform_stride" in p or "offset" in p:
                raise ValueError("uniform_stride and offset apply only to uniform masking")
            if "start" in p and p["mode"] != "continuous":
                raise ValueError("start applies only to continuous masking")
        if self.stochastic() != ("seed" in p):
            raise ValueError(
                "Stochastic mask positions require seed; omit seed for fixed positions"
            )
        if not self.stochastic() and p["refresh"] != "fixed":
            raise ValueError(
                "Explicit uniform/continuous positions do not refresh; set refresh=fixed or choose stochastic positions"
            )

    def uses_gather_context(self):
        return True

    def uses_epoch(self, stage):
        return stage == "train" and self.params["refresh"] == "per_epoch"

    def apply(self, view, *, pipeline, step, stage, state):
        p = self.params
        if view.ref is not None:
            raise ValueError("trace_mask requires a whole gather; place it before patchify")
        if p["source"] not in view.fields:
            raise ValueError("trace_mask requires its explicit complete reference field")
        x = view.fields[p["source"]]
        n = x.shape[0]
        if n < 2:
            raise ValueError(
                "trace_mask needs at least 2 traces; select eligible gathers with data.selection min_traces"
            )
        kwargs = {}
        if p["mode"] == "uniform":
            kwargs.update(uniform_stride=p["uniform_stride"], uniform_offset=p.get("offset", 0))
        else:
            count = p.get("missing_traces")
            if count is None:
                count = max(1, min(int(np.floor(n * p["missing_ratio"] + 0.5)), n - 1))
            if not 1 <= count < n:
                raise ValueError(
                    f"missing_traces={count} must be in [1,{n - 1}]; adjust the count or select larger gathers"
                )
            kwargs["missing_traces"] = count
            if "start" in p:
                kwargs["start_trace"] = p["start"]
        epoch = view.epoch if self.uses_epoch(stage) else None
        if self.uses_epoch(stage) and epoch is None:
            raise ValueError(
                "per_epoch trace_mask needs epoch; call GatherDataset.set_epoch or prepare_gather(epoch=...)"
            )
        rng = (
            source_rng(
                view.record,
                input_field=p["source"],
                seed=p["seed"],
                stage=stage,
                step_id=step["id"],
                epoch=epoch,
            )
            if self.stochastic()
            else 0
        )
        masked, missing = _kernels.mask_traces(x, mode=p["mode"], rng=rng, **kwargs)
        observed = np.broadcast_to(~missing[:, None], x.shape).copy()
        if not observed.any() or observed.all():
            raise ValueError(
                "trace_mask must retain and remove at least one trace; adjust positions"
            )
        masked[missing] = 0
        view.fields[p["output"]] = masked
        view.fields[p["observed_mask"]] = observed
        view.domains[p["output"]] = view.domains.get(p["source"], ())
        view.domains[p["observed_mask"]] = ()
        if p["source"] in view.validity:
            view.validity[p["output"]] = view.validity[p["source"]].copy()
        view.states[step["id"]] = {"missing_traces": int(missing.sum()), "epoch": epoch}


class TargetTransform(Transform):
    constructs_supervision = True

    def validate(self, pipeline, step):
        if "predict" in step["stages"]:
            raise ValueError("Target construction must explicitly exclude predict")
        if self.params["kind"] == "residual" and "input" not in self.params:
            raise ValueError("Residual target requires an explicit input field")
        if self.params["output"] == pipeline.input_field:
            raise ValueError("Supervision construction cannot overwrite prediction input")

    def apply(self, view, *, pipeline, step, stage, state):
        p = self.params
        if p["source"] not in view.fields:
            raise ValueError("Target source is absent; declare its field mapping")
        result = view.fields[p["source"]].copy()
        if p["kind"] == "residual":
            if view.domains.get(p["input"], ()) != view.domains.get(p["source"], ()):
                raise ValueError(
                    "Residual target fields are in different transform domains; apply the same aligned transforms before subtraction"
                )
            result = view.fields[p["input"]] - result
        view.domains[p["output"]] = view.domains.get(p["source"], ())
        view.fields[p["output"]] = result
        if p["source"] in view.validity:
            view.validity[p["output"]] = view.validity[p["source"]].copy()


class FirstBreakLabelValidityTransform(Transform):
    constructs_supervision = True
    requires_full_gather = True

    def validate(self, pipeline, step):
        if not set(step["stages"]) <= {"train", "validation"}:
            raise ValueError(
                "First-break loss validity must explicitly use train/validation stages only; "
                "keep test label accounting and input-only prediction unchanged"
            )
        if self.params["field"] in pipeline.input_fields:
            raise ValueError("Loss label validity cannot modify a prediction input field")

    def uses_gather_context(self):
        return True

    def apply(self, view, *, pipeline, step, stage, state):
        name = self.params["field"]
        if view.ref is not None or not view.structural.all():
            raise ValueError("First-break loss validity requires complete traces before patchify")
        spec = view.record.specs.get(name)
        if (
            name not in view.fields
            or spec is None
            or (spec.axes != ("trace", "time") or spec.meaning != "first_break_step_mask")
        ):
            raise ValueError(
                "First-break loss validity requires an existing trace/time "
                "first_break_step_mask field; map the explicit supervision label first"
            )
        view.validity[name] = first_break_loss_validity(view.fields[name], view.validity.get(name))


class PatchTransform(Transform):
    sample_builder = True


REGISTRY = Registry()
for name, schema, implementation in [
    ("normalize", NORMALIZE_SCHEMA, NormalizeTransform),
    ("patchify", PATCH_SCHEMA, PatchTransform),
    ("spherical_gain", GAIN_SCHEMA, GainTransform),
    ("clip_symmetric", CLIP_SCHEMA, ClipTransform),
    ("add_noise", NOISE_SCHEMA, NoiseTransform),
    ("target", TARGET_SCHEMA, TargetTransform),
    ("trace_mask", TRACE_MASK_SCHEMA, TraceMaskTransform),
    (
        "first_break_label_validity",
        FIRST_BREAK_LABEL_VALIDITY_SCHEMA,
        FirstBreakLabelValidityTransform,
    ),
]:
    REGISTRY.register("processing", name, schema, implementation)


class Pipeline:
    def __init__(self, steps, *, input_field="input", input_fields=None):
        self.input_field = input_field
        self.input_fields = tuple(input_fields or [input_field])
        if input_field not in self.input_fields or "target" in self.input_fields:
            raise ValueError(
                "Prediction inputs must contain the primary input and must not include the supervision target role"
            )
        self.steps = []
        self.transforms = []
        for raw in steps:
            step = resolve_parameters(STEP_SCHEMA, raw, location="data_pipeline")
            component, params = REGISTRY.resolve(
                "processing", {"name": step["name"], "params": step["params"]}
            )
            step["params"] = params
            transform = component.implementation(params)
            if "resolved_stride" in step and not transform.sample_builder:
                raise ValueError("resolved_stride belongs only to the sample builder")
            transform.validate(self, step)
            self.steps.append(step)
            self.transforms.append(transform)
        observation_fields = {
            t.params["observed_mask"]
            for t in self.transforms
            if isinstance(t, (NormalizeTransform, TraceMaskTransform))
            and "observed_mask" in t.params
        }
        for t in self.transforms:
            if observation_fields.intersection(t.params.get("apply_to", [])):
                raise ValueError(
                    "Observation mask fields cannot receive waveform transforms; keep their 0/1 identity"
                )
        self.observation_fields = tuple(sorted(observation_fields))
        if len({s["id"] for s in self.steps}) != len(self.steps):
            raise ValueError("Pipeline step IDs must be unique")
        builders = [i for i, t in enumerate(self.transforms) if t.sample_builder]
        if len(builders) != 1:
            raise ValueError("This sample pipeline requires exactly one registered patch builder")
        self.patch_index = builders[0]
        self.patch_params = resolve_patch(self.steps[self.patch_index]["params"])
        if set(self.steps[self.patch_index]["stages"]) != set(STAGES):
            raise ValueError("The sample builder must run in all executing stages")
        recorded = self.steps[self.patch_index].get("resolved_stride")
        if recorded is not None and recorded != self.patch_params["stride"]:
            raise ValueError("Recorded patch stride disagrees with parameters")
        self.steps[self.patch_index]["resolved_stride"] = self.patch_params["stride"]
        self.signature = sha256(
            json_text(
                {"steps": self.steps, "input_field": input_field, "input_fields": self.input_fields}
            ).encode()
        ).hexdigest()
        for i, t in enumerate(self.transforms):
            if t.requires_full_gather and i > self.patch_index:
                raise ValueError("Component requires whole-gather input; place it before patchify")
            if isinstance(t, NormalizeTransform):
                scope = t.params["scope"]
                if scope == "patch" and i < self.patch_index:
                    raise ValueError("Patch normalization requires patch construction first")
                if scope in {"gather", "trace"} and i > self.patch_index:
                    raise ValueError(
                        "Gather/trace normalization must precede patch construction to preserve its declared population"
                    )

    def plan_patches(self, key, shape):
        """Plan from the declared stride or overlap, before stride resolution."""
        return plan_patches(key, shape, self.steps[self.patch_index]["params"])

    def expand_manifest(self, manifest):
        members = {}
        for partition, refs in manifest.members.items():
            expanded = []
            for ref in refs:
                if (
                    (ref.trace_start, ref.time_start) == (0, 0)
                    and (ref.trace_stop, ref.time_stop) == ref.original_shape
                    and ref.patch_shape == ref.original_shape
                ):
                    expanded.extend(self.plan_patches(ref.key, ref.original_shape))
                else:
                    if ref.patch_shape != tuple(self.patch_params["size"]):
                        raise ValueError("Preplanned sample size differs from the pipeline builder")
                    expanded.append(ref)
            members[partition] = tuple(expanded)
        return SplitManifest(
            manifest.sources,
            members,
            {**manifest.config, "sample_pipeline": self.signature},
            manifest.source_overlap_checked,
        )

    def validate_split(self, manifest):
        uses = any(t.uses_gather_context() for t in self.transforms[: self.patch_index])
        validate_statistical_isolation(manifest, uses_gather_statistics=uses)

    def uses_epoch(self, stage):
        return any(
            stage in step["stages"] and transform.uses_epoch(stage)
            for step, transform in zip(self.steps, self.transforms)
        )

    def _initial(self, record, stage, epoch):
        required_inputs = set(self.input_fields)
        required_inputs.update(
            t.params["observed_mask"]
            for step, t in zip(self.steps, self.transforms)
            if stage in step["stages"]
            and isinstance(t, NormalizeTransform)
            and "observed_mask" in t.params
        )
        fields = (
            record.fields
            if stage != "predict"
            else {
                name: record.fields[name]
                for name in sorted(required_inputs)
                if name in record.fields
            }
        )
        if stage == "predict" and required_inputs - set(fields):
            raise ValueError(
                "Prediction input dependency is missing; provide all explicitly mapped input fields"
            )
        if not fields:
            raise ValueError(
                "Prediction requires the declared input field; no current labels may substitute for it"
            )
        if any(array.dtype.kind not in "biuf" for array in fields.values()):
            raise ValueError(
                "Current waveform processing requires real numeric fields; add an explicit complex layout adapter"
            )
        shape = next(iter(fields.values())).shape
        if len(shape) != 2 or any(a.shape != shape for a in fields.values()):
            raise ValueError("Current sample pipeline expects aligned trace/time fields")
        return ProcessingView(
            {k: np.array(v, copy=True) for k, v in fields.items()},
            {} if stage == "predict" else {k: v.copy() for k, v in record.validity.items()},
            record,
            np.ones(shape, dtype=bool),
            domains={name: () for name in fields},
            epoch=epoch,
        )

    def _fit_epoch(self, stop):
        return (
            0
            if any(
                "train" in step["stages"] and transform.uses_epoch("train")
                for step, transform in zip(self.steps[:stop], self.transforms[:stop])
            )
            else None
        )

    def _segment(self, view, start, stop, stage, states):
        for i in range(start, stop):
            step = self.steps[i]
            transform = self.transforms[i]
            if stage not in step["stages"]:
                continue
            state = states.get(step["id"])
            if (
                isinstance(transform, NormalizeTransform)
                and transform.params["scope"] == "global"
                and state is not None
            ):
                prefix = sha256(json_text(self.steps[:i]).encode()).hexdigest()
                if state.population.get("prefix_identity") != prefix:
                    raise ValueError(
                        "Fitted state belongs to a different preceding pipeline; use its bound configuration"
                    )
                expected_epoch = self._fit_epoch(i)
                saved_epoch = state.population.get("fit_epoch")
                if saved_epoch != expected_epoch or (
                    expected_epoch is not None and type(saved_epoch) is not int
                ):
                    raise ValueError(
                        "Global state has a missing or incompatible fit_epoch; "
                        "fit per_epoch training inputs at epoch 0 and reuse that checkpoint-bound state"
                    )
            transform.apply(view, pipeline=self, step=step, stage=stage, state=state)
            # Prediction also needs the inverse chain for absent supervision fields.
            for name in transform.params.get("apply_to", []):
                view.domains[name] = (*view.domains.get(name, ()), step["id"])
            if isinstance(transform, NormalizeTransform):
                saved = view.states[step["id"]]
                view.states[step["id"]] = replace(
                    saved,
                    population={**saved.population, "view": "patch" if view.ref else "gather"},
                )
        return view

    def prepare_gather(self, record, *, stage, states=None, stop=None, epoch=None):
        if epoch is not None and (
            isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0
        ):
            raise ValueError("epoch must be a nonnegative integer or None")
        if stage not in STAGES:
            raise ValueError("Unknown pipeline stage")
        return self._segment(
            self._initial(record, stage, epoch),
            0,
            self.patch_index if stop is None else stop,
            stage,
            states or {},
        )

    def prepare_test_gather(self, record, *, states=None):
        """Prepare fixed observations once and retain their original-amplitude fields."""
        view = self._initial(record, "test", None)
        original = None
        for i, (step, transform) in enumerate(zip(self.steps, self.transforms)):
            if "test" not in step["stages"]:
                continue
            if isinstance(transform, (NoiseTransform, TraceMaskTransform)):
                if i > self.patch_index:
                    raise ValueError(
                        "Synthetic testing needs gather observations; move degradation before patchify"
                    )
                if view.domains.get(transform.params["source"], ()) or original is not None:
                    raise ValueError(
                        "Synthetic test observations must precede amplitude transforms; use an original-amplitude construction pipeline"
                    )
            if i == self.patch_index:
                break
            if self.input_field in transform.params.get("apply_to", []) and original is None:
                original = {
                    name: value.copy()
                    for name, value in view.fields.items()
                    if name == self.input_field or name in self.observation_fields
                }
            self._segment(view, i, i + 1, "test", states or {})
        # Inspect the suffix too: no independent patch noise can represent a raw gather.
        if any(
            isinstance(t, (NoiseTransform, TraceMaskTransform)) and "test" in s["stages"]
            for s, t in zip(
                self.steps[self.patch_index + 1 :], self.transforms[self.patch_index + 1 :]
            )
        ):
            raise ValueError(
                "Synthetic testing needs gather observations; move degradation before patchify"
            )
        if original is None:
            original = {
                name: value.copy()
                for name, value in view.fields.items()
                if name == self.input_field or name in self.observation_fields
            }
        if self.input_field not in original:
            raise ValueError("Synthetic testing did not construct the declared input")
        return view, original

    def prepare_sample(self, view, ref, *, stage, states=None, stop=None):
        if view.record.key != ref.key:
            raise ValueError("Sample source differs from its prepared gather")
        fields = {}
        structural = None
        for name, array in view.fields.items():
            fields[name], structural = extract_patch(array, ref)
        validity = {name: extract_patch(mask, ref)[0] for name, mask in view.validity.items()}
        sample = ProcessingView(
            fields,
            validity,
            view.record,
            structural,
            dict(view.states),
            ref,
            view.irreversible,
            dict(view.domains),
            view.epoch,
        )
        return self._segment(
            sample,
            self.patch_index + 1,
            len(self.steps) if stop is None else stop,
            stage,
            states or {},
        )

    def fit(self, manifest, store):
        self.validate_split(manifest)
        expanded = self.expand_manifest(manifest)
        states = {}
        for i, transform in enumerate(self.transforms):
            if (
                not isinstance(transform, NormalizeTransform)
                or transform.params["scope"] != "global"
            ):
                continue
            if "train" not in self.steps[i]["stages"]:
                raise ValueError("Global state requires an executing training fit step")
            fit_epoch = self._fit_epoch(i)
            after = i > self.patch_index
            population = expanded if after else manifest

            def read(ref):
                record = store.read(ref.key)
                view = self.prepare_gather(
                    record,
                    stage="train",
                    states=states,
                    stop=None if after else i,
                    epoch=fit_epoch,
                )
                if after:
                    view = self.prepare_sample(view, ref, stage="train", states=states, stop=i)
                else:
                    values = view.fields[transform.params["state_source"]]
                    selection = np.s_[
                        ref.trace_start : ref.trace_stop, ref.time_start : ref.time_stop
                    ]
                    return values[selection], transform.fit_validity(view)[selection]
                return view.fields[transform.params["state_source"]], transform.fit_validity(view)

            prefix = sha256(json_text(self.steps[:i]).encode()).hexdigest()
            fitted = transform.normalizer.fit_training(population, read, prefix_identity=prefix)
            if fit_epoch is not None:
                fitted = replace(fitted, population={**fitted.population, "fit_epoch": fit_epoch})
            states[self.steps[i]["id"]] = fitted
        return states

    def restore(self, prediction, view, *, field, kind="signal"):
        """Restore a single real patch before overlap fusion."""
        if view.ref is None:
            raise ValueError("Restoration requires sample-specific state")
        h, w = view.real_shape
        array = np.asarray(prediction)
        if array.shape != view.ref.patch_shape:
            raise ValueError("Model output shape differs from the patch reference")
        result = array[:h, :w]
        chain = view.domains.get(field, ())
        for step, transform in zip(reversed(self.steps), reversed(self.transforms)):
            if step["id"] in chain and field in transform.params.get("apply_to", []):
                state = view.states.get(step["id"])
                if state is None:
                    raise ValueError(f"{step['id']}: missing inverse state for {field!r}")
                result = transform.inverse(result, state, ref=view.ref, kind=kind)
        output = np.zeros(view.ref.patch_shape, dtype=result.dtype)
        output[:h, :w] = result
        return output
