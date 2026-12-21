"""Ordinary training lifecycle, explicit artifacts and strict bound checkpoints."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import os
from pathlib import Path
import random
import platform
import numpy as np
import tempfile
import torch
from torch.utils.data import DataLoader
import yaml
from ..config import resolve_config
from ..data.records import json_text
from ..data.split import split_dataset
from ..data.storage import GatherStore
from ..data.loading import GatherDataset, collate_samples
from ..data.selection import select_gathers
from ..models import build_model
from ..processing import Pipeline, NormalizationState
from .components import REGISTRY, required_inputs
from .supervised import run_epoch
from .checkpoints import checkpoint_due, validation_due, best_companion, snapshot_best, best_matches
from .monitor import monitor_epoch


@dataclass(frozen=True)
class RunResult:
    run_id: str
    output_dir: str
    status: str
    artifacts: dict
    execution: dict | None = None


def execution_context(device, *, history=None, **details):
    """Record active numeric settings without changing backend policy or experiment identity."""
    context = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "device": str(device),
        "num_threads": torch.get_num_threads(),
        "numpy_disabled_features": os.environ.get("NPY_DISABLE_CPU_FEATURES", ""),
        **details,
    }
    if device.type == "cuda":
        context.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
        )
    if history is not None:
        context["validation_epochs"] = [
            r["epoch"] + 1 for r in history if "validation" in r or "validation_reconstruction" in r
        ]
    return context


def atomic_save(path, value, *, binary=False):
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb" if binary else "w") as handle:
            if binary:
                torch.save(value, handle)
            elif isinstance(value, str):
                handle.write(value)
            else:
                handle.writelines(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def save_epoch(root, checkpoint, encoded_history):
    """Publish complete snapshots while serializing each finished history row only once."""
    history = checkpoint["history"]
    for row in history[len(encoded_history) :]:
        encoded_history.append((", " if encoded_history else "[") + json_text(row))
    atomic_save(root / "history.json", (*encoded_history, "]"))

    epoch = checkpoint["epoch"]
    params = checkpoint["config"]["trainer"]["params"]
    best = root / "best.pt"
    improved = checkpoint["best_epoch"] == epoch
    if improved:
        atomic_save(best, checkpoint, binary=True)
    if not checkpoint_due(epoch, params["epochs"], params):
        return None
    path = root / f"epoch_{epoch:04d}.pt"
    if improved:
        # Best is replaced atomically, so the epoch snapshot retains the original bytes.
        try:
            os.link(best, path)
        except OSError:
            atomic_save(path, checkpoint, binary=True)
    else:
        atomic_save(path, checkpoint, binary=True)
    if "checkpoint_interval" in params and checkpoint["best_epoch"] >= 0:
        snapshot_best(path, best)
    return path


def load_checkpoint(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "version",
        "config",
        "config_id",
        "model",
        "pipeline_states",
        "optimizer",
        "scheduler",
        "epoch",
        "torch_rng",
        "python_rng",
        "best_loss",
        "history",
        "split_identity",
        "best_epoch",
        "cuda_rng",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value["format"] != "seismic-next-checkpoint"
        or value["version"] != 1
    ):
        raise ValueError("Unsupported checkpoint container; use a documented strict translator")
    return value


def manifest_identity(manifest):
    raw = manifest.to_dict()
    raw["sources"] = [
        {k: v for k, v in asdict(ref).items() if k != "path"} for ref in manifest.sources
    ]
    return sha256(json_text(raw).encode()).hexdigest()


def train(config, *, runtime=None):
    resolved = resolve_config(config, runtime=runtime)
    cfg, rt = resolved.scientific, resolved.runtime
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError(
            "The run lifecycle currently supports single-process training; DDP loss reduction is separate from distributed runner support"
        )
    alias = cfg["data"]["source_alias"]
    if alias not in rt["sources"]:
        raise ValueError(f"Runtime sources must bind alias {alias!r}")
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA is unavailable; choose runtime device cpu or expose an allocated GPU"
        )
    torch.manual_seed(cfg["experiment"]["seed"])
    random.seed(cfg["experiment"]["seed"])
    pipeline = Pipeline(cfg["data_pipeline"], input_fields=required_inputs(cfg["model_input"]))
    selected = (
        select_gathers(rt["sources"][alias], cfg["data"]["selection"])
        if "selection" in cfg["data"]
        else None
    )
    samples = None
    if cfg["data"]["split"]["unit"] == "patch":
        samples = []
        with GatherStore(rt["sources"][alias]) as store:
            for key in selected.keys if selected else store.keys:
                info = selected.infos[key] if selected else store.describe(key)
                shapes = [
                    info["shapes"][name]
                    for name, spec in info["specs"].items()
                    if spec.axes == ("trace", "time")
                ]
                if not shapes:
                    raise ValueError("Patch split requires a trace/time waveform")
                samples.extend(pipeline.plan_patches(key, shapes[0]))
    manifest = split_dataset(
        selected or rt["sources"][alias], cfg["data"]["split"], samples=samples
    )
    pipeline.validate_split(manifest)
    expanded = pipeline.expand_manifest(manifest)
    identity = manifest_identity(manifest)
    root = Path(rt["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    datasets = []
    try:
        atomic_save(
            root / "resolved_config.yaml", yaml.safe_dump({**cfg, "runtime": rt}, sort_keys=False)
        )
        atomic_save(
            root / "run.log",
            "Protocol: user_experiment. No published new-library reproduction claim.\n",
        )
        manifest.save(root / "split_manifest.json")
        if selected is not None:
            atomic_save(root / "selection.json", json_text(selected.to_dict()))
        model = build_model(cfg["model"]).to(device)
        component, params = REGISTRY.resolve("optimizer", cfg["optimizer"])
        optimizer = component.implementation(model.parameters(), **params)
        component, params = REGISTRY.resolve("scheduler", cfg["scheduler"])
        scheduler = component.implementation(optimizer, **params)
        mapper = GatherDataset(
            manifest.sources,
            (),
            pipeline,
            stage="train",
            field_mapping=cfg["data"]["roles"],
            cache_bytes=0,
        )
        datasets.append(mapper)

        class MappedStore:
            def read(self, key):
                return mapper.read_record(key)

        start = 0
        best = float("inf")
        history = []
        best_epoch = -1
        parent = None
        if "resume" in rt:
            from ..compat.selected_unet import file_hash

            checkpoint = load_checkpoint(rt["resume"])
            parent = {
                "sha256": file_hash(rt["resume"]),
                "completed_epochs": checkpoint["epoch"] + 1,
            }
            bound_identity = resolve_config(
                checkpoint["config"], runtime={"output_dir": str(root)}
            ).config_id
            if checkpoint["config_id"] != bound_identity:
                raise ValueError("Resume checkpoint configuration identity is inconsistent")
            previous = deepcopy(checkpoint["config"])
            current = deepcopy(cfg)
            previous["trainer"]["params"].pop("epochs")
            current["trainer"]["params"].pop("epochs")
            previous["data"].pop("source_alias")
            current["data"].pop("source_alias")
            if previous != current or checkpoint["split_identity"] != identity:
                raise ValueError(
                    "Resume changes bound scientific parameters or data membership; restore them or start a new experiment"
                )
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(checkpoint["scheduler"])
            states = {
                k: NormalizationState.from_dict(v) for k, v in checkpoint["pipeline_states"].items()
            }
            start = checkpoint["epoch"] + 1
            best = checkpoint["best_loss"]
            history = checkpoint["history"]
            best_epoch = checkpoint["best_epoch"]
            torch.set_rng_state(checkpoint["torch_rng"])
            random.setstate(checkpoint["python_rng"])
            if device.type == "cuda":
                if checkpoint["cuda_rng"] is None:
                    raise ValueError("CUDA resume requires saved CUDA random states")
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        else:
            states = pipeline.fit(manifest, MappedStore())
        if start >= cfg["trainer"]["params"]["epochs"]:
            raise ValueError("Resume already reached the requested epoch target; increase epochs")
        dataset_options = {
            "states": states,
            "field_mapping": cfg["data"]["roles"],
            "cache_bytes": rt["cache_bytes"],
        }
        train_data = GatherDataset(
            manifest.sources, expanded.members["train"], pipeline, stage="train", **dataset_options
        )
        val_data = GatherDataset(
            manifest.sources,
            expanded.members["validation"],
            pipeline,
            stage="validation",
            **dataset_options,
        )
        datasets.extend([train_data, val_data])
        # Check declared existing target meaning. Constructed targets carry their
        # explicit pipeline semantics and are not inferred from numerical values.
        for part in ("train", "validation"):
            for key in dict.fromkeys(s.key for s in manifest.members[part]):
                record = mapper.read_record(key)
                if (
                    "target" in record.specs
                    and record.specs["target"].meaning != cfg["task"]["target_meaning"]
                ):
                    raise ValueError(
                        f"Declared target meaning disagrees with stored FieldSpec in {part} "
                        f"at {key}; correct role mapping or task semantics"
                    )
        best_path = None
        if "resume" in rt and "checkpoint_interval" in cfg["trainer"]["params"] and best_epoch >= 0:
            companion = best_companion(rt["resume"], checkpoint)
            if not companion.is_file():
                raise ValueError(
                    "Resume requires the matching .best.pt companion; retain checkpoint companions"
                )
            prior_best = load_checkpoint(companion)
            if not best_matches(prior_best, checkpoint):
                raise ValueError("Best companion does not match the resumed checkpoint")
            atomic_save(root / "best.pt", prior_best, binary=True)
            best_path = str(root / "best.pt")
        encoded_history = []
        for epoch in range(start, cfg["trainer"]["params"]["epochs"]):
            if pipeline.uses_epoch("train"):
                train_data.set_epoch(epoch)
            generator = torch.Generator().manual_seed(cfg["experiment"]["seed"] + epoch)
            shared = {
                "batch_size": cfg["trainer"]["params"]["batch_size"],
                "num_workers": rt["num_workers"],
                "collate_fn": collate_samples,
                "generator": generator,
            }
            train_loader = DataLoader(
                train_data, shuffle=cfg["trainer"]["params"]["shuffle"], **shared
            )
            val_loader = DataLoader(val_data, shuffle=False, **shared)
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            train_metrics = run_epoch(
                model,
                train_loader,
                cfg,
                device,
                optimizer=optimizer,
                limit=cfg["trainer"]["params"]["max_train_batches"],
            )
            val_metrics = None
            if validation_due(epoch, cfg["trainer"]["params"]["epochs"], cfg["trainer"]["params"]):
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    cfg,
                    device,
                    limit=cfg["trainer"]["params"]["max_validation_batches"],
                )
            if scheduler is not None:
                scheduler.step()
            history.append(
                {
                    "epoch": epoch,
                    "train": train_metrics,
                    **({"validation": val_metrics} if val_metrics is not None else {}),
                    "learning_rates": learning_rates,
                }
            )
            monitor_epoch(
                model,
                {"train": train_data, "validation": val_data},
                cfg,
                device,
                epoch,
                root,
                history,
            )
            improved = val_metrics is not None and val_metrics["loss"] < best
            if improved:
                best = val_metrics["loss"]
                best_epoch = epoch
            checkpoint = {
                "format": "seismic-next-checkpoint",
                "version": 1,
                "config": cfg,
                "config_id": resolved.config_id,
                "model": model.state_dict(),
                "pipeline_states": {k: v.to_dict() for k, v in states.items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "epoch": epoch,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "best_loss": best,
                "history": history,
                "split_identity": identity,
                "best_epoch": best_epoch,
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }
            path = save_epoch(root, checkpoint, encoded_history)
            if improved:
                best_path = str(root / "best.pt")
        if best_path is None:
            # The retained best weight may precede a resumed slice; explicitly
            # preserve its reference instead of labelling the last weight best.
            previous_path = Path(rt["resume"]).resolve().parent / f"epoch_{best_epoch:04d}.pt"
            if not previous_path.is_file():
                raise ValueError(
                    "Prior best epoch checkpoint is unavailable; retain epoch artifacts for resume"
                )
            previous_best = load_checkpoint(previous_path)
            if (
                previous_best["epoch"] != best_epoch
                or previous_best["best_loss"] != best
                or previous_best["split_identity"] != identity
            ):
                raise ValueError(
                    "Prior best artifact does not match the resumed checkpoint's recorded best epoch"
                )
            atomic_save(root / "best.pt", previous_best, binary=True)
            best_path = str(root / "best.pt")
        run_id = sha256(
            json_text(
                [resolved.config_id, identity, {k: v.to_dict() for k, v in states.items()}]
            ).encode()
        ).hexdigest()
        artifacts = {
            "checkpoint": best_path,
            "last_checkpoint": str(path),
            "history": str(root / "history.json"),
            "split_manifest": str(root / "split_manifest.json"),
            "metrics": "network_domain_validation_loss",
        }
        if selected is not None:
            artifacts["selection"] = str(root / "selection.json")
        result = RunResult(
            run_id,
            str(root),
            "success",
            artifacts,
            execution=execution_context(
                device, history=history, parent=parent, input_fields=list(pipeline.input_fields)
            ),
        )
        atomic_save(root / "artifacts.json", json_text(asdict(result)))
        return result
    except BaseException as error:
        atomic_save(root / "artifacts.json", json_text({"status": "failed", "error": str(error)}))
        raise
    finally:
        for dataset in datasets:
            dataset.close()
