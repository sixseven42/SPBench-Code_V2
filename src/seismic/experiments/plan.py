"""Freeze readable plans, resolved experiments and used input byte identities."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import yaml
from ..core import resolve_parameters
from ..config.resolver import resolve_config
from ..compat import resolve_replay
from ..compat.selected_unet import file_hash
from ..data.records import json_text
from ..data.split import load_manifest
from .schema import BATCH_SCHEMA, BATCH_RUNTIME_SCHEMA, PROFILE_SCHEMA, ACTION_SCHEMAS


def _load(value):
    if isinstance(value, (str, Path)):
        path = Path(value).resolve()
        return yaml.safe_load(path.read_text()), path.parent
    return deepcopy(value), Path.cwd()


def _path(value, base):
    path = Path(value).expanduser()
    return str((base / path).resolve() if not path.is_absolute() else path.resolve())


def file_signature(path):
    try:
        st = Path(path).stat()
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def resolve_batch(config, runtime):
    """Resolve and fingerprint used files once; never execute jobs or create outputs."""
    value, base = _load(config)
    machine, rt_base = _load(runtime)
    plan = resolve_parameters(BATCH_SCHEMA, value, location="batch")
    rt = resolve_parameters(BATCH_RUNTIME_SCHEMA, machine, location="batch.runtime")
    rt["output_dir"] = _path(rt["output_dir"], rt_base)
    for name, profile in rt["profiles"].items():
        profile = resolve_parameters(PROFILE_SCHEMA, profile, location=f"profiles.{name}")
        for alias, paths in profile["sources"].items():
            if isinstance(paths, str):
                profile["sources"][alias] = _path(paths, rt_base)
            else:
                profile["sources"][alias] = [_path(p, rt_base) for p in paths]
        rt["profiles"][name] = profile
    rt["files"] = {k: _path(v, rt_base) for k, v in rt["files"].items()}
    files, jobs, previous = set(), [], {}
    output = Path(rt["output_dir"])

    def bind_paths(paths):
        for path in paths if isinstance(paths, list) else [paths]:
            if output == Path(path) or output in Path(path).parents:
                raise ValueError("External inputs must be outside the batch workspace")
            if not Path(path).is_file():
                raise ValueError(f"Batch input is not a file: {path}; repair its runtime binding")
            files.add(path)

    def reference(ref, expected):
        if "binding" in ref:
            name = ref["binding"]
            if name not in rt["files"]:
                raise ValueError(f"Unknown file binding {name}; add runtime.files.{name}")
            path = rt["files"][name]
            bind_paths(path)
            if expected == "manifest":
                for source in load_manifest(path).sources:
                    bind_paths(source.path)
            return {"path": path}
        prior = previous.get(ref["job"])
        if prior is None:
            raise ValueError("Job references must target an earlier unique job")
        allowed = (
            {"checkpoint", "last_checkpoint"} if expected == "checkpoint" else {"split_manifest"}
        )
        if prior["name"] != "train" or ref["artifact"] not in allowed:
            raise ValueError(f"Reference must select a train job's {sorted(allowed)}")
        return ref

    for job in plan["jobs"]:
        if job["id"] in previous:
            raise ValueError(f"Duplicate batch job id: {job['id']}")
        if job["profile"] not in rt["profiles"]:
            raise ValueError(f"Missing runtime profile: {job['profile']}")
        p = resolve_parameters(ACTION_SCHEMAS[job["name"]], job["params"], location=job["id"])
        profile = deepcopy(rt["profiles"][job["profile"]])
        sources = profile.pop("sources")
        profile["sources"] = {}
        if job["name"] == "test" and (("manifest" in p) == ("source_alias" in p)):
            raise ValueError("Test jobs require exactly one manifest or source_alias")
        if job["name"] == "train":
            cfg = yaml.safe_load(Path(_path(p["config"], base)).read_text())
            if "seed" in p:
                cfg["experiment"]["seed"] = p["seed"]
            resolved = resolve_config(
                cfg, runtime={**profile, "output_dir": str(output / "validation")}
            )
            p["config"] = resolved.scientific
            alias = p["config"]["data"]["source_alias"]
        else:
            alias = p.get("source_alias")
        if alias is not None:
            if alias not in sources:
                raise ValueError(f"Missing source alias {alias} in profile {job['profile']}")
            profile["sources"][alias] = sources[alias]
            bind_paths(sources[alias])
        for key in ("checkpoint", "manifest", "resume"):
            if key in p:
                p[key] = reference(p[key], "manifest" if key == "manifest" else "checkpoint")
        if "compatibility" in p:
            p["compatibility"] = resolve_replay(_path(p["compatibility"], base))
        frozen = {**job, "params": p, "runtime": profile}
        previous[job["id"]] = frozen
        jobs.append(frozen)
    for job in jobs:
        ref = job["params"].get("resume", {})
        if "path" in ref:
            from ..training.runner import load_checkpoint

            checkpoint = load_checkpoint(ref["path"])
            from ..training.checkpoints import best_companion

            companion = best_companion(ref["path"], checkpoint)
            files.add(str(companion))
    inputs, signatures = {}, {}
    for path in sorted(files):
        before = file_signature(path)
        inputs[path] = file_hash(path) if before is not None else None
        signatures[path] = file_signature(path)
        if before != signatures[path]:
            raise ValueError(f"Batch input changed while fingerprinting: {path}")
    resolved = {
        "format": plan["format"],
        "schema_version": 1,
        "on_failure": plan["on_failure"],
        "jobs": jobs,
        "inputs": inputs,
    }
    identity = sha256(json_text(resolved).encode()).hexdigest()
    return {
        "batch_id": identity,
        "plan": resolved,
        "output_dir": rt["output_dir"],
        "input_signatures": signatures,
    }
