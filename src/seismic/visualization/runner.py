"""Discover saved checkpoints and supervise isolated gallery workers."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from ..config import resolve_config
from ..data.records import json_text
from .io import digest, locked, read, signature, write
from .sampling import select
from .schema import load, resolve


def training_binding(config, runtime):
    from ..data.split import load_manifest
    from ..training.runner import manifest_identity

    train = Path(runtime["train_dir"])
    scientific = load(train / "resolved_config.yaml")
    scientific.pop("runtime", None)
    resolved = resolve_config(scientific, runtime={"output_dir": runtime["output_dir"]})
    if resolved.scientific["trainer"]["name"] != "supervised":
        raise ValueError("Validation galleries currently support ordinary supervised training")
    manifest = load_manifest(train / "split_manifest.json", sources=runtime["sources"])
    select(manifest, config["sampling"]["params"], 1)
    binding = {
        "format": "seismic-next-gallery",
        "version": 1,
        "visualization": config,
        "config_id": resolved.config_id,
        "split_identity": manifest_identity(manifest),
        "sources": [
            {k: v for k, v in asdict(ref).items() if k != "path"} for ref in manifest.sources
        ],
        "device": runtime["device"],
        "num_threads": runtime["num_threads"],
        "mode": "single" if runtime["checkpoint"] else "periodic",
    }
    return binding, resolved.scientific["trainer"]["params"]["epochs"], manifest


def discover(train, total, config):
    expected = list(range(config["interval"], total + 1, config["interval"]))
    if config["include_final"] and total not in expected:
        expected.append(total)
    available = {}
    for path in train.glob("epoch_*.pt"):
        match = re.fullmatch(r"epoch_(\d+)\.pt", path.name)
        if match and int(match[1]) + 1 in expected:
            available[int(match[1]) + 1] = path.resolve()
    return expected, available


def completed_receipt(destination, identity):
    path = destination / "receipt.json"
    if not path.exists():
        return None
    receipt = read(path)
    if receipt.get("identity") != identity:
        raise ValueError(f"Gallery identity conflict: {destination}; use a new output directory")
    if receipt.get("status") == "completed":
        files = receipt.get("files", {})
        required = {
            "predictions.h5",
            "selection.json",
            "metrics.json",
            "resolved_config.json",
            "README.md",
        }
        if not required <= files.keys() or not receipt.get("figures"):
            raise ValueError(
                f"Incomplete completed receipt: {destination}; use a new output directory"
            )
        if not set(receipt["figures"]) <= files.keys():
            raise ValueError(f"Missing figure identities: {destination}")
        for name, expected in files.items():
            if (
                Path(name).name != name
                or not (destination / name).is_file()
                or digest(destination / name) != expected
            ):
                raise ValueError(
                    f"Completed artifact changed or missing: {destination / name}; preserve it and use a new output directory"
                )
    return receipt


def write_index(root, state):
    write(root / "status.json", state)
    lines = [
        "# 验证图集",
        "",
        f"状态：`{state['status']}`。训练状态：`{state['training_status']}`。",
        "",
        "只展示保存清单中的验证成员；少量选样指标不替代完整验证或测试。",
        "",
        "| 完成轮数 | 状态 | 图集或日志 |",
        "| --- | --- | --- |",
    ]
    for row in state["nodes"]:
        name = row["directory"]
        link = (
            f"[{name}]({name}/README.md)"
            if row["status"] == "completed"
            else f"[日志](logs/{name}.log)"
        )
        lines.append(f"| {row['completed_epochs']} | {row['status']} | {link} |")
    lines += [
        "",
        f"尚无周期权重的计划轮次：{state['missing_epochs']}。",
        "",
        "固定成员跨轮保持；随机成员按独立种子和轮次抽取，允许不同轮次重复。",
        "局部图由完整恢复结果裁剪。重复执行只复用身份和文件均完整的结果。",
        "",
    ]
    (root / "README.md").write_text("\n".join(lines))


def stop_workers(active):
    for process, handle, request in active.values():
        if process.poll() is None:
            process.terminate()
    for process, handle, request in active.values():
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        handle.close()
        destination = Path(request["destination"])
        destination.mkdir(exist_ok=True)
        receipt_path = destination / "receipt.json"
        receipt = read(receipt_path) if receipt_path.exists() else {"identity": request["identity"]}
        if receipt.get("status") != "completed":
            receipt.update(
                status="failed", error="Visualization supervisor stopped before completion"
            )
            write(receipt_path, receipt)


def visualize(config, *, runtime, watch=False, retry_failed=False):
    """Return status and per-checkpoint records; only a complete gallery is completed."""
    config, runtime = resolve(config, runtime)
    if watch and runtime["checkpoint"]:
        raise ValueError("Use either a single checkpoint or --watch, not both")
    root, train = Path(runtime["output_dir"]), Path(runtime["train_dir"])
    # Wait before creating output: a nested gallery must not create train_dir first.
    while not all((train / p).is_file() for p in ("resolved_config.yaml", "split_manifest.json")):
        if not watch:
            raise ValueError(
                "Training config/split not found; set train_dir to an initialized training directory"
            )
        artifact = train / "artifacts.json"
        if artifact.exists():
            raise ValueError(
                f"Training ended before initialization: {read(artifact).get('status')}"
            )
        time.sleep(runtime["poll_seconds"])
    with locked(root):
        return supervise(config, runtime, root, train, watch, retry_failed)


def supervise(config, runtime, root, train, watch, retry_failed):
    from ..training.runner import load_checkpoint

    state = {
        "status": "waiting",
        "training_status": "initializing",
        "nodes": [],
        "missing_epochs": [],
        "output_dir": str(root),
        "watch": watch,
    }
    active, rows, checked, digests = {}, {}, {}, {}
    initialized = False
    try:
        binding, total, manifest = training_binding(config, runtime)
        binding_path = root / "binding.json"
        if binding_path.exists():
            if read(binding_path) != binding:
                raise ValueError(
                    "Gallery configuration/training/source binding changed; use a new output directory"
                )
        else:
            if any(p.name != ".visualization.lock" for p in root.iterdir()):
                raise ValueError(
                    "Unrecognized nonempty output directory; choose a new gallery directory"
                )
            write(binding_path, binding)
        initialized = True
        (root / "requests").mkdir(exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        input_signatures = {
            str(train / p): signature(train / p)
            for p in ("resolved_config.yaml", "split_manifest.json")
        }
        source_signatures = {ref.path: signature(ref.path) for ref in manifest.sources}
        single = None
        if runtime["checkpoint"]:
            single = load_checkpoint(runtime["checkpoint"])["epoch"] + 1
        while True:
            for path, original in {**input_signatures, **source_signatures}.items():
                if signature(path) != original:
                    raise ValueError(f"Training inputs changed during visualization: {path}")
            artifact = train / "artifacts.json"
            state["training_status"] = (
                read(artifact)["status"] if artifact.exists() else "running_or_interrupted"
            )
            if single is None:
                expected, available = discover(train, total, config["checkpoints"])
            else:
                expected, available = [single], {single: Path(runtime["checkpoint"])}
            state["missing_epochs"] = sorted(set(expected) - available.keys())
            for epoch, checkpoint in sorted(available.items()):
                name = f"{'single_' if single is not None else ''}epoch_{epoch:04d}"
                stamp = signature(checkpoint)
                previous = digests.get(str(checkpoint))
                if previous is None or previous[0] != stamp:
                    fingerprint = digest(checkpoint)
                    if signature(checkpoint) != stamp:
                        raise ValueError(
                            f"Checkpoint changed while hashing: {checkpoint}; retry after it is stable"
                        )
                    digests[str(checkpoint)] = stamp, fingerprint
                fingerprint = digests[str(checkpoint)][1]
                identity = sha256(json_text([binding, epoch, fingerprint]).encode()).hexdigest()
                if name in checked:
                    if checked[name] != identity:
                        raise ValueError(
                            f"Checkpoint changed for an existing node: {checkpoint}; use a new output directory"
                        )
                    continue
                destination = root / name
                receipt = completed_receipt(destination, identity) if destination.exists() else None
                row = {
                    "completed_epochs": epoch,
                    "directory": name,
                    "checkpoint": str(checkpoint),
                    "status": "pending",
                    "reused": False,
                }
                if receipt and receipt["status"] == "completed":
                    row.update(status="completed", reused=True)
                elif destination.exists():
                    if retry_failed:
                        archive = root / "attempts"
                        archive.mkdir(exist_ok=True)
                        destination.rename(archive / (name + "_" + uuid.uuid4().hex))
                    else:
                        row.update(
                            status="failed",
                            error="Prior failed/incomplete node retained; inspect it and use --retry-failed",
                        )
                rows[name] = row
                checked[name] = identity
                request = {
                    "config": config,
                    "runtime": runtime,
                    "destination": str(destination),
                    "identity": identity,
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": fingerprint,
                    "checkpoint_signature": stamp,
                    "epoch": epoch,
                    "config_id": binding["config_id"],
                    "manifest": str(train / "split_manifest.json"),
                    "source_signatures": source_signatures,
                }
                if row["status"] == "pending":
                    write(root / "requests" / (name + ".json"), request)
            for name, (process, handle, request) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                handle.close()
                del active[name]
                destination = Path(request["destination"])
                receipt = (
                    completed_receipt(destination, request["identity"])
                    if destination.exists()
                    else None
                )
                if code == 0 and receipt and receipt["status"] == "completed":
                    rows[name]["status"] = "completed"
                else:
                    rows[name].update(
                        status="failed",
                        error=(receipt or {}).get(
                            "error", f"Worker exited {code}; inspect its log"
                        ),
                    )
                    destination.mkdir(exist_ok=True)
                    if not receipt or receipt.get("status") != "failed":
                        write(
                            destination / "receipt.json",
                            {
                                "status": "failed",
                                "identity": request["identity"],
                                "error": rows[name]["error"],
                            },
                        )
            for name, row in rows.items():
                if len(active) >= runtime["workers"]:
                    break
                if row["status"] != "pending":
                    continue
                request_path = root / "requests" / (name + ".json")
                handle = (root / "logs" / (name + ".log")).open("a")
                try:
                    process = subprocess.Popen(
                        [sys.executable, "-m", "seismic.visualization.worker", str(request_path)],
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                    )
                except BaseException:
                    handle.close()
                    raise
                active[name] = process, handle, read(request_path)
                row["status"] = "running"
            state["nodes"] = sorted(rows.values(), key=lambda r: r["completed_epochs"])
            busy = bool(active) or any(r["status"] == "pending" for r in rows.values())
            following = watch and state["training_status"] not in ("success", "failed")
            if busy or following:
                state["status"] = "following" if watch else "running"
            elif any(r["status"] == "failed" for r in rows.values()):
                state["status"] = "failed"
            elif state["missing_epochs"] or (
                single is None and state["training_status"] == "failed"
            ):
                state["status"] = "incomplete"
            else:
                state["status"] = "completed"
            write_index(root, state)
            if not busy and not following:
                return state
            time.sleep(min(runtime["poll_seconds"], 0.2) if busy else runtime["poll_seconds"])
    except BaseException as error:
        stop_workers(active)
        if initialized:
            for name in active:
                rows[name].update(status="failed", error="Supervisor stopped")
            state.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=repr(error),
                nodes=list(rows.values()),
            )
            write_index(root, state)
        raise
