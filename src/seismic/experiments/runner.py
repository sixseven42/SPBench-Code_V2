"""Sequential API orchestration with durable attempts and verified success receipts.

Workspace locking/publication follows the legacy scripts/_sweep/workspace.py and
artifacts.py design at 2a8525b; no legacy task dispatcher or subprocess runner is used.
"""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import traceback
from ..compat.selected_unet import file_hash
from ..data.records import json_text
from ..training.runner import atomic_save
from .plan import resolve_batch, file_signature


@dataclass(frozen=True)
class BatchResult:
    batch_id: str
    output_dir: str
    status: str
    jobs: dict
    artifacts: dict


def _now():
    return datetime.now(timezone.utc).isoformat()


def _save(path, value):
    atomic_save(path, json_text(value))
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _workspace_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".batch.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Batch workspace is already active; wait for its owner to finish"
            ) from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Batch output inventories do not accept symlinks")
        if path.is_file() and not path.name.endswith((".lock", ".tmp")):
            files[str(path.relative_to(root))] = file_hash(path)
    return files


def _verify(attempt, batch_id, job_id):
    path = attempt / "completed.json"
    receipt = json.loads(path.read_text())
    if (
        receipt.get("format") != "seismic-next-batch-completion"
        or receipt.get("schema_version") != 1
    ):
        raise ValueError("Unsupported batch completion schema")
    if receipt.get("batch_id") != batch_id or receipt.get("job_id") != job_id:
        raise ValueError("Completed receipt belongs to another batch or job")
    if receipt.get("files") != _inventory(attempt / "run") or not receipt.get("files"):
        raise ValueError(
            f"Completed artifacts changed or disappeared: {attempt}; restore them or use a new workspace"
        )
    if receipt.get("request_sha256") != file_hash(attempt / "request.json"):
        raise ValueError("Completed request identity changed")
    result = receipt["result"]
    if result != json.loads((attempt / "run" / "artifacts.json").read_text()):
        raise ValueError("Completed result differs from the single-run receipt")
    if result.get("status") != "success" or result.get("output_dir") != str(attempt / "run"):
        raise ValueError("Completed result has an invalid status or output directory")
    return result


def _publish_success(attempt, result, batch_id, job_id, action):
    value = asdict(result)
    if value["status"] != "success" or value["output_dir"] != str(attempt / "run"):
        raise ValueError("Single-run API did not return a successful result for this attempt")
    if value != json.loads((attempt / "run" / "artifacts.json").read_text()):
        raise ValueError("Single-run result and persisted artifacts differ")
    required = (
        ["checkpoint", "last_checkpoint", "split_manifest", "history"]
        if action == "train"
        else ["predictions"]
    )
    for name in required:
        path = Path(value["artifacts"].get(name, "")).resolve()
        if not path.is_file() or attempt / "run" not in path.parents:
            raise ValueError(f"Single-run API omitted required local artifact {name}")
    _save(
        attempt / "completed.json",
        {
            "format": "seismic-next-batch-completion",
            "schema_version": 1,
            "batch_id": batch_id,
            "job_id": job_id,
            "result": value,
            "request_sha256": file_hash(attempt / "request.json"),
            "files": _inventory(attempt / "run"),
        },
    )
    return value


def _invoke(job, runtime, params):
    from .. import api

    if job["name"] == "train":
        if "resume" in params:
            runtime["resume"] = params["resume"]
        return api.train(params["config"], runtime=runtime)
    if job["name"] == "predict":
        return api.predict(
            params["checkpoint"],
            runtime["sources"][params["source_alias"]],
            compatibility=params.get("compatibility"),
            runtime=runtime,
        )
    return api.evaluate_test(
        params["checkpoint"],
        preparation=params["preparation"],
        manifest=params.get("manifest"),
        source=runtime["sources"][params["source_alias"]] if "source_alias" in params else None,
        runtime=runtime,
    )


def run_batch(config, *, runtime, retry_failed=False):
    """Run an ordered batch or resume its exact plan; failed retries are explicit."""
    if type(retry_failed) is not bool:
        raise ValueError("retry_failed must be a boolean")
    resolved = resolve_batch(config, runtime)
    plan, batch_id = resolved["plan"], resolved["batch_id"]
    root = Path(resolved["output_dir"])
    with _workspace_lock(root):
        snapshot = {"batch_id": batch_id, "plan": plan}
        plan_path, state_path = root / "plan.json", root / "state.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != snapshot:
                raise ValueError("Batch plan, runtime or input bytes changed; use a new workspace")
        else:
            if any(p.name != ".batch.lock" for p in root.iterdir()):
                raise ValueError("Batch workspace is not empty and has no matching plan")
            _save(plan_path, snapshot)
        ids = [j["id"] for j in plan["jobs"]]
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if (
                state.get("format") != "seismic-next-batch-state"
                or state.get("schema_version") != 1
            ):
                raise ValueError("Unsupported batch state schema")
            if state.get("batch_id") != batch_id or set(state.get("jobs", {})) != set(ids):
                raise ValueError("Batch state identity or job population differs")
        else:
            if (root / "jobs").exists():
                raise ValueError("Batch state is missing despite existing attempts")
            state = {
                "format": "seismic-next-batch-state",
                "schema_version": 1,
                "batch_id": batch_id,
                "jobs": {i: {"status": "pending", "attempts": []} for i in ids},
            }
            _save(state_path, state)

        def save():
            state["updated_at"] = _now()
            _save(state_path, state)

        def check_inputs():
            for path, signature in resolved["input_signatures"].items():
                if file_signature(path) != signature:
                    raise ValueError(
                        f"Batch input changed during execution: {path}; start a new workspace"
                    )

        # Verify every success before scheduling any additional work. A crash after
        # durable completion but before state publication is recovered here.
        completed = {}
        for job in plan["jobs"]:
            item = state["jobs"][job["id"]]
            attempts = item.get("attempts")
            if not isinstance(attempts, list) or item.get("status") not in {
                "pending",
                "running",
                "interrupted",
                "failed",
                "blocked",
                "success",
            }:
                raise ValueError("Malformed batch job state")
            if not attempts:
                if item["status"] in {"running", "success", "failed", "interrupted"}:
                    raise ValueError("Batch state has a terminal/running job without an attempt")
                continue
            attempt = root / "jobs" / job["id"] / f"attempt-{len(attempts):04d}"
            if (attempt / "completed.json").exists():
                completed[job["id"]] = _verify(attempt, batch_id, job["id"])
                item["status"] = attempts[-1]["status"] = "success"
            elif item["status"] == "success":
                raise ValueError("Successful batch job is missing its completed receipt")
            elif item["status"] == "running":
                item["status"] = attempts[-1]["status"] = "interrupted"
                attempts[-1]["error"] = (
                    "Previous process ended before publishing a completed receipt"
                )
        check_inputs()
        save()
        for job in plan["jobs"]:
            job_id = job["id"]
            item = state["jobs"][job_id]
            if job_id in completed:
                continue
            dependencies = {
                ref["job"]
                for key, ref in job["params"].items()
                if key in {"checkpoint", "manifest", "resume"} and "job" in ref
            }
            missing = sorted(dependencies - completed.keys())
            if missing:
                item["status"], item["blocked_by"] = "blocked", missing
                save()
                continue
            if item["status"] == "failed" and not retry_failed:
                if plan["on_failure"] == "stop":
                    break
                continue
            check_inputs()
            verified = {}
            for dependency in dependencies:
                prior = state["jobs"][dependency]
                previous = root / "jobs" / dependency / f"attempt-{len(prior['attempts']):04d}"
                verified[dependency] = _verify(previous, batch_id, dependency)
            params = dict(job["params"])
            for key in ("checkpoint", "manifest", "resume"):
                if key in params:
                    ref = params[key]
                    params[key] = (
                        ref["path"]
                        if "path" in ref
                        else verified[ref["job"]]["artifacts"][ref["artifact"]]
                    )
            attempt = root / "jobs" / job_id / f"attempt-{len(item['attempts']) + 1:04d}"
            rt = {**job["runtime"], "output_dir": str(attempt / "run")}
            entry = {
                "status": "running",
                "started_at": _now(),
                "output_dir": str(attempt / "run"),
                "log": str(attempt / "execution.log"),
            }
            item["attempts"].append(entry)
            item.pop("blocked_by", None)
            item["status"] = "running"
            save()
            created = False
            try:
                attempt.mkdir(parents=True, exist_ok=False)
                created = True
                _save(
                    attempt / "request.json",
                    {
                        "job": job_id,
                        "name": job["name"],
                        "params": params,
                        "runtime": rt,
                    },
                )
                with (
                    (attempt / "execution.log").open("w") as log,
                    redirect_stdout(log),
                    redirect_stderr(log),
                ):
                    result = _invoke(job, dict(rt), params)
                check_inputs()
                completed[job_id] = _publish_success(attempt, result, batch_id, job_id, job["name"])
                item["status"] = entry["status"] = "success"
            except BaseException as error:
                if created:
                    with (attempt / "execution.log").open("a") as log:
                        traceback.print_exc(file=log)
                interrupted = not isinstance(error, Exception)
                item["status"] = entry["status"] = "interrupted" if interrupted else "failed"
                entry["error"] = f"{type(error).__name__}: {error}"
                if interrupted:
                    entry["finished_at"] = _now()
                    save()
                    raise
            entry["finished_at"] = _now()
            save()
            if item["status"] == "failed" and plan["on_failure"] == "stop":
                break
        states = {i: v["status"] for i, v in state["jobs"].items()}
        status = "success" if all(s == "success" for s in states.values()) else "incomplete"
        result = BatchResult(
            batch_id, str(root), status, states, {"plan": str(plan_path), "state": str(state_path)}
        )
        _save(root / "batch_result.json", asdict(result))
        return result
