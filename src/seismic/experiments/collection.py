"""Read-only experiment collection, with explicit metric adapters and evidence groups."""

from contextlib import contextmanager
import csv
import fcntl
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import yaml
import h5py

from ..core import resolve_parameters
from .collection_schema import COLLECTION_SCHEMA
from ._result_adapters import _describe, _ordinary, _historical


TEXT_FILES = (
    "artifacts.json",
    "resolved_config.yaml",
    "history.json",
    "metrics.json",
    "metrics_summary.json",
    "receipt.json",
    "comparison.json",
    "test_request.json",
    "test_observations.json",
    "split_manifest.json",
    "selection.json",
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _Snapshot:
    """Track only consumed metadata, without loading checkpoints or waveform arrays."""

    def __init__(self):
        self.files = {}
        self.values = {}

    def read(self, path):
        path = Path(path)
        if path in self.files:
            current = _signature(path) if path.exists() else None
            if current != self.files[path][0]:
                raise ValueError(f"Result changed during collection: {path}")
            return self.values[path]
        if not path.exists():
            self.files[path] = (None, None)
            self.values[path] = None
            return None
        before = _signature(path)
        data = path.read_bytes()
        if before != _signature(path):
            raise ValueError(f"Result changed while reading: {path}; collect after it finishes")
        self.files[path] = (before, sha256(data).hexdigest())
        value = yaml.safe_load(data) if path.suffix == ".yaml" else json.loads(data)
        self.values[path] = value
        return value

    def prediction_run(self, path):
        if not path.is_file():
            return {}
        before = _signature(path)
        with h5py.File(path, "r") as handle:
            value = json.loads(handle["run"][()])
        if before != _signature(path):
            raise ValueError(f"Prediction metadata changed: {path}")
        self.files[path] = (before, None)
        return value

    def check(self):
        for path, (signature, _) in self.files.items():
            current = _signature(path) if path.exists() else None
            if signature != current:
                raise ValueError(
                    f"Result changed during collection: {path}; retry after it finishes"
                )


def _empty(root):
    return {
        "directory": str(root),
        "run_id": None,
        "action": None,
        "task": None,
        "model": None,
        "seed": None,
        "target": None,
        "normalization": [],
        "loss": None,
        "sources": [],
        "status": "incomplete",
        "evaluation_status": "not_run",
        "comparison_status": "not_run",
        "protocol": None,
        "metrics": {},
        "counts": {},
        "training": None,
        "comparison_group": None,
        "comparison_identity": None,
        "comparability": "unknown",
        "issues": [],
        "paths": {},
        "evidence": {},
        "integrity": "metadata_snapshot",
        "batch": None,
    }


def _nonfinite(value, path="", reasons=None):
    """Preserve nonfinite semantics in valid JSON, including historical JSON NaN."""
    if reasons is None:
        reasons = {}
    if isinstance(value, dict):
        return {k: _nonfinite(v, f"{path}.{k}", reasons) for k, v in value.items()}
    if isinstance(value, list):
        return [_nonfinite(v, f"{path}[{i}]", reasons) for i, v in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        reasons[path] = "nan" if math.isnan(value) else ("+inf" if value > 0 else "-inf")
        return None
    return value


def _collect_run(root, snapshot, batch=None):
    row = _empty(root)
    row["batch"] = batch
    try:
        artifact = snapshot.read(root / "artifacts.json") or {}
        row.update(run_id=artifact.get("run_id"), status=artifact.get("status", "incomplete"))
        row["paths"]["artifacts.json"] = str(root / "artifacts.json")
        documents = {"artifacts.json": artifact}
        for name in TEXT_FILES[1:]:
            documents[name] = snapshot.read(root / name)
            if documents[name] is not None:
                row["paths"][name] = str(root / name)
        if not isinstance(artifact, dict):
            raise ValueError("artifacts.json must be an object")
        if documents["resolved_config.yaml"]:
            _describe(row, documents["resolved_config.yaml"])
        row.update(run_id=artifact.get("run_id"), status=artifact.get("status", "incomplete"))
        row["evidence"]["artifacts"] = artifact
        row["evidence"]["resolved_config"] = documents["resolved_config.yaml"]
        if artifact.get("error"):
            row["issues"].append(artifact["error"])
        if batch and batch["status"] != "success":
            row["status"] = batch["status"]
        if row["status"] != "success":
            row["evaluation_status"] = "not_run"
            if not artifact:
                row["issues"].append("No final single-run artifacts receipt")
            return row
        if not row["run_id"]:
            raise ValueError("Successful result has no run_id")
        if not documents["resolved_config.yaml"]:
            raise ValueError("Successful result is missing resolved_config.yaml")
        # Check artifact presence locally, permitting relocated result trees. The training
        # metrics marker is a domain label, not a filename.
        for key, value in artifact.get("artifacts", {}).items():
            if key in {"metrics_status", "metrics"} and value in {
                "available",
                "unavailable",
                "not_applicable",
                "network_domain_validation_loss",
            }:
                continue
            for filename in value if isinstance(value, list) else [value]:
                if isinstance(filename, str):
                    local = root / Path(filename).name
                    if not local.is_file():
                        raise ValueError(f"Declared artifact is missing: {local}")
                    row["paths"][key if not isinstance(value, list) else Path(filename).name] = str(
                        local
                    )
        cfg = documents["resolved_config.yaml"]
        if cfg.get("schema_version", 1) != 1 or cfg.get(
            "format", "seismic-next-experiment"
        ) not in {
            "seismic-next-experiment",
            "seismic-next-replay",
            "seismic-special-experiment",
            "seismic-special-ddpm-experiment",
            "seismic-special-ground-roll-ddpm-experiment",
        }:
            raise ValueError(
                f"Unsupported resolved result configuration version/format: "
                f"{cfg.get('format')!r} version {cfg.get('schema_version', 1)}"
            )
        if cfg.get("compatibility"):
            _historical(row, documents)
        else:
            _ordinary(row, documents)
            if row["action"] in {"predict", "test"}:
                saved_run = snapshot.prediction_run(root / "predictions.h5")
                if saved_run.get("run_id") != row["run_id"]:
                    raise ValueError("Prediction file belongs to another run")
                metrics = documents["metrics.json"]
                if metrics.get("run_id", row["run_id"]) != row["run_id"]:
                    raise ValueError("Metrics belong to another run")
                records = (saved_run, metrics, documents["test_request.json"] or {})
                hashes = {r["checkpoint_sha256"] for r in records if "checkpoint_sha256" in r}
                if len(hashes) > 1:
                    raise ValueError(
                        "Checkpoint differs between prediction, metrics or test request"
                    )
                if row["action"] == "predict":
                    row["sources"] = saved_run.get("sources", [])
                row["evidence"]["prediction_run"] = saved_run
        if any(
            v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)))
            for v in row["metrics"].values()
        ):
            raise ValueError("Metrics must be numeric or null")
        comparison = documents["comparison.json"]
        if comparison is not None:
            row["comparison_status"] = comparison.get("status", "unknown")
            row["evidence"]["comparison"] = comparison
        if batch:
            _verify_collected(root, snapshot, row)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, yaml.YAMLError) as error:
        row.update(
            integrity="invalid",
            comparability="unknown",
            comparison_group=None,
            comparison_identity=None,
            evaluation_status="invalid",
            metrics={},
            counts={},
            training=None,
        )
        row["issues"].append(str(error))
    return row


def _verify_collected(root, snapshot, row):
    batch = row["batch"]
    completion = snapshot.read(root.parent / "completed.json")
    snapshot.read(root.parent / "request.json")
    if (
        not completion
        or completion.get("format") != "seismic-next-batch-completion"
        or completion.get("schema_version") != 1
    ):
        raise ValueError("Missing or unsupported batch completion receipt")
    if (
        completion.get("batch_id") != batch["batch_id"]
        or completion.get("job_id") != batch["job_id"]
    ):
        raise ValueError("Batch completion belongs to another job")
    if completion.get("result") != row["evidence"]["artifacts"]:
        raise ValueError("Completion and single-run artifacts differ")
    if completion.get("request_sha256") != snapshot.files[root.parent / "request.json"][1]:
        raise ValueError("Batch request changed since completion")
    files = completion.get("files", {})
    if not files:
        raise ValueError("Batch completion has no artifact inventory")
    for filename in files:
        path = root / filename
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Batch inventory artifact missing or outside run: {filename}")
    for path, (_, digest) in snapshot.files.items():
        if path.parent == root and digest is not None and path.name != "comparison.json":
            if files.get(path.name) != digest:
                raise ValueError(f"Collected batch metadata changed: {path.name}")
    row["integrity"] = "collected_metadata_verified"


@contextmanager
def _batch_read_lock(root):
    path = root / ".batch.lock"
    if not path.exists():
        yield False
        return
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _batch_rows(root, snapshot):
    with _batch_read_lock(root) as locked:
        state = snapshot.read(root / "state.json")
        plan = snapshot.read(root / "plan.json")
        if (
            not state
            or state.get("format") != "seismic-next-batch-state"
            or state.get("schema_version") != 1
        ):
            raise ValueError(f"Unsupported or missing batch state: {root}")
        if (
            not plan
            or state.get("batch_id") != plan.get("batch_id")
            or _digest(plan["plan"]) != plan["batch_id"]
        ):
            raise ValueError(f"Batch state and plan identities differ: {root}")
        rows = []
        jobs = plan["plan"]["jobs"]
        if {j["id"] for j in jobs} != set(state["jobs"]) or len(jobs) != len(state["jobs"]):
            raise ValueError("Batch plan and state job sets differ")
        configs = {}
        for job in plan["plan"]["jobs"]:
            job_id = job["id"]
            if job["name"] == "train":
                configs[job_id] = job["params"]["config"]
            else:
                configs[job_id] = configs.get(job["params"].get("checkpoint", {}).get("job"), {})
            item = state["jobs"][job_id]
            attempts = item["attempts"]
            # One row per planned experiment, with all previous attempts retained as evidence.
            run = (
                root / "jobs" / job_id / f"attempt-{len(attempts):04d}" / "run"
                if attempts
                else root / "jobs" / job_id
            )
            batch = {
                "directory": str(root),
                "batch_id": plan["batch_id"],
                "job_id": job_id,
                "status": item["status"],
                "attempts": attempts,
                "blocked_by": item.get("blocked_by"),
            }
            if locked and attempts:
                row = _collect_run(run, snapshot, batch)
            else:
                row = _empty(run)
                row.update(status=item["status"], batch=batch)
                if not locked:
                    row["issues"].append("Batch active or lock unavailable; metrics deferred")
                    row["integrity"] = "deferred"
            if not row["model"] and configs[job_id]:
                _describe(row, configs[job_id])
            row["action"] = job["name"]
            if attempts:
                row["paths"]["log"] = str(run.parent / "execution.log")
                if attempts[-1].get("error"):
                    row["issues"].append(attempts[-1]["error"])
            rows.append(row)
        snapshot.check()
        return rows


def _single_row(root, snapshot):
    # Explicit batch child paths retain completion verification and writer exclusion.
    if root.name == "run" and len(root.parents) >= 4 and root.parents[2].name == "jobs":
        batch_root = root.parents[3]
        if (batch_root / "state.json").exists():
            with _batch_read_lock(batch_root) as locked:
                if not locked:
                    row = _empty(root)
                    row.update(integrity="deferred", status="unknown")
                    row["issues"].append("Batch active or lock unavailable; metrics deferred")
                    return row
                state = snapshot.read(batch_root / "state.json")
                job_id = root.parents[1].name
                item = state["jobs"][job_id]
                index = int(root.parent.name.removeprefix("attempt-")) - 1
                attempt = item["attempts"][index]
                batch = {
                    "directory": str(batch_root),
                    "batch_id": state["batch_id"],
                    "job_id": job_id,
                    "status": attempt["status"],
                    "attempts": item["attempts"],
                    "blocked_by": item.get("blocked_by"),
                }
                row = _collect_run(root, snapshot, batch)
                row["paths"]["log"] = str(root.parent / "execution.log")
                snapshot.check()
                return row
    return _collect_run(root, snapshot)


def _cell(value, *, spreadsheet=False):
    text = (
        ""
        if value is None
        else (str(value) if isinstance(value, (str, int, float)) else _json(value))
    )
    if spreadsheet and isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        text = "'" + text
    return text


def _tables(rows):
    base = [
        "directory",
        "action",
        "task",
        "model",
        "seed",
        "target",
        "normalization",
        "loss",
        "status",
        "evaluation_status",
        "comparison_status",
        "protocol",
        "comparability",
        "comparison_group",
        "integrity",
        "sources",
        "issues",
        "paths",
    ]
    metrics = sorted({k for r in rows for k in r["metrics"]})
    counts = sorted({k for r in rows for k in r["counts"]})
    fields = (
        base
        + ["metric." + k for k in metrics]
        + ["count." + k for k in counts]
        + ["training.last_train_loss", "training.last_validation_loss"]
    )
    table = []
    for row in rows:
        item = {k: row[k] for k in base}
        item.update({"metric." + k: v for k, v in row["metrics"].items()})
        item.update({"count." + k: v for k, v in row["counts"].items()})
        if row["training"] and row["training"]["epochs"]:
            last = row["training"]["epochs"][-1]
            for stage in ("train", "validation"):
                values = last.get(stage, {})
                if stage == "validation" and "validation_reconstruction" in last:
                    values = last["validation_reconstruction"]
                item[f"training.last_{stage}_loss"] = values.get("values", values).get("loss")
        table.append(item)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows({k: _cell(v, spreadsheet=True) for k, v in item.items()} for item in table)
    md = [
        "# 逐实验结果汇总",
        "",
        "训练损失与测试指标分开；空值不代表零。可比组仅依据已保存身份，不代表排名或效果验收。",
        "",
    ]
    headings = ["运行目录", "动作", "任务 / 模型", "seed", "运行 / 评价 / 对照", "可比组", "证据"]
    md.extend(
        ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    )

    def escape(v):
        return _cell(v).replace("|", "&#124;").replace("\n", "<br>")

    for r in rows:
        model = (r["model"] or {}).get("name")
        md.append(
            "| "
            + " | ".join(
                escape(v)
                for v in (
                    r["directory"],
                    r["action"],
                    f"{r['task']} / {model}",
                    r["seed"],
                    f"{r['status']} / {r['evaluation_status']} / {r['comparison_status']}",
                    r["comparison_group"] or r["comparability"],
                    r["integrity"],
                )
            )
            + " |"
        )
    for r in rows:
        md.extend(["", "## " + escape(r["directory"]), "", "| 测试指标 | 值 |", "| --- | --- |"])
        md.extend(
            "| " + escape(k) + " | " + (escape(v) if v is not None else "null") + " |"
            for k, v in r["metrics"].items()
        )
        for label, key in (
            ("监督目标", "target"),
            ("归一化", "normalization"),
            ("训练损失配置", "loss"),
            ("评价协议", "protocol"),
            ("来源", "sources"),
            ("评价数量", "counts"),
            ("训练记录（network 域）", "training"),
            ("提示", "issues"),
            ("产物路径", "paths"),
        ):
            md.extend(["", f"{label}：{escape(r[key])}"])
    return output.getvalue(), "\n".join(md) + "\n"


def collect_results(sources, *, output_dir):
    """Collect explicit batch/run directories into a new CSV/Markdown/JSON directory."""
    if isinstance(sources, (str, Path)):
        sources = [sources]
    params = resolve_parameters(
        COLLECTION_SCHEMA,
        {"sources": [str(p) for p in sources], "output_dir": str(output_dir)},
        location="collection",
    )
    roots = list(dict.fromkeys(Path(p).resolve() for p in params["sources"]))
    destination = Path(params["output_dir"]).resolve()
    if destination.exists():
        raise ValueError("Collection output already exists; choose a new output directory")
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Result directory does not exist: {root}")
        if destination.is_relative_to(root) or root.is_relative_to(destination):
            raise ValueError("Collection output must be outside all input result trees")
    snapshot = _Snapshot()
    rows = {}
    # Batch context wins deduplication, independent of input order.
    ordered = sorted(roots, key=lambda p: not (p / "state.json").exists())
    for root in ordered:
        if str(root) in rows:
            continue
        if (root / "state.json").exists():
            found = _batch_rows(root, snapshot)
        else:
            found = [_single_row(root, snapshot)]
        for row in found:
            rows.setdefault(row["directory"], row)
    snapshot.check()
    reasons = {}
    result = _nonfinite(
        {
            "format": "seismic-next-collection",
            "schema_version": 1,
            "sources": [str(p) for p in roots],
            "rows": list(rows.values()),
        },
        reasons=reasons,
    )
    result["nonfinite"] = reasons
    result["metadata_sha256"] = {
        str(p): digest for p, (_, digest) in snapshot.files.items() if digest
    }
    result["artifacts"] = {
        suffix: str(destination / ("results." + suffix)) for suffix in ("json", "csv", "md")
    }
    csv_text, markdown = _tables(result["rows"])
    # Never mutate inputs. A new directory prevents overwriting earlier collections.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "results.csv").write_text(csv_text, encoding="utf-8-sig")
    (destination / "results.md").write_text(markdown, encoding="utf-8")
    (destination / "results.json").write_text(_json(result) + "\n", encoding="utf-8")
    return result
