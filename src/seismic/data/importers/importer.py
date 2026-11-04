"""Source organization, aligned pairing, provenance, and HDF5 publication."""

from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np
import yaml

from ..records import FieldSpec, GatherRecord, DatasetRef
from ..storage import write_dataset
from .arrays import ArraySource
from .segy import SegySource
from .schema import resolve_import
from .receiver_lines import receiver_line_groups


@dataclass(frozen=True)
class ImportResult:
    dataset: DatasetRef
    summary: dict


def content_hash(path):
    digest = sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _headers(config, primary):
    definitions = (
        config["headers"] + config["trace_order"] + config["organization"]["params"].get("keys", [])
    )
    if config["organization"]["name"] == "receiver_lines":
        definitions += [
            config["organization"]["params"][key]
            for key in ("shot_header", "line_header", "x_header", "y_header")
        ]
    unique = {}
    for item in definitions:
        if item["name"] in unique and unique[item["name"]] != item:
            raise ValueError(f"Conflicting definitions for header {item['name']}")
        unique[item["name"]] = item
    return {name: primary.header(item) for name, item in unique.items()}


def _organization(config, primary, headers):
    params = config["organization"]["params"]
    if config["organization"]["name"] == "fixed_traces":
        n = params["traces_per_gather"]
        return (
            np.arange(i * n, (i + 1) * n, dtype=np.int64) for i in range(primary.count // n)
        ), primary.count % n
    if config["organization"]["name"] == "receiver_lines":
        return receiver_line_groups(headers, params), 0
    columns = [headers[k["name"]] for k in params["keys"]]
    order = np.lexsort(tuple(columns[::-1]))
    boundaries = np.zeros(primary.count, dtype=bool)
    boundaries[0] = True
    for column in columns:
        boundaries[1:] |= column[order[1:]] != column[order[:-1]]
    starts = np.flatnonzero(boundaries)
    stops = np.r_[starts[1:], primary.count]
    return (order[a:b] for a, b in zip(starts, stops)), 0


def import_data(config, *, runtime=None):
    """Import a mapping or YAML file; paths in YAML are relative to its directory."""
    base = Path.cwd()
    if isinstance(config, (str, Path)):
        base = Path(config).resolve().parent
        with open(config, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    config = resolve_import(config)
    if runtime is not None:
        if not isinstance(runtime, dict) or set(runtime) - {"output", "sources"}:
            raise ValueError("Import runtime accepts only output and sources path overrides")
        if "output" in runtime:
            config["output"] = str(runtime["output"])
        for name, path in runtime.get("sources", {}).items():
            if name not in config["sources"]:
                raise ValueError(f"Runtime source {name!r} is not declared")
            config["sources"][name]["path"] = str(Path(path).resolve())
    for source in config["sources"].values():
        source["path"] = str((base / source["path"]).resolve())
    config["output"] = str((base / config["output"]).resolve())
    if Path(config["output"]).exists():
        raise FileExistsError(f"Output exists: {config['output']}; choose a new path")
    snapshots = {}
    hashes = {}
    for source in config["sources"].values():
        path = source["path"]
        if path not in hashes:
            stat = Path(path).stat()
            snapshots[path] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            hashes[path] = content_hash(path)
    with ExitStack() as stack:
        sources = {}
        for name, spec in config["sources"].items():
            source = (
                SegySource(spec["path"], spec.get("endian", config["endian"]))
                if spec["format"] == "segy"
                else ArraySource(spec["path"], key=spec.get("key"))
            )
            stack.callback(source.close)
            sources[name] = source
        primary = sources[config["primary_source"]]
        is_segy = isinstance(primary, SegySource)
        headers, geometry, sampling_headers = {}, {}, {}
        if is_segy:
            for source in sources.values():
                if source.count != primary.count or source.ns != primary.ns:
                    raise ValueError(
                        "Paired SEG-Y sources must have equal trace/sample counts and position-aligned traces"
                    )
                if source.dt and primary.dt and source.dt != primary.dt:
                    raise ValueError("Paired SEG-Y sampling intervals disagree")
            for name, source in sources.items():
                if source is primary:
                    continue
                for byte, dtype, default_primary, default_source in (
                    (117, "uint16", primary.dt, source.dt),
                    (109, "int16", 0, 0),
                ):
                    a = primary.header({"byte": byte, "dtype": dtype})
                    b = source.header({"byte": byte, "dtype": dtype})
                    if byte == 117:
                        a = np.where(a == 0, default_primary, a)
                        b = np.where(b == 0, default_source, b)
                        mismatch = (a > 0) & (b > 0) & (a != b)
                    else:
                        mismatch = a != b
                    if np.any(mismatch):
                        raise ValueError(
                            f"Paired SEG-Y source {name!r} has a different time grid at trace {int(np.flatnonzero(mismatch)[0])}; align sources before import"
                        )
            headers = _headers(config, primary)
            groups, discarded = _organization(config, primary, headers)
            sampling_headers = {
                "dt_seconds": primary.header({"byte": 117, "dtype": "uint16"}).astype(float) / 1e6,
                "t0_seconds": primary.header({"byte": 109, "dtype": "int16"}).astype(float) / 1000,
            }
            if config["geometry"]:
                scalar = primary.header({"byte": 71, "dtype": "int16"}).astype(float)
                factor = np.ones_like(scalar)
                factor[scalar > 0] = scalar[scalar > 0]
                factor[scalar < 0] = 1 / np.abs(scalar[scalar < 0])
                for name, byte in [
                    ("source_x", 73),
                    ("source_y", 77),
                    ("receiver_x", 81),
                    ("receiver_y", 85),
                ]:
                    geometry[name] = primary.header({"byte": byte, "dtype": "int32"}) * factor
                units = primary.header({"byte": 89, "dtype": "uint16"})
                if "coordinate_units" in headers and not np.array_equal(
                    headers["coordinate_units"], units
                ):
                    raise ValueError(
                        "Custom coordinate_units header conflicts with standard geometry units"
                    )
                headers["coordinate_units"] = units
        else:
            for source in sources.values():
                if source.shape != primary.shape:
                    raise ValueError(
                        "Paired array sources must have identical canonical gather/trace/time shapes"
                    )
            groups = (np.arange(primary.shape[1], dtype=np.int64) for _ in range(primary.shape[0]))
            discarded = 0
        summary = {
            "discarded_traces": discarded,
            "source_traces": primary.count if is_segy else primary.shape[0] * primary.shape[1],
            "retained_traces": primary.count - discarded
            if is_segy
            else primary.shape[0] * primary.shape[1],
            "source_hashes": hashes,
            "endian": {
                name: source.endian
                for name, source in sources.items()
                if isinstance(source, SegySource)
            },
            "metadata_conflicts": [],
        }
        specs = {
            name: FieldSpec(
                ("trace", "time"), spec["meaning"], spec.get("units"), spec.get("related_to")
            )
            for name, spec in config["sources"].items()
            if "validity_of" not in spec
        }

        def records():
            for gather, indices in enumerate(groups):
                if is_segy and config["trace_order"]:
                    order = np.lexsort(
                        tuple(headers[k["name"]][indices] for k in config["trace_order"][::-1])
                    )
                    indices = indices[order]
                fields, validity = {}, {}
                provenance = {}
                for name, source in sources.items():
                    spec = config["sources"][name]
                    array = source.read(indices if is_segy else gather)
                    if "validity_of" in spec:
                        target = spec["validity_of"]
                        if target in validity or not np.all((array == 0) | (array == 1)):
                            raise ValueError(
                                "Validity sources must be unique per field and contain only 0/1"
                            )
                        validity[target] = array.astype(bool)
                    else:
                        fields[name] = array
                    provenance[name] = {
                        "source_sha256": hashes[spec["path"]],
                        "format": spec["format"],
                        "key": spec.get("key"),
                        "source_gather": None if is_segy else gather,
                    }
                sampling = dict(config["metadata"])
                if is_segy:
                    for name, values in sampling_headers.items():
                        observed = np.unique(values[indices])
                        if name == "dt_seconds":
                            observed = observed[observed > 0]
                            if primary.dt:
                                observed = np.array([primary.dt / 1e6])
                        if len(observed) > 1:
                            raise ValueError(
                                f"Gather {gather}: inconsistent {name}; uniform gather sampling is required"
                            )
                        if len(observed):
                            value = float(observed[0])
                            if name in sampling and sampling[name] != value:
                                summary["metadata_conflicts"].append(
                                    {
                                        "gather": gather,
                                        "field": name,
                                        "requested": sampling[name],
                                        "source": value,
                                    }
                                )
                            sampling[name] = value
                yield GatherRecord(
                    fields,
                    specs,
                    indices,
                    sampling,
                    {n: a[indices] for n, a in headers.items()},
                    {n: a[indices] for n, a in geometry.items()},
                    validity,
                    {"fields": provenance},
                )

        # Finalize summary after lazy records have been exhausted, inside the
        # transactional writer rather than editing the published file.
        def provenance():
            for path, previous in snapshots.items():
                stat = Path(path).stat()
                if previous != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
                    raise ValueError(
                        f"Source changed during import: {path}; retry with stable source files"
                    )
            return {"import_config": config, "summary": summary}

        ref = write_dataset(config["output"], records(), provenance=provenance)
        summary["gathers"] = ref.count
        return ImportResult(ref, summary)
