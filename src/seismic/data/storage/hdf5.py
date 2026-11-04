"""Versioned, uncompressed HDF5 records with locks and atomic publication."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import fcntl
import json
import os
import shutil
import tempfile
import uuid

import h5py
import numpy as np
from ..records import DatasetRef, FieldSpec, GatherKey, GatherRecord, json_text

FORMAT = "seismic-next"
VERSION = 1


@contextmanager
def _lock(path: Path, *, exclusive: bool):
    # Never unlink a lock file: doing so would let processes lock different inodes.
    with open(str(path) + ".lock", "a+b") as lock:
        try:
            fcntl.flock(lock, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Dataset is in use: {path}; close readers/writers before modifying it"
            ) from error
        owner_pid = os.getpid()
        try:
            yield
        finally:
            # Forked descriptors share the parent's lock. Close the child's
            # inherited descriptor without explicitly unlocking the parent.
            if os.getpid() == owner_pid:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _text(group, name, value):
    if name in group:
        del group[name]
    group.create_dataset(name, data=json_text(value), dtype=h5py.string_dtype("utf-8"))


def _read_json(value):
    return json.loads(value.asstr()[()])


def _sync(path):
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def _sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _temporary(destination):
    fd, path = tempfile.mkstemp(
        prefix="." + destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    return Path(path)


def write_dataset(destination, records, *, provenance=None, kind="dataset") -> DatasetRef:
    """Stream records into a new file; never overwrite an existing destination."""
    if kind not in {"dataset", "result"}:
        raise ValueError("kind must be dataset or result")
    path = Path(destination).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock(path, exclusive=True):
        if path.exists():
            raise FileExistsError(f"Output exists: {path}; choose a new path")
        temporary = _temporary(path)
        file_id = str(uuid.uuid4())
        count = 0
        expected = None
        try:
            with h5py.File(temporary, "w") as handle:
                handle.attrs.update(
                    format=FORMAT,
                    schema_version=VERSION,
                    kind=kind,
                    file_id=file_id,
                    revision=1,
                    complete=False,
                )
                specs_group = handle.create_group("field_specs")
                gathers = handle.create_group("gathers")
                if not callable(provenance):
                    _text(handle, "provenance", provenance or {})
                for count, record in enumerate(records, start=1):
                    record.validate(kind=kind)
                    specs = {name: asdict(spec) for name, spec in record.specs.items()}
                    signature = json_text(specs)
                    if expected is None:
                        expected = signature
                        for name, spec in specs.items():
                            _text(specs_group, name, spec)
                    elif signature != expected:
                        raise ValueError(
                            "All gathers in a file must have the same field definitions; use separate sources for input-only records"
                        )
                    group = gathers.create_group(str(count - 1))
                    fields = group.create_group("fields")
                    for name, array in record.fields.items():
                        fields.create_dataset(name, data=array, compression=None)
                    group.create_dataset(
                        "source_indices",
                        data=np.asarray(record.source_indices, dtype=np.int64),
                        compression=None,
                    )
                    _text(group, "sampling", record.sampling)
                    _text(group, "provenance", record.provenance)
                    if kind == "result" and "source_key" in record.provenance:
                        _text(group, "source_key", record.provenance["source_key"])
                        group.create_dataset(
                            "source_positions",
                            data=np.asarray(record.source_indices, dtype=np.int64),
                        )
                    for name in ("headers", "geometry", "validity"):
                        target = group.create_group(name)
                        for field_name, array in getattr(record, name).items():
                            target.create_dataset(field_name, data=array, compression=None)
                if count == 0:
                    raise ValueError(
                        "No gathers were produced; change source selection or grouping"
                    )
                if callable(provenance):
                    _text(handle, "provenance", provenance())
                handle.create_dataset("gather_order", data=np.arange(count, dtype=np.int64))
                if kind == "result":
                    run = _read_json(handle["provenance"]).get("run")
                    if run is not None:
                        _text(handle, "run", run)
                handle.attrs["complete"] = True
                handle.flush()
            _sync(temporary)
            os.link(temporary, path)  # Atomic no-clobber: EEXIST leaves its owner intact.
            temporary.unlink()
            _sync_dir(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
        return DatasetRef(str(path), file_id, 1, count)


def _validate_file(handle):
    if handle.attrs.get("format") != FORMAT or handle.attrs.get("schema_version") != VERSION:
        raise ValueError(
            "Unsupported HDF5 format/version; import it through a supported source adapter"
        )
    if not bool(handle.attrs.get("complete", False)):
        raise ValueError("Incomplete HDF5 dataset; finish or rerun the import")
    if handle.attrs.get("kind") not in {"dataset", "result"}:
        raise ValueError("Invalid HDF5 file kind")
    try:
        uuid.UUID(str(handle.attrs["file_id"]))
        revision = handle.attrs["revision"]
        if (
            not isinstance(revision, (int, np.integer))
            or isinstance(revision, (bool, np.bool_))
            or revision < 1
        ):
            raise ValueError("revision must be a positive integer")
        for name in ("gather_order", "gathers", "field_specs", "provenance"):
            if name not in handle:
                raise ValueError(f"Missing required dataset member: {name}")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid HDF5 identity/structure: {error}") from error
    order = handle["gather_order"][:]
    if (
        order.dtype.kind not in "iu"
        or order.ndim != 1
        or not np.array_equal(order, np.arange(len(order)))
    ):
        raise ValueError("Invalid gather_order; expected sequential unique local identities")
    if len(order) == 0 or len(handle["gathers"]) != len(order):
        raise ValueError("Gather index and record count disagree")
    if set(handle["gathers"]) != {str(i) for i in order}:
        raise ValueError("Gather names disagree with gather_order")
    return order


class GatherStore:
    """Context-managed ordered collection of independently locked source files."""

    def __init__(self, sources):
        if isinstance(sources, (str, Path, DatasetRef)):
            sources = [sources]
        self.sources = tuple(sources)
        if not self.sources:
            raise ValueError("At least one source is required")
        self._handles = {}
        self._locks = []
        self.keys = ()
        self.refs = ()
        self._open = False

    def __enter__(self):
        if self._open:
            raise RuntimeError("Store is already open")
        keys, refs = [], []
        try:
            for source in self.sources:
                path = Path(source.path if isinstance(source, DatasetRef) else source).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                lock = _lock(path, exclusive=False)
                lock.__enter__()
                self._locks.append(lock)
                handle = h5py.File(path, "r")
                try:
                    order = _validate_file(handle)
                    identity = (str(handle.attrs["file_id"]), int(handle.attrs["revision"]))
                    if identity in self._handles:
                        raise ValueError(
                            "Duplicate dataset identity in source collection; list each dataset once"
                        )
                    if isinstance(source, DatasetRef) and identity != (
                        source.file_id,
                        source.revision,
                    ):
                        raise ValueError(
                            "Dataset revision changed; refresh the reference and split manifest explicitly"
                        )
                    if isinstance(source, DatasetRef) and source.count != len(order):
                        raise ValueError(
                            "Dataset reference count differs from its gather index; refresh the reference"
                        )
                    self._handles[identity] = handle
                except BaseException:
                    handle.close()
                    raise
                refs.append(DatasetRef(str(path), *identity, len(order)))
                keys.extend(GatherKey(*identity, int(i)) for i in order)
            self.keys, self.refs = tuple(keys), tuple(refs)
            self._open = True
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        for lock in reversed(self._locks):
            lock.__exit__(None, None, None)
        self._locks.clear()
        self._open = False

    def __exit__(self, *exc):
        self.close()

    def _require_open(self):
        if not self._open:
            raise RuntimeError("Store is closed; use 'with open_dataset(...) as store'")

    def __len__(self):
        self._require_open()
        return len(self.keys)

    def __iter__(self):
        self._require_open()
        for key in self.keys:
            yield self.read(key)

    def describe(self, key: GatherKey) -> dict:
        """Read indexing metadata and shapes without materializing waveforms."""
        self._require_open()
        identity = (key.file_id, key.revision)
        if identity not in self._handles:
            raise KeyError(f"Unknown or stale dataset identity: {identity}")
        handle = self._handles[identity]
        if str(key.gather_id) not in handle["gathers"]:
            raise KeyError(f"Unknown gather: {key}")
        group = handle["gathers"][str(key.gather_id)]
        return {
            "key": key,
            "kind": str(handle.attrs["kind"]),
            "shapes": {name: tuple(item.shape) for name, item in group["fields"].items()},
            "specs": {
                name: FieldSpec(**_read_json(item)) for name, item in handle["field_specs"].items()
            },
            "source_indices": group["source_indices"][:],
            "sampling": _read_json(group["sampling"]),
            "headers": {name: item[:] for name, item in group["headers"].items()},
            "provenance": _read_json(group["provenance"]),
        }

    def read(self, key: GatherKey) -> GatherRecord:
        self._require_open()
        identity = (key.file_id, key.revision)
        if identity not in self._handles:
            raise KeyError(f"Unknown or stale dataset identity: {identity}")
        handle = self._handles[identity]
        if str(key.gather_id) not in handle["gathers"]:
            raise KeyError(f"Unknown gather: {key}")
        group = handle["gathers"][str(key.gather_id)]
        specs = {
            name: FieldSpec(**_read_json(item)) for name, item in handle["field_specs"].items()
        }
        record = GatherRecord(
            fields={name: item[:] for name, item in group["fields"].items()},
            specs=specs,
            source_indices=group["source_indices"][:],
            sampling=_read_json(group["sampling"]),
            headers={name: item[:] for name, item in group["headers"].items()},
            geometry={name: item[:] for name, item in group["geometry"].items()},
            validity={name: item[:] for name, item in group["validity"].items()},
            provenance=_read_json(group["provenance"]),
            key=key,
        )
        record.validate(kind=handle.attrs["kind"])
        return record


def update_metadata(source, patch, *, expected_revision: int) -> DatasetRef:
    """Copy-on-write metadata correction with exclusive lock and revision check."""
    path = Path(source.path if isinstance(source, DatasetRef) else source).resolve()
    if (
        not isinstance(patch, dict)
        or set(patch) != {"gathers"}
        or not isinstance(patch["gathers"], dict)
        or not patch["gathers"]
    ):
        raise ValueError("Metadata patch requires a nonempty gathers mapping")
    if (
        isinstance(expected_revision, bool)
        or not isinstance(expected_revision, int)
        or expected_revision < 1
    ):
        raise ValueError("expected_revision must be an integer")
    with _lock(path, exclusive=True):
        temporary = _temporary(path)
        try:
            shutil.copyfile(path, temporary)
            with h5py.File(temporary, "r+") as handle:
                order = _validate_file(handle)
                revision = int(handle.attrs["revision"])
                if isinstance(source, DatasetRef) and (
                    source.file_id != str(handle.attrs["file_id"]) or source.revision != revision
                ):
                    raise ValueError(
                        "Dataset reference identity/revision changed; refresh before updating"
                    )
                if revision != expected_revision:
                    raise ValueError(
                        f"Revision is {revision}, not {expected_revision}; refresh metadata before retrying"
                    )
                for gather_id, updates in patch["gathers"].items():
                    allowed = {"sampling", "headers", "geometry", "validity"}
                    if (
                        str(gather_id) not in handle["gathers"]
                        or not isinstance(updates, dict)
                        or not updates
                        or set(updates) - allowed
                    ):
                        raise ValueError(
                            "Update an existing gather with sampling/headers/geometry/validity; waveform/semantic edits are forbidden"
                        )
                    group = handle["gathers"][str(gather_id)]
                    for section, values in updates.items():
                        if not isinstance(values, dict) or not values:
                            raise ValueError(f"{section}: expected a nonempty metadata mapping")
                        if section == "sampling":
                            sampling = _read_json(group["sampling"])
                            sampling.update(values)
                            if set(sampling) - {"dt_seconds", "t0_seconds"}:
                                raise ValueError("Unknown sampling fields")
                            for name, value in sampling.items():
                                if (
                                    isinstance(value, bool)
                                    or not isinstance(value, (int, float))
                                    or not np.isfinite(value)
                                    or (name == "dt_seconds" and value <= 0)
                                ):
                                    raise ValueError(f"{name}: invalid sampling value")
                            _text(group, "sampling", sampling)
                        else:
                            from ..records import valid_name

                            for name, value in values.items():
                                valid_name(name)
                                array = np.asarray(value)
                                if section == "validity":
                                    if (
                                        name not in group["fields"]
                                        or array.dtype != np.dtype(bool)
                                        or array.shape != group["fields"][name].shape
                                    ):
                                        raise ValueError(
                                            f"{name}: validity must match its field exactly and be boolean"
                                        )
                                elif (
                                    array.shape != group["source_indices"].shape
                                    or array.dtype.kind not in "biuf"
                                ):
                                    raise ValueError(
                                        f"{name}: metadata must have one numeric value per trace"
                                    )
                                if name in group[section]:
                                    del group[section][name]
                                group[section].create_dataset(name, data=array, compression=None)
                provenance = _read_json(handle["provenance"])
                provenance.setdefault("metadata_history", []).append(
                    {"from_revision": revision, "patch": patch}
                )
                _text(handle, "provenance", provenance)
                handle.attrs["revision"] = revision + 1
                ref = DatasetRef(str(path), str(handle.attrs["file_id"]), revision + 1, len(order))
                handle.flush()
            _sync(temporary)
            os.replace(temporary, path)
            _sync_dir(path.parent)
            return ref
        finally:
            temporary.unlink(missing_ok=True)
