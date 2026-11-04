"""Array records with explicit semantic axes and source identity."""

from dataclasses import dataclass, field
from pathlib import Path
import json
import re
import numpy as np


def valid_name(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid field name {name!r}; use letters, digits and underscores")


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} as metadata")


def json_text(value) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=json_value
    )


@dataclass(frozen=True)
class GatherKey:
    file_id: str
    revision: int
    gather_id: int


@dataclass(frozen=True)
class DatasetRef:
    path: str
    file_id: str
    revision: int
    count: int


@dataclass(frozen=True)
class FieldSpec:
    axes: tuple[str, ...]
    meaning: str
    units: str | None = None
    related_to: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "axes", tuple(self.axes))
        if (
            not self.axes
            or len(set(self.axes)) != len(self.axes)
            or any(x not in {"trace", "time", "channel"} for x in self.axes)
        ):
            raise ValueError("Field axes must be distinct trace/time/channel axes")
        if self.units is not None and not isinstance(self.units, str):
            raise ValueError("Field units must be a string or None")
        if self.related_to is not None:
            valid_name(self.related_to)
        if not isinstance(self.meaning, str) or not self.meaning.strip():
            raise ValueError("Field meaning must be explicit and nonempty")


@dataclass
class GatherRecord:
    fields: dict[str, np.ndarray]
    specs: dict[str, FieldSpec]
    source_indices: np.ndarray
    sampling: dict = field(default_factory=dict)
    headers: dict[str, np.ndarray] = field(default_factory=dict)
    geometry: dict[str, np.ndarray] = field(default_factory=dict)
    validity: dict[str, np.ndarray] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    key: GatherKey | None = None

    def validate(self, *, kind: str = "dataset") -> None:
        if set(self.fields) != set(self.specs) or not self.fields:
            raise ValueError("Each numeric field needs exactly one FieldSpec")
        if kind not in {"dataset", "result"}:
            raise ValueError("kind must be dataset or result")
        indices = np.asarray(self.source_indices)
        if (
            indices.ndim != 1
            or indices.dtype.kind not in "iu"
            or indices.size == 0
            or np.any(indices < 0)
        ):
            raise ValueError(
                "source_indices must be a nonempty one-dimensional nonnegative integer array"
            )
        if np.any(indices > np.iinfo(np.int64).max):
            raise ValueError("source_indices must fit the signed int64 storage representation")
        if len(np.unique(indices)) != len(indices):
            raise ValueError("source_indices must not repeat a source trace within a gather")
        axis_lengths = {"trace": len(indices)}
        waveform = False
        for name, array in self.fields.items():
            valid_name(name)
            array = np.asarray(array)
            spec = self.specs[name]
            if spec.related_to is not None and spec.related_to not in self.fields:
                raise ValueError(f"{name}: related_to refers to an absent field")
            if (
                array.dtype.kind not in "biufc"
                or array.ndim != len(spec.axes)
                or any(n == 0 for n in array.shape)
            ):
                raise ValueError(
                    f"{name}: expected a nonempty numeric array matching declared axes"
                )
            waveform |= spec.axes == ("trace", "time")
            for axis, length in zip(spec.axes, array.shape):
                if axis in axis_lengths and axis_lengths[axis] != length:
                    raise ValueError(
                        f"{name}: {axis} size {length} differs from aligned size {axis_lengths[axis]}"
                    )
                axis_lengths[axis] = length
        if kind == "dataset" and not waveform:
            raise ValueError("A base gather requires a trace-by-time field")
        for group in (self.headers, self.geometry):
            for name, array in group.items():
                valid_name(name)
                array = np.asarray(array)
                if array.shape != indices.shape or array.dtype.kind not in "biuf":
                    raise ValueError(
                        f"{name}: header/geometry must contain one numeric value per trace"
                    )
        for name, mask in self.validity.items():
            if (
                name not in self.fields
                or np.asarray(mask).dtype != np.dtype(bool)
                or np.shape(mask) != np.shape(self.fields[name])
            ):
                raise ValueError(
                    f"{name}: validity must be boolean and exactly match its field; expand axes explicitly"
                )
        if set(self.sampling) - {"dt_seconds", "t0_seconds"}:
            raise ValueError("Unknown sampling fields; use dt_seconds and t0_seconds")
        for name, value in self.sampling.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.number))
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name}: expected a finite numeric value")
            if name == "dt_seconds" and value <= 0:
                raise ValueError("dt_seconds must be positive")
        if not isinstance(self.provenance, dict):
            raise ValueError("provenance must be a mapping")
        json_text(self.provenance)


@dataclass(frozen=True)
class SampleRef:
    key: GatherKey
    sample_id: str
    trace_start: int
    trace_stop: int
    time_start: int
    time_stop: int
    original_shape: tuple[int, int]
    patch_shape: tuple[int, int]

    def __post_init__(self):
        object.__setattr__(self, "original_shape", tuple(self.original_shape))
        object.__setattr__(self, "patch_shape", tuple(self.patch_shape))
        if len(self.original_shape) != 2 or len(self.patch_shape) != 2:
            raise ValueError("Sample shapes must have trace,time axes")
        values = (
            *self.original_shape,
            *self.patch_shape,
            self.trace_start,
            self.trace_stop,
            self.time_start,
            self.time_stop,
        )
        if any(
            isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in values
        ):
            raise ValueError("Sample bounds and shapes must be integers")
        if not (
            0 <= self.trace_start < self.trace_stop <= self.original_shape[0]
            and 0 <= self.time_start < self.time_stop <= self.original_shape[1]
        ):
            raise ValueError("Sample window must lie within its original gather")
        if (
            self.patch_shape[0] < self.trace_stop - self.trace_start
            or self.patch_shape[1] < self.time_stop - self.time_start
        ):
            raise ValueError("Patch shape must contain the real sample window")
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("sample_id must be a nonempty string")
