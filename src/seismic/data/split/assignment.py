"""Shared allocation and original-source window isolation for all tasks."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
import numpy as np
from ..records import DatasetRef, GatherKey, SampleRef, json_text
from ..storage import GatherStore
from ..selection import GatherSelection, select_gathers
from .schema import NAMES, resolve_split


@dataclass(frozen=True)
class SplitManifest:
    sources: tuple[DatasetRef, ...]
    members: dict[str, tuple[SampleRef, ...]]
    config: dict
    source_overlap_checked: bool

    def to_dict(self):
        return {"format": "seismic-next-split", "schema_version": 1, **asdict(self)}

    def save(self, path):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json_text(self.to_dict()) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)


def _whole(info):
    shapes = [
        info["shapes"][name]
        for name, spec in info["specs"].items()
        if spec.axes == ("trace", "time")
    ]
    if info["kind"] != "dataset" or not shapes or len(set(shapes)) != 1:
        raise ValueError("Splitting requires a base dataset with aligned trace/time fields")
    shape = shapes[0]
    key = info["key"]
    sample_id = sha256(json_text([asdict(key), [0, shape[0], 0, shape[1]]]).encode()).hexdigest()
    return SampleRef(key, sample_id, 0, shape[0], 0, shape[1], shape, shape)


def _check_members(members, infos):
    all_samples = [s for name in NAMES for s in members[name]]
    if any(not members[name] for name in NAMES):
        raise ValueError("train/validation/test must all be nonempty; adjust allocation")
    if len({s.sample_id for s in all_samples}) != len(all_samples):
        raise ValueError("Duplicate sample identities in split; provide each sample once")
    positions = {}
    complete = True
    for partition, name in enumerate(NAMES):
        for sample in members[name]:
            if sample.key not in infos:
                raise ValueError("Sample references an unknown or stale source; replan samples")
            info = infos[sample.key]
            if sample.original_shape != _whole(info).original_shape:
                raise ValueError("Sample original shape disagrees with its source")
            # Always check common storage positions, even without external provenance.
            identities = [
                ("storage", sample.key.file_id, sample.key.revision, sample.key.gather_id)
            ]
            fields = info["provenance"].get("fields", {})
            if not fields:
                complete = False
            for source in fields.values():
                if not source.get("source_sha256"):
                    complete = False
                    continue
                identities.append(
                    (
                        "source",
                        source["source_sha256"],
                        source.get("key"),
                        source.get("source_gather"),
                    )
                )
            indices = info["source_indices"][sample.trace_start : sample.trace_stop]
            for identity in set(identities):
                for trace in indices:
                    positions.setdefault((*identity, int(trace)), []).append(
                        (sample.time_start, sample.time_stop, partition)
                    )
    for intervals in positions.values():
        maximum = [-1, -1, -1]
        for start, stop, partition in sorted(intervals):
            if any(maximum[p] > start for p in range(3) if p != partition):
                raise ValueError(
                    "Cross-split original-source windows overlap; select disjoint gathers/windows or independent sources"
                )
            maximum[partition] = max(maximum[partition], stop)
    return complete


def split_dataset(sources, config, *, samples=None):
    """Allocate units; never cut patches, transform values, or regroup waveforms."""
    config = resolve_split(config)
    selection = sources if isinstance(sources, GatherSelection) else None
    with GatherStore(selection.sources if selection else sources) as store:
        infos = selection.infos if selection else {key: store.describe(key) for key in store.keys}
        refs = store.refs
    if config["unit"] == "patch":
        if samples is None:
            raise ValueError(
                "patch split requires preplanned SampleRef records from the sample builder"
            )
        entries = tuple(samples)
        if any(s.key not in infos for s in entries):
            raise ValueError("Sample references an unknown or stale dataset")
    else:
        if samples is not None:
            raise ValueError("Only patch splitting accepts sample references")
        entries = tuple(_whole(info) for info in infos.values())
    groups = {}
    for index, sample in enumerate(entries):
        identity = index
        if config["unit"] == "field_group":
            info = infos[sample.key]
            values = []
            for name in config["group_fields"]:
                if name not in info["headers"]:
                    raise ValueError(f"Missing grouping header {name!r}; retain it during import")
                column = info["headers"][name]
                if (
                    not len(column)
                    or not np.all(np.isfinite(column))
                    or not np.all(column == column[0])
                ):
                    raise ValueError(
                        f"Grouping header {name!r} is not constant in gather {sample.key.gather_id}; choose a different grouping/unit"
                    )
                values.append(column[0].item())
            identity = (sample.key.file_id, sample.key.revision, *values)
        groups.setdefault(identity, []).append(sample)
    units = tuple(groups.values())
    n = len(units)
    if config["assignment"] == "explicit":
        assigned = config["members"]
        flattened = [i for name in NAMES for i in assigned[name]]
        if sorted(flattened) != list(range(n)):
            raise ValueError(
                "Explicit members must cover each unit exactly once, with no duplicates or omissions"
            )
    else:
        if "counts" in config:
            counts = np.array(config["counts"], dtype=np.int64)
            if counts.sum() != n:
                raise ValueError(f"Split counts must sum to selected unit count {n}")
        else:
            weights = np.array(config["ratios"], dtype=np.float64)
            if not np.all(np.isfinite(weights)) or not np.isfinite(weights.sum()):
                raise ValueError("Ratios must be finite with a finite sum")
            exact = weights / weights.sum() * n
            counts = np.floor(exact).astype(np.int64)
            for i in np.argsort(-(exact - counts), kind="stable")[: n - int(counts.sum())]:
                counts[i] += 1
        if np.any(counts == 0):
            raise ValueError(
                "Split would have an empty train/validation/test; adjust counts/ratios or add units"
            )
        order = np.arange(n)
        if config["assignment"] == "random":
            order = np.random.Generator(np.random.PCG64(config["seed"])).permutation(order)
        boundaries = np.r_[0, np.cumsum(counts)]
        assigned = {
            name: order[boundaries[i] : boundaries[i + 1]].tolist() for i, name in enumerate(NAMES)
        }
    members = {name: tuple(sample for i in assigned[name] for sample in units[i]) for name in NAMES}
    complete = _check_members(members, infos)
    resolved = {
        **config,
        "resolved_unit_members": assigned,
        "rng": "PCG64" if config["assignment"] == "random" else None,
        "unit_count": n,
        "overlap_policy": "error",
        "statistic_population": "training_members_only",
    }
    if selection is not None:
        resolved["selection"] = selection.to_dict()
    return SplitManifest(refs, members, resolved, complete)


def split_sources(sources_by_partition, *, selection=None):
    """Use independent explicit train/validation/test source lists without resplitting."""
    if set(sources_by_partition) != set(NAMES):
        raise ValueError("Specify exactly train, validation and test source lists")
    sources, assigned = [], {}
    offset = 0
    for name in NAMES:
        source = sources_by_partition[name]
        with GatherStore(source) as store:
            sources.extend(store.refs)
            count = len(select_gathers(store, selection).keys) if selection else len(store)
            assigned[name] = list(range(offset, offset + count))
            offset += count
    chosen = select_gathers(sources, selection) if selection else sources
    return split_dataset(chosen, {"unit": "gather", "assignment": "explicit", "members": assigned})


def load_manifest(path, *, sources=None):
    """Load, validate identities and recheck isolation against current source metadata."""
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    expected = {
        "format",
        "schema_version",
        "sources",
        "members",
        "config",
        "source_overlap_checked",
    }
    if (
        set(value) != expected
        or value["format"] != "seismic-next-split"
        or value["schema_version"] != 1
    ):
        raise ValueError("Unsupported split manifest schema")
    refs = tuple(DatasetRef(**source) for source in value["sources"])
    if set(value["members"]) != set(NAMES):
        raise ValueError("Split manifest requires train/validation/test")
    members = {
        name: tuple(
            SampleRef(**{**s, "key": GatherKey(**s["key"])}) for s in value["members"][name]
        )
        for name in NAMES
    }
    with GatherStore(refs if sources is None else sources) as store:
        if sources is not None:
            actual = {(r.file_id, r.revision, r.count): r for r in store.refs}
            expected = [(r.file_id, r.revision, r.count) for r in refs]
            if set(actual) != set(expected):
                raise ValueError(
                    "Source identities/revisions/counts differ from the saved split; supply the original HDF5 files"
                )
            refs = tuple(actual[key] for key in expected)
        infos = {key: store.describe(key) for key in store.keys}
    if "selection" in value["config"]:
        report = value["config"]["selection"]
        selected = select_gathers(refs, report["component"])
        if selected.to_dict() != report:
            raise ValueError(
                "Selection report disagrees with current sources; rebuild the manifest"
            )
        infos = selected.infos
    complete = _check_members(members, infos)
    if complete != value["source_overlap_checked"]:
        raise ValueError("Source provenance coverage changed; rebuild the manifest")
    return SplitManifest(refs, members, value["config"], complete)
