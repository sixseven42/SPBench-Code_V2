"""Select immutable source identities without editing or renumbering HDF5 gathers."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from ...core import Registry
from ..storage import GatherStore

MIN_TRACES_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "minimum": {
            "type": "integer",
            "minimum": 1,
            "description": "Minimum original traces per eligible gather, inclusive; before padding or degradation.",
        }
    },
    "required": ["minimum"],
}


def _trace_count(info):
    shapes = [
        info["shapes"][name]
        for name, spec in info["specs"].items()
        if spec.axes == ("trace", "time")
    ]
    if info["kind"] != "dataset" or not shapes or len(set(shapes)) != 1:
        raise ValueError("Gather selection requires aligned trace/time fields in a base dataset")
    return shapes[0][0]


def _min_traces(info, params):
    return "below_minimum_traces" if _trace_count(info) < params["minimum"] else None


REGISTRY = Registry()
REGISTRY.register("selection", "min_traces", MIN_TRACES_SCHEMA, _min_traces)


def resolve_selection(config):
    component, params = REGISTRY.resolve("selection", config)
    return {"name": component.name, "params": params}


@dataclass(frozen=True)
class GatherSelection:
    sources: tuple
    infos: dict
    component: dict
    excluded: tuple

    @property
    def keys(self):
        return tuple(self.infos)

    def to_dict(self):
        return {
            "component": self.component,
            "included": [
                {"key": asdict(k), "trace_count": _trace_count(info)}
                for k, info in self.infos.items()
            ],
            "excluded": list(self.excluded),
        }


def select_gathers(sources, config):
    """Read metadata, apply a registered rule and retain original ordered keys."""
    component, params = REGISTRY.resolve("selection", config)
    manager = nullcontext(sources) if isinstance(sources, GatherStore) else GatherStore(sources)
    kept, excluded = {}, []
    with manager as store:
        refs = store.refs
        for key in store.keys:
            info = store.describe(key)
            count = _trace_count(info)
            reason = component.implementation(info, params)
            if reason is None:
                kept[key] = info
            else:
                excluded.append({"key": asdict(key), "trace_count": count, "reason": reason})
    if not kept:
        raise ValueError(
            f"Selection {component.name} {params} excludes all {len(excluded)} gathers; "
            "lower the threshold or supply eligible data"
        )
    return GatherSelection(
        tuple(refs), kept, {"name": component.name, "params": params}, tuple(excluded)
    )
