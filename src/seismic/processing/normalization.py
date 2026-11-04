"""Input-fitted normalization with explicit training population and valid extent."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import numpy as np
from ..data.records import json_text
from . import _kernels
from .schema import resolve_normalize


@dataclass(frozen=True)
class NormalizationState:
    params: dict
    stats: dict
    population: dict
    signature: str

    def to_dict(self):
        return {
            "params": self.params,
            "stats": {k: np.asarray(v).tolist() for k, v in self.stats.items()},
            "population": self.population,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {
            "params",
            "stats",
            "population",
            "signature",
        }:
            raise ValueError("Normalization state requires params/stats/population/signature")
        params = resolve_normalize(value["params"])
        signature = sha256(json_text(params).encode()).hexdigest()
        if signature != value["signature"]:
            raise ValueError(
                "Normalization state parameter identity is invalid; use its checkpoint-bound configuration"
            )
        required = _kernels._REQUIRED_STATS_KEYS[params["method"]]
        if set(value["stats"]) != set(required):
            raise ValueError(
                "Normalization state statistics are missing or inconsistent with its method"
            )
        stats = {k: np.asarray(v) for k, v in value["stats"].items()}
        if any(not np.all(np.isfinite(v)) for v in stats.values()):
            raise ValueError("Normalization statistics must be finite")
        if any(np.any(stats[k] < 0) for k in ("std", "max_abs") if k in stats) or (
            "min" in stats and np.any(stats["max"] < stats["min"])
        ):
            raise ValueError("Normalization scale/range statistics are invalid")
        if params["scope"] != "trace" and any(v.size != 1 for v in stats.values()):
            raise ValueError("Global/gather/patch states require scalar statistics")
        if params["scope"] == "global" and value["population"].get("partition") != "train":
            raise ValueError("Global state must identify its training fit population")
        return cls(params, stats, value["population"], signature)


def _values(array, valid=None, *, allow_empty=False):
    array = np.asarray(array)
    if array.ndim != 2 or array.dtype.kind not in "iuf":
        raise ValueError("Normalization requires real numeric trace/time arrays")
    if valid is not None:
        valid = np.asarray(valid)
        if valid.dtype != np.dtype(bool) or valid.shape != array.shape:
            raise ValueError(
                "Structural validity must exactly match the array; no implicit mask broadcast"
            )
        values = array[valid]
    else:
        values = array.reshape(-1)
    if (not values.size and not allow_empty) or not np.all(np.isfinite(values)):
        raise ValueError(
            "Normalization fit population must contain finite valid values; provide observed input in every local/selected training fit view or use an existing global state"
        )
    return values


class Normalizer:
    def __init__(self, params, *, input_field):
        self.params = resolve_normalize(params)
        if self.params["state_source"] != input_field:
            raise ValueError(
                "Normalization state_source must be the declared prediction input; current labels cannot determine input statistics"
            )
        self.signature = sha256(json_text(self.params).encode()).hexdigest()

    def fit_local(self, array, *, valid=None, identity=None):
        scope = self.params["scope"]
        if scope == "global":
            raise ValueError("Global normalization needs fit_training over the training manifest")
        values = _values(array, valid)
        if scope == "trace":
            if valid is not None and not np.all(valid):
                raise ValueError(
                    "Trace normalization currently needs complete real traces; apply before patch padding"
                )
            _, stats = _kernels.normalize(
                np.asarray(array),
                mode=self.params["method"],
                per="trace",
                epsilon=self.params["epsilon"],
            )
        else:
            _, stats = _kernels.normalize(
                values.reshape(1, -1),
                mode=self.params["method"],
                per="shot",
                epsilon=self.params["epsilon"],
            )
        return NormalizationState(
            self.params,
            stats,
            {"kind": "current_input", "identity": identity, "count": int(values.size)},
            self.signature,
        )

    def fit_training(self, manifest, read_training_view, *, prefix_identity):
        """Only request train members; callback applies preceding ordered steps.

        read_training_view(ref) returns (array, structural_valid_or_None).
        Overlapping training windows count valid occurrences explicitly.
        """
        if self.params["scope"] != "global":
            raise ValueError("Only global normalization has persistent training-population state")
        if not prefix_identity:
            raise ValueError("Record a nonempty prefix_identity for the transformed training view")
        count = 0
        mean = 0.0
        m2 = 0.0
        minimum = np.inf
        maximum = -np.inf
        for ref in manifest.members["train"]:
            array, valid = read_training_view(ref)
            values = _values(array, valid).astype(np.float64, copy=False)
            n = values.size
            part_mean = float(values.mean())
            part_m2 = float(np.square(values - part_mean).sum())
            delta = part_mean - mean
            merged = count + n
            m2 += part_m2 + delta * delta * count * n / merged
            mean += delta * n / merged
            count = merged
            minimum = min(minimum, float(values.min()))
            maximum = max(maximum, float(values.max()))
        if count == 0:
            raise ValueError("Training fit population is empty")
        method = self.params["method"]
        if method == "minmax":
            stats = {"min": minimum, "max": maximum}
        elif method == "mean_std":
            stats = {"mean": mean, "std": float(np.sqrt(m2 / count))}
        else:
            stats = {"max_abs": max(abs(minimum), abs(maximum))}
        population = {
            "partition": "train",
            "members": [asdict(ref) for ref in manifest.members["train"]],
            "count": int(count),
            "counting": "occurrences",
            "prefix_identity": prefix_identity,
        }
        return NormalizationState(self.params, stats, population, self.signature)

    def _check(self, state):
        if not isinstance(state, NormalizationState):
            raise ValueError(
                "Missing normalization state; load checkpoint state or fit the permitted population"
            )
        if state.signature != self.signature or state.params != self.params:
            raise ValueError(
                "Normalization state does not match this component's complete parameters"
            )

    def apply(self, array, state, *, valid=None):
        self._check(state)
        array = np.asarray(array)
        _values(array, valid, allow_empty=True)
        scope = "trace" if self.params["scope"] == "trace" else "shot"
        # Invalid labels/padding must not participate even transiently in arithmetic.
        safe = np.where(valid, array, 0) if valid is not None else array
        result, _ = _kernels.normalize(
            safe,
            mode=self.params["method"],
            per=scope,
            override_stats=state.stats,
            epsilon=self.params["epsilon"],
        )
        return np.where(valid, result, 0) if valid is not None else result

    def inverse(self, array, state, *, kind="signal", valid=None):
        """kind=residual removes affine offsets; direct_noise follows signal inverse."""
        self._check(state)
        if kind not in {"signal", "residual", "direct_noise"}:
            raise ValueError("Output kind must be signal/residual/direct_noise")
        scope = "trace" if self.params["scope"] == "trace" else "shot"
        array = np.asarray(array)
        _values(array, valid, allow_empty=True)
        safe = np.where(valid, array, 0) if valid is not None else array
        result = _kernels.denormalize(
            safe, state.stats, mode=self.params["method"], per=scope, epsilon=self.params["epsilon"]
        )
        if kind == "residual":
            # Derive the slope directly: subtracting two offset-bearing inverses
            # loses small residuals when the mean is large in float32.
            x = _kernels._float(safe)
            method = self.params["method"]
            stats = {k: np.asarray(v, dtype=x.dtype) for k, v in state.stats.items()}
            if method == "minmax":
                scale = stats["max"] - stats["min"]
            elif method == "mean_std":
                scale = stats["std"]
            else:
                scale = stats["max_abs"]
            scale = np.maximum(scale, self.params["epsilon"])
            if method == "pan2020_symmetric":
                scale = 2 * scale
            scale = scale.reshape(-1, 1) if scope == "trace" else scale.reshape(1, 1)
            result = x * scale
        return np.where(valid, result, 0) if valid is not None else result


def validate_statistical_isolation(manifest, *, uses_gather_statistics):
    """Fail only when a gather-context statistic sees members of another split."""
    if not uses_gather_statistics:
        return
    owners = {}
    for partition, members in manifest.members.items():
        for ref in members:
            previous = owners.setdefault(ref.key, partition)
            if previous != partition:
                raise ValueError(
                    "Gather-context statistics cross split membership; split by gather or move input statistics after patch construction"
                )
