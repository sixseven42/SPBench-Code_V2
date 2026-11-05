"""Deterministic selection from saved validation members, independent of models."""

from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..data.records import json_text


def rng(seed, population, epoch, purpose):
    key = json_text([seed, population, epoch, purpose]).encode()
    return np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "big"))


def select(manifest, params, epoch):
    if manifest.config.get("unit") == "patch":
        raise ValueError(
            "Validation galleries require complete-gather splits; patch splits are unsupported"
        )
    members = sorted(
        manifest.members["validation"],
        key=lambda r: (r.key.file_id, r.key.revision, r.key.gather_id),
    )
    if len({r.key for r in members}) != len(members) or any(
        (r.trace_start, r.time_start) != (0, 0)
        or (r.trace_stop, r.time_stop) != r.original_shape
        or r.patch_shape != r.original_shape
        for r in members
    ):
        raise ValueError(
            "Validation galleries require complete-gather split members; patch splits are unsupported"
        )
    count = params["fixed_gathers"] + params["random_gathers"]
    if count > len(members):
        raise ValueError(
            f"Requested {count} distinct gathers but validation has {len(members)}; reduce gather counts"
        )
    if {r.key for r in members} & {
        r.key for split in ("train", "test") for r in manifest.members[split]
    }:
        raise ValueError("Validation gather membership overlaps train/test")
    population = [asdict(r.key) for r in members]
    fixed = rng(params["seed"], population, 0, "fixed").permutation(len(members))[
        : params["fixed_gathers"]
    ]
    remaining = [i for i in range(len(members)) if i not in set(fixed)]
    random = rng(params["seed"], population, epoch, "random").permutation(remaining)[
        : params["random_gathers"]
    ]
    return [(f"fixed_{n:02d}", members[int(i)]) for n, i in enumerate(fixed, 1)] + [
        (f"random_{n:02d}", members[int(i)]) for n, i in enumerate(random, 1)
    ]


def crops(params, key, epoch, shape):
    h, w = shape
    ch, cw = [min(size, actual) for size, actual in zip(params["patch_size"], shape)]
    positions = (h - ch + 1) * (w - cw + 1)
    count = min(params["patches_per_random_gather"], positions)
    indices = rng(params["seed"], asdict(key), epoch, "crops").choice(
        positions, count, replace=False
    )
    result = []
    for index in indices:
        a, c = divmod(int(index), w - cw + 1)
        result.append([a, a + ch, c, c + cw])
    return result
