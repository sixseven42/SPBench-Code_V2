"""Selected numerical kernels retained from reference commit 2a8525bf.

Only source registration/import plumbing is removed. Scientific formulas and
array behavior remain characterized against the original utilities.
"""

from __future__ import annotations
from typing import Any, Dict, Literal, Optional, Tuple, Union
import numpy as np

RNGLike = Union[None, int, np.random.Generator]
NoiseKind = Literal["gaussian", "poisson"]
MaskMode = Literal["uniform", "random", "continuous"]
NormMode = Literal["minmax", "max_abs", "mean_std", "pan2020_symmetric"]
NormScope = Literal["shot", "trace", "global"]
_EPS = 1e-8
_REDUCE_AXES = {"shot": (-2, -1), "trace": (-1,), "global": (0, 1, 2)}
_REQUIRED_STATS_KEYS = {
    "minmax": ("min", "max"),
    "max_abs": ("max_abs",),
    "mean_std": ("mean", "std"),
    "pan2020_symmetric": ("max_abs",),
}


def as_3d(data: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Promote ``(n_traces, n_time)`` to ``(1, n_traces, n_time)``; pass 3D through. Returns ``(x3d, was_2d)``."""
    if data.ndim == 2:
        return data[None, ...], True
    if data.ndim == 3:
        return data, False
    raise ValueError(
        f"Expected shape (n_traces, n_time) or (n_shots, n_traces, n_time); got ndim={data.ndim}."
    )


def restore(x: np.ndarray, was_2d: bool) -> np.ndarray:
    """Reverse of :func:`as_3d` based on the ``was_2d`` flag."""
    return x[0] if was_2d else x


def as_generator(rng: "RNGLike") -> np.random.Generator:
    """Coerce ``None`` / ``int`` / :class:`numpy.random.Generator` into a local Generator."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


_as_3d = as_3d
_restore = restore
_as_generator = as_generator


def _float(x: np.ndarray) -> np.ndarray:
    """Promote integer arrays to float32; keep any floating dtype as-is."""
    return x if np.issubdtype(x.dtype, np.floating) else x.astype(np.float32)


def _reduce_max_abs(
    values: np.ndarray,
    axes: Tuple[int, ...],
) -> np.ndarray:
    """Compute max-absolute statistics without a full-size ``abs`` temporary."""

    minimum = values.min(axis=axes, keepdims=True)
    maximum = values.max(axis=axes, keepdims=True)
    return np.maximum(np.abs(minimum), np.abs(maximum))


def add_noise(
    shots: np.ndarray,
    kind: NoiseKind = "gaussian",
    snr_db: float = 20.0,
    rng: RNGLike = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Inject IID per-shot SNR-controlled noise.

    Parameters
    ----------
    kind   : ``"gaussian"`` (additive ``N(0, sigma_i)``) or ``"poisson"``
             (scaled Poisson on the per-shot non-negative shift).
    snr_db : target SNR in dB; larger = cleaner.
    rng    : seed / :class:`numpy.random.Generator`; ``None`` = fresh.

    Returns
    -------
    noisy : same shape / float dtype as ``shots``.
    info  : ``{"sigma": (n_shots,)}`` for gaussian, ``{"scale": (n_shots,)}`` for poisson.
    """
    gen = _as_generator(rng)
    x, was_2d = _as_3d(_float(shots))

    var_s = x.var(axis=(-2, -1), keepdims=True)  # (n_shots, 1, 1)
    var_n = np.maximum(var_s / (10.0 ** (snr_db / 10.0)), _EPS)

    if kind == "gaussian":
        sigma = np.sqrt(var_n)
        noisy = x + gen.standard_normal(x.shape).astype(x.dtype) * sigma
        info = {"sigma": sigma.reshape(-1)}
    elif kind == "poisson":
        # Shift per shot so Poisson is well-defined, then match target variance.
        x_min = x.min(axis=(-2, -1), keepdims=True)
        x_pos = x - x_min  # >= 0
        mean_pos = np.maximum(x_pos.mean(axis=(-2, -1), keepdims=True), _EPS)
        # Poisson(lam)/k has variance lam/k^2 ~ x_pos/k per pixel;
        # pixel-averaged variance = mean(x_pos) / k. Pick k so this equals var_n.
        scale = mean_pos / var_n
        sampled = gen.poisson(scale * x_pos).astype(x.dtype) / scale
        noisy = x + (sampled - x_pos)
        info = {"scale": scale.reshape(-1)}
    else:
        raise ValueError(f"Unknown noise kind: {kind!r}.")

    return _restore(noisy.astype(x.dtype, copy=False), was_2d), info


def mask_traces(
    shots: np.ndarray,
    mode: MaskMode = "random",
    ratio: float = 0.5,
    *,
    uniform_stride: Optional[int] = None,
    missing_traces: Optional[int] = None,
    ratio_range: Optional[Tuple[float, float]] = None,
    rng: RNGLike = None,
    uniform_offset: int = 0,
    start_trace: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero out traces along the trace axis and return the boolean mask.

    Parameters
    ----------
    mode           : ``"uniform"`` keeps every ``uniform_stride``-th trace
                     (fallback stride = ``max(2, round(1/(1-ratio)))`` if
                     ``uniform_stride`` is omitted); ``"random"`` masks
                     ``round(n_traces*ratio)`` positions per shot; ``"continuous"``
                     masks one contiguous block of the same length per shot.
    ratio          : missing fraction in ``(0, 1)``.
    uniform_stride : keyword-only; integer >= 2; only valid for ``mode="uniform"``.
    missing_traces : keyword-only; exact number of traces to mask; only valid
                     for ``mode="random"`` / ``"continuous"``. When provided, ``ratio`` is
                     ignored for computing the mask length (but must still be
                     a valid float for backward compatibility).
    ratio_range    : keyword-only; ``(low, high)`` with ``0 < low <= high < 1``;
                     only valid for ``mode="random"`` / ``"continuous"``. Each
                     shot draws its own missing fraction uniformly from the
                     range; overrides ``ratio`` and is mutually exclusive with
                     ``missing_traces``.
    rng            : seed / :class:`numpy.random.Generator`.

    uniform_offset : zero-based first retained trace for uniform mode, default 0.
    start_trace    : optional fixed continuous start; otherwise use the existing RNG.
                     Registered trace_mask supplies an exact count, not ratio_range.

    Returns
    -------
    masked : same shape as ``shots``; masked traces are zeroed.
    mask   : bool of shape ``(n_shots, n_traces)`` (or ``(n_traces,)`` for 2D input);
             ``True`` = missing.
    """
    if mode != "uniform" and uniform_stride is not None:
        raise ValueError(f"uniform_stride only applies when mode='uniform', got mode={mode!r}.")
    if missing_traces is not None and mode not in {"random", "continuous"}:
        raise ValueError("missing_traces requires random or continuous mode")
    if uniform_offset != 0 and mode != "uniform":
        raise ValueError("uniform_offset requires uniform mode")
    if start_trace is not None and mode != "continuous":
        raise ValueError("start_trace requires continuous mode")
    if start_trace is not None and ratio_range is not None:
        raise ValueError("Fixed continuous start requires an exact count or fixed ratio")
    if ratio_range is not None:
        if mode == "uniform":
            raise ValueError(
                f"ratio_range only applies when mode='random' or 'continuous', got mode={mode!r}."
            )
        if missing_traces is not None:
            raise ValueError("ratio_range and missing_traces are mutually exclusive.")
        low, high = float(ratio_range[0]), float(ratio_range[1])
        if not (0.0 < low <= high < 1.0):
            raise ValueError(f"ratio_range must satisfy 0 < low <= high < 1, got {ratio_range!r}.")
    gen = _as_generator(rng)
    x, was_2d = _as_3d(shots)
    n_shots, n_traces, _ = x.shape

    mask = np.zeros((n_shots, n_traces), dtype=bool)

    if mode == "uniform":
        if uniform_stride is None:
            if not 0.0 < ratio < 1.0:
                raise ValueError(f"ratio must be in (0, 1), got {ratio}.")
            uniform_stride = max(2, int(round(1.0 / max(1.0 - ratio, _EPS))))
        if not isinstance(uniform_stride, (int, np.integer)) or uniform_stride < 2:
            raise ValueError(f"uniform_stride must be an integer >= 2, got {uniform_stride!r}.")
        if not 0 <= uniform_offset < min(uniform_stride, n_traces):
            raise ValueError("uniform_offset must be below both stride and gather trace count")
        keep_idx = np.arange(uniform_offset, n_traces, int(uniform_stride))
        mask[:] = True
        mask[:, keep_idx] = False
    else:
        if ratio_range is not None:
            low, high = float(ratio_range[0]), float(ratio_range[1])
            per_shot_ratio = gen.uniform(low, high, size=n_shots)
            n_missing_vec = np.clip(
                np.round(n_traces * per_shot_ratio).astype(np.int64), 1, n_traces - 1
            )
            if mode == "random":
                keys = gen.random((n_shots, n_traces))
                ranks = keys.argsort(axis=1).argsort(axis=1)
                mask = ranks < n_missing_vec[:, None]
            elif mode == "continuous":
                u = gen.random(n_shots)
                starts = np.floor(u * (n_traces - n_missing_vec + 1)).astype(np.int64)
                cols = np.arange(n_traces)[None, :]
                mask = (cols >= starts[:, None]) & (cols < (starts + n_missing_vec)[:, None])
            else:
                raise ValueError(f"Unknown mask mode: {mode!r}.")
        else:
            if missing_traces is not None:
                if not 1 <= missing_traces < n_traces:
                    raise ValueError(
                        f"missing_traces must be in [1, {n_traces - 1}], got {missing_traces}."
                    )
                n_missing = missing_traces
            else:
                if not 0.0 < ratio < 1.0:
                    raise ValueError(f"ratio must be in (0, 1), got {ratio}.")
                n_missing = max(1, min(int(round(n_traces * ratio)), n_traces - 1))
            rows = np.arange(n_shots)[:, None]
            if mode == "random":
                keys = gen.random((n_shots, n_traces))
                idx = np.argpartition(keys, n_missing - 1, axis=1)[:, :n_missing]
                mask[rows, idx] = True
            elif mode == "continuous":
                if start_trace is None:
                    starts = gen.integers(0, n_traces - n_missing + 1, size=n_shots)
                else:
                    if not 0 <= start_trace <= n_traces - n_missing:
                        raise ValueError("Continuous start and missing count exceed gather bounds")
                    starts = np.full(n_shots, start_trace, dtype=np.int64)
                cols = starts[:, None] + np.arange(n_missing)[None, :]
                mask[rows, cols] = True
            else:
                raise ValueError(f"Unknown mask mode: {mode!r}.")

    masked = x * (~mask)[..., None]
    return _restore(masked, was_2d), _restore(mask, was_2d)


def spherical_divergence_correction(
    shots: np.ndarray,
    dt: float,
    t0: float = 0.0,
    power: float = 1.0,
) -> np.ndarray:
    """Apply spherical-divergence gain ``(t + t0) ** power`` along the time axis.

    Parameters
    ----------
    dt    : sampling interval (s); must be > 0.
    t0    : time of the first sample (s); clamped to ``dt`` to avoid zero-gain.
    power : exponent. Default ``1.0`` for 3D amplitude compensation
            (Yilmaz 2001). Use ``2.0`` only when compensating energy decay.

    Returns
    -------
    corrected : same shape / float dtype as ``shots``.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}.")
    x, was_2d = _as_3d(_float(shots))
    n_time = x.shape[-1]
    t = np.arange(n_time, dtype=x.dtype) * dt + t0
    t = np.maximum(t, dt)
    gain = t**power
    return _restore(x * gain, was_2d)


def clip_symmetric(
    shots: np.ndarray,
    *,
    percentile: Optional[float] = None,
    threshold: Optional[Any] = None,
    per: NormScope = "shot",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Symmetrically clip amplitudes with one threshold per reduction group.

    Exactly one of ``percentile`` or ``threshold`` must be supplied.  The first
    form fits absolute thresholds from ``shots``; the second replays already
    fitted *absolute* thresholds on an aligned array.  Replaying the noisy
    input's threshold is the supported way to clip a paired clean reference.

    Clipping is intentionally separate from normalization: it is nonlinear
    and cannot be undone by :func:`denormalize`.
    """
    if per not in _REDUCE_AXES:
        raise ValueError(f"per must be one of {list(_REDUCE_AXES)}, got {per!r}.")
    if (percentile is None) == (threshold is None):
        raise ValueError("Exactly one of percentile or threshold must be supplied.")

    x, was_2d = _as_3d(_float(shots))
    n_shots, n_traces, _ = x.shape
    if percentile is not None:
        if not 0.0 < float(percentile) <= 100.0:
            raise ValueError(f"percentile must be in (0, 100], got {percentile}.")
        threshold_array = np.quantile(
            np.abs(x),
            float(percentile) / 100.0,
            axis=_REDUCE_AXES[per],
            keepdims=True,
        )
    else:
        threshold_array = np.asarray(threshold, dtype=x.dtype)
        if threshold_array.size == 1:
            # One authored absolute value applies everywhere, independent of
            # the reduction granularity that would have been used for fitting.
            threshold_array = threshold_array.reshape(1, 1, 1)
        elif per == "global":
            threshold_array = threshold_array.reshape(1, 1, 1)
        elif per == "shot":
            threshold_array = threshold_array.reshape(n_shots, 1, 1)
        else:
            threshold_array = threshold_array.reshape(n_shots, n_traces, 1)

    if not np.isfinite(threshold_array).all():
        raise ValueError("clip threshold must contain only finite values.")
    if np.any(threshold_array < 0):
        raise ValueError("clip threshold must be non-negative.")

    clipped = np.clip(x, -threshold_array, threshold_array)
    stats = {"clip_threshold": np.asarray(threshold_array).squeeze()}
    return _restore(clipped.astype(x.dtype, copy=False), was_2d), stats


def normalize(
    shots: np.ndarray,
    mode: NormMode = "max_abs",
    clip_percentile: Optional[float] = None,
    per: NormScope = "shot",
    override_stats: Optional[Dict[str, float]] = None,
    epsilon: float = _EPS,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Normalize with optional absolute-percentile clipping.

    Parameters
    ----------
    mode            : ``"minmax"`` -> [0, 1]; ``"max_abs"`` -> [-1, 1];
                      ``"mean_std"`` -> zero mean, unit std;
                      ``"pan2020_symmetric"`` -> ``(x/max(|x|)+1)/2`` (Pan et al. 2020).
    clip_percentile : percentile of ``|x|`` used to symmetrically clip the
                      input **before** computing stats; ``None`` disables.
    per             : reduction scope — ``"shot"`` (default), ``"trace"``, or ``"global"``.
    override_stats  : pre-computed scalars that bypass on-the-fly reduction
                      (train-set stats at inference, physical bounds, ...).
                      Required keys: ``{"min","max"}`` / ``{"max_abs"}`` /
                      ``{"mean","std"}``. Shape must broadcast to the reduction
                      axes implied by ``per``; mutually exclusive with
                      ``clip_percentile``.
    epsilon         : positive finite denominator floor; recorded by canonical
                      pipeline state and replayed at inference.

    Returns
    -------
    normalized : same shape as ``shots``.
    stats      : reducers actually used (echoes ``override_stats`` when given);
                 includes ``"clip_threshold"`` when ``clip_percentile`` is set.
    """
    if per not in _REDUCE_AXES:
        raise ValueError(f"per must be one of {list(_REDUCE_AXES)}, got {per!r}.")
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not np.isfinite(float(epsilon))
        or float(epsilon) <= 0.0
    ):
        raise ValueError(f"epsilon must be a finite number > 0, got {epsilon!r}.")
    eps = float(epsilon)
    if mode not in _REQUIRED_STATS_KEYS:
        raise ValueError(f"Unknown normalization mode: {mode!r}.")
    if override_stats is not None:
        if clip_percentile is not None:
            raise ValueError(
                "override_stats and clip_percentile are mutually exclusive: "
                "user-supplied stats are authoritative; clip the input "
                "yourself before calling normalize() if needed."
            )
        missing = [k for k in _REQUIRED_STATS_KEYS[mode] if k not in override_stats]
        if missing:
            raise ValueError(
                f"override_stats is missing required keys for mode={mode!r}: "
                f"{missing}. Expected: {list(_REQUIRED_STATS_KEYS[mode])}."
            )

    x, was_2d = _as_3d(_float(shots))
    n_shots, n_traces, _ = x.shape
    axes = _REDUCE_AXES[per]

    stats: Dict[str, Any] = {}

    if override_stats is not None and "clip_threshold" in override_stats:
        x, clip_stats = clip_symmetric(
            x,
            threshold=override_stats["clip_threshold"],
            per=per,
        )
        stats.update(clip_stats)

    if clip_percentile is not None:
        x, clip_stats = clip_symmetric(
            x,
            percentile=clip_percentile,
            per=per,
        )
        stats.update(clip_stats)

    if mode == "minmax":
        if override_stats is not None:
            xmin = np.asarray(override_stats["min"], dtype=x.dtype)
            xmax = np.asarray(override_stats["max"], dtype=x.dtype)
            if per == "shot":
                xmin = xmin.reshape(-1, 1, 1)
                xmax = xmax.reshape(-1, 1, 1)
            elif per == "trace":
                xmin = xmin.reshape(n_shots, n_traces, 1)
                xmax = xmax.reshape(n_shots, n_traces, 1)
        else:
            xmin = x.min(axis=axes, keepdims=True)
            xmax = x.max(axis=axes, keepdims=True)
        out = (x - xmin) / np.maximum(xmax - xmin, eps)
        stats["min"] = np.asarray(xmin).squeeze()
        stats["max"] = np.asarray(xmax).squeeze()
    elif mode == "max_abs":
        if override_stats is not None:
            m = np.asarray(override_stats["max_abs"], dtype=x.dtype)
            if per == "shot":
                m = m.reshape(-1, 1, 1)
            elif per == "trace":
                m = m.reshape(n_shots, n_traces, 1)
        else:
            m = _reduce_max_abs(x, axes)
        out = x / np.maximum(m, eps)
        stats["max_abs"] = np.asarray(m).squeeze()
    elif mode == "pan2020_symmetric":
        # Pan et al. 2020: (x / max(|x|) + 1) / 2  →  [0, 1], zero at 0.5.
        if override_stats is not None:
            m = np.asarray(override_stats["max_abs"], dtype=x.dtype)
            if per == "shot":
                m = m.reshape(-1, 1, 1)
            elif per == "trace":
                m = m.reshape(n_shots, n_traces, 1)
        else:
            m = _reduce_max_abs(x, axes)
        out = (x / np.maximum(m, eps) + 1.0) / 2.0
        stats["max_abs"] = np.asarray(m).squeeze()
    else:  # mean_std
        if override_stats is not None:
            mu = np.asarray(override_stats["mean"], dtype=x.dtype)
            sd = np.asarray(override_stats["std"], dtype=x.dtype)
            if per == "shot":
                mu = mu.reshape(-1, 1, 1)
                sd = sd.reshape(-1, 1, 1)
            elif per == "trace":
                mu = mu.reshape(n_shots, n_traces, 1)
                sd = sd.reshape(n_shots, n_traces, 1)
        else:
            mu = x.mean(axis=axes, keepdims=True)
            sd = x.std(axis=axes, keepdims=True)
        out = (x - mu) / np.maximum(sd, eps)
        stats["mean"] = np.asarray(mu).squeeze()
        stats["std"] = np.asarray(sd).squeeze()

    return _restore(out.astype(x.dtype, copy=False), was_2d), stats


def denormalize(
    normalized: np.ndarray,
    stats: Dict[str, Any],
    mode: NormMode = "max_abs",
    per: NormScope = "shot",
    epsilon: float = _EPS,
) -> np.ndarray:
    """Inverse of ``normalize``: restore the original scale from ``stats``.

    Parameters
    ----------
    normalized : array normalized by a previous call to ``normalize``.
    stats      : dict returned by that ``normalize`` call (``min``/``max``,
                 ``max_abs``, or ``mean``/``std``).
    mode       : must match the mode used during normalization.
    per        : must match the scope used during normalization.
    epsilon    : positive finite denominator floor used during normalization.

    Returns
    -------
    restored : same shape / dtype as ``normalized``.
    """
    if per not in _REDUCE_AXES:
        raise ValueError(f"per must be one of {list(_REDUCE_AXES)}, got {per!r}.")
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not np.isfinite(float(epsilon))
        or float(epsilon) <= 0.0
    ):
        raise ValueError(f"epsilon must be a finite number > 0, got {epsilon!r}.")
    eps = float(epsilon)
    if mode not in _REQUIRED_STATS_KEYS:
        raise ValueError(f"Unknown normalization mode: {mode!r}.")

    x, was_2d = _as_3d(_float(normalized))
    n_shots, n_traces, _ = x.shape

    if per == "global":
        shape = (1, 1, 1)
    elif per == "shot":
        shape = (-1, 1, 1)
    else:  # trace
        shape = (n_shots, n_traces, 1)

    if mode == "minmax":
        xmin = np.asarray(stats["min"], dtype=x.dtype).reshape(shape)
        xmax = np.asarray(stats["max"], dtype=x.dtype).reshape(shape)
        out = x * np.maximum(xmax - xmin, eps) + xmin
    elif mode == "max_abs":
        m = np.asarray(stats["max_abs"], dtype=x.dtype).reshape(shape)
        out = x * np.maximum(m, eps)
    elif mode == "pan2020_symmetric":
        # Inverse of (x/m + 1) / 2:  x = (normalized * 2 - 1) * m
        m = np.asarray(stats["max_abs"], dtype=x.dtype).reshape(shape)
        out = (x * 2.0 - 1.0) * np.maximum(m, eps)
    else:  # mean_std
        mu = np.asarray(stats["mean"], dtype=x.dtype).reshape(shape)
        sd = np.asarray(stats["std"], dtype=x.dtype).reshape(shape)
        out = x * np.maximum(sd, eps) + mu

    return _restore(out.astype(x.dtype, copy=False), was_2d)


def inverse_spherical_divergence_correction(
    corrected: np.ndarray,
    dt: float,
    t0: float = 0.0,
    power: float = 1.0,
) -> np.ndarray:
    """Undo ``spherical_divergence_correction`` by dividing by ``(t + t0) ** power``.

    Parameters
    ----------
    dt    : sampling interval (s); must be > 0.
    t0    : time of the first sample (s); clamped to ``dt`` to avoid division by zero.
    power : exponent used during forward correction. Default ``1.0``.

    Returns
    -------
    restored : same shape / float dtype as ``corrected``.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}.")
    x, was_2d = _as_3d(_float(corrected))
    n_time = x.shape[-1]
    t = np.arange(n_time, dtype=x.dtype) * dt + t0
    t = np.maximum(t, dt)
    gain = t**power
    return _restore(x / gain, was_2d)


def _gen_uniform_starts(length: int, patch_len: int, stride: int) -> np.ndarray:
    """Regular-grid starts with the last position anchored to ``length - patch_len``."""
    if patch_len <= 0:
        raise ValueError(f"patch length must be positive, got {patch_len}.")
    if stride <= 0:
        raise ValueError(f"patch stride must be positive, got {stride}.")
    if length <= patch_len:
        return np.asarray([0], dtype=np.int64)
    last_valid = length - patch_len
    starts = list(range(0, last_valid + 1, stride))
    if starts[-1] != last_valid:
        starts.append(last_valid)
    return np.asarray(starts, dtype=np.int64)
