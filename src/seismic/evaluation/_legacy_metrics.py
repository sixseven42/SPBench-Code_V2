"""Per-shot, energy-binned, and frequency-binned inference metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ._legacy_scalar import (
    SSIM,
    _mae_per_sample_numpy,
    _mse_per_sample_numpy,
    _psnr_per_sample_numpy,
    _rmse_per_sample_numpy,
    _snr_per_sample_numpy,
)


def compute_shot_metrics(
    pred_shots: np.ndarray,
    target_shots: np.ndarray,
    metric_names: List[str],
    *,
    psnr_peak: float = 1.0,
    ssim_data_range: float = 2.0,
    eps: float = 1e-12,
    snr_min_signal_energy: float = 0.0,
    ssim_window_size: int = 11,
    ssim_sigma: float = 1.5,
    ssim_k1: float = 0.01,
    ssim_k2: float = 0.03,
    mask: Optional[np.ndarray] = None,
    strict_sample_mean: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Compute per-shot metrics and their means.

    Parameters
    ----------
    pred_shots      : ``(n_shots, n_traces, n_time)``.
    target_shots    : same shape as ``pred_shots``.
    metric_names    : list of metric names; supported: ``mse``, ``rmse``, ``mae``,
                      ``snr``, ``psnr``, ``ssim``.
    psnr_peak       : maximum amplitude (peak) for PSNR. For ``max_abs``
                      normalized data in ``[-1, 1]`` this is ``1.0``, **not**
                      the peak-to-peak range ``2.0``.
    ssim_data_range : peak-to-peak range for SSIM (``L`` in Wang et al. 2004).
                      For ``max_abs`` ``[-1, 1]`` data this is ``2.0``.
    eps             : small constant to avoid division by zero / log of zero.
    snr_min_signal_energy : samples below this target energy are excluded from SNR.
    ssim_window_size, ssim_sigma, ssim_k1, ssim_k2 : SSIM construction values.
    mask            : optional boolean array of same shape as pred_shots.
                      ``True`` = evaluate this position (missing trace).
                      When ``None``, all positions are evaluated (backward
                      compatible). Scalar metrics (MSE/MAE/RMSE/SNR/PSNR)
                      are computed only on masked positions; SSIM is
                      computed on the full image with observed positions
                      filled from target_shots.
    strict_sample_mean : when true, reject every non-finite per-sample value
                      and use a float64 arithmetic mean. The default retains
                      the legacy ``nanmean`` behavior.

    Returns
    -------
    per_shot : ``{metric_name: (n_shots,) ndarray}``.
    mean     : ``{metric_name: float}`` — mean over shots.
    """
    if pred_shots.shape != target_shots.shape:
        raise ValueError(f"Shape mismatch: pred {pred_shots.shape} vs target {target_shots.shape}.")
    if not isinstance(strict_sample_mean, bool):
        raise ValueError("strict_sample_mean must be a boolean")
    if mask is not None and mask.shape != pred_shots.shape:
        raise ValueError(f"Mask shape {mask.shape} != pred shape {pred_shots.shape}.")

    pred = pred_shots.astype(np.float32)
    tgt = target_shots.astype(np.float32)
    use_mask = mask is not None
    if use_mask:
        mask_float = mask.astype(np.float32)
        counts = mask_float.sum(axis=(1, 2))  # (n_shots,) masked pixels per shot
        empty_shots = counts == 0
        counts = np.maximum(counts, 1)  # avoid div-by-zero on empty shots
    else:
        counts = None

    if use_mask:
        sq_err = (pred - tgt) ** 2
        sq_err[~mask] = 0.0
        mse_arr = sq_err.sum(axis=(1, 2)) / counts

        abs_err = np.abs(pred - tgt)
        abs_err[~mask] = 0.0
        mae_arr = abs_err.sum(axis=(1, 2)) / counts

        # Shots with no masked pixels carry no evaluation signal; mark them
        # NaN so ``nanmean`` skips them (same convention as the SNR branch).
        # NaN propagates into ``rmse_arr`` and ``psnr_arr`` below.
        mse_arr[empty_shots] = np.nan
        mae_arr[empty_shots] = np.nan

        rmse_arr = np.sqrt(mse_arr)

        signal_power = ((tgt**2) * mask_float).sum(axis=(1, 2))
        noise_power = ((pred - tgt) ** 2 * mask_float).sum(axis=(1, 2))
        ratio = signal_power / np.maximum(noise_power, eps)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr_arr = 10.0 * np.log10(ratio)
        snr_arr = np.where((signal_power == 0.0) & (noise_power == 0.0), np.nan, snr_arr)
        if snr_min_signal_energy > 0.0:
            snr_arr = np.where(signal_power < snr_min_signal_energy, np.nan, snr_arr)

        psnr_arr = 10.0 * np.log10((psnr_peak**2) / np.maximum(mse_arr, eps))
    else:
        mse_arr = _mse_per_sample_numpy(pred, tgt)
        mae_arr = _mae_per_sample_numpy(pred, tgt)
        rmse_arr = _rmse_per_sample_numpy(pred, tgt)
        snr_arr = _snr_per_sample_numpy(pred, tgt, eps, min_signal_energy=snr_min_signal_energy)
        psnr_arr = _psnr_per_sample_numpy(pred, tgt, psnr_peak, eps)

    per_shot: Dict[str, np.ndarray] = {}
    mean: Dict[str, float] = {}

    for name in metric_names:
        name_lower = name.lower()
        if name_lower == "mse":
            arr = mse_arr
        elif name_lower == "rmse":
            arr = rmse_arr
        elif name_lower == "mae":
            arr = mae_arr
        elif name_lower == "snr":
            arr = snr_arr
        elif name_lower == "psnr":
            arr = psnr_arr
        elif name_lower == "ssim":
            if use_mask:
                ssim_pred = np.where(mask, pred, tgt)
            else:
                ssim_pred = pred
            arr = _compute_ssim_per_shot(
                ssim_pred,
                tgt,
                ssim_data_range,
                window_size=ssim_window_size,
                sigma=ssim_sigma,
                k1=ssim_k1,
                k2=ssim_k2,
            )
            if use_mask:
                # Empty-mask shots degenerate to SSIM(target, target) == 1.0;
                # mark them NaN so ``nanmean`` skips them like the other metrics.
                arr = np.where(empty_shots, np.nan, arr)
        else:
            raise ValueError(f"Unsupported metric for per-shot computation: {name!r}")
        per_shot[name_lower] = arr
        if strict_sample_mean:
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"Metric {name_lower!r} contains a non-finite per-sample "
                    "value; strict_sample_mean never drops samples."
                )
            val = float(np.mean(arr, dtype=np.float64))
        else:
            val = float(np.nanmean(arr))
        if not strict_sample_mean:
            if name_lower == "mse":
                pass  # keep full precision
            elif name_lower in ("mae", "rmse"):
                val = round(val, 6)
            elif name_lower in ("snr", "psnr", "ssim"):
                val = round(val, 4)
            else:
                val = round(val, 2)
        mean[name_lower] = val

    return per_shot, mean


def _compute_ssim_per_shot(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> np.ndarray:
    """SSIM for each shot; pred/target are ``(n_shots, n_traces, n_time)``."""
    n_shots = pred.shape[0]
    ssim_metric = SSIM(
        data_range=data_range,
        window_size=window_size,
        sigma=sigma,
        k1=k1,
        k2=k2,
    )
    values = np.empty(n_shots, dtype=np.float32)
    for i in range(n_shots):
        pred_t = torch.from_numpy(pred[i]).unsqueeze(0).unsqueeze(0)
        tgt_t = torch.from_numpy(target[i]).unsqueeze(0).unsqueeze(0)
        values[i] = ssim_metric(pred_t, tgt_t)
    return values


def compute_binned_metrics(
    pred_shots: np.ndarray,
    target_shots: np.ndarray,
    dt: float,
    *,
    eb_enabled: bool = True,
    eb_bins: Sequence[Tuple[int, int]] = ((5, 20), (20, 40), (40, 70), (70, 100)),
    eb_smooth_sigma: float = 1.0,
    fb_enabled: bool = True,
    fb_rel_threshold: float = 0.001,
    fb_band_ratios: Sequence[float] = (0.20, 0.30, 0.30, 0.20),
    fb_band_names: Sequence[str] = ("low", "mid", "high", "very_high"),
    fb_taper_width: Optional[float] = None,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """Compute mean EB-WSE and FB-FRE metrics over all shots.

    EB-WSE reports normalized error (``ne``) and SNR (``snr``) per energy
    percentile bin. FB-FRE estimates an effective frequency band from the clean
    volume, splits it into adaptive bands, and reports per-band ``ne``,
    ``snr``, and an energy ratio computed on band-pass filtered shots.

    Parameters
    ----------
    pred_shots       : ``(n_shots, n_traces, n_time)``.
    target_shots     : same shape as ``pred_shots``.
    dt               : time sampling interval in seconds.
    eb_enabled       : whether to compute EB-WSE diagnostics.
    eb_bins          : sequence of ``(low_percentile, high_percentile)`` tuples.
    eb_smooth_sigma  : Gaussian smoothing sigma for the EB-WSE energy map.
    fb_enabled       : whether to compute FB-FRE diagnostics.
    fb_rel_threshold : fraction of peak power used to define the effective band.
    fb_band_ratios   : relative widths of the adaptive FB-FRE bands; must sum to 1.
    fb_band_names    : name for each adaptive FB-FRE band.
    fb_taper_width   : optional cap on the cosine taper width in Hz. When
        ``None``, each band uses ``0.1 * band_width`` as its taper width.
        When a positive float is given, the actual taper is
        ``min(0.1 * band_width, fb_taper_width)``. ``0.0`` disables tapering
        (rectangular passband).
    eps              : small constant to avoid division by zero.

    Returns
    -------
    mean : ``{metric_key: float | list | None}`` — mean over shots. Non-finite
           values are replaced with ``None`` so the result is JSON-serializable.
           Empty when both EB-WSE and FB-FRE are disabled.
    """
    if not eb_enabled and not fb_enabled:
        return {}

    if pred_shots.shape != target_shots.shape:
        raise ValueError(f"Shape mismatch: pred {pred_shots.shape} vs target {target_shots.shape}.")

    n_shots = pred_shots.shape[0]
    pred = pred_shots.astype(np.float64, copy=False)
    tgt = target_shots.astype(np.float64, copy=False)

    def _sanitize_for_json(value: float) -> Optional[float]:
        """Cap infinities and replace NaN so JSON output stays standard.

        ``inf`` / ``-inf`` are replaced with large finite caps; ``nan`` becomes
        ``None``.
        """
        if np.isnan(value):
            return None
        if np.isposinf(value):
            return 999.0
        if np.isneginf(value):
            return -999.0
        return value

    mean: Dict[str, Any] = {}

    if eb_enabled:
        from ._legacy_energy import energy_binned_weak_signal_metrics

        # Run shot 0 first to discover the bin keys (default keys are named;
        # custom keys follow ``bin_low_high``) and seed the accumulators.
        eb_sample = energy_binned_weak_signal_metrics(
            tgt[0], pred[0], bins=eb_bins, smooth_sigma=eb_smooth_sigma, eps=eps
        )
        eb_keys = list(eb_sample.keys())
        eb_sums: Dict[str, Dict[str, float]] = {key: {"ne": 0.0, "snr": 0.0} for key in eb_keys}
        eb_counts: Dict[str, Dict[str, int]] = {key: {"ne": 0, "snr": 0} for key in eb_keys}

        def _accumulate_eb(eb_result: Dict[str, Dict[str, float]]) -> None:
            # Skip non-finite values so a single empty bin cannot poison
            # the running sum with NaN/inf.
            for key in eb_keys:
                ne_val = eb_result[key]["NE"]
                snr_val = eb_result[key]["SNR"]
                if np.isfinite(ne_val):
                    eb_sums[key]["ne"] += ne_val
                    eb_counts[key]["ne"] += 1
                if np.isfinite(snr_val):
                    eb_sums[key]["snr"] += snr_val
                    eb_counts[key]["snr"] += 1

        _accumulate_eb(eb_sample)
        for i in range(1, n_shots):
            _accumulate_eb(
                energy_binned_weak_signal_metrics(
                    tgt[i],
                    pred[i],
                    bins=eb_bins,
                    smooth_sigma=eb_smooth_sigma,
                    eps=eps,
                )
            )

        for key in eb_keys:
            ne_mean = (
                eb_sums[key]["ne"] / eb_counts[key]["ne"]
                if eb_counts[key]["ne"] > 0
                else float("nan")
            )
            snr_mean = (
                eb_sums[key]["snr"] / eb_counts[key]["snr"]
                if eb_counts[key]["snr"] > 0
                else float("nan")
            )
            mean[f"eb_wse_{key}_ne"] = _sanitize_for_json(round(ne_mean, 6))
            mean[f"eb_wse_{key}_snr"] = _sanitize_for_json(round(snr_mean, 6))

    if fb_enabled:
        from ._legacy_frequency import (
            _bandpass_filter,
            build_auto_bands,
            estimate_effective_band,
        )

        # Estimate effective band on the full clean volume and reuse bands per shot.
        f_min, f_max = estimate_effective_band(tgt, dt=dt, rel_threshold=fb_rel_threshold)
        bands = build_auto_bands(f_min, f_max, ratios=fb_band_ratios, names=fb_band_names)
        fb_sums: Dict[str, Dict[str, float]] = {
            band_name: {"ne": 0.0, "snr": 0.0, "energy_ratio": 0.0} for band_name, _ in bands
        }

        for i in range(n_shots):
            total_energy = float(np.sum(tgt[i] ** 2))
            for band_name, (fmin, fmax) in bands:
                band_width = fmax - fmin
                taper_width = 0.1 * band_width
                if fb_taper_width is not None:
                    taper_width = min(taper_width, fb_taper_width)
                ref_band = _bandpass_filter(tgt[i], dt, fmin, fmax, taper_width=taper_width)
                pred_band = _bandpass_filter(pred[i], dt, fmin, fmax, taper_width=taper_width)
                diff = pred_band - ref_band
                ref_energy = float(np.sum(ref_band**2))
                err_energy = float(np.sum(diff**2))
                ne = float(np.sqrt(err_energy) / (np.sqrt(ref_energy) + eps))
                if ref_energy > 0.0:
                    snr = float(10.0 * np.log10(ref_energy / (err_energy + eps)))
                else:
                    snr = float("-inf")
                energy_ratio = float(ref_energy / (total_energy + eps))
                fb_sums[band_name]["ne"] += ne
                fb_sums[band_name]["snr"] += snr
                fb_sums[band_name]["energy_ratio"] += energy_ratio

        for band_name, (fmin, fmax) in bands:
            mean[f"fb_fre_{band_name}_ne"] = _sanitize_for_json(
                round(fb_sums[band_name]["ne"] / n_shots, 6)
            )
            mean[f"fb_fre_{band_name}_snr"] = _sanitize_for_json(
                round(fb_sums[band_name]["snr"] / n_shots, 6)
            )
            mean[f"fb_fre_{band_name}_energy_ratio"] = _sanitize_for_json(
                round(fb_sums[band_name]["energy_ratio"] / n_shots, 6)
            )
            mean[f"fb_fre_{band_name}_frequency_range_hz"] = [
                round(float(fmin), 4),
                round(float(fmax), 4),
            ]

    return mean
