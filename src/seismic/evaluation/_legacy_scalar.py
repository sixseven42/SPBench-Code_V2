"""Retained float32 scalar kernels from reference 2a8525b; no old registry."""

from typing import Dict, Tuple
import numpy as np
import torch
from torch.nn import functional as F

_EPS = 1e-12


class BaseMetric:
    """Common metric interface; ``__call__(pred, target) -> float`` (or 0-d Tensor)."""

    higher_is_better: bool = True

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        raise NotImplementedError


def _prepare(
    pred: torch.Tensor, target: torch.Tensor, name: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shape-check, detach from autograd, and cast to float32."""
    if pred.shape != target.shape:
        raise ValueError(
            f"{name}: pred shape {tuple(pred.shape)} != target shape {tuple(target.shape)}."
        )
    pred = pred.detach().to(dtype=torch.float32)
    target = target.detach().to(dtype=torch.float32)
    return pred, target


def _reduce_axes(t: np.ndarray) -> Tuple[int, ...]:
    """Axes to reduce for per-sample statistics (all except leading batch dim)."""
    return tuple(range(1, t.ndim))


def _mse_per_sample_numpy(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    axes = _reduce_axes(pred)
    return ((pred - target) ** 2).mean(axis=axes)


def _mae_per_sample_numpy(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    axes = _reduce_axes(pred)
    return np.abs(pred - target).mean(axis=axes)


def _rmse_per_sample_numpy(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sqrt(_mse_per_sample_numpy(pred, target))


def _snr_per_sample_numpy(
    pred: np.ndarray,
    target: np.ndarray,
    eps: float = _EPS,
    min_signal_energy: float = 0.0,
) -> np.ndarray:
    axes = _reduce_axes(target)
    signal = (target**2).sum(axis=axes)
    noise = ((pred - target) ** 2).sum(axis=axes)
    # Clamp both powers so zero-signal samples stay finite instead of -inf;
    # the (0, 0) case remains undefined (NaN) below.
    ratio = np.maximum(signal, eps) / np.maximum(noise, eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = 10.0 * np.log10(ratio)
    # signal=0, noise=0 -> nan (0/0 undefined)
    snr = np.where((signal == 0.0) & (noise == 0.0), np.nan, snr)
    if min_signal_energy > 0.0:
        snr = np.where(signal < min_signal_energy, np.nan, snr)
    return snr


def _psnr_per_sample_numpy(
    pred: np.ndarray, target: np.ndarray, peak: float, eps: float = _EPS
) -> np.ndarray:
    mse = _mse_per_sample_numpy(pred, target)
    return 10.0 * np.log10((peak**2) / np.maximum(mse, eps))


class SSIM(BaseMetric):
    """Structural similarity index (SSIM) averaged over samples, channels, and windows.

    Formula (per window, per channel)
    ---------------------------------
    SSIM(x, y) =
        ( (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2) )
      / ( (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x ** 2 + sigma_y ** 2 + C2) )

    where ``mu_x``, ``mu_y`` are Gaussian-weighted local means, ``sigma_x``,
    ``sigma_y`` local stds, ``sigma_xy`` the local covariance, and
    ``C1 = (K1 * data_range) ** 2``, ``C2 = (K2 * data_range) ** 2``.

    Reference: Wang, Bovik, Sheikh, Simoncelli, "Image Quality Assessment:
    From Error Visibility to Structural Similarity", IEEE TIP 13(4), 2004.

    Parameters
    ----------
    data_range  : peak-to-peak range of the target signal (see :class:`PSNR`).
    window_size : odd integer >= 3; side length of the Gaussian window. Default 11.
    sigma       : stddev of the Gaussian window in pixels. Default 1.5.
    k1, k2      : stability constants from the paper. Defaults 0.01 / 0.03.

    Inputs / Returns
    ----------------
    pred, target : ``(B, C, H, W)`` or ``(B, H, W)`` (auto-promoted to ``C=1``);
                   spatial sides must be >= ``window_size``.
    returns      : python ``float`` in roughly ``[-1, 1]`` (1 = identical);
                   averaged over every (B, C, window) position. Higher is better.
    """

    higher_is_better = True

    def __init__(
        self,
        data_range: float = 1.0,
        window_size: int = 11,
        sigma: float = 1.5,
        k1: float = 0.01,
        k2: float = 0.03,
    ) -> None:
        if data_range <= 0:
            raise ValueError(f"data_range must be > 0, got {data_range}.")
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError(f"window_size must be odd and >= 3, got {window_size}.")
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}.")
        self.data_range = float(data_range)
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        self.k1 = float(k1)
        self.k2 = float(k2)
        # (channels, dtype, device) -> depthwise Gaussian kernel (C, 1, W, W).
        self._kernel_cache: Dict[Tuple[int, torch.dtype, str], torch.Tensor] = {}

    def _gaussian_kernel(
        self, channels: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        key = (channels, dtype, str(device))
        cached = self._kernel_cache.get(key)
        if cached is not None:
            return cached
        coords = (
            torch.arange(self.window_size, dtype=dtype, device=device)
            - (self.window_size - 1) / 2.0
        )
        g1d = torch.exp(-(coords**2) / (2.0 * self.sigma**2))
        g1d = g1d / g1d.sum()
        g2d = g1d[:, None] * g1d[None, :]  # (W, W)
        kernel = g2d.expand(channels, 1, self.window_size, self.window_size).contiguous()
        self._kernel_cache[key] = kernel
        return kernel

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        pred, target = _prepare(pred, target, "SSIM")
        if pred.dim() == 3:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)
        elif pred.dim() != 4:
            raise ValueError(f"SSIM expects (B, C, H, W) or (B, H, W); got ndim={pred.dim()}.")
        _, c, h, w = pred.shape
        if h < self.window_size or w < self.window_size:
            raise ValueError(
                f"SSIM: spatial size ({h}, {w}) smaller than window_size {self.window_size}."
            )

        kernel = self._gaussian_kernel(c, pred.dtype, pred.device)

        # Valid (no-padding) convolution: every window is fully supported.
        def _filt(x: torch.Tensor) -> torch.Tensor:
            return F.conv2d(x, kernel, padding=0, groups=c)

        mu_x = _filt(pred)
        mu_y = _filt(target)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = _filt(pred * pred) - mu_x2
        sigma_y2 = _filt(target * target) - mu_y2
        sigma_xy = _filt(pred * target) - mu_xy

        c1 = (self.k1 * self.data_range) ** 2
        c2 = (self.k2 * self.data_range) ** 2

        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        return (numerator / denominator).mean().item()
