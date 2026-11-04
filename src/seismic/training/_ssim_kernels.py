"""Retained SSIM composite formulas; validity and epoch populations belong to losses.py."""

from typing import Any, Dict, Optional
import torch
from torch import nn
from torch.nn import functional as F


class ANetSSIML1Loss(nn.Module):
    """ANet hybrid loss ``-SSIM(pred, target) + lambda_l1 * L1(pred, target)``.

    Reproduces the hybrid loss of Yu and Wu (IEEE TGRS 2022,
    DOI 10.1109/TGRS.2021.3068279): SSIM uses per-sample global-patch
    statistics (paper Eq. (1)-(6), ``c3 = c2 / 2`` merged form) and L1 is the
    plain mean absolute error.  The loss equals ``-1`` for a perfect
    reconstruction; this matches the paper and must not be shifted to
    ``1 - SSIM``.  ``lambda_l1`` weights the L1 term (paper: 1.0).
    """

    def __init__(
        self,
        lambda_l1: float = 1.0,
        ssim_mode: str = "global_patch",
        c1: float = 1.0e-4,
        c2: float = 9.0e-4,
    ) -> None:
        super().__init__()
        if ssim_mode != "global_patch":
            raise ValueError(
                f"ANetSSIML1Loss supports ssim_mode='global_patch' only, got {ssim_mode!r}."
            )
        if c1 <= 0 or c2 <= 0:
            raise ValueError(f"c1 and c2 must be positive, got c1={c1}, c2={c2}.")
        self.lambda_l1 = float(lambda_l1)
        self.ssim_mode = ssim_mode
        self.c1 = float(c1)
        self.c2 = float(c2)

    def _global_patch_ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-sample SSIM from global-patch statistics; returns shape ``(B,)``."""
        x = pred.flatten(start_dim=1)
        y = target.flatten(start_dim=1)
        mu_x = x.mean(dim=1)
        mu_y = y.mean(dim=1)
        var_x = x.var(dim=1, unbiased=False)
        var_y = y.var(dim=1, unbiased=False)
        cov_xy = (x * y).mean(dim=1) - mu_x * mu_y
        numerator = (2.0 * mu_x * mu_y + self.c1) * (2.0 * cov_xy + self.c2)
        denominator = (mu_x.square() + mu_y.square() + self.c1) * (var_x + var_y + self.c2)
        return numerator / denominator

    def components(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Return ``loss_total`` / ``loss_ssim`` / ``loss_l1`` / ``ssim`` tensors."""
        ssim = self._global_patch_ssim(pred, target).mean()
        loss_ssim = -ssim
        loss_l1 = (pred - target).abs().flatten(start_dim=1).mean(dim=1).mean()
        loss_total = loss_ssim + self.lambda_l1 * loss_l1
        return {
            "loss_total": loss_total,
            "loss_ssim": loss_ssim,
            "loss_l1": loss_l1,
            "ssim": ssim,
        }

    def forward(
        self,
        pred: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        **extras: Any,
    ) -> torch.Tensor:
        if target is None:
            raise ValueError("ANetSSIML1Loss requires `target`.")
        return self.components(pred, target)["loss_total"]


def _gaussian_window_1d(size: int, sigma: float) -> torch.Tensor:
    """1D Gaussian window, normalised to sum to 1."""
    coords = torch.arange(size, dtype=torch.float32)
    half = (size - 1) / 2.0
    g = torch.exp(-((coords - half) ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def _create_gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    """2D Gaussian window ``(channels, 1, window_size, window_size)``."""
    w1d = _gaussian_window_1d(window_size, sigma)
    w2d = torch.outer(w1d, w1d)  # (WS, WS)
    w2d = w2d.unsqueeze(0).unsqueeze(0)  # (1, 1, WS, WS)
    return w2d.expand(channels, 1, window_size, window_size)


class WRDLSSIMHuberLoss(nn.Module):
    """WRDL hybrid loss: ``ssim_weight * (1 - SSIM) + huber_weight * Huber``.

    SSIM uses a local Gaussian window (not global-patch), matching the WRDL
    paper's structural similarity formulation.  Huber uses the standard
    piecewise definition with configurable delta.

    All terms and the total loss are scalar tensors suitable for backprop.

    Parameters
    ----------
    ssim_weight : weight of the SSIM term. Default 1.0.
    huber_weight : weight of the Huber term. Default 1.0.
    huber_delta : Huber transition threshold. Default 1.0.
    window_size : Gaussian window size for local SSIM. Default 11.
    window_sigma : Gaussian sigma for SSIM window. Default 1.5.
    data_range : data value range for SSIM C1/C2 computation. Default 2.0
        (for [-1, 1] normalised data).
    c1_factor : C1 = (c1_factor * data_range)^2. Default 0.01.
    c2_factor : C2 = (c2_factor * data_range)^2. Default 0.03.
    """

    def __init__(
        self,
        ssim_weight: float = 1.0,
        huber_weight: float = 1.0,
        huber_delta: float = 1.0,
        window_size: int = 11,
        window_sigma: float = 1.5,
        data_range: float = 2.0,
        c1_factor: float = 0.01,
        c2_factor: float = 0.03,
    ) -> None:
        super().__init__()
        if ssim_weight < 0 or huber_weight < 0:
            raise ValueError("Loss weights must be non-negative.")
        if huber_delta <= 0:
            raise ValueError(f"huber_delta must be positive, got {huber_delta}.")
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError(f"window_size must be an odd integer >= 3, got {window_size}.")

        self.ssim_weight = float(ssim_weight)
        self.huber_weight = float(huber_weight)
        self.huber_delta = float(huber_delta)
        self.window_size = int(window_size)
        self.window_sigma = float(window_sigma)
        self.data_range = float(data_range)
        self.c1 = (c1_factor * data_range) ** 2
        self.c2 = (c2_factor * data_range) ** 2

    def _local_ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-channel local-window SSIM; returns scalar mean across batch and space."""
        C = pred.shape[1]
        window = _create_gaussian_window(self.window_size, self.window_sigma, C).to(
            device=pred.device, dtype=pred.dtype
        )
        pad = self.window_size // 2

        # Local means
        mu_p = F.conv2d(pred, window, padding=pad, groups=C)
        mu_t = F.conv2d(target, window, padding=pad, groups=C)

        mu_p_sq = mu_p.square()
        mu_t_sq = mu_t.square()
        mu_pt = mu_p * mu_t

        # Local variances and covariance
        sigma_p_sq = F.conv2d(pred.square(), window, padding=pad, groups=C) - mu_p_sq
        sigma_t_sq = F.conv2d(target.square(), window, padding=pad, groups=C) - mu_t_sq
        sigma_pt = F.conv2d(pred * target, window, padding=pad, groups=C) - mu_pt

        # SSIM map
        numerator = (2.0 * mu_pt + self.c1) * (2.0 * sigma_pt + self.c2)
        denominator = (mu_p_sq + mu_t_sq + self.c1) * (sigma_p_sq + sigma_t_sq + self.c2)
        ssim_map = numerator / (denominator + 1e-8)

        return ssim_map.mean()

    def _huber(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Standard Huber loss, mean reduction."""
        diff = pred - target
        abs_diff = diff.abs()
        quadratic = 0.5 * diff.square()
        linear = self.huber_delta * (abs_diff - 0.5 * self.huber_delta)
        mask = abs_diff <= self.huber_delta
        loss = torch.where(mask, quadratic, linear)
        return loss.mean()

    def components(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return ``loss_total`` / ``loss_ssim`` / ``loss_huber`` / ``ssim`` tensors."""
        ssim_val = self._local_ssim(pred, target)
        loss_ssim = 1.0 - ssim_val
        loss_huber = self._huber(pred, target)
        loss_total = self.ssim_weight * loss_ssim + self.huber_weight * loss_huber
        return {
            "loss_total": loss_total,
            "loss_ssim": loss_ssim,
            "loss_huber": loss_huber,
            "ssim": ssim_val,
        }

    def forward(
        self,
        pred: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        **extras: Any,
    ) -> torch.Tensor:
        if target is None:
            raise ValueError("WRDLSSIMHuberLoss requires `target`.")
        return self.components(pred, target)["loss_total"]
