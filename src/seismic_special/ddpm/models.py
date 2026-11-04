"""Shared standard conditional DDPM implementation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_embedding(
    t: torch.Tensor,
    dim: int,
    max_period: float = 10000.0,
) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class _TimeEmbedding(nn.Module):
    def __init__(self, out_dim: int, base_dim: int = 128) -> None:
        super().__init__()
        self.base_dim = base_dim
        self.net = nn.Sequential(
            nn.Linear(base_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(_sinusoidal_embedding(t, self.base_dim))


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, num_groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(num_groups, in_ch), in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(min(num_groups, out_ch), out_ch)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_emb_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        t_out = self.time_proj(t_emb)
        while t_out.dim() < h.dim():
            t_out = t_out.unsqueeze(-1)
        h = h + t_out
        h = self.conv2(self.act2(self.norm2(h)))
        skip_x = self.skip(x) if self.skip is not None else x
        return h + skip_x


class _SelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)

        head_dim = channels // self.num_heads
        scale = head_dim**-0.5
        q = q.reshape(batch, self.num_heads, head_dim, height * width).permute(0, 1, 3, 2)
        k = k.reshape(batch, self.num_heads, head_dim, height * width)
        v = v.reshape(batch, self.num_heads, head_dim, height * width).permute(0, 1, 3, 2)

        attn = F.softmax((q @ k) * scale, dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(batch, channels, height, width)
        return x + self.proj(out)


class _Downsample(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Upsample(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))


class ConditionalDDPMUNet(nn.Module):
    """Conditional U-Net that predicts diffusion noise from ``[condition, x_t]``."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8),
        time_emb_dim: int = 256,
        num_res_blocks: int = 1,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        chs = [base_channels * m for m in channel_mults]
        self.time_emb = _TimeEmbedding(time_emb_dim)
        self.input_conv = nn.Conv2d(in_channels, chs[0], kernel_size=3, padding=1)

        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        enc_chs: List[int] = []

        prev = chs[0]
        for level, channels in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(_ResBlock(prev, channels, time_emb_dim))
                prev = channels
            enc_chs.append(prev)
            self.enc_blocks.append(blocks)
            if level < len(chs) - 1:
                self.downsamples.append(_Downsample(prev))

        self.mid_block1 = _ResBlock(prev, prev, time_emb_dim)
        self.mid_attn = _SelfAttention(prev) if use_attention else nn.Identity()
        self.mid_block2 = _ResBlock(prev, prev, time_emb_dim)

        self.dec_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in range(len(chs) - 1, -1, -1):
            channels = chs[level]
            blocks = nn.ModuleList()
            in_ch = prev + enc_chs[level]
            for _ in range(num_res_blocks):
                blocks.append(_ResBlock(in_ch, channels, time_emb_dim))
                in_ch = channels
            if level > 0:
                self.upsamples.append(_Upsample(prev))
            prev = channels
            self.dec_blocks.append(blocks)

        self.out_norm = nn.GroupNorm(min(8, prev), prev)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(prev, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            # Scalar timestep: broadcast to the whole batch
            t = t.unsqueeze(0).expand(x.shape[0])
        if t.dim() > 1:
            t = t.squeeze(-1)  # accept (B, 1)
        if t.shape[0] != x.shape[0]:
            raise ValueError(f"t batch size ({t.shape[0]}) must match x batch size ({x.shape[0]})")
        t_emb = self.time_emb(t)
        h = self.input_conv(x)

        skips: List[torch.Tensor] = []
        for blocks, downsample in zip(self.enc_blocks, list(self.downsamples) + [None]):
            for block in blocks:
                h = block(h, t_emb)
            skips.append(h)
            if downsample is not None:
                h = downsample(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for blocks, upsample, skip in zip(
            self.dec_blocks, list(self.upsamples) + [None], reversed(skips)
        ):
            if upsample is not None:
                h = upsample(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = torch.cat([skip, h], dim=1)
            for block in blocks:
                h = block(h, t_emb)

        return self.out_conv(self.out_act(self.out_norm(h)))


class DDPMNoiseScheduler:
    """Standard DDPM scheduler for one denoising variable ``x_t``."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1.0e-4,
        beta_end: float = 0.02,
    ) -> None:
        self.num_timesteps = int(num_timesteps)

        betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self._betas = betas.float()
        self._alphas = alphas.float()
        self._alphas_cumprod = alphas_cumprod.float()
        self._alphas_cumprod_prev = alphas_cumprod_prev.float()
        self._sqrt_alphas_cumprod = self._alphas_cumprod.sqrt()
        self._sqrt_one_minus_alphas_cumprod = (1.0 - self._alphas_cumprod).sqrt()
        self._posterior_variance = (
            self._betas * (1.0 - self._alphas_cumprod_prev) / (1.0 - self._alphas_cumprod)
        )

    def to(self, device: torch.device) -> "DDPMNoiseScheduler":
        for name, value in list(self.__dict__.items()):
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device))
        return self

    def add_noise(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if eps is None:
            eps = torch.randn_like(x_0)
        # Move schedule tensors once instead of copying them on every call
        if self._alphas_cumprod.device != x_0.device:
            self.to(x_0.device)
        a_bar = self._alphas_cumprod[t]
        while a_bar.dim() < x_0.dim():
            a_bar = a_bar.unsqueeze(-1)
        x_t = a_bar.sqrt() * x_0 + (1.0 - a_bar).sqrt() * eps
        return x_t, eps

    @torch.inference_mode()
    def predict_x0_from_eps(
        self, x_t: torch.Tensor, eps_pred: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        a_bar = self._alphas_cumprod[t].to(x_t.device)
        while a_bar.dim() < x_t.dim():
            a_bar = a_bar.unsqueeze(-1)
        return (x_t - (1.0 - a_bar).sqrt() * eps_pred) / a_bar.sqrt().clamp(min=1.0e-8)

    @torch.inference_mode()
    def sample_prev_step(
        self,
        model: nn.Module,
        condition: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.cat([condition, x_t], dim=1)
        eps_pred = model(inp, t)

        alpha_t = self._alphas[t]
        alpha_bar_t = self._alphas_cumprod[t]
        beta_t = self._betas[t]
        posterior_variance_t = self._posterior_variance[t]
        while alpha_t.dim() < x_t.dim():
            alpha_t = alpha_t.unsqueeze(-1)
            alpha_bar_t = alpha_bar_t.unsqueeze(-1)
            beta_t = beta_t.unsqueeze(-1)
            posterior_variance_t = posterior_variance_t.unsqueeze(-1)

        mean = alpha_t.rsqrt() * (x_t - beta_t / (1.0 - alpha_bar_t).sqrt() * eps_pred)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t > 0).float()
        while nonzero_mask.dim() < x_t.dim():
            nonzero_mask = nonzero_mask.unsqueeze(-1)
        return mean + nonzero_mask * posterior_variance_t.sqrt() * noise

    @torch.inference_mode()
    def _sample_ddim_step(
        self,
        model: nn.Module,
        condition: torch.Tensor,
        x_t: torch.Tensor,
        t_curr: int,
        t_prev: int,
        eta: float = 0.0,
    ) -> torch.Tensor:
        device = x_t.device
        batch = x_t.shape[0]
        t = torch.full((batch,), t_curr, device=device, dtype=torch.long)
        inp = torch.cat([condition, x_t], dim=1)
        eps_pred = model(inp, t)

        a_curr = self._alphas_cumprod[t_curr]
        if t_prev >= 0:
            a_prev = self._alphas_cumprod[t_prev]
        else:
            # Final step: alpha_bar_{-1} = 1 so no residual noise remains
            a_prev = torch.ones_like(a_curr)
        while a_curr.dim() < x_t.dim():
            a_curr = a_curr.unsqueeze(-1)
            a_prev = a_prev.unsqueeze(-1)

        x0_pred = (x_t - (1.0 - a_curr).sqrt() * eps_pred) / a_curr.sqrt().clamp(min=1.0e-8)
        if eta > 0:
            sigma = (
                eta
                * ((1.0 - a_prev) / (1.0 - a_curr).clamp(min=1.0e-8)).sqrt()
                * (1.0 - a_curr / a_prev.clamp(min=1.0e-8)).sqrt().clamp(min=0.0)
            )
        else:
            sigma = torch.zeros_like(a_curr)

        coeff_dir = (1.0 - a_prev - sigma**2).clamp(min=0.0).sqrt()
        x_prev = a_prev.sqrt() * x0_pred + coeff_dir * eps_pred
        if eta > 0:
            x_prev = x_prev + sigma * torch.randn_like(x_t)
        return x_prev

    @torch.inference_mode()
    def sample_full(
        self,
        model: nn.Module,
        condition: torch.Tensor,
        num_steps: Optional[int] = None,
        use_ddim: bool = True,
        ddim_eta: float = 0.0,
        progress: bool = False,
        out_channels: int = 1,
    ) -> torch.Tensor:
        """Full DDPM/DDIM reverse chain: pure noise → x_0.

        Parameters
        ----------
        model     : trained ConditionalDDPMUNet.
        condition : (B, C, H, W) condition (noisy input).
        num_steps : number of steps for accelerated sampling (None = full num_timesteps).
        use_ddim  : use DDIM sampling when num_steps is set (default True).
        ddim_eta  : DDIM stochasticity (0 = deterministic, 1 = DDPM-like).
        progress  : print progress every 100 steps.
        out_channels : channels of the sampled variable (default 1).
        """
        if num_steps is not None and not use_ddim:
            raise ValueError(
                "num_steps with use_ddim=False is not self-consistent: strided "
                "timesteps require the DDIM update, not single-step posterior coefficients."
            )
        device = next(model.parameters()).device
        self.to(device)  # move schedule tensors once, not on every step
        batch, _, height, width = condition.shape
        x_t = torch.randn(batch, out_channels, height, width, device=device)

        if num_steps is None:
            ts = list(range(self.num_timesteps - 1, -1, -1))
        else:
            step = max(1, self.num_timesteps // int(num_steps))
            ts = list(range(self.num_timesteps - 1, -1, -step))

        total_steps = len(ts)
        for index, t_curr in enumerate(ts):
            # -1 marks the final step: alpha_bar_{-1} = 1 by DDIM convention
            t_prev = ts[index + 1] if index + 1 < len(ts) else -1
            if use_ddim and num_steps is not None:
                x_t = self._sample_ddim_step(model, condition, x_t, t_curr, t_prev, ddim_eta)
            else:
                t = torch.full((batch,), t_curr, device=device, dtype=torch.long)
                x_t = self.sample_prev_step(model, condition, x_t, t)
            if progress and (index + 1) % 100 == 0:
                print(f"  DDPM sampling step {index + 1}/{total_steps}")
        return x_t

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "betas": self._betas,
            "alphas": self._alphas,
            "alphas_cumprod": self._alphas_cumprod,
            "alphas_cumprod_prev": self._alphas_cumprod_prev,
        }

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self._betas = state_dict["betas"]
        self._alphas = state_dict["alphas"]
        self._alphas_cumprod = state_dict["alphas_cumprod"]
        self._alphas_cumprod_prev = state_dict["alphas_cumprod_prev"]
        self._sqrt_alphas_cumprod = self._alphas_cumprod.sqrt()
        self._sqrt_one_minus_alphas_cumprod = (1.0 - self._alphas_cumprod).sqrt()
        self._posterior_variance = (
            self._betas * (1.0 - self._alphas_cumprod_prev) / (1.0 - self._alphas_cumprod)
        )
        self.num_timesteps = len(self._betas)
