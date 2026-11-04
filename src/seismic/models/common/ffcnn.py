"""Checkpoint-compatible fast and flexible convolutional denoiser.

The retained benchmark calls this model ``ffcnn``.  Its topology is the
grayscale FFDNet arrangement: pixel-unshuffle the input, append a constant
noise-level map, predict clean low-resolution sub-images with a DnCNN-style
backbone, and pixel-shuffle them back to the input layout.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


_BATCH_NORM_EPS = 1.0e-4
_BATCH_NORM_MOMENTUM = 0.95


class FFCNN(nn.Module):
    """FFDNet-style direct-clean predictor used by retained FFCNN weights."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        depth: int = 17,
        base_channels: int = 64,
        kernel_size: int = 3,
        noise_level: float = 0.1,
        downscale: int = 2,
        pad_to_even: bool = True,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be >= 1.")
        if out_channels < 1:
            raise ValueError("out_channels must be >= 1.")
        if depth < 2:
            raise ValueError("depth must be >= 2.")
        if base_channels < 1:
            raise ValueError("base_channels must be >= 1.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if float(noise_level) < 0.0:
            raise ValueError("noise_level must be >= 0.")
        if downscale < 1:
            raise ValueError("downscale must be >= 1.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.noise_level = float(noise_level)
        self.downscale = int(downscale)
        self.pad_to_even = bool(pad_to_even)

        padding = kernel_size // 2
        input_features = in_channels * downscale**2 + 1
        output_features = out_channels * downscale**2
        layers: List[nn.Module] = [
            nn.Conv2d(
                input_features,
                base_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.extend(
                [
                    nn.Conv2d(
                        base_channels,
                        base_channels,
                        kernel_size=kernel_size,
                        padding=padding,
                        bias=False,
                    ),
                    nn.BatchNorm2d(
                        base_channels,
                        eps=_BATCH_NORM_EPS,
                        momentum=_BATCH_NORM_MOMENTUM,
                    ),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(
            nn.Conv2d(
                base_channels,
                output_features,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            )
        )
        # The attribute and sequential indices are checkpoint identities.
        self.net = nn.Sequential(*layers)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                "FFCNN expects a four-dimensional [batch, channel, height, width] "
                f"tensor; got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(f"FFCNN expects {self.in_channels} input channels, got {x.shape[1]}.")

        height, width = x.shape[-2:]
        pad_bottom = (-height) % self.downscale
        pad_right = (-width) % self.downscale
        if pad_bottom or pad_right:
            if not self.pad_to_even:
                raise ValueError(
                    "FFCNN input height and width must be divisible by downscale "
                    "when pad_to_even=False; "
                    f"got {(height, width)} and downscale={self.downscale}."
                )
            # The reference FFDNet path extends only the bottom and right edge.
            x = F.pad(x, (0, pad_right, 0, pad_bottom), mode="replicate")

        features = F.pixel_unshuffle(x, self.downscale)
        noise_map = features.new_full(
            (features.shape[0], 1, features.shape[-2], features.shape[-1]),
            self.noise_level,
        )
        clean_features = self.net(torch.cat((features, noise_map), dim=1))
        clean = F.pixel_shuffle(clean_features, self.downscale)
        return clean[..., :height, :width]

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


__all__ = ["FFCNN"]
