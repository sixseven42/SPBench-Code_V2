"""Feedback residual network for additive seismic-noise suppression.

The module topology intentionally matches the retained ``fbresnet``
checkpoints.  The backbone predicts noise and the public model returns the
clean estimate ``input - predicted_noise``.  Optional feedback follows the
paper's convex input update and relative residual-energy stopping rule.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


_BATCH_NORM_EPS = 1.0e-4
_BATCH_NORM_MOMENTUM = 0.95


def _conv_bn_relu(channels: int, kernel_size: int) -> nn.Sequential:
    """Build one checkpoint-compatible hidden CNN block."""

    padding = kernel_size // 2
    return nn.Sequential(
        nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        ),
        nn.BatchNorm2d(
            channels,
            eps=_BATCH_NORM_EPS,
            momentum=_BATCH_NORM_MOMENTUM,
        ),
        nn.ReLU(inplace=True),
    )


class FBResidualBlock(nn.Module):
    """Pre-activation residual block used by the retained FBResNet weights."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        # Keep the name and indices stable: retained checkpoints store the
        # convolution as ``block.1`` and batch normalization as ``block.2``.
        self.block = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(
                channels,
                eps=_BATCH_NORM_EPS,
                momentum=_BATCH_NORM_MOMENTUM,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class FBResNetCore(nn.Module):
    """Checkpoint-compatible noise-prediction backbone and residual output."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_residual_blocks: int,
        base_channels: int,
        kernel_size: int,
        edge_cnn_layers: int,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                base_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=True,
            ),
            nn.BatchNorm2d(
                base_channels,
                eps=_BATCH_NORM_EPS,
                momentum=_BATCH_NORM_MOMENTUM,
            ),
            nn.ReLU(inplace=True),
        ]
        layers.extend(_conv_bn_relu(base_channels, kernel_size) for _ in range(edge_cnn_layers - 1))
        layers.extend(
            FBResidualBlock(base_channels, kernel_size) for _ in range(num_residual_blocks)
        )
        layers.extend(_conv_bn_relu(base_channels, kernel_size) for _ in range(edge_cnn_layers - 1))
        layers.append(
            nn.Conv2d(
                base_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            )
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.net(x)


class FBResNet(nn.Module):
    """Residual denoiser with optional iterative output-to-input feedback."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_residual_blocks: int = 8,
        base_channels: int = 64,
        kernel_size: int = 3,
        edge_cnn_layers: int = 3,
        feedback_lambda: float = 0.5,
        feedback_threshold: float = 0.1,
        max_feedback_iters: int = 20,
        use_feedback: bool = False,
        training_feedback: bool = False,
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError(
                "FBResNet residual output requires in_channels == "
                f"out_channels; got {in_channels} vs {out_channels}."
            )
        if num_residual_blocks < 1:
            raise ValueError("num_residual_blocks must be >= 1.")
        if base_channels < 1:
            raise ValueError("base_channels must be >= 1.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if edge_cnn_layers < 1:
            raise ValueError("edge_cnn_layers must be >= 1.")
        if not 0.0 <= float(feedback_lambda) <= 1.0:
            raise ValueError("feedback_lambda must be in [0, 1].")
        if float(feedback_threshold) <= 0.0:
            raise ValueError("feedback_threshold must be > 0.")
        if max_feedback_iters < 1:
            raise ValueError("max_feedback_iters must be >= 1.")
        if training_feedback and not use_feedback:
            raise ValueError("training_feedback requires use_feedback=True.")

        self.core = FBResNetCore(
            in_channels=in_channels,
            out_channels=out_channels,
            num_residual_blocks=num_residual_blocks,
            base_channels=base_channels,
            kernel_size=kernel_size,
            edge_cnn_layers=edge_cnn_layers,
        )
        self.feedback_lambda = float(feedback_lambda)
        self.feedback_threshold = float(feedback_threshold)
        self.max_feedback_iters = int(max_feedback_iters)
        self.use_feedback = bool(use_feedback)
        self.training_feedback = bool(training_feedback)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feedback_enabled = self.use_feedback and (not self.training or self.training_feedback)
        if not feedback_enabled:
            return self.core(x)
        return self._forward_with_feedback(x)

    def _forward_with_feedback(self, x: torch.Tensor) -> torch.Tensor:
        """Apply feedback independently to each item in a model batch."""

        current = x
        output = self.core(current)
        if self.max_feedback_iters == 1:
            return output

        reduce_dims = tuple(range(1, x.ndim))
        initial_energy = (output - current).square().sum(dim=reduce_dims)
        thresholds = initial_energy.detach() * self.feedback_threshold
        active = torch.ones_like(initial_energy, dtype=torch.bool)

        current = output * (1.0 - self.feedback_lambda) + current * self.feedback_lambda
        final = output

        for _ in range(1, self.max_feedback_iters):
            candidate = self.core(current)
            energy = (candidate - current).square().sum(dim=reduce_dims)
            converged = energy.detach() < thresholds
            final = torch.where(
                active.reshape((-1,) + (1,) * (x.ndim - 1)),
                candidate,
                final,
            )
            active = active & ~converged
            if not bool(active.any()):
                break
            updated = candidate * (1.0 - self.feedback_lambda) + current * self.feedback_lambda
            current = torch.where(
                active.reshape((-1,) + (1,) * (x.ndim - 1)),
                updated,
                current,
            )
        return final

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


__all__ = ["FBResidualBlock", "FBResNet", "FBResNetCore"]
