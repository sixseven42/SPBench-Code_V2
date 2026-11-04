"""Shared waveform forwarding and explicit patch-reference validation."""

import torch
from ..training.supervised import forward


def forward_patch_batches(model, batches, config, device):
    """Yield CPU prediction arrays and their original views, without restoration."""
    with torch.no_grad():
        for batch in batches:
            result, _ = forward(model, batch, config, device)
            output = result.primary
            expected = (len(batch.views), 1, *batch.structural.shape[-2:])
            if tuple(output.shape) != expected:
                raise ValueError(
                    f"Scalar patch prediction requires matching [batch,1,trace,time]: {expected}"
                )
            yield output[:, 0].cpu().numpy(), batch.views


def forward_waveform_batches(model, batches, config, device):
    """Compatibility entry for the retained waveform replay consumer."""
    yield from forward_patch_batches(model, batches, config, device)
