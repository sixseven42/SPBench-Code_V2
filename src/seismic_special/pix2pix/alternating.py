"""Retained single-process Pix2Pix updates; no masked adversarial objective."""

import torch
from torch import nn


def validate_batch(batch, *, training):
    if not batch.structural.all():
        raise ValueError("Pix2Pix requires complete structural patches; choose unpadded geometry")
    for name in ("input", "target"):
        if name not in batch.fields or not batch.label_validity[name].all():
            raise ValueError(
                "Pix2Pix requires complete input/target validity; supply complete paired labels"
            )
        values = batch.fields[name]
        if values.ndim != 4 or not values.numel() or not torch.isfinite(values).all():
            raise ValueError("Pix2Pix requires finite nonempty BCHW tensors")
    x, y = batch.fields["input"], batch.fields["target"]
    if x.shape != y.shape or x.shape[1] != 1:
        raise ValueError("Pix2Pix condition and target must have matching scalar waveform shapes")
    if training and x.shape[0] * (x.shape[-2] // 128) * (x.shape[-1] // 128) <= 1:
        raise ValueError(
            "Training BatchNorm needs more than one bottleneck value; enlarge patch or batch"
        )


def _finite(loss):
    if not torch.isfinite(loss).item():
        raise ValueError("Nonfinite adversarial loss; rescale data before training")
    return loss


def alternating_step(
    generator, discriminator, x, y, g_optimizer, d_optimizer, *, lambda_l1, grad_clip
):
    """Preserve two G forwards, train-mode BN/Dropout, and unfrozen D during G backward."""
    bce, l1 = nn.BCEWithLogitsLoss(), nn.L1Loss()
    d_optimizer.zero_grad(set_to_none=True)
    real = discriminator(x, y)
    d_real = _finite(bce(real, torch.ones_like(real)) * 0.5)
    d_real.backward()
    with torch.no_grad():
        fake = generator(x)
    logits = discriminator(x, fake.detach())
    d_fake = _finite(bce(logits, torch.zeros_like(logits)) * 0.5)
    d_fake.backward()
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
    d_optimizer.step()
    g_optimizer.zero_grad(set_to_none=True)
    fake = generator(x)
    logits = discriminator(x, fake)
    g_gan = _finite(bce(logits, torch.ones_like(logits)))
    g_l1 = _finite(l1(fake, y))
    total = _finite(g_gan + float(lambda_l1) * g_l1)
    total.backward()
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
    g_optimizer.step()
    return {
        k: float(v.detach())
        for k, v in {
            "d_real": d_real,
            "d_fake": d_fake,
            "g_gan": g_gan,
            "g_l1": g_l1,
            "g_total": total,
        }.items()
    }


def run_epoch(generator, discriminator, loader, cfg, device, *, optimizers=None, limit=None):
    training = optimizers is not None
    generator.train(training)
    discriminator.train(training)
    totals, samples, elements, batches = {}, 0, 0, 0
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(loader):
            if limit is not None and i >= limit:
                break
            validate_batch(batch, training=training)
            x, y = (batch.fields[k].to(device) for k in ("input", "target"))
            if training:
                values = alternating_step(
                    generator,
                    discriminator,
                    x,
                    y,
                    *optimizers,
                    lambda_l1=cfg["loss"]["params"]["lambda_l1"],
                    grad_clip=cfg["trainer"]["params"]["grad_clip"],
                )
            else:
                predicted = generator(x)
                # Preserve the historical clean subtraction before validation MSE.
                if cfg["task"]["target_meaning"] == "noise":
                    predicted, reference = x - predicted, x - y
                else:
                    reference = y
                values = {"loss": float(_finite(nn.functional.mse_loss(predicted, reference)))}
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value * x.shape[0]
            samples += x.shape[0]
            elements += x.numel()
            batches += 1
    if not samples:
        raise ValueError("Special epoch has no complete supervised samples")
    return {
        "values": {k: v / samples for k, v in totals.items()},
        "samples": samples,
        "elements": elements,
        "batches": batches,
        "updates": batches if training else 0,
        "aggregation": "sample_weighted_means_fixed_patch_geometry",
        "domain": "network",
    }
