"""Conditional noise prediction and separate reconstruction validation."""

import torch
from seismic.training.components import REGISTRY
from seismic.training._contracts import LossContext, LossAccumulator
from .sampling import Sampler


def validate_batch(batch):
    if not batch.structural.all():
        raise ValueError("DDPM requires complete structural patches; choose unpadded geometry")
    for name in ("input", "target"):
        if (
            name not in batch.fields
            or name not in batch.label_validity
            or not batch.label_validity[name].all()
        ):
            raise ValueError("DDPM requires complete input and clean target validity")
        value = batch.fields[name]
        if value.ndim != 4 or not value.numel() or not torch.isfinite(value).all():
            raise ValueError("DDPM requires finite nonempty BCHW tensors")
        if batch.structural.shape != value.shape or batch.label_validity[name].shape != value.shape:
            raise ValueError("DDPM validity shape differs from the supervised waveform")
    x, y = batch.fields["input"], batch.fields["target"]
    if x.shape != y.shape or x.shape[1] != 1:
        raise ValueError("DDPM condition and clean target must be aligned scalar waveforms")


def objective(prediction, target, loss_block):
    comp, params = REGISTRY.resolve("loss", loss_block)
    valid = torch.ones_like(target, dtype=torch.bool)
    result = comp.implementation(
        LossContext(prediction, {}, {"target": target}, valid, {"target": valid}), **params
    )
    if (
        result.objective is None
        or result.objective.ndim != 0
        or not torch.isfinite(result.objective)
    ):
        raise ValueError("DDPM objective must be a finite scalar")
    return result


def noise_step(model, schedule, x, y, loss_block, *, optimizer=None, grad_clip=None):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    t = torch.randint(0, schedule.num_timesteps, (x.shape[0],), device=x.device)
    x_t, noise = schedule.add_noise(y, t)
    predicted = model(torch.cat([x, x_t], dim=1), t)
    result = objective(predicted, noise, loss_block)
    if optimizer is not None:
        result.objective.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return result


def run_epoch(
    model, schedule, loader, cfg, device, *, optimizer=None, limit=None, reconstruction=False
):
    training = optimizer is not None
    if training and reconstruction:
        raise ValueError("Reconstruction sampling is validation-only")
    model.train(training)
    sampler = Sampler(model, schedule, cfg["diffusion"]["params"], validation=True)
    accumulator = LossAccumulator()
    batches = samples = elements = 0
    batch_sum = 0.0
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(loader):
            if limit is not None and i >= limit:
                break
            validate_batch(batch)
            x, y = (batch.fields[k].to(device) for k in ("input", "target"))
            result = (
                objective(sampler(x), y, cfg["reconstruction_loss"])
                if reconstruction
                else noise_step(
                    model,
                    schedule,
                    x,
                    y,
                    cfg["loss"],
                    optimizer=optimizer,
                    grad_clip=cfg["trainer"]["params"]["grad_clip"],
                )
            )
            accumulator.add(result)
            batch_sum += float(result.objective.detach())
            batches += 1
            samples += x.shape[0]
            elements += x.numel()
    summary = accumulator.summary()
    return {
        **summary,
        "samples": samples,
        "elements": elements,
        "batches": batches,
        "updates": batches if training else 0,
        "batch_mean_objective": batch_sum / batches,
        "domain": "network_clean_reconstruction" if reconstruction else "diffusion_noise",
    }
