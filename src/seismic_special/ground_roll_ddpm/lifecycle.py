"""Conditional noise prediction and separate reconstruction validation."""

import torch
from seismic.training._contracts import LossAccumulator, LossResult
from ..ddpm.lifecycle import objective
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
            raise ValueError("DDPM requires complete input and noise target validity")
        value = batch.fields[name]
        if value.ndim != 4 or not value.numel() or not torch.isfinite(value).all():
            raise ValueError("DDPM requires finite nonempty BCHW tensors")
        if batch.structural.shape != value.shape or batch.label_validity[name].shape != value.shape:
            raise ValueError("DDPM validity shape differs from the supervised waveform")
    x, y = batch.fields["input"], batch.fields["target"]
    if x.shape != y.shape or x.shape[1] != 1:
        raise ValueError("DDPM condition and noise target must be aligned scalar waveforms")


def noise_step(model, schedule, x, y, loss_block, *, optimizer=None, grad_clip=None):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    t = torch.randint(0, schedule.num_timesteps, (x.shape[0],), device=x.device)
    clean = x - y
    eps_signal = torch.randn_like(clean)
    eps_ground_roll = torch.randn_like(y)
    x_t, z_t = schedule.add_noise(clean, y, t, eps_signal, eps_ground_roll)
    predicted = model(torch.cat([x, x_t, z_t], dim=1), t)
    signal_loss = objective(predicted[:, :1], eps_signal, loss_block)
    ground_roll_loss = objective(predicted[:, 1:], eps_ground_roll, loss_block)
    result = LossResult(
        signal_loss.objective + ground_roll_loss.objective,
        {
            **{f"signal.{k}": v for k, v in signal_loss.terms.items()},
            **{f"ground_roll.{k}": v for k, v in ground_roll_loss.terms.items()},
        },
    )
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
                objective(sampler(x), x - y, cfg["reconstruction_loss"])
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
        "domain": "network_clean_reconstruction" if reconstruction else "dual_diffusion_noise",
    }
