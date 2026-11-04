"""Three-state schedule binding and dual-variable clean reconstruction adapter."""

import torch
from .models import DDPMNoiseScheduler


def build_schedule(params, state=None):
    schedule = DDPMNoiseScheduler(
        **{k: params[k] for k in ("num_timesteps", "beta_start", "beta_end")}
    )
    if state is not None:
        expected = schedule.state_dict()
        if set(state) != set(expected) or any(
            not isinstance(state[k], torch.Tensor)
            or state[k].dtype != v.dtype
            or state[k].shape != v.shape
            or not torch.equal(state[k].cpu(), v)
            for k, v in expected.items()
        ):
            raise ValueError("Diffusion schedule state differs from the configured schedule")
        schedule.load_state_dict(state)
    return schedule


class Sampler(torch.nn.Module):
    def __init__(self, model, schedule, params, *, validation=False):
        super().__init__()
        self.model, self.schedule, self.params = model, schedule, params
        self.steps = params["eval_sample_steps" if validation else "inference_steps"]

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or not torch.isfinite(x).all():
            raise ValueError("DDPM condition must be finite [B,1,H,W]")
        signal, _ = self.schedule.sample_full(
            self.model,
            x,
            num_steps=self.steps,
            use_ddim=self.params["use_ddim"],
            ddim_eta=self.params["ddim_eta"],
        )

        return signal
