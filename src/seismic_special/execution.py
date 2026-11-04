"""Shared single-process device policy for special lifecycles."""

import torch


def execution_device(rt):
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError(
            "Special workflow requires a single process; full DDP is outside this lifecycle"
        )
    if "resume" in rt:
        raise ValueError("Special workflow resume is unsupported")
    torch.set_num_threads(rt["num_threads"])
    device = torch.device(rt["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; select cpu or expose a CUDA device")
    return device
