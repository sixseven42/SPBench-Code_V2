"""Independent validation galleries using checkpoint-bound inference."""


def visualize(config, *, runtime, watch=False, retry_failed=False):
    """Render one checkpoint, saved periodic checkpoints, or follow new checkpoints."""
    from .runner import visualize as run

    return run(config, runtime=runtime, watch=watch, retry_failed=retry_failed)


__all__ = ["visualize"]
