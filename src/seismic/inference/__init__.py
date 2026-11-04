"""Independent checkpoint-bound prediction."""


def predict(checkpoint, source, *, runtime=None, overrides=None):
    from .runner import predict as execute

    return execute(checkpoint, source, runtime=runtime, overrides=overrides)


__all__ = ["predict"]
