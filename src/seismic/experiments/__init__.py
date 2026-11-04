"""Experiment orchestration and result collection with lazy execution dependencies."""

from importlib import import_module

__all__ = ["resolve_batch", "BatchResult", "run_batch", "collect_results"]


def __getattr__(name):
    modules = {
        "resolve_batch": ".plan",
        "BatchResult": ".runner",
        "run_batch": ".runner",
        "collect_results": ".collection",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
