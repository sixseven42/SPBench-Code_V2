"""Public data APIs; algorithms remain in their owning modules."""

from .data.importers import import_data
from .data.storage import GatherStore, update_metadata
from .data.split import split_dataset, split_sources, load_manifest
from .data.selection import select_gathers


def open_dataset(sources):
    return GatherStore(sources)


def resolve_config(config, *, runtime=None, overrides=None):
    from .config import resolve_config as resolve

    return resolve(config, runtime=runtime, overrides=overrides)


def train(config, *, runtime=None):
    from .training.runner import train as execute

    return execute(config, runtime=runtime)


def predict(checkpoint, source, *, runtime=None, overrides=None, compatibility=None):
    if compatibility is not None:
        if overrides:
            raise ValueError("Historical replay rejects scientific overrides; use the bound recipe")
        from .inference.replay import replay_selected

        return replay_selected(checkpoint, source, compatibility, runtime=runtime)

    from .inference import predict as execute

    return execute(checkpoint, source, runtime=runtime, overrides=overrides)


def evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime=None):
    from .inference.runner import evaluate_test as execute

    return execute(
        checkpoint, preparation=preparation, manifest=manifest, source=source, runtime=runtime
    )


def run_batch(config, *, runtime, retry_failed=False):
    from .experiments import run_batch as execute

    return execute(config, runtime=runtime, retry_failed=retry_failed)


def collect_results(sources, *, output_dir):
    from .experiments.collection import collect_results as execute

    return execute(sources, output_dir=output_dir)


__all__ = [
    "import_data",
    "open_dataset",
    "update_metadata",
    "split_dataset",
    "split_sources",
    "load_manifest",
    "resolve_config",
    "train",
    "predict",
    "select_gathers",
    "evaluate_test",
    "run_batch",
    "collect_results",
]
