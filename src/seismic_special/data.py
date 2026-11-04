"""Shared preparation orchestration for special training lifecycles."""

from seismic.data.loading import GatherDataset
from seismic.data.selection import select_gathers
from seismic.data.split import split_dataset
from seismic.data.storage import GatherStore
from seismic.processing import Pipeline, plan_patches


def prepare_split(cfg, source):
    pipeline = Pipeline(cfg["data_pipeline"])
    selection = (
        select_gathers(source, cfg["data"]["selection"]) if "selection" in cfg["data"] else None
    )
    samples = None
    if cfg["data"]["split"]["unit"] == "patch":
        samples = []
        with GatherStore(source) as store:
            for key in selection.keys if selection else store.keys:
                info = store.describe(key)
                shapes = [
                    info["shapes"][name]
                    for name, spec in info["specs"].items()
                    if spec.axes == ("trace", "time")
                ]
                if not shapes:
                    raise ValueError("Patch split requires a trace/time waveform")
                shape = shapes[0]
                samples.extend(
                    plan_patches(key, shape, pipeline.steps[pipeline.patch_index]["params"])
                )
    manifest = split_dataset(selection or source, cfg["data"]["split"], samples=samples)
    pipeline.validate_split(manifest)
    expanded = pipeline.expand_manifest(manifest)
    return pipeline, selection, manifest, expanded


def prepare_datasets(cfg, rt, pipeline, manifest, expanded, datasets):
    mapper = GatherDataset(
        manifest.sources,
        (),
        pipeline,
        stage="train",
        field_mapping=cfg["data"]["roles"],
        cache_bytes=0,
    )
    datasets.append(mapper)
    for part in ("train", "validation"):
        for key in dict.fromkeys(s.key for s in manifest.members[part]):
            record = mapper.read_record(key)
            if (
                "target" in record.specs
                and record.specs["target"].meaning != cfg["task"]["target_meaning"]
            ):
                raise ValueError(
                    "Stored target meaning differs from the declared supervised target"
                )

    class MappedStore:
        def read(self, key):
            return mapper.read_record(key)

    states = pipeline.fit(manifest, MappedStore())
    for part in ("train", "validation"):
        datasets.append(
            GatherDataset(
                manifest.sources,
                expanded.members[part],
                pipeline,
                stage=part,
                states=states,
                field_mapping=cfg["data"]["roles"],
                cache_bytes=rt["cache_bytes"],
            )
        )
    return states
