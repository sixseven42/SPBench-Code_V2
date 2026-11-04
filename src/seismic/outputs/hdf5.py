"""Prediction semantics layered on the shared transactional HDF5 writer."""

from dataclasses import asdict, dataclass, field
import numpy as np
from ..data.records import FieldSpec, GatherRecord, GatherKey, valid_name
from ..data.storage import write_dataset, GatherStore


@dataclass
class PredictionField:
    values: np.ndarray
    meaning: str
    domain: str
    axes: tuple
    coverage: np.ndarray
    prediction_valid: np.ndarray
    units: str | None = None

    def validate(self):
        FieldSpec(self.axes, self.meaning, self.units)
        if self.values.dtype.kind not in "fiu" or self.values.ndim != len(self.axes):
            raise ValueError(
                "Prediction values must be real numeric arrays matching their declared axes"
            )
        if not isinstance(self.domain, str) or not self.domain:
            raise ValueError("Prediction domain must be explicit")
        if self.coverage.dtype != bool or self.prediction_valid.dtype != bool:
            raise ValueError("Prediction coverage and validity must be boolean")
        if (
            self.coverage.shape != self.values.shape
            or self.prediction_valid.shape != self.values.shape
        ):
            raise ValueError("Prediction coverage/validity must match output axes exactly")
        if np.any(self.prediction_valid & ~self.coverage):
            raise ValueError("A valid prediction cannot be outside coverage")
        if not np.isfinite(self.values[self.prediction_valid]).all():
            raise ValueError("Valid prediction values must be finite")


@dataclass
class PredictionRecord:
    source_key: GatherKey
    source_indices: np.ndarray
    prediction: np.ndarray
    meaning: str
    domain: str
    coverage: np.ndarray
    prediction_valid: np.ndarray
    sampling: dict
    provenance: dict
    additional: dict[str, PredictionField] = field(default_factory=dict)


def write_predictions(destination, records, *, run):
    def gathers():
        for record in records:
            primary = PredictionField(
                record.prediction,
                record.meaning,
                record.domain,
                ("trace", "time"),
                record.coverage,
                record.prediction_valid,
            )
            fields, specs, metadata = {}, {}, {}
            for name, value in {"prediction": primary, **record.additional}.items():
                valid_name(name)
                if name in record.additional and name in {
                    "prediction",
                    "coverage",
                    "prediction_valid",
                }:
                    raise ValueError(
                        "Additional predictions cannot replace reserved primary fields"
                    )
                value.validate()
                coverage_name = "coverage" if name == "prediction" else name + "_coverage"
                validity_name = "prediction_valid" if name == "prediction" else name + "_valid"
                for key in (name, coverage_name, validity_name):
                    if key in fields:
                        raise ValueError("Prediction field and mask names must not collide")
                fields.update(
                    {
                        name: value.values,
                        coverage_name: value.coverage,
                        validity_name: value.prediction_valid,
                    }
                )
                specs.update(
                    {
                        name: FieldSpec(value.axes, value.meaning, value.units),
                        coverage_name: FieldSpec(value.axes, "sample_coverage", related_to=name),
                        validity_name: FieldSpec(
                            value.axes, "prediction_validity", related_to=name
                        ),
                    }
                )
                if name != "prediction":
                    metadata[name] = {
                        "domain": value.domain,
                        "coverage": coverage_name,
                        "validity": validity_name,
                    }
            provenance = {
                **record.provenance,
                "source_key": asdict(record.source_key),
                "domain": record.domain,
            }
            provenance.pop("result_contract_version", None)
            provenance.pop("additional_outputs", None)
            if metadata:
                provenance.update(result_contract_version=2, additional_outputs=metadata)
            yield GatherRecord(
                fields,
                specs,
                record.source_indices,
                sampling=record.sampling,
                provenance=provenance,
            )

    return write_dataset(destination, gathers(), kind="result", provenance={"run": run})


def read_predictions(source):
    with GatherStore(source) as store:
        for record in store:
            if store.describe(record.key)["kind"] != "result" or not {
                "prediction",
                "coverage",
                "prediction_valid",
            } <= set(record.fields):
                raise ValueError(
                    "File is not a supported prediction result; use base dataset access for imported data"
                )
            if record.specs["prediction"].axes != ("trace", "time"):
                raise ValueError("Primary predictions require trace/time axes")
            version = record.provenance.get("result_contract_version", 1)
            if type(version) is not int or version not in (1, 2):
                raise ValueError("Unsupported prediction result contract version")
            additional = {}
            metadata = record.provenance.get("additional_outputs", {})
            if metadata and version != 2:
                raise ValueError("Additional prediction fields require result contract version 2")
            for name, item in metadata.items():
                if name in {"prediction", "coverage", "prediction_valid"}:
                    raise ValueError("Additional outputs cannot replace primary prediction fields")
                if (
                    set(item) != {"domain", "coverage", "validity"}
                    or not {name, item["coverage"], item["validity"]} <= record.fields.keys()
                ):
                    raise ValueError("Additional prediction metadata references absent fields")
                spec = record.specs[name]
                for key in (item["coverage"], item["validity"]):
                    if record.specs[key].axes != spec.axes or record.specs[key].related_to != name:
                        raise ValueError(
                            "Prediction masks must declare matching axes and related_to"
                        )
                value = PredictionField(
                    record.fields[name],
                    spec.meaning,
                    item["domain"],
                    spec.axes,
                    record.fields[item["coverage"]],
                    record.fields[item["validity"]],
                    spec.units,
                )
                value.validate()
                additional[name] = value
            primary = PredictionField(
                record.fields["prediction"],
                record.specs["prediction"].meaning,
                record.provenance["domain"],
                ("trace", "time"),
                record.fields["coverage"],
                record.fields["prediction_valid"],
            )
            primary.validate()
            yield PredictionRecord(
                GatherKey(**record.provenance["source_key"]),
                record.source_indices,
                primary.values,
                primary.meaning,
                primary.domain,
                primary.coverage,
                primary.prediction_valid,
                record.sampling,
                record.provenance,
                additional,
            )
