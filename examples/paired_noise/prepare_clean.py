"""Add a clean reference to complete, additive input/noise pairs."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from seismic.api import open_dataset
from seismic.data import FieldSpec
from seismic.data.storage import write_dataset


def prepare_clean(source: Path, output: Path):
    """Stream aligned float32 pairs into a new HDF5 with clean = input - target."""
    with open_dataset(source) as store:
        source_ref = asdict(store.refs[0])

        def records():
            for key in store.keys:
                record = store.read(key)
                if "clean" in record.fields:
                    raise ValueError("Source already has clean; use the existing reference")
                for field, meaning in (("input", "observed"), ("target", "noise")):
                    if field not in record.fields:
                        raise ValueError(
                            f"Missing {field!r}; import aligned input/noise pairs first"
                        )
                    spec, array = record.specs[field], record.fields[field]
                    if spec.axes != ("trace", "time") or spec.meaning != meaning:
                        raise ValueError(
                            f"{field} must be a trace/time field with meaning={meaning}"
                        )
                    if array.dtype != np.dtype("float32") or not np.isfinite(array).all():
                        raise ValueError(f"{field} must contain finite float32 amplitudes")
                    if field in record.validity and not record.validity[field].all():
                        raise ValueError("This example requires complete input and noise labels")
                if record.fields["input"].shape != record.fields["target"].shape:
                    raise ValueError("Input and noise must have identical shapes")
                if record.specs["input"].units != record.specs["target"].units:
                    raise ValueError("Input and noise must use the same amplitude units")
                clean = record.fields["input"] - record.fields["target"]
                if not np.isfinite(clean).all():
                    raise ValueError("Subtraction produced nonfinite clean amplitudes")
                yield replace(
                    record,
                    fields={**record.fields, "clean": clean},
                    specs={
                        **record.specs,
                        "clean": FieldSpec(
                            ("trace", "time"), "clean", units=record.specs["input"].units
                        ),
                    },
                    provenance={
                        **record.provenance,
                        "derived_clean": {
                            "operation": "float32(input - target)",
                            "source_key": asdict(key),
                        },
                    },
                )

        return write_dataset(
            output,
            records(),
            provenance={"source": source_ref, "derived_clean": "float32(input - target)"},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Complete input/noise HDF5")
    parser.add_argument("--output", type=Path, required=True, help="New HDF5 with clean reference")
    args = parser.parse_args()
    print(json.dumps(asdict(prepare_clean(args.source, args.output)), indent=2))


if __name__ == "__main__":
    main()
