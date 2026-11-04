"""Plot the completed SEG C3 example using existing result and display APIs."""

import argparse
import json
from pathlib import Path

import yaml

from seismic.api import open_dataset
from seismic.evaluation.metrics import aggregate_gathers, evaluate_prediction
from seismic.outputs import read_predictions
from seismic.outputs.training import plot_curves, plot_sample
from seismic.processing import Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original clean HDF5")
    parser.add_argument(
        "--train-dir", type=Path, required=True, help="Completed training directory"
    )
    parser.add_argument(
        "--test-dir", type=Path, required=True, help="Completed synthetic test directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New figure directory")
    args = parser.parse_args()
    config = yaml.safe_load((args.train_dir / "resolved_config.yaml").read_text())
    steps = config["data_pipeline"]
    if [step["name"] for step in steps] != ["add_noise", "target", "normalize", "patchify"]:
        parser.error("This example requires noise, clean target, normalization, then patches")
    pipeline = Pipeline(steps)
    metrics = json.loads((args.test_dir / "metrics.json").read_text())
    rows = metrics["per_gather"]
    if not rows:
        parser.error("The test must contain evaluated gathers")
    selected = {0, len(rows) // 2, len(rows) - 1}
    args.output.mkdir(parents=True, exist_ok=False)
    history = json.loads((args.train_dir / "history.json").read_text())
    plot_curves(args.output, history)
    input_metrics = []
    with open_dataset(args.source) as store:
        for index, result in enumerate(read_predictions(args.test_dir / "predictions.h5")):
            record = store.read(result.source_key)
            observed = pipeline.prepare_gather(record, stage="test", stop=2).fields["input"]
            input_metrics.append(
                evaluate_prediction(
                    observed,
                    record.fields["clean"],
                    coverage=result.coverage,
                    prediction_valid=result.prediction_valid,
                )
            )
            if index not in selected:
                continue
            plot_sample(
                args.output / f"gather_{result.source_key.gather_id}.png",
                observed,
                result.prediction,
                record.fields["clean"],
                sampling=record.sampling,
                title=f"SEG C3 test gather {result.source_key.gather_id}",
            )
    if len(input_metrics) != len(rows):
        raise ValueError("Prediction and metric gather counts differ")
    comparison = {"input": aggregate_gathers(input_metrics), "prediction": metrics["summary"]}
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
