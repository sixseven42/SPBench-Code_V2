import numpy as np
from seismic.evaluation import evaluate_prediction, aggregate_gathers


def test_metric_counts_missing_and_nonfinite():
    target = np.array([[1.0, 2.0, 3.0]])
    prediction = target + 0.5
    covered = np.array([[True, True, False]])
    row = evaluate_prediction(prediction, target, coverage=covered, prediction_valid=covered)
    assert (
        row["eligible_elements"] == 2
        and row["values"]["mse"] == 0.25
        and row["values"]["mae"] == 0.5
    )
    row = evaluate_prediction(
        prediction, target, coverage=covered, prediction_valid=np.array([[True, False, False]])
    )
    assert row["status"] == "unavailable" and row["missing_predictions"] == 1
    perfect = evaluate_prediction(target, target, coverage=covered, prediction_valid=covered)
    assert perfect["values"]["snr"] is None and perfect["nonfinite"]["snr"] == "+inf"
    summary = aggregate_gathers([row, perfect])
    assert summary["unavailable_gathers"] == 1 and summary["finite_gather_counts"]["snr"] == 0
