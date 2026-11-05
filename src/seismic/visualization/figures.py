"""Validation overlays using complete-trace picks before display cropping."""

import numpy as np


def plot_first_break(path, observation, prediction, record, window, title, percentile):
    from ..outputs.training import pyplot
    from ..processing.first_break_labels import step_target_picks

    a, b, c, d = window
    truth, valid, excluded = step_target_picks(
        record.fields["target"], record.validity.get("target")
    )
    picks = prediction.additional["pick_sample"]
    truth = np.where(valid[a:b] & (truth[a:b] >= c) & (truth[a:b] < d), truth[a:b], np.nan)
    guess = np.where(
        picks.prediction_valid[a:b] & (picks.values[a:b] >= c) & (picks.values[a:b] < d),
        picks.values[a:b],
        np.nan,
    )
    image = observation[a:b, c:d]
    finite = np.abs(image[np.isfinite(image)])
    limit = max(float(np.percentile(finite, percentile)) if finite.size else 1.0, 1e-12)
    dt, t0 = record.sampling.get("dt_seconds"), record.sampling.get("t0_seconds")
    physical = dt is not None and t0 is not None
    times = (lambda x: t0 + x * dt) if physical else (lambda x: x)
    extent = (a - 0.5, b - 0.5, times(d - 0.5), times(c - 0.5))
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    try:
        axes[0].imshow(image.T, aspect="auto", cmap="gray", vmin=-limit, vmax=limit, extent=extent)
        prob = axes[1].imshow(
            prediction.prediction[a:b, c:d].T,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1,
            extent=extent,
        )
        for ax in axes:
            ax.plot(
                np.arange(a, b), times(truth), color="cyan", linewidth=1.0, label="Reference pick"
            )
            ax.plot(
                np.arange(a, b), times(guess), color="red", linewidth=0.8, label="Predicted pick"
            )
            ax.set_xlabel("Trace index within gather")
            ax.set_ylim(times(d - 0.5), times(c - 0.5))
            ax.legend()
        axes[0].set_ylabel("Time (s)" if physical else "Time sample index")
        axes[0].set_title("Input with reference and prediction")
        axes[1].set_title("Probability with reference and prediction")
        fig.colorbar(prob, ax=axes[1], label="Probability")
        fig.suptitle(title)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)
    return excluded
