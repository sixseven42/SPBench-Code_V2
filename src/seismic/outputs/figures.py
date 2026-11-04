"""Display-only gather comparison; never part of model preprocessing."""

from pathlib import Path
import numpy as np


def plot_gather(path, input_array, prediction, *, sampling, target=None, percentile=99.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.abs(input_array[np.isfinite(input_array)])
    limit = max(float(np.quantile(values, percentile / 100)) if len(values) else 1.0, 1e-12)
    arrays = [input_array, prediction]
    titles = ["Input", "Prediction"]
    if target is not None:
        arrays.append(target)
        titles.append("Reference")
    fig, axes = plt.subplots(
        1, len(arrays), figsize=(4 * len(arrays), 5), sharey=True, layout="constrained"
    )
    try:
        dt = sampling.get("dt_seconds")
        t0 = sampling.get("t0_seconds")
        extent = None
        if dt is not None and t0 is not None:
            extent = (0, input_array.shape[0], t0 + input_array.shape[1] * dt, t0)
        for ax, array, title in zip(axes, arrays, titles):
            artist = ax.imshow(
                np.ma.masked_invalid(array.T),
                aspect="auto",
                origin="upper",
                cmap="gray",
                vmin=-limit,
                vmax=limit,
                extent=extent,
            )
            ax.set_title(title)
            ax.set_xlabel("Trace index within gather")
        axes[0].set_ylabel("Time (s)" if extent is not None else "Time sample index")
        fig.colorbar(artist, ax=axes, label="Amplitude (shared input display scale)", shrink=0.75)
        fig.savefig(Path(path), dpi=120)
    finally:
        plt.close(fig)


def plot_prediction(
    path, input_array, result, *, target=None, percentile=99.0, comparison_layout="standard"
):
    """Render a declared output domain without changing predictions or statistics."""
    if result.domain == "original_amplitude":
        if comparison_layout == "residual" and target is not None:
            from .training import plot_sample

            return plot_sample(
                path,
                input_array,
                result.prediction,
                target,
                sampling=result.sampling,
                title="Gather comparison",
                percentile=percentile,
            )
        return plot_gather(
            path,
            input_array,
            result.prediction,
            sampling=result.sampling,
            target=target,
            percentile=percentile,
        )
    if result.domain != "probability" or "pick_sample" not in result.additional:
        raise ValueError("No renderer for this result domain; register one or set max_figures=0")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.abs(input_array[np.isfinite(input_array)])
    limit = max(float(np.quantile(values, percentile / 100)) if len(values) else 1.0, 1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharey=True, layout="constrained")
    try:
        axes[0].imshow(
            np.ma.masked_invalid(input_array.T),
            aspect="auto",
            origin="upper",
            cmap="gray",
            vmin=-limit,
            vmax=limit,
        )
        prob = axes[1].imshow(
            np.ma.masked_invalid(result.prediction.T),
            aspect="auto",
            origin="upper",
            cmap="viridis",
            vmin=0,
            vmax=1,
        )
        picks = result.additional["pick_sample"]
        for ax in axes:
            ax.plot(
                np.arange(len(picks.values)),
                np.where(picks.prediction_valid, picks.values, np.nan),
                color="red",
                linewidth=0.8,
                label="Predicted pick",
            )
            ax.set_xlabel("Trace index within gather")
            ax.legend()
        axes[0].set_ylabel("Time sample index")
        axes[0].set_title("Input and picks")
        axes[1].set_title("Probability and picks")
        fig.colorbar(prob, ax=axes[1], label="Probability")
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)
