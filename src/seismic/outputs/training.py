"""Training diagnostics rendered from recorded metrics and restored waveforms."""

from pathlib import Path
import numpy as np


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_sample(path, observation, prediction, target, *, sampling, title, percentile=99):
    plt = pyplot()
    arrays = [observation, prediction, target, prediction - target]
    labels = ["Input", "Prediction", "Reference", "Residual (prediction - reference)"]

    def display_scale(a):
        values = np.abs(a[np.isfinite(a)])
        return max(float(np.percentile(values, percentile)) if values.size else 1.0, 1e-12)

    scale = max(display_scale(a) for a in arrays[:3])
    dt, t0 = sampling.get("dt_seconds"), sampling.get("t0_seconds")
    extent = (
        None
        if dt is None or t0 is None
        else (0, observation.shape[0], t0 + observation.shape[1] * dt, t0)
    )
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    try:
        for i, (ax, a, label) in enumerate(zip(axes, arrays, labels)):
            limit = display_scale(a) if i == 3 else scale
            im = ax.imshow(
                np.ma.masked_invalid(a.T),
                cmap="seismic",
                aspect="auto",
                vmin=-limit,
                vmax=limit,
                extent=extent,
            )
            ax.set_title(label)
            ax.set_xlabel("Trace index")
            ax.set_ylabel("Time (s)" if extent is not None else "Time sample")
            fig.colorbar(im, ax=ax)
        fig.suptitle(title)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def plot_curves(root, history):
    plt = pyplot()
    root = Path(root)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    try:
        for label in ("train", "validation", "validation_noise", "validation_reconstruction"):
            rows = [(r["epoch"] + 1, r[label]["loss"]) for r in history if label in r]
            if rows:
                ax.plot(*zip(*rows), label=label)
        ax.set(xlabel="Completed epoch", ylabel="Training objective (network domain)")
        ax.legend()
        fig.savefig(root / "loss_curve.png", dpi=120)
    finally:
        plt.close(fig)
    names = sorted(
        {
            name
            for row in history
            for summary in row.get("monitoring", {}).get("splits", {}).values()
            for name in summary["values"]
        }
    )
    if not names:
        return
    fig, axes = plt.subplots(
        (len(names) + 3) // 4,
        4,
        figsize=(16, 3 * ((len(names) + 3) // 4)),
        squeeze=False,
        layout="constrained",
    )
    try:
        for ax, name in zip(axes.flat, names):
            for split in ("train", "validation"):
                rows = [
                    (row["epoch"] + 1, row["monitoring"]["splits"][split]["values"].get(name))
                    for row in history
                    if split in row.get("monitoring", {}).get("splits", {})
                ]
                if rows:
                    ax.plot(
                        [r[0] for r in rows],
                        [np.nan if r[1] is None else r[1] for r in rows],
                        label=split,
                    )
            ax.set(title=name, xlabel="Completed epoch")
            ax.legend()
        for ax in list(axes.flat)[len(names) :]:
            ax.set_visible(False)
        fig.suptitle("Original-amplitude gather metrics (finite-gather means)")
        fig.savefig(root / "metrics_curve.png", dpi=120)
    finally:
        plt.close(fig)
