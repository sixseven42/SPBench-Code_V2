"""Prepare small tutorial data and explicit machine resource YAML files."""

import argparse
from pathlib import Path
import numpy as np
import yaml
from seismic.api import import_data


def prepare(output):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    t = np.arange(32, dtype=np.float32)[None, None, :]
    trace = np.arange(32, dtype=np.float32)[None, :, None]
    shot = np.arange(4, dtype=np.float32)[:, None, None]
    arrival = 8 + trace / 8 + shot
    z = (t - arrival) / 2
    clean = ((1 - 2 * z**2) * np.exp(-(z**2))).astype("float32")
    noise = rng.normal(0, 0.1, clean.shape).astype("float32")
    observed = np.ones_like(clean, dtype="float32")
    observed[:, 1::2] = 0
    arrays = {
        "input": clean + noise,
        "clean": clean,
        "noise": noise,
        "step": (t >= arrival).astype("float32"),
        "masked": clean * observed,
        "observed": observed,
    }
    np.savez(root / "source.npz", **arrays)
    np.save(root / "external.npy", arrays["input"][:1])
    datasets = {
        "paired_clean": {"input": ("input", "observed"), "target": ("clean", "clean")},
        "paired_noise": {
            "input": ("input", "observed"),
            "target": ("noise", "noise"),
            "clean": ("clean", "clean"),
        },
        "complete": {"reference": ("clean", "complete")},
        "clean": {"clean": ("clean", "clean")},
        "first_break": {
            "input": ("input", "observed"),
            "target": ("step", "first_break_step_mask"),
        },
        "masked": {"input": ("masked", "observed"), "observed": ("observed", "observation_mask")},
    }
    for name, fields in datasets.items():
        primary = next(iter(fields))
        sources = {
            field: {
                "path": "source.npz",
                "format": "npz",
                "key": key,
                "meaning": meaning,
                **({"related_to": primary} if field != primary else {}),
            }
            for field, (key, meaning) in fields.items()
        }
        config = {
            "sources": sources,
            "primary_source": primary,
            "organization": {"name": "array", "params": {}},
            "metadata": {"dt_seconds": 0.002, "t0_seconds": 0.0},
            "output": name + ".h5",
        }
        config_path = root / ("import_" + name + ".yaml")
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        import_data(config_path)
    external = {
        "sources": {"input": {"path": "external.npy", "format": "npy", "meaning": "observed"}},
        "primary_source": "input",
        "organization": {"name": "array", "params": {}},
        "metadata": {"dt_seconds": 0.002, "t0_seconds": 0.0},
        "output": "external.h5",
    }
    (root / "import_external.yaml").write_text(yaml.safe_dump(external, sort_keys=False))
    import_data(root / "import_external.yaml")
    for action in ("train", "test", "predict", "external_test"):
        runtime = {
            "output_dir": str(root / action),
            "device": "cpu",
            "num_threads": 1,
            "num_workers": 0,
            "cache_bytes": 67108864,
        }
        if action == "train":
            runtime["sources"] = {"prepared": str(root / "paired_clean.h5")}
        (root / (action + "-runtime.yaml")).write_text(yaml.safe_dump(runtime, sort_keys=False))
    for task, dataset in {
        "random_noise": "clean",
        "interpolation": "complete",
        "blending": "paired_clean",
        "ground_roll": "paired_noise",
        "multiples": "paired_noise",
        "first_break": "first_break",
        "cfunet": "clean",
        "extension": "paired_clean",
    }.items():
        for action in ("train", "test", "predict"):
            runtime = {"output_dir": str(root / task / action), "device": "cpu", "num_threads": 1}
            if action == "train":
                runtime["sources"] = {"prepared": str(root / (dataset + ".h5"))}
            (root / f"{task}-{action}-runtime.yaml").write_text(
                yaml.safe_dump(runtime, sort_keys=False)
            )
    batch_runtime = {
        "output_dir": str(root / "batch"),
        "profiles": {
            "default": {
                "device": "cpu",
                "num_threads": 1,
                "sources": {"prepared": str(root / "paired_clean.h5")},
            }
        },
    }
    (root / "batch-runtime.yaml").write_text(yaml.safe_dump(batch_runtime, sort_keys=False))
    print(root)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create small, non-physical tutorial fixtures and resource files"
    )
    parser.add_argument("--output", type=Path, required=True, help="New tutorial workspace")
    prepare(parser.parse_args().output)
