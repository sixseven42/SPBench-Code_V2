"""Thin command-line adapters to public APIs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import yaml
from . import api


def import_main():
    parser = argparse.ArgumentParser(description="Import NPY/NPZ/SEG-Y into standard HDF5")
    parser.add_argument("config", type=Path, help="Import YAML configuration")
    args = parser.parse_args()
    result = api.import_data(args.config)
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))


def metadata_main():
    parser = argparse.ArgumentParser(
        description="Update HDF5 metadata without changing waveform values"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("patch", type=Path, help="YAML metadata patch")
    parser.add_argument("--expected-revision", type=int, required=True)
    args = parser.parse_args()
    with args.patch.open(encoding="utf-8") as handle:
        patch = yaml.safe_load(handle)
    print(
        json.dumps(
            asdict(
                api.update_metadata(args.source, patch, expected_revision=args.expected_revision)
            ),
            indent=2,
        )
    )


def train_main():
    parser = argparse.ArgumentParser(description="Run a canonical supervised experiment")
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--runtime", type=Path, required=True, help="Machine paths and resource YAML"
    )
    args = parser.parse_args()
    with args.runtime.open(encoding="utf-8") as handle:
        runtime = yaml.safe_load(handle)
    print(json.dumps(asdict(api.train(args.config, runtime=runtime)), indent=2))


def predict_main():
    parser = argparse.ArgumentParser(
        description="Predict from a strict bound checkpoint on an independent source"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument(
        "--compatibility", type=Path, help="Explicit selected historical replay recipe YAML"
    )
    parser.add_argument(
        "--runtime", type=Path, required=True, help="New output directory and resources YAML"
    )
    args = parser.parse_args()
    with args.runtime.open(encoding="utf-8") as handle:
        runtime = yaml.safe_load(handle)
    print(
        json.dumps(
            asdict(
                api.predict(
                    args.checkpoint, args.source, runtime=runtime, compatibility=args.compatibility
                )
            ),
            indent=2,
        )
    )


def test_main():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved test split or all eligible external gathers"
    )
    parser.add_argument("checkpoint", type=Path)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--manifest", type=Path, help="Checkpoint-bound original split JSON")
    selector.add_argument(
        "--source", type=Path, nargs="+", help="External sources without repartitioning"
    )
    parser.add_argument("--preparation", choices=["existing", "synthetic"], required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    runtime = yaml.safe_load(args.runtime.read_text())
    result = api.evaluate_test(
        args.checkpoint,
        preparation=args.preparation,
        manifest=args.manifest,
        source=args.source,
        runtime=runtime,
    )
    print(json.dumps(asdict(result), indent=2))


def batch_main():
    parser = argparse.ArgumentParser(description="Run or resume an ordered local experiment batch")
    parser.add_argument("config", type=Path, help="Batch plan YAML")
    parser.add_argument("--runtime", type=Path, required=True, help="Batch machine bindings YAML")
    parser.add_argument(
        "--retry-failed", action="store_true", help="Retry failed jobs in new attempt directories"
    )
    args = parser.parse_args()
    result = api.run_batch(args.config, runtime=args.runtime, retry_failed=args.retry_failed)
    print(json.dumps(asdict(result), indent=2))
    if result.status != "success":
        raise SystemExit(1)


def collect_main():
    parser = argparse.ArgumentParser(
        description="Collect saved experiment results without inference"
    )
    parser.add_argument("sources", type=Path, nargs="+", help="Batch or single-run directories")
    parser.add_argument("--output-dir", type=Path, required=True, help="New summary directory")
    args = parser.parse_args()
    result = api.collect_results(args.sources, output_dir=args.output_dir)
    print(json.dumps({"rows": len(result["rows"]), "artifacts": result["artifacts"]}, indent=2))
    if any(row["integrity"] == "invalid" for row in result["rows"]):
        raise SystemExit(1)
