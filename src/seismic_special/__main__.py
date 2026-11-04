"""Thin unified command entry for isolated special workflows."""

import argparse
from importlib import import_module
from dataclasses import asdict
from pathlib import Path
import json
import yaml


def main():
    parser = argparse.ArgumentParser(description="Run isolated special workflows")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "predict", "test", "replay"):
        cmd = sub.add_parser(action)
        cmd.add_argument(
            "--method",
            choices=["pix2pix", "ddpm", "ground_roll_ddpm"],
            default="pix2pix",
            help="Explicit special method; default preserves Pix2Pix commands",
        )
        cmd.add_argument("--runtime", required=True, help="Machine resource YAML")
        if action == "train":
            cmd.add_argument("--config", required=True)
        else:
            cmd.add_argument("--checkpoint", required=True)
        if action in ("predict", "replay"):
            cmd.add_argument("--source", required=True)
        if action == "test":
            sources = cmd.add_mutually_exclusive_group(required=True)
            sources.add_argument("--source")
            sources.add_argument("--manifest")
            cmd.add_argument("--preparation", required=True, choices=["existing", "synthetic"])
        if action == "replay":
            cmd.add_argument("--frozen-record", required=True)
            cmd.add_argument(
                "--protocol", help="Explicit DDPM historical protocol; default is seg45"
            )
    args = parser.parse_args()
    runtime = yaml.safe_load(Path(args.runtime).read_text())
    if args.action == "train":
        train = import_module(f"seismic_special.{args.method}.training").train

        result = train(args.config, runtime=runtime)
    elif args.action == "replay":
        replay = import_module(f"seismic_special.{args.method}.replay").replay

        options = {}
        if args.protocol is not None:
            if args.method != "ddpm":
                parser.error("--protocol applies only to DDPM replay")
            options["protocol"] = args.protocol
        result = replay(
            args.checkpoint, args.source, args.frozen_record, runtime=runtime, **options
        )
    else:
        module = import_module(f"seismic_special.{args.method}.prediction")
        predict, evaluate_test = module.predict, module.evaluate_test

        result = (
            predict(args.checkpoint, args.source, runtime=runtime)
            if args.action == "predict"
            else evaluate_test(
                args.checkpoint,
                source=args.source,
                manifest=args.manifest,
                preparation=args.preparation,
                runtime=runtime,
            )
        )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
