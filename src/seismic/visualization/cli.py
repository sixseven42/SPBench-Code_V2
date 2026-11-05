"""Render validation gathers without changing the training process."""

import argparse
from ..data.records import json_text
from . import visualize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Visualization YAML")
    parser.add_argument(
        "--runtime", required=True, help="Training/output paths and inference resources YAML"
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Follow saved checkpoints until training finishes; Ctrl+C stops visualization only",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Archive failed/incomplete nodes and retry them without deleting prior outputs",
    )
    args = parser.parse_args()
    try:
        result = visualize(
            args.config, runtime=args.runtime, watch=args.watch, retry_failed=args.retry_failed
        )
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Visualization failed: {error}\n")
    print(json_text(result))
    raise SystemExit({"completed": 0, "incomplete": 2, "failed": 1}[result["status"]])


if __name__ == "__main__":
    main()
