"""Register tutorial components, then delegate unchanged arguments to the shared CLI."""

import argparse
import sys
from .extensions import register
from seismic.cli import train_main, test_main, predict_main


def main():
    parser = argparse.ArgumentParser(description="Run the registered tutorial extension example")
    parser.add_argument("action", choices=["train", "test", "predict"])
    args, remaining = parser.parse_known_args()
    register()
    sys.argv = [sys.argv[0], *remaining]
    {"train": train_main, "test": test_main, "predict": predict_main}[args.action]()


if __name__ == "__main__":
    main()
