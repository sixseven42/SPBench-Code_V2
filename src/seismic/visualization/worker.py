"""Isolated checkpoint worker; keeps model initialization away from caller RNG state."""

import argparse
from .io import read
from .rendering import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    args = parser.parse_args()
    render(read(args.request))


if __name__ == "__main__":
    main()
