"""Make all figures and animations: python -m visualizations.generate_all"""

import argparse
from pathlib import Path

from . import generate_animations, generate_figures
from .export import FIGURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURES)
    args = parser.parse_args()
    generate_figures.main(["--output", str(args.output)])
    generate_animations.main(["--output", str(args.output)])


if __name__ == "__main__":
    main()
