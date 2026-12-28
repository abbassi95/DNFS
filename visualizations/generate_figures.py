"""Make the static figures: python -m visualizations.generate_figures [names]"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import style
from .export import FIGURES
from .figures import ames, benchmarks, convergence, dynamics, method, mnist, parameter_study
from .figures import shuffling, stability

ALL = {
    "method": method.method,
    "graphical_abstract": method.graphical_abstract,
    "shuffling": shuffling.shuffling,
    "convergence": convergence.convergence,
    "stability": stability.stability,
    "parameter_study": parameter_study.parameter_study,
    "benchmarks": benchmarks.benchmarks,
    "tradeoff": benchmarks.tradeoff,
    "mnist_selected": mnist.mnist_selected,
    "mnist38_selected": mnist.mnist38_selected,
    "training_dynamics": dynamics.training_dynamics,
    "ames_features": ames.ames_features,
}


def make(name, output=FIGURES):
    """Make one figure and return the paths written."""
    style.apply()
    return ALL[name](output)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help=f"default: all of {', '.join(ALL)}")
    parser.add_argument("--output", type=Path, default=FIGURES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(arguments)
    names = args.names or list(ALL)
    if unknown := set(names) - set(ALL):
        parser.error(f"unknown figures: {', '.join(sorted(unknown))}")
    with ProcessPoolExecutor(min(args.workers, len(names))) as pool:
        for paths in pool.map(make, names, [args.output] * len(names)):
            for path in paths:
                print(f"{path} ({path.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
