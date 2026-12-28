"""Make the animations: python -m visualizations.generate_animations [names]"""

import argparse
from pathlib import Path

from . import style
from .animations.method import MethodScene
from .animations.mnist import MnistPairScene, MnistScene
from .animations.synthetic import SyntheticScene
from .export import FIGURES, render

ALL = {  # scene, options of the GIF
    "method": (MethodScene, dict(gif_fps=15, gif_width=1200)),
    "synthetic_masks": (SyntheticScene, dict(gif_fps=15, gif_width=1100)),
    "mnist_mask": (MnistScene, dict(gif_fps=15, gif_width=1100)),
    "mnist38_mask": (MnistPairScene, dict(gif_fps=15, gif_width=1100)),
}
VIDEO = ("method",)  # the other videos are only written with --video


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help=f"default: all of {', '.join(ALL)}")
    parser.add_argument("--output", type=Path, default=FIGURES)
    parser.add_argument("--workers", type=int, default=6, help="parallel processes")
    parser.add_argument("--fps", type=int, default=30, help="frame rate of the MP4 files")
    parser.add_argument("--video", action="store_true", help="write an MP4 for every animation")
    parser.add_argument("--uhd", action="store_true",
                        help="videos 3840 pixels wide, for presentations (use with --output)")
    args = parser.parse_args(arguments)
    names = args.names or list(ALL)
    if unknown := set(names) - set(ALL):
        parser.error(f"unknown animations: {', '.join(sorted(unknown))}")
    style.apply()
    for name in names:
        scene, options = ALL[name]
        paths = render(scene, name, args.output, fps=args.fps, workers=args.workers,
                       width=3840 if args.uhd else 1920, mp4=args.video or name in VIDEO,
                       **options)
        for path in paths:
            print(f"{path} ({path.stat().st_size / 1024:.0f} kB)", flush=True)


if __name__ == "__main__":
    main()
