"""Old and new figures side by side: python -m visualizations.before_after OLD_DIR OUTPUT"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import colors as c
from .export import FIGURES
from .typography import FONT_DIR

FILES = ["method.gif", "method.png", "graphical_abstract.png", "shuffling.png",
         "synthetic_masks.gif", "convergence.png", "stability.png", "parameter_study.png",
         "benchmarks.png", "tradeoff.png", "mnist_mask.gif", "mnist_selected.png",
         "mnist38_mask.gif", "mnist38_selected.png", "training_dynamics.png",
         "ames_features.png"]  # those missing in the old folder are left out
GAP = 40


def load(path):
    """Return a PNG, or a GIF frame just before the end (the last ones may be faded)."""
    with Image.open(path) as image:
        frames = getattr(image, "n_frames", 1)
        if frames > 1:
            image.seek(int(0.93 * (frames - 1)))
        rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="folder with the old files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=880, help="width of each column in pixels")
    args = parser.parse_args()
    font = ImageFont.truetype(str(FONT_DIR / "IBMPlexSans-SemiBold.ttf"), 22)

    rows = []
    for name in [n for n in FILES if (args.old / n).exists()]:
        pair = [load(folder / name) for folder in (args.old, FIGURES)]
        rows.append((name, [im.resize((args.width, round(args.width * im.height / im.width)),
                                      Image.LANCZOS) for im in pair]))
    height = sum(max(im.height for im in pair) + 2 * GAP + 20 for _, pair in rows) + GAP
    sheet = Image.new("RGB", (2 * args.width + 3 * GAP, height), "white")
    draw = ImageDraw.Draw(sheet)
    y = GAP
    for name, pair in rows:
        for k, (image, label) in enumerate(zip(pair, ("before", "after"))):
            x = GAP + k * (args.width + GAP)
            draw.text((x, y), f"{name}, {label}", font=font, fill=c.INK)
            sheet.paste(image, (x, y + GAP))
        y += max(im.height for im in pair) + GAP + 20
        draw.line([(GAP, y), (sheet.width - GAP, y)], fill=c.INACTIVE, width=2)
        y += GAP
    sheet.save(args.output, optimize=True, quality=88)


if __name__ == "__main__":
    main()
