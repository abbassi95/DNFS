"""Contact sheet of a GIF for checking: python -m visualizations.contact_sheet FILE OUTPUT"""

import argparse

import numpy as np
from PIL import Image


def frames_at(path, count):
    """Return ``count`` frames spread evenly over a GIF, with the first and the last one."""
    with Image.open(path) as gif:
        index = np.unique(np.linspace(0, gif.n_frames - 1, count).round().astype(int))
        frames = []
        for k in index:
            gif.seek(int(k))
            frames.append(gif.convert("RGB"))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("output")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--width", type=int, default=880, help="width of one frame in pixels")
    args = parser.parse_args()
    frames = frames_at(args.file, args.frames)
    height = round(args.width * frames[0].height / frames[0].width)
    rows = -(-len(frames) // args.columns)
    sheet = Image.new("RGB", (args.columns * (args.width + 8), rows * (height + 8)), "#666666")
    for k, frame in enumerate(frames):
        sheet.paste(frame.resize((args.width, height), Image.LANCZOS),
                    (k % args.columns * (args.width + 8), k // args.columns * (height + 8)))
    sheet.save(args.output)


if __name__ == "__main__":
    main()
