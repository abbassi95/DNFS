"""Colours used in every figure and animation.

A hue always has the same meaning: blue is the task network, teal the selection network and
its mask, amber a feature above the threshold or selected, gray a feature that is not.
Data values with a sign (standardised inputs, differences of images) use the slate and mauve
scale, so that they are not confused with the two networks.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

TASK = "#2563EB"
SELECTION = "#0D9488"
SELECTED = "#F59E0B"
INACTIVE = "#CBD5E1"
INK = "#0F172A"
INK_SECONDARY = "#475569"
GRID = "#E2E8F0"
BACKGROUND = "#FFFFFF"

TASK_LIGHT = "#EFF4FE"
SELECTION_LIGHT = "#ECF7F6"
SELECTION_TEXT = "#0B7A70"  # SELECTION itself has too little contrast for text
INACTIVE_LINE = "#94A3B8"  # INACTIVE is too light for thin lines
POSITIVE = "#334155"
NEGATIVE = "#A3476B"
EMPTY = "#F8FAFC"
REMOVED = "#E2E8F0"  # pixels that the mask takes away

MASK_MAP = LinearSegmentedColormap.from_list(
    "dnfs_mask", ["#FFFFFF", "#CFEAE7", "#86CCC5", "#3BAEA3", "#0D9488", "#075A52"])
SIGNED_MAP = LinearSegmentedColormap.from_list(
    "dnfs_signed", [NEGATIVE, "#D9A5B8", EMPTY, "#A3AEBD", POSITIVE])
INTENSITY_MAP = LinearSegmentedColormap.from_list("dnfs_intensity", ["#FFFFFF", INK])


def luminance(color):
    """Relative luminance as defined by the WCAG."""
    rgb = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in to_rgb(color)]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def readable_on(color):
    """White or dark ink, whichever has the higher contrast on ``color``."""
    light = luminance(color)
    return BACKGROUND if 1.05 / (light + 0.05) > (light + 0.05) / (luminance(INK) + 0.05) else INK


def masked(image, mask):
    """Colours of an image seen through a mask: removed pixels are gray, kept ones show the ink."""
    ink, gray = np.array(to_rgb(INK)), np.array(to_rgb(REMOVED))
    image, mask = np.asarray(image, float)[..., None], np.asarray(mask, float)[..., None]
    return gray * (1 - mask) + mask * (1 - image + ink * image)


def blend(color, amount, base=BACKGROUND):
    """Mix ``color`` into ``base``; amount 0 gives base, 1 gives color."""
    c, b = to_rgb(color), to_rgb(base)
    return tuple(b[k] + (c[k] - b[k]) * float(amount) for k in range(3))
