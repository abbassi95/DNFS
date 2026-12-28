"""Colours used in every figure and animation.

A hue always has the same meaning: blue is the task network, teal the selection network and
its mask, amber a feature above the threshold or selected, gray a feature that is not.
Data values with a sign (standardised inputs, differences of images) use the slate and mauve
scale, so that they are not confused with the two networks.
"""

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
INACTIVE_LINE = "#94A3B8"  # INACTIVE is too light for thin lines
POSITIVE = "#334155"
NEGATIVE = "#A3476B"
EMPTY = "#F8FAFC"

MASK_MAP = LinearSegmentedColormap.from_list(
    "dnfs_mask", ["#FFFFFF", "#CFEAE7", "#86CCC5", "#3BAEA3", "#0D9488", "#0A6E65"])
SIGNED_MAP = LinearSegmentedColormap.from_list(
    "dnfs_signed", [NEGATIVE, "#D9A5B8", EMPTY, "#A3AEBD", POSITIVE])
INTENSITY_MAP = LinearSegmentedColormap.from_list("dnfs_intensity", ["#FFFFFF", INK])


def blend(color, amount, base=BACKGROUND):
    """Mix ``color`` into ``base``; amount 0 gives base, 1 gives color."""
    c, b = to_rgb(color), to_rgb(base)
    return tuple(b[k] + (c[k] - b[k]) * float(amount) for k in range(3))
