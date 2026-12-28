"""Fonts and font sizes.

Text is set in IBM Plex Sans (in visualizations/fonts, SIL Open Font License) and mathematics
in STIX, which comes with matplotlib. All figures are WIDTH inches wide. At the usual width of
a GitHub page, about 880 pixels, one point is then 1.4 pixels.
"""

from pathlib import Path

from matplotlib import font_manager

FONT_DIR = Path(__file__).parent / "fonts"
FAMILY = "IBM Plex Sans"
WIDTH = 8.8

TITLE = 11.0
LABEL = 9.5
TICK = 8.8
NOTE = 8.5
SMALL = 7.6


def register_fonts():
    """Make the bundled fonts known to matplotlib."""
    for path in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(path))
