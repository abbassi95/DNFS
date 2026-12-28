"""Kept for old instructions; the figures are now made by the package visualizations.

    python -m visualizations.generate_all
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    runpy.run_module("visualizations.generate_all", run_name="__main__")
