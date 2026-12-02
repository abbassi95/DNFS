"""Dual-network feature selection (DNFS)."""

from .selector import FeatureSelector, build_mlp
from .synthetic import generate_data

__all__ = ["FeatureSelector", "build_mlp", "generate_data"]
__version__ = "1.0.0"
