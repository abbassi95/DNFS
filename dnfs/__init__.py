"""Dual-network feature selection (DNFS)."""

from .selector import FeatureSelector, build_mlp, select_features
from .synthetic import generate_data

__all__ = ["FeatureSelector", "build_mlp", "generate_data", "select_features"]
__version__ = "1.1.0"
