"""A small Local Outlier Factor detector for numeric data."""

from .engine import LOFModel, OutlierScore, fit

__all__ = ["LOFModel", "OutlierScore", "fit"]
__version__ = "1.0.0"
