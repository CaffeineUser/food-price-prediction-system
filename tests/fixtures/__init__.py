"""Reusable synthetic data fixtures for time-series tests."""

from .synthetic import (
    Lag1PlusOne,
    Lag7Value,
    NegativeOutput,
    controlled_gaps,
    linear_trend,
    random_walk,
)

__all__ = [
    "Lag1PlusOne",
    "Lag7Value",
    "NegativeOutput",
    "controlled_gaps",
    "linear_trend",
    "random_walk",
]
