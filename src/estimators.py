"""Estimator factory and non-ML baselines for time-series forecasting."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config


_CALENDAR_FEATURES = ("day_of_week", "month")


def _calendar_columns(frame: pd.DataFrame) -> list[str]:
    return [name for name in _CALENDAR_FEATURES if name in frame.columns]


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [name for name in frame.columns if name not in _CALENDAR_FEATURES]


def _column_values(X: pd.DataFrame, name: str) -> np.ndarray:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X harus berupa pandas.DataFrame dengan nama fitur")
    if name not in X.columns:
        raise ValueError(f"Fitur wajib {name!r} tidak tersedia")
    return X[name].to_numpy(dtype=float, copy=True)


class NaiveEstimator:
    """Naive baseline: predict the supplied lag_1 value unchanged."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _column_values(X, "lag_1")


class SeasonalNaive7Estimator:
    """Seasonal naive baseline: predict the supplied lag_7 value unchanged."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _column_values(X, "lag_7")


def make_estimator(name: str, params: Mapping[str, Any] | None, seed: int):
    """Construct a configured estimator without fitting it.

    ``params`` contains the selected algorithm-specific values. RF/GB fixed
    parameters come from ``ml_config.yaml``; callers provide the seed from
    ``Config.ml["seed"]``.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed harus bilangan bulat non-negatif dari Config")
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise TypeError("params harus berupa pemetaan parameter")

    selected_params = dict(params)
    if name == "LinearRegression":
        preprocessor = ColumnTransformer(
            transformers=[
                ("calendar", OneHotEncoder(handle_unknown="ignore"), _calendar_columns),
                ("numeric", StandardScaler(), _numeric_columns),
            ],
            remainder="drop",
        )
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", LinearRegression(**selected_params)),
            ]
        )

    model_key = {
        "RandomForest": "random_forest",
        "GradientBoosting": "gradient_boosting",
    }.get(name)
    if model_key is None:
        raise ValueError(f"Algoritma tidak dikenal: {name!r}")

    cfg = load_config()
    model_config = cfg.ml["models"][model_key]
    fixed_params = dict(model_config["fixed"])
    allowed_params = set(fixed_params) | set(model_config["grid"])
    unknown_params = sorted(set(selected_params) - allowed_params)
    if unknown_params:
        raise ValueError(f"Parameter tidak dikonfigurasi untuk {name}: {unknown_params}")

    fixed_conflicts = sorted(
        key for key in selected_params
        if key in fixed_params and selected_params[key] != fixed_params[key]
    )
    if fixed_conflicts:
        raise ValueError(f"Parameter tetap tidak dapat ditimpa untuk {name}: {fixed_conflicts}")

    estimator_params = {**selected_params, **fixed_params, "random_state": seed}
    if name == "RandomForest":
        return RandomForestRegressor(**estimator_params)
    return GradientBoostingRegressor(**estimator_params)
