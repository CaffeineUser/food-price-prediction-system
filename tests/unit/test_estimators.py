import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config
from src.estimators import (
    NaiveEstimator,
    SeasonalNaive7Estimator,
    make_estimator,
)

pytestmark = pytest.mark.unit


def test_naive_baselines_return_their_named_lag_columns_without_mutation():
    features = pd.DataFrame({"lag_1": [10.0, 20.0], "lag_7": [7.0, 17.0]})
    before = features.copy(deep=True)

    np.testing.assert_array_equal(NaiveEstimator().predict(features), [10.0, 20.0])
    np.testing.assert_array_equal(SeasonalNaive7Estimator().predict(features), [7.0, 17.0])
    pd.testing.assert_frame_equal(features, before)


@pytest.mark.parametrize(
    "estimator,feature",
    [(NaiveEstimator(), "lag_1"), (SeasonalNaive7Estimator(), "lag_7")],
)
def test_baselines_require_their_expected_feature(estimator, feature):
    other_feature = "lag_7" if feature == "lag_1" else "lag_1"
    with pytest.raises(ValueError, match=feature):
        estimator.predict(pd.DataFrame({other_feature: [1.0]}))


def test_linear_regression_factory_builds_calendar_and_numeric_pipeline():
    estimator = make_estimator("LinearRegression", {}, seed=load_config().ml["seed"])

    assert isinstance(estimator, Pipeline)
    preprocessor = estimator.named_steps["preprocessor"]
    assert isinstance(preprocessor, ColumnTransformer)
    assert isinstance(estimator.named_steps["regressor"], LinearRegression)
    transformers = {name: (transformer, columns) for name, transformer, columns in preprocessor.transformers}
    assert isinstance(transformers["calendar"][0], OneHotEncoder)
    assert isinstance(transformers["numeric"][0], StandardScaler)
    subset = pd.DataFrame(columns=["lag_1", "day_of_week"])
    assert transformers["calendar"][1](subset) == ["day_of_week"]
    assert transformers["numeric"][1](subset) == ["lag_1"]


def test_random_forest_uses_configured_fixed_values_and_config_seed():
    cfg = load_config()
    params = {"max_depth": None, "min_samples_leaf": 3, "max_features": 1.0}

    estimator = make_estimator("RandomForest", params, seed=cfg.ml["seed"])

    assert isinstance(estimator, RandomForestRegressor)
    for name, value in cfg.ml["models"]["random_forest"]["fixed"].items():
        assert getattr(estimator, name) == value
    assert estimator.random_state == cfg.ml["seed"]
    assert estimator.max_depth is None
    assert estimator.min_samples_leaf == 3
    assert estimator.max_features == 1.0


def test_gradient_boosting_uses_configured_fixed_values_and_config_seed():
    cfg = load_config()
    params = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3}

    estimator = make_estimator("GradientBoosting", params, seed=cfg.ml["seed"])

    assert isinstance(estimator, GradientBoostingRegressor)
    for name, value in cfg.ml["models"]["gradient_boosting"]["fixed"].items():
        assert getattr(estimator, name) == value
    assert estimator.random_state == cfg.ml["seed"]
    assert estimator.n_estimators == 300
    assert estimator.learning_rate == 0.05
    assert estimator.max_depth == 3


@pytest.mark.parametrize(
    "name,config_key",
    [("RandomForest", "random_forest"), ("GradientBoosting", "gradient_boosting")],
)
def test_initial_tree_hyperparameters_are_read_from_config(name, config_key):
    cfg = load_config()
    model_config = cfg.ml["models"][config_key]

    estimator = make_estimator(name, dict(model_config["initial"]), seed=cfg.ml["seed"])

    for parameter, value in model_config["initial"].items():
        assert getattr(estimator, parameter) == value
    for parameter, value in model_config["fixed"].items():
        assert getattr(estimator, parameter) == value
    assert estimator.random_state == cfg.ml["seed"]


@pytest.mark.parametrize("name", ["RandomForest", "GradientBoosting"])
def test_tree_factory_does_not_enable_oob_or_early_stopping(name):
    cfg = load_config()
    estimator = make_estimator(name, {}, seed=cfg.ml["seed"])
    estimator_params = estimator.get_params(deep=True)

    assert estimator_params.get("oob_score", False) is False
    assert estimator_params.get("n_iter_no_change") is None


@pytest.mark.parametrize(
    "name,params",
    [
        ("RandomForest", {"unconfigured_parameter": 1}),
        ("GradientBoosting", {"n_estimators": 300, "min_samples_leaf": 3}),
    ],
)
def test_tree_factory_rejects_unconfigured_or_conflicting_params(name, params):
    with pytest.raises(ValueError, match="Parameter"):
        make_estimator(name, params, seed=load_config().ml["seed"])


def test_factory_rejects_unknown_name_invalid_params_and_seed():
    seed = load_config().ml["seed"]
    with pytest.raises(ValueError, match="Algoritma tidak dikenal"):
        make_estimator("Unknown", {}, seed=seed)
    with pytest.raises(TypeError, match="params"):
        make_estimator("LinearRegression", [], seed=seed)
    with pytest.raises(ValueError, match="seed"):
        make_estimator("RandomForest", {}, seed=True)
