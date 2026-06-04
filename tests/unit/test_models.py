import pytest
import numpy as np
from tests.fixtures.sample_data import make_series

from src.models.statistical.arima import AutoARIMAForecaster
from src.models.ml.xgboost_model import XGBoostForecaster
from src.models.ml.lightgbm_model import LightGBMForecaster
from src.models.ensemble import WeightedEnsembleForecaster


class TestAutoARIMA:
    def test_fit_and_predict(self):
        df = make_series(n_points=200)
        model = AutoARIMAForecaster(m=7, stepwise=True, max_p=3, max_q=3)
        model.fit(df)
        preds = model.predict(14)
        assert len(preds) == 14
        assert np.all(np.isfinite(preds))

    def test_predict_interval(self):
        df = make_series(n_points=200)
        model = AutoARIMAForecaster(m=7, stepwise=True, max_p=3, max_q=3)
        model.fit(df)
        lower, upper = model.predict_interval(14)
        assert len(lower) == 14
        assert len(upper) == 14
        assert np.all(lower <= upper)


class TestXGBoost:
    def test_fit_and_predict(self):
        df = make_series(n_points=200)
        model = XGBoostForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            xgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42},
        )
        model.fit(df)
        preds = model.predict(7)
        assert len(preds) == 7
        assert np.all(np.isfinite(preds))

    def test_predict_interval(self):
        df = make_series(n_points=200)
        model = XGBoostForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            xgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42},
        )
        model.fit(df)
        lower, upper = model.predict_interval(7, n_bootstrap=10)
        assert len(lower) == 7
        assert len(upper) == 7
        assert np.all(lower <= upper)


class TestLightGBM:
    def test_fit_and_predict(self):
        df = make_series(n_points=200)
        model = LightGBMForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            lgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42, "verbosity": -1},
        )
        model.fit(df)
        preds = model.predict(7)
        assert len(preds) == 7
        assert np.all(np.isfinite(preds))


class TestEnsemble:
    def test_ensemble_average(self):
        df = make_series(n_points=200)
        model1 = AutoARIMAForecaster(m=7, stepwise=True, max_p=3, max_q=3)
        model2 = XGBoostForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            xgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42},
        )
        ensemble = WeightedEnsembleForecaster(models=[model1, model2], weights=[0.5, 0.5])
        ensemble.fit(df)
        preds = ensemble.predict(7)
        assert len(preds) == 7
        assert np.all(np.isfinite(preds))

    def test_ensemble_optimize_weights(self):
        df = make_series(n_points=200)
        train = df.iloc[:180]
        val = df.iloc[180:200]
        model1 = AutoARIMAForecaster(m=7, stepwise=True, max_p=3, max_q=3)
        model2 = XGBoostForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            xgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42},
        )
        ensemble = WeightedEnsembleForecaster(models=[model1, model2])
        ensemble.fit(train)
        weights = ensemble.optimize_weights(val, horizon=len(val))
        assert len(weights) == 2
        assert abs(sum(weights) - 1.0) < 1e-6
