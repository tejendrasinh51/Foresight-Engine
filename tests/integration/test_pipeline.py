import pytest
import pandas as pd
import numpy as np
from tests.fixtures.sample_data import make_series

from src.data.preprocessing import TimeSeriesPreprocessor
from src.data.splitting import temporal_split
from src.features.pipeline import FeaturePipeline
from src.models.ml.xgboost_model import XGBoostForecaster
from src.evaluation.metrics import evaluate_all


class TestEndToEnd:
    def test_data_to_forecast_pipeline(self):
        df = make_series(n_points=500)

        preprocessor = TimeSeriesPreprocessor(freq="D", log_transform=False)
        df_processed = preprocessor.fit_transform(df)
        assert len(df_processed) >= len(df)

        train, val, test = temporal_split(df_processed, val_size=0.1, test_size=0.1)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0

        feature_pipeline = FeaturePipeline(
            lags=[1, 2, 7],
            rolling_windows=[7],
            ewm_spans=[7],
            include_calendar=True,
            include_fourier=True,
        )
        train_feat = feature_pipeline.fit_transform(train)

        model = XGBoostForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            xgb_params={"n_estimators": 50, "max_depth": 4, "random_state": 42},
        )
        model.fit(train_feat)

        horizon = min(14, len(test))
        preds = model.predict(horizon)
        assert len(preds) == horizon
        assert np.all(np.isfinite(preds))

        lower, upper = model.predict_interval(horizon, n_bootstrap=20)
        assert len(lower) == horizon
        assert len(upper) == horizon
        assert np.all(lower <= upper)

        metrics = evaluate_all(
            y_true=test["target"].values[:horizon],
            y_pred=preds,
            y_train=train["target"].values,
            lower=lower,
            upper=upper,
        )
        assert metrics["rmse"] >= 0
        assert metrics["mae"] >= 0
        assert 0 <= metrics["coverage_95"] <= 1

    def test_model_save_load_roundtrip(self):
        import tempfile, os

        df = make_series(n_points=200)
        model = XGBoostForecaster(
            lags=[1, 2, 7],
            rolling_windows=[7],
            xgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42},
        )
        model.fit(df)
        preds_before = model.predict(7)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
            model.save(tmp_path)

        loaded = XGBoostForecaster.load(tmp_path)
        preds_after = loaded.predict(7)

        os.unlink(tmp_path)

        np.testing.assert_array_almost_equal(preds_before, preds_after)
