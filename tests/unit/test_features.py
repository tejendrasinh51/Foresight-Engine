import pytest
import pandas as pd
from tests.fixtures.sample_data import make_series

from src.features.temporal import (
    create_lag_features,
    create_rolling_features,
    create_ewm_features,
)
from src.features.calendar import create_calendar_features
from src.features.fourier import fourier_features, add_fourier_series


class TestTemporalFeatures:
    def test_lag_features(self):
        df = make_series(n_points=100)
        result = create_lag_features(df, "target", lags=[1, 7, 14])
        assert "target_lag_1" in result.columns
        assert "target_lag_7" in result.columns
        assert "target_lag_14" in result.columns

    def test_rolling_features(self):
        df = make_series(n_points=100)
        result = create_rolling_features(df, "target", windows=[7, 14])
        assert "target_rolling_7_mean" in result.columns
        assert "target_rolling_14_std" in result.columns

    def test_ewm_features(self):
        df = make_series(n_points=100)
        result = create_ewm_features(df, "target", spans=[7, 14])
        assert "target_ewm_7" in result.columns
        assert "target_ewm_14" in result.columns


class TestCalendarFeatures:
    def test_calendar_features(self):
        df = make_series(n_points=365)
        result = create_calendar_features(df)
        assert "day_of_week" in result.columns
        assert "month" in result.columns
        assert "quarter" in result.columns
        assert "is_weekend" in result.columns
        assert "is_holiday" in result.columns
        assert result["day_of_week"].min() >= 0
        assert result["day_of_week"].max() <= 6
        assert result["month"].min() >= 1
        assert result["month"].max() <= 12


class TestFourierFeatures:
    def test_fourier_features(self):
        df = make_series(n_points=100)
        result = fourier_features(df, period=7, order=3)
        assert "fourier_sin_7_1" in result.columns
        assert "fourier_cos_7_3" in result.columns

    def test_add_fourier_series(self):
        df = make_series(n_points=365)
        result = add_fourier_series(df, yearly_order=5, weekly_order=3)
        fourier_cols = [c for c in result.columns if c.startswith("fourier_")]
        assert len(fourier_cols) > 0
