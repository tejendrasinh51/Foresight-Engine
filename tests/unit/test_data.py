import pytest
import pandas as pd
import numpy as np
from tests.fixtures.sample_data import make_series

from src.data.validation import TimeSeriesValidator
from src.data.preprocessing import TimeSeriesPreprocessor
from src.data.splitting import temporal_split


class TestTimeSeriesValidator:
    def test_validate_valid_data(self):
        df = make_series(n_points=100)
        validator = TimeSeriesValidator()
        assert validator.validate(df) is True

    def test_validate_missing_columns(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        validator = TimeSeriesValidator()
        with pytest.raises(ValueError, match="Missing required columns"):
            validator.validate(df)

    def test_validate_quality_report(self):
        df = make_series(n_points=100)
        validator = TimeSeriesValidator()
        report = validator.validate_quality(df)
        assert report["total_rows"] == 100
        assert report["missing_target"] == 0


class TestTimeSeriesPreprocessor:
    def test_fit_transform_no_missing(self):
        df = make_series(n_points=100)
        preprocessor = TimeSeriesPreprocessor()
        result = preprocessor.fit_transform(df)
        assert result["target"].isnull().sum() == 0

    def test_fit_transform_with_missing(self):
        df = make_series(n_points=100)
        df.loc[10:15, "target"] = np.nan
        preprocessor = TimeSeriesPreprocessor(imputation_method="interpolate")
        result = preprocessor.fit_transform(df)
        assert result["target"].isnull().sum() == 0

    def test_log_transform(self):
        df = make_series(n_points=100)
        preprocessor = TimeSeriesPreprocessor(log_transform=True)
        result = preprocessor.fit_transform(df)
        assert result["target"].min() >= 0

    def test_inverse_transform(self):
        df = make_series(n_points=100)
        preprocessor = TimeSeriesPreprocessor(log_transform=True)
        transformed = preprocessor.fit_transform(df)
        inversed = preprocessor.inverse_transform(transformed)
        assert "target" in inversed.columns


class TestTemporalSplit:
    def test_temporal_split_basic(self):
        df = make_series(n_points=100)
        train, val, test = temporal_split(df, val_size=0.1, test_size=0.1)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0
        assert len(train) + len(val) + len(test) <= len(df) + 2

    def test_temporal_split_order(self):
        df = make_series(n_points=100)
        train, val, test = temporal_split(df, val_size=0.1, test_size=0.1)
        assert train["date"].max() <= val["date"].min()
        assert val["date"].max() <= test["date"].min()

    def test_temporal_split_with_gap(self):
        df = make_series(n_points=100)
        train, val, test = temporal_split(df, val_size=0.1, test_size=0.1, gap=5)
        gap_days = (val["date"].min() - train["date"].max()).days
        assert gap_days >= 5
