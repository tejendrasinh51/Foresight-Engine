import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TimeSeriesPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        freq: str = "D",
        imputation_method: str = "interpolate",
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
        log_transform: bool = False,
    ):
        self.freq = freq
        self.imputation_method = imputation_method
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
        self.log_transform = log_transform
        self._fitted_stats: dict = {}
        self._period_map = {"D": 7, "W": 4, "M": 12}

    def fit(self, X: pd.DataFrame, y=None) -> "TimeSeriesPreprocessor":
        self._fitted_stats["mean"] = float(X["target"].mean())
        self._fitted_stats["std"] = float(X["target"].std())
        self._fitted_stats["q1"] = float(X["target"].quantile(0.25))
        self._fitted_stats["q3"] = float(X["target"].quantile(0.75))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = df.set_index("date").asfreq(self.freq)
        df = self._impute(df)
        df = self._treat_outliers(df)
        if self.log_transform:
            df["target"] = np.log1p(df["target"])
        return df.reset_index()

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.log_transform and "target" in df.columns:
            df = df.copy()
            df["target"] = np.expm1(df["target"])
        return df

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.imputation_method == "interpolate":
            df["target"] = df["target"].interpolate(method="time")
        elif self.imputation_method == "forward_fill":
            df["target"] = df["target"].ffill().bfill()
        elif self.imputation_method == "seasonal":
            period = self._period_map.get(self.freq, 7)
            df["target"] = df["target"].fillna(df["target"].shift(period))
        return df

    def _treat_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.outlier_method == "iqr":
            iqr = self._fitted_stats["q3"] - self._fitted_stats["q1"]
            lower = self._fitted_stats["q1"] - self.outlier_threshold * iqr
            upper = self._fitted_stats["q3"] + self.outlier_threshold * iqr
        elif self.outlier_method == "zscore":
            lower = self._fitted_stats["mean"] - self.outlier_threshold * self._fitted_stats["std"]
            upper = self._fitted_stats["mean"] + self.outlier_threshold * self._fitted_stats["std"]
        else:
            return df

        df["is_outlier"] = (df["target"] < lower) | (df["target"] > upper)
        df.loc[df["is_outlier"], "target"] = np.nan
        df["target"] = df["target"].interpolate(method="time")
        return df
