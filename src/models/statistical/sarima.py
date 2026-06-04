import joblib
import numpy as np
import pandas as pd
from typing import Optional

from src.models.base import BaseForecaster


class SARIMAXForecaster(BaseForecaster):
    def __init__(
        self,
        order: tuple = (1, 1, 1),
        seasonal_order: tuple = (1, 1, 1, 7),
        trend: str = "c",
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        self._result = None
        self._exog_cols: list[str] = []

    def fit(self, train: pd.DataFrame, exog_cols: list[str] | None = None) -> "SARIMAXForecaster":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        self._exog_cols = exog_cols or []
        endog = train["target"]
        exog = train[self._exog_cols] if self._exog_cols else None

        model = SARIMAX(
            endog=endog,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._result = model.fit(disp=False, maxiter=200)
        return self

    def predict(self, horizon: int, future_exog: pd.DataFrame | None = None) -> np.ndarray:
        forecast = self._result.forecast(
            steps=horizon,
            exog=future_exog[self._exog_cols] if future_exog is not None and self._exog_cols else None,
        )
        return forecast.values

    def predict_interval(
        self,
        horizon: int,
        alpha: float = 0.05,
        future_exog: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        pred = self._result.get_forecast(
            steps=horizon,
            exog=future_exog[self._exog_cols] if future_exog is not None and self._exog_cols else None,
        )
        ci = pred.conf_int(alpha=alpha)
        return ci.iloc[:, 0].values, ci.iloc[:, 1].values

    def save(self, path: str) -> None:
        self._result.save(path)

    @classmethod
    def load(cls, path: str) -> "SARIMAXForecaster":
        from statsmodels.tsa.statespace.sarimax import SARIMAXResultsWrapper

        instance = cls.__new__(cls)
        instance._result = SARIMAXResultsWrapper.load(path)
        return instance
