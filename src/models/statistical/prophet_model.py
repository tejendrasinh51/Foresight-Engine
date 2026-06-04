import joblib
import numpy as np
import pandas as pd
from typing import Optional

from prophet import Prophet
from src.models.base import BaseForecaster


class ProphetForecaster(BaseForecaster):
    def __init__(
        self,
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = False,
        seasonality_mode: str = "additive",
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        **kwargs,
    ):
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.seasonality_mode = seasonality_mode
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.kwargs = kwargs
        self._model = None
        self._freq = "D"

    def fit(self, train: pd.DataFrame, freq: str = "D") -> "ProphetForecaster":
        self._freq = freq
        df = train[["date", "target"]].rename(columns={"date": "ds", "target": "y"})

        self._model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            seasonality_mode=self.seasonality_mode,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            **self.kwargs,
        )
        self._model.fit(df)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        future = self._model.make_future_dataframe(periods=horizon, freq=self._freq)
        forecast = self._model.predict(future)
        return forecast["yhat"].values[-horizon:]

    def predict_interval(self, horizon: int, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        future = self._model.make_future_dataframe(periods=horizon, freq=self._freq)
        forecast = self._model.predict(future)
        lower_col = f"yhat_lower"
        upper_col = f"yhat_upper"
        return (
            forecast[lower_col].values[-horizon:],
            forecast[upper_col].values[-horizon:],
        )

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            joblib.dump(self._model, f)

    @classmethod
    def load(cls, path: str) -> "ProphetForecaster":
        instance = cls.__new__(cls)
        with open(path, "rb") as f:
            instance._model = joblib.load(f)
        return instance
