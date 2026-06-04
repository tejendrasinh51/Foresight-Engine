import joblib
import numpy as np
import pandas as pd
import pmdarima as pm

from src.models.base import BaseForecaster


class AutoARIMAForecaster(BaseForecaster):
    def __init__(
        self,
        m: int = 7,
        information_criterion: str = "aic",
        max_p: int = 5,
        max_q: int = 5,
        max_P: int = 2,
        max_Q: int = 2,
        stepwise: bool = True,
        n_jobs: int = -1,
        **kwargs,
    ):
        self.m = m
        self.information_criterion = information_criterion
        self.max_p = max_p
        self.max_q = max_q
        self.max_P = max_P
        self.max_Q = max_Q
        self.stepwise = stepwise
        self.n_jobs = n_jobs
        self.kwargs = kwargs
        self._model = None

    def fit(self, train: pd.DataFrame) -> "AutoARIMAForecaster":
        series = train["target"].values
        try:
            self._model = pm.auto_arima(
                series,
                m=self.m,
                information_criterion=self.information_criterion,
                max_p=self.max_p,
                max_q=self.max_q,
                max_P=self.max_P,
                max_Q=self.max_Q,
                stepwise=self.stepwise,
                n_jobs=self.n_jobs,
                error_action="ignore",
                suppress_warnings=True,
                **self.kwargs,
            )
        except Exception:
            self._model = pm.auto_arima(
                series,
                seasonal=False,
                information_criterion=self.information_criterion,
                max_p=self.max_p,
                max_q=self.max_q,
                stepwise=self.stepwise,
                n_jobs=self.n_jobs,
                error_action="ignore",
                suppress_warnings=True,
                **{k: v for k, v in self.kwargs.items() if k not in ("max_P", "max_Q")},
            )
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return self._model.predict(n_periods=horizon)

    def predict_interval(self, horizon: int, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        _, conf_int = self._model.predict(n_periods=horizon, return_conf_int=True, alpha=alpha)
        return conf_int[:, 0], conf_int[:, 1]

    def save(self, path: str) -> None:
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str) -> "AutoARIMAForecaster":
        instance = cls.__new__(cls)
        instance._model = joblib.load(path)
        return instance

    def summary(self) -> str:
        return str(self._model.summary())
