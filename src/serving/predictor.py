import os
import pandas as pd
import numpy as np

from src.models.base import BaseForecaster
from src.data.preprocessing import TimeSeriesPreprocessor


def _create_fallback_model():
    from src.models.statistical.arima import AutoARIMAForecaster
    return AutoARIMAForecaster(m=7, stepwise=True, max_p=3, max_q=3)


class Predictor:
    def __init__(self, model: BaseForecaster, model_version: str = "unknown"):
        self.model = model
        self.model_version = model_version
        self.preprocessor = TimeSeriesPreprocessor()

    @classmethod
    def from_registry(cls, model_name: str = "ts_forecaster", alias: str = "champion") -> "Predictor":
        try:
            import mlflow
            tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
            mlflow.set_tracking_uri(tracking_uri)
            model_uri = f"models:/{model_name}@{alias}"
            model = mlflow.pyfunc.load_model(model_uri)
            return cls(model, f"{model_name}@{alias}")
        except Exception:
            print(f"Could not load champion model. Using fallback ARIMA.")
            return cls(_create_fallback_model(), "fallback_arima")

    @classmethod
    def from_path(cls, path: str, model_class: type | None = None) -> "Predictor":
        if model_class is None:
            return cls(_create_fallback_model(), "fallback_arima")
        model = model_class.load(path)
        return cls(model, f"local:{path}")

    def predict(
        self,
        history_df: pd.DataFrame,
        horizon: int,
        return_intervals: bool = True,
        alpha: float = 0.05,
    ) -> dict:
        processed = self.preprocessor.fit_transform(history_df)
        self.model.fit(processed)

        forecasts = self.model.predict(horizon)
        dates = pd.date_range(
            start=history_df["date"].iloc[-1] + pd.Timedelta(days=1),
            periods=horizon,
            freq="D",
        )

        if return_intervals:
            lower, upper = self.model.predict_interval(horizon, alpha)
            forecast_points = [
                {
                    "date": str(d.date()),
                    "forecast": round(float(f), 4),
                    "lower": round(float(l), 4),
                    "upper": round(float(u), 4),
                }
                for d, f, l, u in zip(dates, forecasts, lower, upper)
            ]
        else:
            forecast_points = [
                {"date": str(d.date()), "forecast": round(float(f), 4)}
                for d, f in zip(dates, forecasts)
            ]

        return {"forecasts": forecast_points}
