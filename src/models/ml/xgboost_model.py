import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.base import BaseForecaster
from src.features.temporal import create_lag_features, create_rolling_features


class XGBoostForecaster(BaseForecaster):
    def __init__(
        self,
        lags: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        xgb_params: dict | None = None,
    ):
        self.lags = lags or [1, 2, 3, 7, 14, 21, 28]
        self.rolling_windows = rolling_windows or [7, 14, 28]
        self.xgb_params = xgb_params or {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
        }
        self._model = None
        self._feature_cols: list[str] = []
        self._train_tail: pd.DataFrame | None = None

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = create_lag_features(df, "target", self.lags)
        df = create_rolling_features(df, "target", self.rolling_windows)
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        for c in ["date", "target", "entity_id"]:
            if c in numeric_cols:
                numeric_cols.remove(c)
        keep = numeric_cols + ["date", "target"]
        keep = [c for c in keep if c in df.columns]
        return df[keep].dropna()

    def fit(self, train: pd.DataFrame) -> "XGBoostForecaster":
        df = self._build_features(train.copy())
        feature_cols = [c for c in df.columns if c not in ["date", "target", "entity_id"]]
        self._feature_cols = feature_cols

        X = df[feature_cols]
        y = df["target"]

        self._model = xgb.XGBRegressor(**self.xgb_params)
        self._model.fit(X, y, eval_set=[(X, y)], verbose=False)
        self._train_tail = train.tail(max(self.lags + self.rolling_windows) + 10).copy()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        history = self._train_tail.copy()
        predictions = []

        for _ in range(horizon):
            features = self._build_features(history)
            if len(features) == 0:
                raise ValueError("Insufficient history for feature construction.")
            last_row = features.iloc[[-1]][self._feature_cols]
            pred = self._model.predict(last_row)[0]
            predictions.append(pred)

            next_date = history["date"].iloc[-1] + pd.Timedelta(days=1)
            new_row = pd.DataFrame({"date": [next_date], "target": [pred]})
            history = pd.concat([history, new_row], ignore_index=True)

        return np.array(predictions)

    def predict_interval(
        self, horizon: int, alpha: float = 0.05, n_bootstrap: int = 100
    ) -> tuple[np.ndarray, np.ndarray]:
        bootstrap_preds = np.array([self.predict(horizon) for _ in range(n_bootstrap)])
        lower = np.percentile(bootstrap_preds, 100 * alpha / 2, axis=0)
        upper = np.percentile(bootstrap_preds, 100 * (1 - alpha / 2), axis=0)
        return lower, upper

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "XGBoostForecaster":
        return joblib.load(path)
