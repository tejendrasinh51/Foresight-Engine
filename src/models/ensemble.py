import joblib
import numpy as np
import pandas as pd

from src.models.base import BaseForecaster


class WeightedEnsembleForecaster(BaseForecaster):
    def __init__(
        self,
        models: list[BaseForecaster],
        weights: list[float] | None = None,
    ):
        assert len(models) >= 2, "Ensemble requires at least 2 models."
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        assert abs(sum(self.weights) - 1.0) < 1e-6, "Weights must sum to 1."

    def fit(self, train: pd.DataFrame) -> "WeightedEnsembleForecaster":
        for model in self.models:
            model.fit(train)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        preds = np.array([m.predict(horizon) for m in self.models])
        return np.average(preds, axis=0, weights=self.weights)

    def predict_interval(self, horizon: int, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        all_lower, all_upper = [], []
        for m in self.models:
            l, u = m.predict_interval(horizon, alpha)
            all_lower.append(l)
            all_upper.append(u)
        lower = np.average(np.array(all_lower), axis=0, weights=self.weights)
        upper = np.average(np.array(all_upper), axis=0, weights=self.weights)
        return lower, upper

    def optimize_weights(self, val_df: pd.DataFrame, horizon: int) -> list[float]:
        from scipy.optimize import minimize

        y_true = val_df["target"].values[:horizon]
        preds = np.array([m.predict(horizon) for m in self.models])

        def objective(w):
            w = np.array(w)
            combined = np.dot(w, preds)
            return float(np.sqrt(np.mean((y_true - combined) ** 2)))

        constraints = [{"type": "eq", "fun": lambda w: sum(w) - 1}]
        bounds = [(0, 1)] * len(self.models)
        x0 = [1.0 / len(self.models)] * len(self.models)

        result = minimize(objective, x0, bounds=bounds, constraints=constraints)
        self.weights = list(result.x)
        return self.weights

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "WeightedEnsembleForecaster":
        return joblib.load(path)
