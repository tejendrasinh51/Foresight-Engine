from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class BaseForecaster(ABC):
    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "BaseForecaster":
        ...

    @abstractmethod
    def predict(self, horizon: int) -> np.ndarray:
        ...

    @abstractmethod
    def predict_interval(
        self, horizon: int, alpha: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray]:
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "BaseForecaster":
        ...
