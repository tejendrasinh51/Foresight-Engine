import pandas as pd
import numpy as np
from typing import Any, Optional

from src.data.ingestion import DataIngestion
from src.data.preprocessing import TimeSeriesPreprocessor
from src.data.splitting import temporal_split
from src.features.pipeline import FeaturePipeline
from src.evaluation.metrics import evaluate_all
from src.models.base import BaseForecaster
from src.models.statistical.arima import AutoARIMAForecaster
from src.models.statistical.prophet_model import ProphetForecaster
from src.models.ml.xgboost_model import XGBoostForecaster
from src.models.ml.lightgbm_model import LightGBMForecaster
from src.models.deep_learning.lstm import LSTMForecaster
from src.models.ensemble import WeightedEnsembleForecaster


MODEL_MAP = {
    "arima": AutoARIMAForecaster,
    "prophet": ProphetForecaster,
    "xgboost": XGBoostForecaster,
    "lightgbm": LightGBMForecaster,
    "lstm": LSTMForecaster,
}


class Trainer:
    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.models: dict[str, BaseForecaster] = {}
        self.results: dict[str, dict] = {}

    @classmethod
    def from_config(cls, config_path: str = "config/base.yaml") -> "Trainer":
        from src.utils.config import load_config
        config = load_config(config_path)
        return cls(config)

    def load_data(self) -> pd.DataFrame:
        ingestion = DataIngestion(
            raw_path=self.config.get("data", {}).get("raw_path", "data/raw"),
            processed_path=self.config.get("data", {}).get("processed_path", "data/processed"),
        )
        df = ingestion.load_raw("raw_data.csv")
        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        preproc_cfg = self.config.get("preprocessing", {})
        preprocessor = TimeSeriesPreprocessor(
            freq=preproc_cfg.get("freq", "D"),
            imputation_method=preproc_cfg.get("imputation_method", "interpolate"),
            outlier_method=preproc_cfg.get("outlier_method", "iqr"),
            outlier_threshold=preproc_cfg.get("outlier_threshold", 3.0),
            log_transform=preproc_cfg.get("log_transform", False),
        )
        df = preprocessor.fit_transform(df)
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feat_cfg = self.config.get("features", {})
        pipeline = FeaturePipeline(
            lags=feat_cfg.get("lags"),
            rolling_windows=feat_cfg.get("rolling_windows"),
            rolling_funcs=feat_cfg.get("rolling_funcs"),
            ewm_spans=feat_cfg.get("ewm_spans"),
            calendar_country=feat_cfg.get("calendar", {}).get("country", "US"),
            yearly_fourier=feat_cfg.get("fourier_orders", {}).get("yearly", 10),
            weekly_fourier=feat_cfg.get("fourier_orders", {}).get("weekly", 3),
            include_calendar=feat_cfg.get("calendar", {}).get("include_holidays", True),
            include_fourier=True,
        )
        df = pipeline.fit_transform(df)
        return df

    def train_model(
        self,
        model_type: str,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        horizon: int,
        **model_kwargs,
    ) -> dict:
        if model_type not in MODEL_MAP:
            raise ValueError(f"Unknown model type: {model_type}. Choose from {list(MODEL_MAP.keys())}")

        model_class = MODEL_MAP[model_type]
        merged_kwargs = {**self.config.get("models", {}).get(model_type, {}), **model_kwargs}
        model = model_class(**merged_kwargs)
        model.fit(train_df)

        preds = model.predict(horizon)
        lower, upper = model.predict_interval(horizon)
        metrics = evaluate_all(
            y_true=val_df["target"].values[:horizon],
            y_pred=preds,
            y_train=train_df["target"].values,
            lower=lower[: len(preds)],
            upper=upper[: len(preds)],
        )

        self.models[model_type] = model
        self.results[model_type] = metrics
        return metrics

    def train_all(self, train_df: pd.DataFrame, val_df: pd.DataFrame, horizon: int) -> dict:
        for model_type in MODEL_MAP:
            try:
                self.train_model(model_type, train_df, val_df, horizon)
            except Exception as e:
                self.results[model_type] = {"error": str(e)}
        return self.results

    def train_ensemble(self, train_df: pd.DataFrame, val_df: pd.DataFrame, horizon: int) -> None:
        if len(self.models) < 2:
            raise ValueError("Train at least 2 models before creating ensemble.")
        models_list = list(self.models.values())
        ensemble = WeightedEnsembleForecaster(models=models_list)
        ensemble.fit(train_df)
        ensemble.optimize_weights(val_df, horizon)
        self.models["ensemble"] = ensemble

        preds = ensemble.predict(horizon)
        lower, upper = ensemble.predict_interval(horizon)
        self.results["ensemble"] = evaluate_all(
            y_true=val_df["target"].values[:horizon],
            y_pred=preds,
            y_train=train_df["target"].values,
            lower=lower,
            upper=upper,
        )

    def run(self, horizon: int | None = None) -> dict:
        print("Loading data...")
        df = self.load_data()
        print("Preprocessing...")
        df = self.preprocess(df)
        print("Engineering features...")
        df = self.engineer_features(df)
        print("Splitting data...")
        split_cfg = self.config.get("data", {})

        train, val, test = temporal_split(
            df,
            val_size=split_cfg.get("val_size", 0.1),
            test_size=split_cfg.get("test_size", 0.1),
            gap=split_cfg.get("gap", 0),
        )

        horizon = horizon or self.config.get("training", {}).get("horizon", 14)
        print(f"Training models with horizon={horizon}...")
        self.train_all(train, val, horizon)
        self.train_ensemble(train, val, horizon)

        print("\nResults:")
        for name, metrics in self.results.items():
            if "error" in metrics:
                print(f"  {name}: ERROR - {metrics['error']}")
            else:
                print(f"  {name}: RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, SMAPE={metrics['smape']:.2f}%")

        return self.results
