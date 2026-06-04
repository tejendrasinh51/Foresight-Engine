import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd
from src.data.ingestion import DataIngestion
from src.data.preprocessing import TimeSeriesPreprocessor
from src.data.splitting import temporal_split
from src.evaluation.backtesting import walk_forward_validation
from src.models.ml.xgboost_model import XGBoostForecaster
from src.models.statistical.arima import AutoARIMAForecaster
from src.evaluation.metrics import evaluate_all
from src.utils.config import setup_logging
import logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate forecasting models")
    parser.add_argument("--config", type=str, default="config/base.yaml")
    parser.add_argument("--model", type=str, default="xgboost", choices=["arima", "xgboost", "lightgbm"])
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    setup_logging()
    logger.info(f"Evaluating {args.model} with horizon={args.horizon}, {args.n_splits} folds")

    ingestion = DataIngestion()
    df = ingestion.load_raw("raw_data.csv")

    preprocessor = TimeSeriesPreprocessor()
    df = preprocessor.fit_transform(df)

    model_map = {
        "arima": AutoARIMAForecaster,
        "xgboost": XGBoostForecaster,
    }

    if args.model not in model_map:
        logger.error(f"Unknown model: {args.model}")
        return

    results = walk_forward_validation(
        df=df,
        model_class=model_map[args.model],
        model_kwargs={},
        horizon=args.horizon,
        n_splits=args.n_splits,
    )

    print("\nWalk-Forward Results:")
    print(results.to_string())
    print(f"\nAverage RMSE: {results['rmse'].mean():.4f}")
    print(f"Average MAE: {results['mae'].mean():.4f}")
    print(f"Average SMAPE: {results['smape'].mean():.2f}%")


if __name__ == "__main__":
    main()
