import optuna
import mlflow
import pandas as pd

from src.models.ml.xgboost_model import XGBoostForecaster
from src.evaluation.backtesting import walk_forward_validation


def tune_xgboost(
    train_df: pd.DataFrame,
    n_trials: int = 50,
    horizon: int = 14,
    n_splits: int = 3,
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

        lag_max = trial.suggest_int("lag_max", 7, 28)
        lags = list(range(1, lag_max + 1))

        results = walk_forward_validation(
            df=train_df,
            model_class=XGBoostForecaster,
            model_kwargs={"lags": lags, "xgb_params": params},
            horizon=horizon,
            n_splits=n_splits,
        )
        mean_rmse = float(results["rmse"].mean())

        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_rmse", mean_rmse)

        return mean_rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=True)

    print(f"Best RMSE: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    return study.best_params


def tune_lightgbm(
    train_df: pd.DataFrame,
    n_trials: int = 50,
    horizon: int = 14,
    n_splits: int = 3,
) -> dict:
    from src.models.ml.lightgbm_model import LightGBMForecaster

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "num_leaves": trial.suggest_int("num_leaves", 16, 256),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

        lag_max = trial.suggest_int("lag_max", 7, 28)
        lags = list(range(1, lag_max + 1))

        results = walk_forward_validation(
            df=train_df,
            model_class=LightGBMForecaster,
            model_kwargs={"lags": lags, "lgb_params": params},
            horizon=horizon,
            n_splits=n_splits,
        )
        mean_rmse = float(results["rmse"].mean())

        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_rmse", mean_rmse)

        return mean_rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=True)

    print(f"Best RMSE: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    return study.best_params
