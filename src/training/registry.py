import mlflow
import mlflow.sklearn
import mlflow.pyfunc
import pandas as pd
import numpy as np
import os

from src.models.base import BaseForecaster
from src.evaluation.metrics import evaluate_all


class ModelRegistry:
    def __init__(self, tracking_uri: str | None = None, experiment_name: str | None = None):
        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        exp_name = experiment_name or os.environ.get("MLFLOW_EXPERIMENT_NAME", "business_forecasting")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(exp_name)
        self.experiment_name = exp_name

    def log_run(
        self,
        model: BaseForecaster,
        model_name: str,
        params: dict,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        horizon: int,
        tags: dict | None = None,
    ) -> str:
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params(params)

            if tags:
                mlflow.set_tags(tags)

            preds = model.predict(horizon)
            lower, upper = model.predict_interval(horizon)
            metrics = evaluate_all(
                y_true=val_df["target"].values[: min(horizon, len(preds))],
                y_pred=preds,
                y_train=train_df["target"].values,
                lower=lower,
                upper=upper,
            )
            mlflow.log_metrics(metrics)
            mlflow.log_param("model_class", type(model).__name__)

            tmp_path = f"/tmp/{model_name}_model.pkl"
            model.save(tmp_path)
            mlflow.log_artifact(tmp_path)

        return run.info.run_id

    def promote_to_champion(self, run_id: str, model_name: str = "ts_forecaster") -> None:
        client = mlflow.MlflowClient()
        model_uri = f"runs:/{run_id}/model"
        mv = mlflow.register_model(model_uri, model_name)
        client.set_registered_model_alias(model_name, "champion", mv.version)
        print(f"Model {model_name} v{mv.version} promoted to champion")

    def load_champion(self, model_name: str = "ts_forecaster"):
        return mlflow.pyfunc.load_model(f"models:/{model_name}@champion")

    def list_models(self, model_name: str = "ts_forecaster") -> list:
        client = mlflow.MlflowClient()
        try:
            versions = client.search_model_versions(f"name='{model_name}'")
            return [
                {"version": v.version, "stage": v.current_stage, "run_id": v.run_id}
                for v in versions
            ]
        except Exception:
            return []

    def get_best_run(self, metric: str = "rmse") -> str | None:
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return None
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"metrics.{metric} ASC"],
            max_results=1,
        )
        if len(runs) > 0:
            return runs.iloc[0]["run_id"]
        return None
