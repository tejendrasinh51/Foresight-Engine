from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

default_args = {
    "owner": "ml-platform",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="weekly_model_evaluation",
    default_args=default_args,
    schedule_interval="0 6 * * 1",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["evaluation", "monitoring"],
) as dag:

    def run_backtesting(**context):
        from src.evaluation.backtesting import walk_forward_validation
        from src.data.ingestion import DataIngestion
        from src.data.preprocessing import TimeSeriesPreprocessor
        from src.models.ml.xgboost_model import XGBoostForecaster

        ingestion = DataIngestion()
        df = ingestion.load_raw("raw_data.csv")
        preprocessor = TimeSeriesPreprocessor()
        df = preprocessor.fit_transform(df)

        results = walk_forward_validation(
            df=df,
            model_class=XGBoostForecaster,
            model_kwargs={},
            horizon=14,
            n_splits=5,
        )

        avg_rmse = results["rmse"].mean()
        logger.info(f"Average RMSE: {avg_rmse:.4f}")
        return float(avg_rmse)

    def check_degradation(**context):
        avg_rmse = context["ti"].xcom_pull(task_ids="run_backtesting")
        threshold = 2.0
        if avg_rmse > threshold:
            raise ValueError(f"Performance degraded: RMSE={avg_rmse:.4f} > threshold={threshold}")
        logger.info("Performance OK")

    t1 = PythonOperator(task_id="run_backtesting", python_callable=run_backtesting)
    t2 = PythonOperator(task_id="check_degradation", python_callable=check_degradation)

    t1 >> t2
