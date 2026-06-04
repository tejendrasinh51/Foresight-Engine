from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

default_args = {
    "owner": "ml-platform",
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": True,
    "email": ["ml-alerts@yourcompany.com"],
}

with DAG(
    dag_id="daily_model_retrain",
    default_args=default_args,
    schedule_interval="0 2 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["forecasting", "production"],
) as dag:

    def validate_data(**context):
        from src.data.validation import TimeSeriesValidator
        from src.data.ingestion import DataIngestion
        ingestion = DataIngestion()
        df = ingestion.load_raw("raw_data.csv")
        validator = TimeSeriesValidator()
        validator.validate(df)
        logger.info(f"Data validation passed. {len(df)} rows.")

    def train_models(**context):
        from src.training.trainer import Trainer
        trainer = Trainer.from_config("config/production.yaml")
        results = trainer.run()
        context["ti"].xcom_push(key="results", value=str(results))
        logger.info("Model training completed.")

    def evaluate_and_promote(**context):
        from src.training.registry import ModelRegistry
        registry = ModelRegistry()
        best_run_id = registry.get_best_run(metric="rmse")
        if best_run_id:
            registry.promote_to_champion(best_run_id)
            logger.info(f"Promoted run {best_run_id} to champion")

    def send_alert(**context):
        from src.monitoring.alerts import AlertManager
        alerts = AlertManager()
        results_str = context["ti"].xcom_pull(key="results")
        alerts.send_alert(
            title="Daily Retrain Complete",
            message=f"Results: {results_str[:500]}",
            severity="info",
        )

    t1 = PythonOperator(task_id="validate_data", python_callable=validate_data)
    t2 = PythonOperator(task_id="train_models", python_callable=train_models)
    t3 = PythonOperator(task_id="evaluate_and_promote", python_callable=evaluate_and_promote)
    t4 = PythonOperator(task_id="send_alert", python_callable=send_alert)

    t1 >> t2 >> t3 >> t4
