from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.email import EmailOperator
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

default_args = {
    "owner": "data-engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="data_validation_pipeline",
    default_args=default_args,
    schedule_interval="0 4 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["data", "validation"],
) as dag:

    def run_validation(**context):
        from src.data.validation import TimeSeriesValidator
        from src.data.ingestion import DataIngestion
        ingestion = DataIngestion()
        df = ingestion.load_raw("raw_data.csv")
        validator = TimeSeriesValidator()
        quality = validator.validate_quality(df)
        logger.info(f"Data quality report: {quality}")

        missing_pct = quality["missing_target"] / max(quality["total_rows"], 1) * 100
        if missing_pct > 10:
            raise ValueError(f"Missing target ratio too high: {missing_pct:.1f}%")
        return quality

    t1 = PythonOperator(task_id="validate_data_quality", python_callable=run_validation)

    t1
