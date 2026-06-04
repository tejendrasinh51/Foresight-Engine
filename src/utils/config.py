import os
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql://user:password@localhost:5432/tsforecast"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "business_forecasting"
    redis_url: str = "redis://localhost:6379/0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    prometheus_port: int = 9090
    alert_webhook_url: str = ""
    model_registry_path: str = "./mlruns"
    champion_model_alias: str = "champion"
    prediction_cache_ttl: int = 3600
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expiration_hours: int = 24
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()


def load_config(path: str = "config/base.yaml") -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}

    with open(path) as f:
        config = yaml.safe_load(f)

    env = os.environ.get("APP_ENV", "development")
    env_file = path.parent / f"{env}.yaml"
    if env_file.exists():
        with open(env_file) as f:
            env_config = yaml.safe_load(f)
        if env_config:
            _deep_merge(config, env_config)

    return config


def _deep_merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
