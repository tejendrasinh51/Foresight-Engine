from src.models.base import BaseForecaster


def get_model(model_type: str, **kwargs) -> BaseForecaster:
    models = {
        "arima": "src.models.statistical.arima.AutoARIMAForecaster",
        "sarimax": "src.models.statistical.sarima.SARIMAXForecaster",
        "prophet": "src.models.statistical.prophet_model.ProphetForecaster",
        "xgboost": "src.models.ml.xgboost_model.XGBoostForecaster",
        "lightgbm": "src.models.ml.lightgbm_model.LightGBMForecaster",
        "lstm": "src.models.deep_learning.lstm.LSTMForecaster",
        "ensemble": "src.models.ensemble.WeightedEnsembleForecaster",
    }
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")

    import importlib
    module_path, class_name = models[model_type].rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**kwargs)


__all__ = ["BaseForecaster", "get_model"]
