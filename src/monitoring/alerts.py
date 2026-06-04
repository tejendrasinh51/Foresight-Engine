import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AlertManager:
    def __init__(self, webhook_url: str | None = None):
        self.webhook_url = webhook_url or os.environ.get("ALERT_WEBHOOK_URL", "")

    def send_alert(self, title: str, message: str, severity: str = "warning") -> bool:
        logger.warning(f"ALERT [{severity}]: {title} - {message}")
        if not self.webhook_url:
            return False
        try:
            import httpx
            payload = {
                "text": f"*{title}*\n{message}\nSeverity: {severity}",
            }
            resp = httpx.post(self.webhook_url, json=payload, timeout=10)
            return resp.is_success
        except Exception as e:
            logger.error(f"Failed to send alert: {e}")
            return False

    def alert_drift_detected(
        self, n_drifted: int, total_features: int, drifted_names: list[str]
    ) -> bool:
        title = "Data Drift Detected"
        message = (
            f"{n_drifted}/{total_features} features have drifted.\n"
            f"Drifted features: {', '.join(drifted_names)}"
        )
        return self.send_alert(title, message, severity="warning")

    def alert_performance_degradation(
        self, current_rmse: float, baseline_rmse: float, degradation_pct: float
    ) -> bool:
        title = "Model Performance Degradation"
        message = (
            f"RMSE increased by {degradation_pct:.1f}%\n"
            f"Current RMSE: {current_rmse:.4f}\n"
            f"Baseline RMSE: {baseline_rmse:.4f}"
        )
        return self.send_alert(title, message, severity="critical")

    def alert_training_failure(self, model_name: str, error: str) -> bool:
        title = f"Training Failed: {model_name}"
        return self.send_alert(title, f"Error: {error}", severity="critical")
