import time
import json
import os
from datetime import datetime
from collections import deque
from typing import Any

import numpy as np


class PerformanceTracker:
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.metrics: dict[str, deque] = {
            "latency_ms": deque(maxlen=max_size),
            "forecast_rmse": deque(maxlen=max_size),
            "forecast_mae": deque(maxlen=max_size),
        }
        self._start_time = time.time()

    def record_latency(self, latency_ms: float) -> None:
        self.metrics["latency_ms"].append(
            {"value": latency_ms, "timestamp": datetime.utcnow().isoformat()}
        )

    def record_accuracy(self, y_true: float, y_pred: float) -> None:
        error = abs(y_true - y_pred)
        self.metrics["forecast_mae"].append(
            {"value": float(error), "timestamp": datetime.utcnow().isoformat()}
        )
        self.metrics["forecast_rmse"].append(
            {"value": float(error ** 2), "timestamp": datetime.utcnow().isoformat()}
        )

    def get_summary(self) -> dict[str, Any]:
        summary = {"uptime_seconds": round(time.time() - self._start_time, 2)}

        for name, dq in self.metrics.items():
            if len(dq) > 0:
                values = [m["value"] for m in dq]
                summary[f"{name}_mean"] = round(float(np.mean(values)), 4)
                summary[f"{name}_std"] = round(float(np.std(values)), 4)
                summary[f"{name}_p50"] = round(float(np.percentile(values, 50)), 4)
                summary[f"{name}_p95"] = round(float(np.percentile(values, 95)), 4)
                summary[f"{name}_p99"] = round(float(np.percentile(values, 99)), 4)
                summary[f"{name}_count"] = len(values)
            else:
                summary[f"{name}_count"] = 0

        return summary
