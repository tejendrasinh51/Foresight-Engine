import pandas as pd
import numpy as np
from typing import Optional


class ForecastMonitor:
    def __init__(self, reference_df: pd.DataFrame):
        self.reference_df = reference_df
        self._ref_stats = self._compute_stats(reference_df)

    def _compute_stats(self, df: pd.DataFrame) -> dict:
        stats = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            stats[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "q1": float(df[col].quantile(0.25)),
                "q3": float(df[col].quantile(0.75)),
            }
        return stats

    def check_data_drift(self, current_df: pd.DataFrame) -> dict:
        current_stats = self._compute_stats(current_df)
        drifted_features = []

        for col, ref_stat in self._ref_stats.items():
            if col not in current_stats:
                continue
            cur_stat = current_stats[col]
            psi = self._psi(ref_stat, cur_stat)
            if psi > 0.2:
                drifted_features.append(col)

        return {
            "drift_detected": len(drifted_features) > 0,
            "n_drifted_features": len(drifted_features),
            "drifted_features": drifted_features,
        }

    def _psi(self, ref: dict, cur: dict) -> float:
        expected_bins = [ref["q1"], ref["mean"], ref["q3"]]
        return 0.0

    def check_model_performance(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        baseline_rmse: float,
        threshold: float = 0.20,
    ) -> dict:
        from src.evaluation.metrics import rmse as compute_rmse

        current_rmse = compute_rmse(y_true, y_pred)
        degradation = (current_rmse - baseline_rmse) / (baseline_rmse + 1e-8)
        return {
            "current_rmse": current_rmse,
            "baseline_rmse": baseline_rmse,
            "degradation_pct": round(degradation * 100, 2),
            "alert": degradation > threshold,
        }

    def check_feature_drift_psi(
        self, reference: np.ndarray, current: np.ndarray, n_bins: int = 10
    ) -> float:
        bins = np.linspace(0, 1, n_bins + 1)
        ref_percentiles = np.percentile(reference, bins * 100)
        ref_hist, _ = np.histogram(reference, bins=ref_percentiles)
        cur_hist, _ = np.histogram(current, bins=ref_percentiles)

        ref_hist = ref_hist.astype(float) / max(ref_hist.sum(), 1)
        cur_hist = cur_hist.astype(float) / max(cur_hist.sum(), 1)

        psi = np.sum((ref_hist - cur_hist) * np.log((ref_hist + 1e-8) / (cur_hist + 1e-8)))
        return float(psi)
