import numpy as np
import pandas as pd
from typing import Optional


def calibrate_prediction_intervals(
    residuals: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    conformal_scores = np.abs(residuals)
    q = np.quantile(conformal_scores, 1 - alpha)
    return -q, q


def conformal_prediction(
    y_pred: np.ndarray,
    calibration_residuals: np.ndarray,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    lower_q, upper_q = calibrate_prediction_intervals(calibration_residuals, y_pred, alpha)
    return y_pred + lower_q, y_pred + upper_q


def prediction_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict:
    covered = (y_true >= lower) & (y_true <= upper)
    mean_width = np.mean(upper - lower)
    return {
        "coverage": float(np.mean(covered)),
        "mean_interval_width": float(mean_width),
        "pinball_loss": float(np.mean(
            np.maximum(0, lower - y_true) + np.maximum(0, y_true - upper)
        )),
    }
