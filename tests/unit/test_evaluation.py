import pytest
import numpy as np
from src.evaluation.metrics import (
    mae, rmse, mape, smape, mase, coverage, evaluate_all
)
from src.evaluation.backtesting import walk_forward_validation
from tests.fixtures.sample_data import make_series


class TestMetrics:
    def test_mae(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 2.9])
        assert 0.0 < mae(y_true, y_pred) < 0.2

    def test_rmse(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        assert rmse(y_true, y_pred) == 0.0

    def test_smape(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        assert smape(y_true, y_pred) == 0.0

    def test_coverage(self):
        y_true = np.array([1.0, 2.0, 3.0])
        lower = np.array([0.5, 1.5, 2.5])
        upper = np.array([1.5, 2.5, 3.5])
        assert coverage(y_true, lower, upper) == 1.0

    def test_evaluate_all(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 2.9])
        y_train = np.array([0.9, 1.8, 2.1])
        results = evaluate_all(y_true, y_pred, y_train)
        assert "mae" in results
        assert "rmse" in results
        assert "smape" in results
        assert "mase" in results

    def test_evaluate_all_with_intervals(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 2.9])
        y_train = np.array([0.9, 1.8, 2.1])
        lower = np.array([0.5, 1.5, 2.5])
        upper = np.array([1.5, 2.5, 3.5])
        results = evaluate_all(y_true, y_pred, y_train, lower=lower, upper=upper)
        assert "coverage_95" in results
