import pytest
from src.serving.schemas import ForecastRequest, ForecastResponse, ForecastPoint


class TestForecastRequest:
    def test_valid_request(self):
        history = [{"date": f"2024-01-{d:02d}", "target": float(d)} for d in range(1, 32)]
        req = ForecastRequest(
            entity_id="test_1",
            horizon=7,
            history=history,
            return_intervals=True,
            alpha=0.05,
        )
        assert req.entity_id == "test_1"
        assert req.horizon == 7
        assert len(req.history) == 31

    def test_invalid_history_too_short(self):
        history = [{"date": "2024-01-01", "target": 1.0} for _ in range(5)]
        with pytest.raises(ValueError, match="Minimum 30 historical data points"):
            ForecastRequest(
                entity_id="test_1",
                horizon=7,
                history=history,
            )

    def test_invalid_horizon_too_large(self):
        history = [{"date": f"2024-01-{d:02d}", "target": float(d)} for d in range(1, 32)]
        with pytest.raises(ValueError):
            ForecastRequest(
                entity_id="test_1",
                horizon=400,
                history=history,
            )


class TestForecastResponse:
    def test_response_creation(self):
        forecasts = [
            ForecastPoint(date="2024-02-01", forecast=100.0, lower=90.0, upper=110.0),
            ForecastPoint(date="2024-02-02", forecast=101.0, lower=91.0, upper=111.0),
        ]
        resp = ForecastResponse(
            entity_id="test_1",
            model_version="1.0.0",
            horizon=2,
            forecasts=forecasts,
            metadata={"latency_ms": 45.2},
        )
        assert len(resp.forecasts) == 2
        assert resp.model_version == "1.0.0"
