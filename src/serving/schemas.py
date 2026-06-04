from pydantic import BaseModel, Field, field_validator
from typing import Optional


class ForecastRequest(BaseModel):
    entity_id: str = Field(..., description="Unique identifier for the time series")
    horizon: int = Field(..., ge=1, le=365, description="Forecast horizon")
    history: list[dict] = Field(..., description="Historical data: list of {date, target}")
    return_intervals: bool = Field(default=True, description="Return prediction intervals")
    alpha: float = Field(default=0.05, ge=0.01, le=0.20, description="Significance level")

    @field_validator("history")
    @classmethod
    def validate_history_length(cls, v):
        if len(v) < 30:
            raise ValueError("Minimum 30 historical data points required.")
        return v


class ForecastPoint(BaseModel):
    date: str
    forecast: float
    lower: Optional[float] = None
    upper: Optional[float] = None


class ForecastResponse(BaseModel):
    entity_id: str
    model_version: str
    horizon: int
    forecasts: list[ForecastPoint]
    metadata: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    uptime_seconds: float


class ErrorResponse(BaseModel):
    detail: str
    error_code: str
