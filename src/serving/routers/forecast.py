import time
import logging
import pandas as pd

from fastapi import APIRouter, Request, HTTPException

from src.serving.schemas import ForecastRequest, ForecastResponse, ForecastPoint

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/forecast", response_model=ForecastResponse)
async def forecast(request: Request, payload: ForecastRequest):
    predictor = request.app.state.predictor
    start_time = time.time()

    try:
        history_df = pd.DataFrame(payload.history)
        history_df["date"] = pd.to_datetime(history_df["date"])
        history_df = history_df.sort_values("date")

        result = predictor.predict(
            history_df=history_df,
            horizon=payload.horizon,
            return_intervals=payload.return_intervals,
            alpha=payload.alpha,
        )

        latency_ms = (time.time() - start_time) * 1000

        forecast_points = [
            ForecastPoint(**fp) for fp in result["forecasts"]
        ]

        return ForecastResponse(
            entity_id=payload.entity_id,
            model_version=predictor.model_version,
            horizon=payload.horizon,
            forecasts=forecast_points,
            metadata={
                "latency_ms": round(latency_ms, 2),
                "model": predictor.model_version,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Forecast failed")
        raise HTTPException(status_code=500, detail=str(e))
