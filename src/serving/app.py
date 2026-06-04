import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.serving.routers import forecast, health
from src.serving.predictor import Predictor
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Loading champion model from registry...")
    try:
        app.state.predictor = Predictor.from_registry(
            model_name="ts_forecaster",
            alias="champion",
        )
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.warning(f"Could not load champion model: {e}. Using fallback.")
        app.state.predictor = Predictor.from_path("", None)
    app.state.start_time = time.time()
    yield
    logger.info("Shutting down forecasting service.")


app = FastAPI(
    title="Time Series Forecasting API",
    version="1.0.0",
    description="Enterprise-grade time series forecasting service",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(forecast.router, prefix="/api/v1", tags=["Forecast"])
app.include_router(health.router, tags=["Health"])
