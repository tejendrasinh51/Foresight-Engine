import time
from fastapi import APIRouter, Request
from src.serving.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    start_time = getattr(request.app.state, "start_time", time.time())
    uptime = time.time() - start_time

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model_loaded=predictor is not None,
        uptime_seconds=round(uptime, 2),
    )


@router.get("/health/ready")
async def readiness_check(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        from fastapi import Response
        return Response(status_code=503, content="Model not loaded")
    return {"status": "ready"}
