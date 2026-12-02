"""
Health check endpoint for SYNORA backend.
"""

from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from ..schemas.api_schemas import HealthResponse
from .deps import get_predictor
from ..inference.predictor import CardioWavePredictor

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def get_health(predictor: CardioWavePredictor = Depends(get_predictor)):
    """
    Returns API health status, loaded model verification, device (CPU/CUDA),
    and timestamp.
    """
    device_str = str(predictor._device)
    models_ready = bool(
        predictor._models.scalogram_model is not None and
        predictor._models.phasogram_model is not None
    )
    return HealthResponse(
        status="healthy" if models_ready else "degraded",
        models_loaded=models_ready,
        device=device_str,
        timestamp=datetime.now(timezone.utc).isoformat(),
        environment="academic_research_local",
    )
