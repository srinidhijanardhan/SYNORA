"""
Model information endpoint for SYNORA backend.
Exposes architecture parameters, training split sizes, wavelet specs, and checkpoints.
"""

from fastapi import APIRouter, Depends
from ..schemas.api_schemas import CheckpointInfo, ModelInfoResponse
from .deps import get_predictor
from ..inference.predictor import CardioWavePredictor
from ..inference.model_loader import CLASSES

router = APIRouter(tags=["Model Metadata"])


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info(predictor: CardioWavePredictor = Depends(get_predictor)):
    """
    Returns full metadata for the Phase 5 Dual-Branch CWT 2D-CNN Ensemble.
    """
    info = predictor.get_model_info()

    return ModelInfoResponse(
        architecture=info["architecture"],
        num_parameters=info["num_parameters"],
        num_classes=info["num_classes"],
        classes=info["classes"],
        input_shape=info["input_shape"],
        wavelet=info["wavelet"],
        scales=info["scales"],
        freq_range_hz=info["freq_range_hz"],
        sampling_rate_hz=info["sampling_rate_hz"],
        signal_shape=info["signal_shape"],
        fusion_method=info["fusion_method"],
        patient_disjoint=info["patient_disjoint"],
        train_size=info["train_size"],
        val_size=info["val_size"],
        test_size=info["test_size"],
        checkpoints=CheckpointInfo(
            scalogram=info["checkpoints"]["scalogram"]["file"],
            phasogram=info["checkpoints"]["phasogram"]["file"],
        ),
    )
