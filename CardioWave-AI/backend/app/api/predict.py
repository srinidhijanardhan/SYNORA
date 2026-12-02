"""
ECG Prediction endpoints for SYNORA backend.
Enforces backend CSV structure and signal protocol metadata conformance
before dual-branch CWT2DCNN inference runs.
"""

from datetime import datetime, timezone
import json
import logging
from typing import Optional
import uuid
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import PredictionRecord
from ..inference.predictor import CardioWavePredictor
from ..schemas.api_schemas import (
    ModelPredictionBreakdown,
    PredictionResponse,
    ProtocolMetadataSchema,
)
from ..utils.csv_validator import parse_uploaded_csv_with_header_kind
from ..utils.protocol import ProtocolMetadata, enforce_protocol_metadata
from .deps import get_predictor

router = APIRouter(tags=["Inference"])
logger = logging.getLogger("synora.predict")


async def _execute_validated_prediction(
    *,
    file: UploadFile,
    predictor: CardioWavePredictor,
    db: Session,
    sampling_rate_hz: Optional[str],
    sampling_rate_source: Optional[str],
    amplitude_unit: Optional[str],
    amplitude_unit_source: Optional[str],
    lead_order: Optional[str],
    lead_order_source: Optional[str],
    legacy_compatibility: bool,
) -> PredictionResponse:
    # 1. Validate & parse CSV structure (1000x12 finite float32) and classify header
    ecg_array, original_filename, header_kind = await parse_uploaded_csv_with_header_kind(file)

    # 2. Enforce protocol & provenance boundary BEFORE model inference is invoked
    protocol_meta: ProtocolMetadata = enforce_protocol_metadata(
        header_kind=header_kind,
        sampling_rate_hz=sampling_rate_hz,
        sampling_rate_source=sampling_rate_source,
        amplitude_unit=amplitude_unit,
        amplitude_unit_source=amplitude_unit_source,
        lead_order=lead_order,
        lead_order_source=lead_order_source,
        legacy_compatibility=legacy_compatibility,
    )
    protocol_dict = protocol_meta.to_dict()

    # 3. Run dual-branch CWT2DCNN + 50:50 ensemble inference (frozen Phase 5 logic)
    try:
        res = predictor.predict_from_array(ecg_array)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        )
    except Exception:
        logger.exception("Inference pipeline failure for file %s", original_filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference pipeline failure. Please verify input signal format.",
        )

    # 4. Create record identity & timestamp
    record_id = str(uuid.uuid4())
    timestamp_iso = datetime.now(timezone.utc).isoformat()

    thresholds_dict = {
        "scalogram": res.scalogram_thresholds,
        "phasogram": res.phasogram_thresholds,
        "fusion": res.fusion_thresholds,
    }

    # 5. Persist audit record to SQLite
    record = PredictionRecord(
        id=record_id,
        timestamp=timestamp_iso,
        filename=original_filename,
        classes=json.dumps(res.classes),
        scalogram_probs=json.dumps(res.scalogram_probs),
        scalogram_preds=json.dumps(res.scalogram_preds),
        phasogram_probs=json.dumps(res.phasogram_probs),
        phasogram_preds=json.dumps(res.phasogram_preds),
        fusion_probs=json.dumps(res.fusion_probs),
        fusion_preds=json.dumps(res.fusion_preds),
        thresholds=json.dumps(thresholds_dict),
        processing_time_ms=res.processing_time_ms,
        scalogram_image_b64=res.scalogram_image_b64,
        phasogram_image_b64=res.phasogram_image_b64,
        ecg_raw_sample=json.dumps(ecg_array.tolist()),
        protocol_metadata=json.dumps(protocol_dict),
        disclaimer=res.disclaimer,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception:
        db.rollback()
        logger.exception("Database persistence failure for record %s", record_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist analysis record to database.",
        )

    return PredictionResponse(
        id=record_id,
        timestamp=timestamp_iso,
        filename=original_filename,
        classes=res.classes,
        scalogram=ModelPredictionBreakdown(
            probabilities=res.scalogram_probs,
            predictions=res.scalogram_preds,
            thresholds=res.scalogram_thresholds,
        ),
        phasogram=ModelPredictionBreakdown(
            probabilities=res.phasogram_probs,
            predictions=res.phasogram_preds,
            thresholds=res.phasogram_thresholds,
        ),
        fusion=ModelPredictionBreakdown(
            probabilities=res.fusion_probs,
            predictions=res.fusion_preds,
            thresholds=res.fusion_thresholds,
        ),
        scalogram_image_b64=res.scalogram_image_b64,
        phasogram_image_b64=res.phasogram_image_b64,
        processing_time_ms=res.processing_time_ms,
        disclaimer=res.disclaimer,
        ecg_signal_sample=ecg_array.tolist(),
        protocol_metadata=ProtocolMetadataSchema(**protocol_dict),
    )


@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict_ecg(
    file: UploadFile = File(..., description="12-lead ECG CSV file (1000 rows x 12 cols, 100 Hz)"),
    sampling_rate_hz: Optional[str] = Form(default=None, description="Explicit sampling rate in Hz ('100')"),
    sampling_rate_source: Optional[str] = Form(default=None, description="source_verified | user_confirmed | unknown"),
    amplitude_unit: Optional[str] = Form(default=None, description="Explicit amplitude unit ('mV')"),
    amplitude_unit_source: Optional[str] = Form(default=None, description="source_verified | user_confirmed | unknown"),
    lead_order: Optional[str] = Form(default=None, description="explicit_ptbxl | confirmed_ptbxl | incompatible"),
    lead_order_source: Optional[str] = Form(default=None, description="source_verified | user_confirmed | unknown"),
    predictor: CardioWavePredictor = Depends(get_predictor),
    db: Session = Depends(get_db),
):
    """
    Primary strict protocol-enforced inference endpoint:
      1. Validates UTF-8 CSV geometry (1000x12 finite float32)
      2. Enforces explicit 100 Hz, mV, and confirmed/verified I-V6 lead order BEFORE inference
      3. Preserves metadata provenance (source_verified vs user_confirmed)
      4. Executes dual-branch CWT2DCNN + fixed 50:50 fusion
      5. Persists prediction & protocol provenance to SQLite
    """
    return await _execute_validated_prediction(
        file=file,
        predictor=predictor,
        db=db,
        sampling_rate_hz=sampling_rate_hz,
        sampling_rate_source=sampling_rate_source,
        amplitude_unit=amplitude_unit,
        amplitude_unit_source=amplitude_unit_source,
        lead_order=lead_order,
        lead_order_source=lead_order_source,
        legacy_compatibility=False,
    )


@router.post(
    "/legacy/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Legacy Compatibility"],
    deprecated=True,
)
async def predict_ecg_legacy_compatibility(
    file: UploadFile = File(..., description="Legacy un-annotated 12-lead CSV file (1000 rows x 12 cols)"),
    sampling_rate_hz: Optional[str] = Form(default=None),
    sampling_rate_source: Optional[str] = Form(default=None),
    amplitude_unit: Optional[str] = Form(default=None),
    amplitude_unit_source: Optional[str] = Form(default=None),
    lead_order: Optional[str] = Form(default=None),
    lead_order_source: Optional[str] = Form(default=None),
    predictor: CardioWavePredictor = Depends(get_predictor),
    db: Session = Depends(get_db),
):
    """
    Isolated legacy compatibility inference route.
    Allows file-only CSV uploads (including omitted rate/unit or unlabelled 12-column files)
    while explicitly tagging assumed metadata as 'legacy_compatibility_assumed' in DB & PDF.
    Explicitly invalid rates, units, or incompatible lead order values are still rejected.
    """
    return await _execute_validated_prediction(
        file=file,
        predictor=predictor,
        db=db,
        sampling_rate_hz=sampling_rate_hz,
        sampling_rate_source=sampling_rate_source,
        amplitude_unit=amplitude_unit,
        amplitude_unit_source=amplitude_unit_source,
        lead_order=lead_order,
        lead_order_source=lead_order_source,
        legacy_compatibility=True,
    )
