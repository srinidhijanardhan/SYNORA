"""
Inference history and audit trail endpoints for SYNORA backend.
Allows listing previous inferences, retrieving full historical records,
and deleting entries while guarding safely against corrupted DB rows.
"""

import json
import logging
import uuid
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import PredictionRecord
from ..schemas.api_schemas import (
    HistoryItemResponse,
    ModelPredictionBreakdown,
    PredictionResponse,
    ProtocolMetadataSchema,
)
from ..utils.protocol import default_historical_protocol

router = APIRouter(tags=["History"])
logger = logging.getLogger("synora.history")


def _validate_record_id(record_id: str) -> str:
    try:
        return str(uuid.UUID(record_id))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid record ID format. Expected UUID."
        )


def _decode_json_field(raw: object, expected_len: int | None = None):
    val = json.loads(raw) if isinstance(raw, str) else raw
    if expected_len is not None:
        if not isinstance(val, list) or len(val) != expected_len:
            raise ValueError(f"Expected JSON list of length {expected_len}.")
    return val


@router.get("/history", response_model=List[HistoryItemResponse])
def get_history(db: Session = Depends(get_db)):
    """
    Returns list of valid historical prediction runs, newest first.
    Skips individual corrupted rows cleanly so one bad record cannot lock history listing.
    """
    records = db.query(PredictionRecord).order_by(PredictionRecord.timestamp.desc()).all()
    items: List[HistoryItemResponse] = []

    for r in records:
        try:
            classes = _decode_json_field(r.classes, 5)
            fusion_preds = _decode_json_field(r.fusion_preds, 5)
            fusion_probs = _decode_json_field(r.fusion_probs, 5)
            items.append(
                HistoryItemResponse(
                    id=r.id,
                    timestamp=r.timestamp,
                    filename=r.filename,
                    classes=classes,
                    fusion_predictions=fusion_preds,
                    fusion_probabilities=fusion_probs,
                    processing_time_ms=r.processing_time_ms,
                )
            )
        except Exception:
            logger.warning("Skipping corrupted history row id=%s during listing.", getattr(r, "id", "unknown"))
    return items


@router.get("/history/{record_id}", response_model=PredictionResponse)
def get_history_detail(record_id: str, db: Session = Depends(get_db)):
    """
    Retrieves full prediction details and visual representations for a past analysis.
    """
    valid_id = _validate_record_id(record_id)
    record = db.query(PredictionRecord).filter(PredictionRecord.id == valid_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record '{valid_id}' not found."
        )

    try:
        classes = _decode_json_field(record.classes, 5)
        scalo_probs = _decode_json_field(record.scalogram_probs, 5)
        scalo_preds = _decode_json_field(record.scalogram_preds, 5)
        phaso_probs = _decode_json_field(record.phasogram_probs, 5)
        phaso_preds = _decode_json_field(record.phasogram_preds, 5)
        fusion_probs = _decode_json_field(record.fusion_probs, 5)
        fusion_preds = _decode_json_field(record.fusion_preds, 5)

        thresh = _decode_json_field(record.thresholds)
        if not isinstance(thresh, dict):
            raise ValueError("Invalid thresholds JSON object.")
        scalo_thresh = thresh.get("scalogram", [0.5] * len(classes))
        phaso_thresh = thresh.get("phasogram", [0.5] * len(classes))
        fusion_thresh = thresh.get("fusion", [0.5] * len(classes))
    except Exception:
        logger.exception("Corrupted database record encountered for id=%s", valid_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored analysis record is corrupted and cannot be reconstructed."
        )

    ecg_sample = None
    if record.ecg_raw_sample:
        try:
            parsed_sig = json.loads(record.ecg_raw_sample) if isinstance(record.ecg_raw_sample, str) else record.ecg_raw_sample
            if isinstance(parsed_sig, list) and len(parsed_sig) == 1000:
                ecg_sample = parsed_sig
        except Exception:
            ecg_sample = None

    protocol_payload = default_historical_protocol()
    raw_proto = getattr(record, "protocol_metadata", None)
    if raw_proto:
        try:
            parsed_proto = json.loads(raw_proto) if isinstance(raw_proto, str) else raw_proto
            if isinstance(parsed_proto, dict):
                protocol_payload.update(parsed_proto)
        except Exception:
            pass

    return PredictionResponse(
        id=record.id,
        timestamp=record.timestamp,
        filename=record.filename,
        classes=classes,
        scalogram=ModelPredictionBreakdown(
            probabilities=scalo_probs,
            predictions=scalo_preds,
            thresholds=scalo_thresh,
        ),
        phasogram=ModelPredictionBreakdown(
            probabilities=phaso_probs,
            predictions=phaso_preds,
            thresholds=phaso_thresh,
        ),
        fusion=ModelPredictionBreakdown(
            probabilities=fusion_probs,
            predictions=fusion_preds,
            thresholds=fusion_thresh,
        ),
        scalogram_image_b64=record.scalogram_image_b64,
        phasogram_image_b64=record.phasogram_image_b64,
        processing_time_ms=record.processing_time_ms,
        disclaimer=record.disclaimer,
        ecg_signal_sample=ecg_sample,
        protocol_metadata=ProtocolMetadataSchema(**protocol_payload),
    )


@router.delete("/history/{record_id}", status_code=status.HTTP_200_OK)
def delete_history_record(record_id: str, db: Session = Depends(get_db)):
    """
    Deletes a historical prediction record from the database.
    """
    valid_id = _validate_record_id(record_id)
    record = db.query(PredictionRecord).filter(PredictionRecord.id == valid_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record '{valid_id}' not found."
        )

    db.delete(record)
    db.commit()
    return {"status": "deleted", "id": valid_id}
