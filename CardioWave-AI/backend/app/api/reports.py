"""
PDF Report download endpoint for SYNORA backend.
Renders and streams high-resolution research & education PDF reports.
"""

import logging
import uuid
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import PredictionRecord
from ..utils.pdf_reporter import generate_pdf_report

router = APIRouter(tags=["Reports"])
logger = logging.getLogger("synora.reports")


@router.get("/report/{record_id}")
def download_pdf_report(record_id: str, db: Session = Depends(get_db)):
    """
    Generates and returns an academic/clinical PDF report for the given analysis ID.
    """
    try:
        valid_id = str(uuid.UUID(record_id))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid report ID format. Expected UUID."
        )

    record = db.query(PredictionRecord).filter(PredictionRecord.id == valid_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record '{valid_id}' not found."
        )

    try:
        pdf_buffer = generate_pdf_report(record)
    except Exception:
        logger.exception("Failed to generate PDF report for record %s", valid_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate PDF report."
        )

    filename = f"SYNORA_Report_{valid_id[:8]}.pdf"
    return Response(
        content=pdf_buffer.getvalue(),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-cache",
        },
    )
