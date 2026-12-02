"""
SQLAlchemy ORM models for SYNORA backend SQLite storage.
"""

from sqlalchemy import Column, String, Float, Text
from .database import Base


class PredictionRecord(Base):
    """
    Persisted record of an ECG prediction request,
    including inputs, protocol provenance, outputs, thresholds, and base64 imagery.
    """
    __tablename__ = "prediction_records"

    id = Column(String(36), primary_key=True, index=True)
    timestamp = Column(String(32), nullable=False, index=True)
    filename = Column(String(255), nullable=False)

    # JSON-encoded array fields
    classes = Column(Text, nullable=False)                 # ["CD", "HYP", "MI", "NORM", "STTC"]
    scalogram_probs = Column(Text, nullable=False)         # [0.1, 0.2, ...]
    scalogram_preds = Column(Text, nullable=False)         # [0, 1, ...]
    phasogram_probs = Column(Text, nullable=False)         # [0.1, 0.2, ...]
    phasogram_preds = Column(Text, nullable=False)         # [0, 1, ...]
    fusion_probs = Column(Text, nullable=False)            # [0.1, 0.2, ...]
    fusion_preds = Column(Text, nullable=False)            # [0, 1, ...]
    thresholds = Column(Text, nullable=False)              # {"scalogram": [...], "phasogram": [...], "fusion": [...]}

    # Performance and visualization
    processing_time_ms = Column(Float, nullable=False)
    scalogram_image_b64 = Column(Text, nullable=False)
    phasogram_image_b64 = Column(Text, nullable=False)
    ecg_raw_sample = Column(Text, nullable=True)           # JSON-encoded sample for waveform plotting
    protocol_metadata = Column(Text, nullable=True)        # JSON-encoded validated protocol & provenance metadata
    disclaimer = Column(String(255), nullable=False)
