"""
Pydantic API schemas for SYNORA backend.
Preserves Phase 5 CWT dual-branch ensemble contracts and adds protocol provenance schemas.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ProvenanceStatus = Literal[
    "source_verified",
    "user_confirmed",
    "unknown",
    "legacy_compatibility_assumed",
]


class ProtocolMetadataSchema(BaseModel):
    """Explicit signal protocol validation and provenance record."""
    sampling_rate_hz: Optional[int] = Field(default=None, description="Sampling rate in Hz (100 when verified/confirmed)")
    sampling_rate_provenance: ProvenanceStatus = Field(default="unknown", description="Provenance of sampling rate metadata")
    amplitude_unit: Optional[str] = Field(default=None, description="Amplitude units ('mV' when verified/confirmed)")
    amplitude_unit_provenance: ProvenanceStatus = Field(default="unknown", description="Provenance of amplitude unit metadata")
    lead_order: str = Field(default="I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6", description="Validated anatomical lead sequence")
    lead_order_provenance: ProvenanceStatus = Field(default="unknown", description="Provenance of anatomical lead ordering")
    header_kind: str = Field(default="unknown", description="Detected CSV header kind (explicit_ptbxl, generic_numbered, headerless, unknown)")
    compatibility_mode: str = Field(default="strict", description="strict | legacy_compatibility | legacy_historical_record")


class ModelPredictionBreakdown(BaseModel):
    """Prediction outputs for a single model modality or fusion."""
    probabilities: List[float] = Field(..., description="Sigmoid model probabilities for [CD, HYP, MI, NORM, STTC]")
    predictions: List[int] = Field(..., description="Binary classifications [0, 1] using validation-tuned thresholds")
    thresholds: List[float] = Field(..., description="Validation-tuned decision thresholds for [CD, HYP, MI, NORM, STTC]")


class PredictionResponse(BaseModel):
    """Full prediction payload returned by POST /api/predict."""
    id: str = Field(..., description="Unique UUID for this inference run")
    timestamp: str = Field(..., description="ISO 8601 UTC timestamp")
    filename: str = Field(..., description="Original uploaded filename")
    classes: List[str] = Field(
        default=["CD", "HYP", "MI", "NORM", "STTC"],
        description="Diagnostic superclasses"
    )
    scalogram: ModelPredictionBreakdown = Field(..., description="CWT Scalogram 2D-CNN predictions")
    phasogram: ModelPredictionBreakdown = Field(..., description="CWT Phasogram 2D-CNN predictions")
    fusion: ModelPredictionBreakdown = Field(..., description="50:50 equal-weight probability average fusion")
    scalogram_image_b64: str = Field(..., description="Base64-encoded PNG of Lead 0 scalogram")
    phasogram_image_b64: str = Field(..., description="Base64-encoded PNG of Lead 0 phasogram")
    processing_time_ms: float = Field(..., description="Total inference pipeline latency in milliseconds")
    disclaimer: str = Field(
        default="Research prototype. Not clinically validated.",
        description="Mandatory clinical research disclaimer"
    )
    ecg_signal_sample: Optional[List[List[float]]] = Field(
        default=None,
        description="12-lead signal sample (1000 time steps x 12 leads) for frontend waveform rendering"
    )
    protocol_metadata: Optional[ProtocolMetadataSchema] = Field(
        default=None,
        description="Validated signal protocol and metadata provenance (source_verified vs user_confirmed vs unknown)"
    )


class CheckpointInfo(BaseModel):
    scalogram: str
    phasogram: str


class ModelInfoResponse(BaseModel):
    """Architecture and training configuration metadata returned by GET /api/model-info."""
    architecture: str
    num_parameters: int
    num_classes: int
    classes: List[str]
    input_shape: List[int]
    wavelet: str
    scales: int
    freq_range_hz: List[float]
    sampling_rate_hz: int
    signal_shape: List[int]
    fusion_method: str
    patient_disjoint: bool
    train_size: int
    val_size: int
    test_size: int
    checkpoints: CheckpointInfo


class ResearchMetricsResponse(BaseModel):
    """Phase 5 patient-disjoint benchmark test results returned by GET /api/research-metrics."""
    test_records: int
    models: Dict[str, Any]
    classwise_threshold_metrics: List[Dict[str, Any]]
    classwise_metrics: List[Dict[str, Any]]
    training_summary: Dict[str, Any]


class HistoryItemResponse(BaseModel):
    """Summary item for the inference history list."""
    id: str
    timestamp: str
    filename: str
    classes: List[str]
    fusion_predictions: List[int]
    fusion_probabilities: List[float]
    processing_time_ms: float


class HealthResponse(BaseModel):
    """System health check payload returned by GET /api/health."""
    status: str
    models_loaded: bool
    device: str
    timestamp: str
    environment: str
