"""
SYNORA — Backend Protocol Enforcement & Provenance Validation Layer.

Enforces strict PTB-XL input protocol conformance on API requests before any
signal preprocessing or model inference runs:
  - Matrix shape: 1000 rows x 12 columns (float32 finite)
  - Sampling rate: exactly 100 Hz (no silent resampling)
  - Amplitude units: physical millivolts mV (no silent rescaling)
  - Anatomical lead order: I, II, III, aVR, aVL, aVF, V1-V6 (no silent reordering)
  - Explicit distinction between:
      * source_verified
      * user_confirmed
      * unknown (blocked on strict /api/predict)
      * legacy_compatibility_assumed (isolated to /api/legacy/predict only)
"""

from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional
from fastapi import HTTPException, status

ProvenanceKind = Literal[
    "source_verified",
    "user_confirmed",
    "unknown",
    "legacy_compatibility_assumed",
]

HeaderKind = Literal["explicit_ptbxl", "generic_numbered", "headerless"]
CompatibilityMode = Literal["strict", "legacy_compatibility", "legacy_historical_record"]

REQUIRED_SAMPLING_HZ = 100
REQUIRED_AMPLITUDE_UNIT = "mV"
REQUIRED_LEAD_ORDER_CANONICAL = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
ALLOWED_CONFIRMED_PROVENANCES = {"source_verified", "user_confirmed"}


@dataclass(frozen=True)
class ProtocolMetadata:
    """Validated protocol metadata and provenance attached to an inference record."""

    sampling_rate_hz: Optional[int]
    sampling_rate_provenance: ProvenanceKind
    amplitude_unit: Optional[str]
    amplitude_unit_provenance: ProvenanceKind
    lead_order: str
    lead_order_provenance: ProvenanceKind
    header_kind: str
    compatibility_mode: CompatibilityMode

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_provenance_token(raw: Optional[str], field_name: str) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned == "":
        return None
    if cleaned in {"source_verified", "user_confirmed", "unknown"}:
        return cleaned
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            f"Invalid {field_name} provenance '{raw}'. Expected 'source_verified', "
            "'user_confirmed', or 'unknown'."
        ),
    )


def _parse_sampling_rate(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    cleaned = raw.strip().lower().removesuffix("hz").strip()
    if cleaned == "" or cleaned == "unknown":
        return None
    try:
        numeric = float(cleaned)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Unsupported sampling frequency '{raw}'. SYNORA Phase 5 models require "
                "native 100 Hz recordings and will not silently infer or resample signals."
            ),
        )
    if not float(numeric).is_integer() or int(numeric) != REQUIRED_SAMPLING_HZ:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Unsupported sampling frequency '{raw}'. SYNORA Phase 5 models require "
                "exactly 100 Hz (1000 samples = 10.0 s); signals are never resampled."
            ),
        )
    return REQUIRED_SAMPLING_HZ


def _parse_amplitude_unit(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned == "" or cleaned.lower() == "unknown":
        return None
    if cleaned.lower() == "mv" or cleaned.lower() == "millivolts":
        return REQUIRED_AMPLITUDE_UNIT
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            f"Unsupported amplitude unit '{raw}'. SYNORA Phase 5 StandardScaler requires "
            "physical millivolts (mV); signals are never silently rescaled."
        ),
    )


def enforce_protocol_metadata(
    *,
    header_kind: HeaderKind,
    sampling_rate_hz: Optional[str] = None,
    sampling_rate_source: Optional[str] = None,
    amplitude_unit: Optional[str] = None,
    amplitude_unit_source: Optional[str] = None,
    lead_order: Optional[str] = None,
    lead_order_source: Optional[str] = None,
    legacy_compatibility: bool = False,
) -> ProtocolMetadata:
    """
    Validate sampling rate, amplitude units, and anatomical lead-order metadata
    against the parsed CSV header semantics before model inference executes.
    """
    rate_prov = _normalize_provenance_token(sampling_rate_source, "sampling_rate_source")
    unit_prov = _normalize_provenance_token(amplitude_unit_source, "amplitude_unit_source")
    lead_prov = _normalize_provenance_token(lead_order_source, "lead_order_source")

    parsed_rate = _parse_sampling_rate(sampling_rate_hz)
    parsed_unit = _parse_amplitude_unit(amplitude_unit)

    norm_lead_order = lead_order.strip().lower() if isinstance(lead_order, str) and lead_order.strip() else None

    # Contradictory or unsupported explicit lead_order values must fail even in legacy mode.
    if norm_lead_order in {"incompatible", "custom", "unknown_order", "mismatch", "other"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Incompatible anatomical lead ordering declared. SYNORA requires exact PTB-XL "
                "ordering (I, II, III, aVR, aVL, aVF, V1–V6) and never reorders columns silently."
            ),
        )
    if norm_lead_order is not None and norm_lead_order not in {
        "explicit_ptbxl",
        "confirmed_ptbxl",
        "ptbxl",
        "unspecified",
        "unknown",
    }:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Invalid lead_order '{lead_order}'. Expected 'explicit_ptbxl', "
                "'confirmed_ptbxl', or 'incompatible'."
            ),
        )

    if legacy_compatibility:
        resolved_rate = parsed_rate if parsed_rate is not None else REQUIRED_SAMPLING_HZ
        resolved_rate_prov: ProvenanceKind = (
            rate_prov  # type: ignore[assignment]
            if (parsed_rate is not None and rate_prov in ALLOWED_CONFIRMED_PROVENANCES)
            else ("user_confirmed" if parsed_rate is not None else "legacy_compatibility_assumed")
        )
        resolved_unit = parsed_unit if parsed_unit is not None else REQUIRED_AMPLITUDE_UNIT
        resolved_unit_prov: ProvenanceKind = (
            unit_prov  # type: ignore[assignment]
            if (parsed_unit is not None and unit_prov in ALLOWED_CONFIRMED_PROVENANCES)
            else ("user_confirmed" if parsed_unit is not None else "legacy_compatibility_assumed")
        )
        if header_kind == "explicit_ptbxl":
            resolved_lead_prov: ProvenanceKind = "source_verified"
        elif norm_lead_order == "confirmed_ptbxl":
            resolved_lead_prov = "user_confirmed"
        else:
            resolved_lead_prov = "legacy_compatibility_assumed"

        return ProtocolMetadata(
            sampling_rate_hz=resolved_rate,
            sampling_rate_provenance=resolved_rate_prov,
            amplitude_unit=resolved_unit,
            amplitude_unit_provenance=resolved_unit_prov,
            lead_order=REQUIRED_LEAD_ORDER_CANONICAL,
            lead_order_provenance=resolved_lead_prov,
            header_kind=header_kind,
            compatibility_mode="legacy_compatibility",
        )

    # --- Strict Mode (Default POST /api/predict) ---
    if parsed_rate is None or rate_prov == "unknown":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Sampling frequency metadata is unknown or missing. Explicitly provide "
                "sampling_rate_hz=100 (source_verified or user_confirmed) before running inference."
            ),
        )
    resolved_rate_prov_strict: ProvenanceKind = (
        rate_prov  # type: ignore[assignment]
        if rate_prov in ALLOWED_CONFIRMED_PROVENANCES
        else "user_confirmed"
    )

    if parsed_unit is None or unit_prov == "unknown":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Amplitude calibration unit metadata is unknown or missing. Explicitly provide "
                "amplitude_unit=mV (source_verified or user_confirmed) before running inference."
            ),
        )
    resolved_unit_prov_strict: ProvenanceKind = (
        unit_prov  # type: ignore[assignment]
        if unit_prov in ALLOWED_CONFIRMED_PROVENANCES
        else "user_confirmed"
    )

    if header_kind == "explicit_ptbxl":
        if norm_lead_order in {"unspecified", "unknown"} or lead_prov == "unknown":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "Lead order metadata marked unknown/unspecified despite explicit PTB-XL header. "
                    "Cannot execute inference with ambiguous protocol metadata."
                ),
            )
        resolved_lead_prov_strict: ProvenanceKind = "source_verified"
    else:
        # Generic lead_0..lead_11 or headerless numeric CSV cannot verify anatomy from file contents.
        kind_desc = (
            "Generic 'lead_0..lead_11' headers"
            if header_kind == "generic_numbered"
            else "Headerless 12-column CSV files"
        )
        if lead_prov == "source_verified":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Invalid lead provenance claim: {kind_desc} do not verify anatomical "
                    "lead identity and cannot be marked 'source_verified'. Use 'user_confirmed' "
                    "with lead_order='confirmed_ptbxl' or include explicit I–V6 headers."
                ),
            )
        if norm_lead_order != "confirmed_ptbxl" or lead_prov == "unknown":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Unconfirmed anatomical lead order: {kind_desc} do not identify leads "
                    "I, II, III, aVR, aVL, aVF, V1–V6. Explicitly set lead_order='confirmed_ptbxl' "
                    "(with lead_order_source='user_confirmed') or provide named PTB-XL lead headers."
                ),
            )
        resolved_lead_prov_strict = "user_confirmed"

    return ProtocolMetadata(
        sampling_rate_hz=parsed_rate,
        sampling_rate_provenance=resolved_rate_prov_strict,
        amplitude_unit=parsed_unit,
        amplitude_unit_provenance=resolved_unit_prov_strict,
        lead_order=REQUIRED_LEAD_ORDER_CANONICAL,
        lead_order_provenance=resolved_lead_prov_strict,
        header_kind=header_kind,
        compatibility_mode="strict",
    )


def default_historical_protocol() -> dict[str, Any]:
    """Honest fallback metadata for SQLite rows stored prior to strict protocol persistence."""
    return {
        "sampling_rate_hz": None,
        "sampling_rate_provenance": "unknown",
        "amplitude_unit": None,
        "amplitude_unit_provenance": "unknown",
        "lead_order": REQUIRED_LEAD_ORDER_CANONICAL,
        "lead_order_provenance": "unknown",
        "header_kind": "unknown",
        "compatibility_mode": "legacy_historical_record",
    }
