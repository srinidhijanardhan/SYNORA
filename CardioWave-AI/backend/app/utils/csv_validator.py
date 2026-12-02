"""
SYNORA — Strict ECG CSV Validation & Structural Parser Utility.
Validates uploaded ECG CSV files to guarantee PTB-XL protocol conformance:
  - Valid UTF-8 CSV file format (max 10 MB)
  - Exactly 12 leads (columns)
  - Exactly 1000 time steps (rows, representing 10.0s at 100 Hz)
  - Finite float32 numeric values (no NaN, Inf, blank rows, or overflow)
  - Anatomical header verification (distinguishes explicit I..V6 headers from
    generic lead_0..lead_11 or headerless numeric files; refuses silent reordering)
"""

import csv
import io
import re
from pathlib import Path
from typing import Literal, Tuple
import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile, status

from .protocol import HeaderKind

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
EXPECTED_LEADS = 12
EXPECTED_TIME_STEPS = 1000
EXPECTED_LEAD_ORDER = ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"]
GENERIC_LEAD_ORDER = [f"lead_{i}" for i in range(EXPECTED_LEADS)]
KNOWN_LEAD_SET = set(EXPECTED_LEAD_ORDER)


def _sanitize_filename(raw_name: str | None) -> str:
    """Strip directory paths and control characters from uploaded filename."""
    base = Path(raw_name or "uploaded_ecg.csv").name
    cleaned = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]+", "_", base).strip()
    return cleaned[:200] if cleaned else "uploaded_ecg.csv"


def _is_float_token(token: str) -> bool:
    if token == "":
        return False
    try:
        float(token)
        return True
    except ValueError:
        return False


def _classify_header_tokens(tokens: list[str]) -> HeaderKind | None:
    """
    Validate 12-lead CSV header names/ordering and return the header classification:
      - 'explicit_ptbxl' for exact I..V6 header
      - 'generic_numbered' for generic lead_0..lead_11 header
      - None when columns count != 12 (handled cleanly after parsing)
    """
    if len(tokens) != EXPECTED_LEADS:
        return None  # Handled uniformly by column-count check after parsing
    if any(t == "" for t in tokens):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="CSV header contains blank column names. Expected 12 named ECG leads."
        )
    lower_tokens = [t.lower() for t in tokens]
    if len(set(lower_tokens)) != len(lower_tokens):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Duplicate ECG lead columns detected in CSV header. Expected 12 unique leads: "
                "I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6."
            ),
        )
    if lower_tokens == EXPECTED_LEAD_ORDER:
        return "explicit_ptbxl"
    if lower_tokens == GENERIC_LEAD_ORDER:
        return "generic_numbered"
    if set(lower_tokens) == KNOWN_LEAD_SET:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Invalid 12-lead column ordering. Expected PTB-XL order: "
                "I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6."
            ),
        )
    missing = [lead.upper() for lead in EXPECTED_LEAD_ORDER if lead not in lower_tokens]
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            "Invalid ECG lead header names. Expected PTB-XL leads "
            "(I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6)"
            + (f"; missing: {', '.join(missing)}." if missing else ".")
        ),
    )


async def parse_uploaded_csv_with_header_kind(file: UploadFile) -> Tuple[np.ndarray, str, HeaderKind]:
    """
    Validate file constraints, UTF-8 CSV structure, finite 1000x12 signal array,
    and return (ecg_array, sanitized_filename, header_kind).
    Note: protocol confirmation for generic_numbered / headerless CSVs is enforced
    either by callers via `enforce_protocol_metadata` or `validate_and_parse_uploaded_csv`.
    """
    filename = _sanitize_filename(file.filename)

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{filename}'. Only .csv files are supported."
        )

    # Stream upload in bounded chunks to avoid excessive memory usage
    chunks = []
    total_bytes = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024*1024)}MB."
            )
        chunks.append(chunk)
    content = b"".join(chunks)

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty."
        )

    # Decode text strictly as UTF-8 (reject arbitrary binary streams)
    if b"\x00" in content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to parse CSV: binary null bytes detected."
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to decode CSV text. File must be valid UTF-8."
        )

    trimmed_text = text.rstrip("\r\n")
    if not trimmed_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file contains no data rows."
        )

    raw_lines = trimmed_text.splitlines()
    if any(line.strip() == "" for line in raw_lines):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="CSV contains blank rows. All 1000 time-step rows must be contiguous and populated."
        )

    first_line = raw_lines[0]
    delim = "\t" if "\t" in first_line else (";" if ";" in first_line else ",")
    try:
        parsed_first = next(csv.reader([first_line], delimiter=delim))
    except csv.Error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to parse CSV header row."
        )
    tokens = [t.strip().strip('"').strip("'").strip() for t in parsed_first]

    # Treat row 0 as a header when all tokens are non-numeric strings (not NaN/Inf/floats)
    has_header = bool(tokens) and all(not _is_float_token(t) for t in tokens)
    header_kind: HeaderKind = "headerless"
    if has_header:
        classified = _classify_header_tokens(tokens)
        if classified is not None:
            header_kind = classified

    try:
        df = (
            pd.read_csv(io.StringIO(trimmed_text), sep=delim, skip_blank_lines=False, on_bad_lines="error")
            if has_header
            else pd.read_csv(io.StringIO(trimmed_text), sep=delim, header=None, skip_blank_lines=False, on_bad_lines="error")
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to parse CSV structure. Ensure rows and delimiters are well-formed."
        )

    if df.shape[1] != EXPECTED_LEADS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Invalid ECG lead count: expected {EXPECTED_LEADS} columns (one per lead), "
                f"but found {df.shape[1]} columns. Only standard 12-lead ECGs are supported."
            )
        )

    if df.shape[0] != EXPECTED_TIME_STEPS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Invalid signal duration: expected {EXPECTED_TIME_STEPS} rows (10 seconds at 100 Hz), "
                f"but found {df.shape[0]} rows. Non-10-second recordings cannot be processed."
            )
        )

    try:
        arr = df.to_numpy(dtype=np.float32)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="CSV contains non-numeric signal entries. All 12 lead columns must be numeric."
        )

    if np.isnan(arr).any():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="ECG data contains NaN (Not a Number) values. Signal must be complete and valid."
        )

    if np.isinf(arr).any():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="ECG data contains Infinite values. Signal must be within finite voltage ranges."
        )

    return arr, filename, header_kind


async def validate_and_parse_uploaded_csv(
    file: UploadFile,
    *,
    allow_unconfirmed_lead_headers: bool = False,
) -> Tuple[np.ndarray, str]:
    """
    Validates and parses an uploaded ECG CSV file strictly.
    By default, generic lead_0..lead_11 or headerless numeric files are rejected unless
    `allow_unconfirmed_lead_headers=True` is explicitly provided for confirmed workflows.
    """
    arr, filename, header_kind = await parse_uploaded_csv_with_header_kind(file)
    if not allow_unconfirmed_lead_headers and header_kind != "explicit_ptbxl":
        kind_desc = (
            "Generic 'lead_0..lead_11' headers"
            if header_kind == "generic_numbered"
            else "Headerless 12-column CSV files"
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Unconfirmed anatomical lead order: {kind_desc} do not verify leads "
                "I, II, III, aVR, aVL, aVF, V1–V6. Include explicit PTB-XL headers or submit "
                "with explicit confirmation."
            ),
        )
    return arr, filename
