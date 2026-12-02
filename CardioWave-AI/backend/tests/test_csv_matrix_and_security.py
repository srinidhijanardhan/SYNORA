"""
test_csv_matrix_and_security.py — Comprehensive Section 2 (CSV Input Test Matrix) & Section 13 (Security).
Tests every required valid & invalid CSV variation and security/file-handling restriction against
both validate_and_parse_uploaded_csv and POST /api/predict without altering research artifacts.
"""

import asyncio
import io
import logging
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent
_APP = _BACKEND / "app"
_REPO_ROOT = _BACKEND.parent

for p in [str(_REPO_ROOT), str(_BACKEND), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.main import app  # noqa: E402
from app.utils.csv_validator import (  # noqa: E402
    EXPECTED_LEAD_ORDER,
    validate_and_parse_uploaded_csv,
)

PTB_HEADER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _make_csv_bytes(rows: int = 1000, cols: int = 12, header=None, delim: str = ",", val: str = "0.02") -> bytes:
    lines = []
    if header is not None:
        lines.append(delim.join(header))
    for _ in range(rows):
        lines.append(delim.join([val] * cols))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _run_validator(filename: str, content: bytes, *, allow_unconfirmed_lead_headers: bool = False):
    uf = UploadFile(filename=filename, file=io.BytesIO(content))
    return asyncio.run(
        validate_and_parse_uploaded_csv(
            uf,
            allow_unconfirmed_lead_headers=allow_unconfirmed_lead_headers,
        )
    )


class TestCSVValidMatrix(unittest.TestCase):
    """Valid CSV matrix cases verified cleanly at parser level."""

    def test_valid_standard_12_lead_header(self):
        arr, name = _run_validator("std.csv", _make_csv_bytes(1000, 12, header=PTB_HEADER))
        self.assertEqual(arr.shape, (1000, 12))
        self.assertEqual(name, "std.csv")

    def test_valid_lowercase_lead_names(self):
        arr, _ = _run_validator("lower.csv", _make_csv_bytes(1000, 12, header=[h.lower() for h in PTB_HEADER]))
        self.assertEqual(arr.shape, (1000, 12))

    def test_valid_whitespace_and_quoted_header_variations(self):
        varied = [f' "{h.lower()}" ' for h in PTB_HEADER]
        arr, _ = _run_validator("varied.csv", _make_csv_bytes(1000, 12, header=varied))
        self.assertEqual(arr.shape, (1000, 12))

    def test_valid_generic_numbered_leads(self):
        # Strictly rejected without explicit confirmation
        with self.assertRaises(HTTPException) as ctx:
            _run_validator("gen.csv", _make_csv_bytes(1000, 12, header=[f"lead_{i}" for i in range(12)]))
        self.assertEqual(ctx.exception.status_code, 422)
        # Accepted when unconfirmed lead header pass-through is explicitly enabled
        arr, _ = _run_validator(
            "gen.csv",
            _make_csv_bytes(1000, 12, header=[f"lead_{i}" for i in range(12)]),
            allow_unconfirmed_lead_headers=True,
        )
        self.assertEqual(arr.shape, (1000, 12))

    def test_valid_headerless_numeric_csv(self):
        # Strictly rejected without explicit confirmation
        with self.assertRaises(HTTPException) as ctx:
            _run_validator("no_header.csv", _make_csv_bytes(1000, 12, header=None))
        self.assertEqual(ctx.exception.status_code, 422)
        # Accepted when explicitly confirmed
        arr, _ = _run_validator(
            "no_header.csv",
            _make_csv_bytes(1000, 12, header=None),
            allow_unconfirmed_lead_headers=True,
        )
        self.assertEqual(arr.shape, (1000, 12))

    def test_valid_semicolon_and_tab_delimiters(self):
        for delim in (";", "\t"):
            arr, _ = _run_validator("delim.csv", _make_csv_bytes(1000, 12, header=PTB_HEADER, delim=delim))
            self.assertEqual(arr.shape, (1000, 12))

    def test_valid_utf8_bom_and_scientific_notation(self):
        raw = ("\ufeff" + ",".join(PTB_HEADER) + "\n" + "\n".join([",".join(["-1.5e-2"] * 12) for _ in range(1000)])).encode("utf-8")
        arr, _ = _run_validator("bom.csv", raw)
        self.assertEqual(arr.shape, (1000, 12))
        self.assertAlmostEqual(float(arr[0, 0]), -0.015, places=6)


class TestCSVInvalidMatrix(unittest.TestCase):
    """Complete invalid CSV test matrix verifying safe 400/413/422 rejection."""

    def _assert_rejected(self, filename: str, content: bytes, expected_statuses=(400, 413, 422)):
        with self.assertRaises(HTTPException) as ctx:
            _run_validator(filename, content)
        self.assertIn(ctx.exception.status_code, expected_statuses, f"{filename}: got {ctx.exception.status_code} ({ctx.exception.detail})")
        return ctx.exception

    def test_empty_file_and_whitespace_only_csv(self):
        self._assert_rejected("empty.csv", b"", (400,))
        self._assert_rejected("blank.csv", b"   \n\r\n   \t\n", (400,))

    def test_headers_only_csv(self):
        exc = self._assert_rejected("header_only.csv", (",".join(PTB_HEADER) + "\n").encode("utf-8"), (422,))
        self.assertIn("0 rows", exc.detail.lower())

    def test_missing_each_individual_lead_I_through_V6(self):
        """Missing any one of the 12 standard leads (either 11 cols or replaced by invalid name) must fail."""
        for idx, missing_lead in enumerate(PTB_HEADER):
            # Case A: 11 leads (omitted)
            cols_11 = [h for i, h in enumerate(PTB_HEADER) if i != idx]
            self._assert_rejected(f"omit_{missing_lead}.csv", _make_csv_bytes(1000, 11, header=cols_11), (422,))
            # Case B: 12 cols with missing lead replaced by INVALID
            cols_rep = list(PTB_HEADER)
            cols_rep[idx] = "BAD_LEAD"
            exc = self._assert_rejected(f"replace_{missing_lead}.csv", _make_csv_bytes(1000, 12, header=cols_rep), (422,))
            self.assertIn(missing_lead.upper(), exc.detail.upper())

    def test_duplicate_lead_columns(self):
        dup = ["I", "I", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        exc = self._assert_rejected("dup.csv", _make_csv_bytes(1000, 12, header=dup), (422,))
        self.assertIn("duplicate", exc.detail.lower())

    def test_incorrect_lead_names(self):
        bad_names = [f"COL_{i}" for i in range(12)]
        self._assert_rejected("bad_names.csv", _make_csv_bytes(1000, 12, header=bad_names), (422,))

    def test_wrong_lead_counts_1_6_8_11_13_leads(self):
        for n_cols in (1, 6, 8, 11, 13):
            exc = self._assert_rejected(f"{n_cols}_leads.csv", _make_csv_bytes(1000, n_cols), (422,))
            self.assertIn("12 columns", exc.detail)

    def test_extra_metadata_column_rejected(self):
        meta_hdr = PTB_HEADER + ["patient_id"]
        rows = [",".join(["0.01"] * 12 + ["14120"]) for _ in range(1000)]
        raw = (",".join(meta_hdr) + "\n" + "\n".join(rows)).encode("utf-8")
        self._assert_rejected("extra_meta.csv", raw, (422,))

    def test_incorrect_column_ordering(self):
        swapped = ["II", "I"] + PTB_HEADER[2:]
        exc = self._assert_rejected("swapped.csv", _make_csv_bytes(1000, 12, header=swapped), (422,))
        self.assertIn("ordering", exc.detail.lower())

    def test_mixed_text_nonnumeric_nan_inf_neginf_missing_cells(self):
        for token in ("0.1abc", "TEXT", "NaN", "nan", "Inf", "+Inf", "-Inf", "-infinity", ""):
            rows = [",".join(["0.02"] * 12) for _ in range(999)]
            rows.append(",".join(["0.02"] * 11 + [token]))
            raw = (",".join(PTB_HEADER) + "\n" + "\n".join(rows)).encode("utf-8")
            self._assert_rejected(f"bad_{token or 'empty_cell'}.csv", raw, (422,))

    def test_blank_rows_and_blank_columns(self):
        # Internal blank row must NOT be silently dropped
        rows = [",".join(["0.02"] * 12) for _ in range(500)] + [""] + [",".join(["0.02"] * 12) for _ in range(500)]
        raw_blank_row = (",".join(PTB_HEADER) + "\n" + "\n".join(rows)).encode("utf-8")
        exc = self._assert_rejected("blank_row.csv", raw_blank_row, (422,))
        self.assertIn("blank rows", exc.detail.lower())

        # Blank header column
        hdr_blank_col = PTB_HEADER[:11] + [""]
        self._assert_rejected("blank_col_hdr.csv", _make_csv_bytes(1000, 12, header=hdr_blank_col), (422,))

    def test_delimiter_mismatch_and_malformed_csv(self):
        # Comma header, semicolon body -> mismatched structure
        body = "\n".join([";".join(["0.02"] * 12) for _ in range(1000)])
        raw = (",".join(PTB_HEADER) + "\n" + body).encode("utf-8")
        self._assert_rejected("delim_mismatch.csv", raw, (400, 422))

        # Malformed unclosed quote / ragged rows
        ragged = ",".join(PTB_HEADER) + "\n" + "\n".join([",".join(["0.02"] * 12) for _ in range(999)]) + "\n" + ",".join(["0.02"] * 14)
        self._assert_rejected("ragged.csv", ragged.encode("utf-8"), (400, 422))

    def test_corrupted_binary_unsupported_encoding_and_oversized(self):
        self._assert_rejected("binary.csv", b"\x00\xff\xfe\x89PNG\r\n", (400,))
        self._assert_rejected("latin1.csv", b"\xe9\xe0\xfc,0.1,0.2\n", (400,))
        self._assert_rejected("huge.csv", b"0.1," * 2_700_000, (413,))

    def test_formula_cells_and_excessively_long_values(self):
        for bad_cell in ("=CMD|' /C calc'!A0", "@SUM(1+1)", "1" * 10000):
            rows = [",".join(["0.02"] * 12) for _ in range(999)] + [",".join(["0.02"] * 11 + [bad_cell])]
            raw = (",".join(PTB_HEADER) + "\n" + "\n".join(rows)).encode("utf-8")
            self._assert_rejected("formula_or_long.csv", raw, (422,))

    def test_extension_mismatch_rejected(self):
        for bad_name in ("ecg.txt", "ecg.dat", "ecg.xlsx", "ecg.csv.exe", "noext"):
            self._assert_rejected(bad_name, _make_csv_bytes(1000, 12), (400,))


class TestAPISecurityAndIsolation(unittest.TestCase):
    """Section 13: Malicious filenames, injection payloads, missing files, error hygiene."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_malicious_filenames_and_formula_or_xss_names_sanitized(self):
        payload = _make_csv_bytes(1000, 12, header=PTB_HEADER)
        proto_data = {
            "sampling_rate_hz": "100",
            "sampling_rate_source": "user_confirmed",
            "amplitude_unit": "mV",
            "amplitude_unit_source": "user_confirmed",
        }
        for bad_name in (
            "../../etc/passwd.csv",
            "..\\..\\Windows\\System32\\cmd.csv",
            "=HYPERLINK(\"http://evil\",\"click\").csv",
            "<script>alert(1)</script>.csv",
        ):
            resp = self.client.post(
                "/api/predict",
                files={"file": (bad_name, io.BytesIO(payload), "text/csv")},
                data=proto_data,
            )
            self.assertEqual(resp.status_code, 200, f"Failed for {bad_name}: {resp.text}")
            data = resp.json()
            try:
                self.assertNotIn("..", data["filename"])
                self.assertNotIn("/", data["filename"])
                self.assertNotIn("\\", data["filename"])
                self.assertNotIn("<", data["filename"])
                self.assertNotIn(">", data["filename"])
            finally:
                self.client.delete(f"/api/history/{data['id']}")

    def test_missing_file_and_unexpected_payload_rejected(self):
        resp_missing = self.client.post("/api/predict")
        self.assertEqual(resp_missing.status_code, 422)

        resp_json = self.client.post("/api/predict", json={"unexpected": "payload"})
        self.assertEqual(resp_json.status_code, 422)

    def test_error_responses_do_not_expose_stack_traces_or_paths(self):
        bad_csv = b"not,valid,csv\n"
        resp = self.client.post("/api/predict", files={"file": ("bad.csv", io.BytesIO(bad_csv), "text/csv")})
        self.assertEqual(resp.status_code, 422)
        body = resp.text.lower()
        self.assertNotIn("traceback", body)
        self.assertNotIn("c:\\", body)
        self.assertNotIn("d:\\", body)

    def test_logs_do_not_leak_raw_ecg_array_on_success(self):
        payload = _make_csv_bytes(1000, 12, header=PTB_HEADER, val="0.123456")
        with self.assertLogs("app", level="INFO") as cm:
            resp = self.client.post(
                "/api/predict",
                files={"file": ("privacy_check.csv", io.BytesIO(payload), "text/csv")},
                data={
                    "sampling_rate_hz": "100",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "user_confirmed",
                },
            )
        self.assertEqual(resp.status_code, 200)
        try:
            joined_logs = "\n".join(cm.output)
            self.assertNotIn("0.123456", joined_logs)
        finally:
            self.client.delete(f"/api/history/{resp.json()['id']}")

    def test_malformed_uuid_and_sql_injection_paths_blocked(self):
        for attempt in ("not-a-uuid", "' OR '1'='1", "../../etc/passwd"):
            r1 = self.client.get(f"/api/history/{attempt}")
            r2 = self.client.get(f"/api/report/{attempt}")
            r3 = self.client.delete(f"/api/history/{attempt}")
            for r in (r1, r2, r3):
                self.assertIn(r.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main(verbosity=2)
