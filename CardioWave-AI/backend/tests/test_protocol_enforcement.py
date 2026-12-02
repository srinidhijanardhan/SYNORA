"""
test_protocol_enforcement.py — Strict Backend Protocol & Provenance Verification Suite.

Proves that direct POST /api/predict requests enforce sampling rate (100 Hz),
amplitude units (mV), and anatomical PTB-XL lead order (I..V6) BEFORE model inference runs,
preserving source_verified vs user_confirmed vs unknown vs legacy_compatibility_assumed distinctions.
"""

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent
_APP = _BACKEND / "app"
_REPO_ROOT = _BACKEND.parent

for p in [str(_REPO_ROOT), str(_BACKEND), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.main import app  # noqa: E402

PTB_HEADER = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
GENERIC_HEADER = ",".join([f"lead_{i}" for i in range(12)])


def _csv_bytes(header: str | None, rows: int = 1000, val: str = "0.02") -> bytes:
    lines = []
    if header is not None:
        lines.append(header)
    row = ",".join([val] * 12)
    lines.extend([row] * rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


class TestBackendProtocolEnforcement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_unconfirmed_generic_leads_and_headerless_blocked_before_inference(self):
        generic_bytes = _csv_bytes(GENERIC_HEADER)
        headerless_bytes = _csv_bytes(None)

        for fname, payload in (("generic.csv", generic_bytes), ("headerless.csv", headerless_bytes)):
            # Without any protocol metadata
            with patch("app.api.predict.CardioWavePredictor.predict_from_array") as mock_infer:
                r1 = self.client.post("/api/predict", files={"file": (fname, io.BytesIO(payload), "text/csv")})
                self.assertEqual(r1.status_code, 422, f"{fname} should be blocked without metadata")
                mock_infer.assert_not_called()

            # Even with 100 Hz & mV confirmed, unconfirmed lead order must still be blocked
            with patch("app.api.predict.CardioWavePredictor.predict_from_array") as mock_infer:
                r2 = self.client.post(
                    "/api/predict",
                    files={"file": (fname, io.BytesIO(payload), "text/csv")},
                    data={
                        "sampling_rate_hz": "100",
                        "sampling_rate_source": "user_confirmed",
                        "amplitude_unit": "mV",
                        "amplitude_unit_source": "user_confirmed",
                    },
                )
                self.assertEqual(r2.status_code, 422)
                self.assertIn("lead order", r2.json()["detail"].lower())
                mock_infer.assert_not_called()

    def test_missing_or_unknown_rate_and_unit_blocked_even_with_ptbxl_header(self):
        ptb_bytes = _csv_bytes(PTB_HEADER)

        # Missing rate & unit
        with patch("app.api.predict.CardioWavePredictor.predict_from_array") as mock_infer:
            r_empty = self.client.post("/api/predict", files={"file": ("ptb.csv", io.BytesIO(ptb_bytes), "text/csv")})
            self.assertEqual(r_empty.status_code, 422)
            self.assertIn("sampling frequency", r_empty.json()["detail"].lower())
            mock_infer.assert_not_called()

        # Unknown unit or unknown provenance explicitly passed
        for bad_data in (
            {
                "sampling_rate_hz": "100",
                "sampling_rate_source": "unknown",
                "amplitude_unit": "mV",
                "amplitude_unit_source": "user_confirmed",
            },
            {
                "sampling_rate_hz": "100",
                "sampling_rate_source": "user_confirmed",
                "amplitude_unit": "unknown",
                "amplitude_unit_source": "unknown",
            },
            {
                "sampling_rate_hz": "100",
                "sampling_rate_source": "user_confirmed",
                "amplitude_unit": "mV",
                "amplitude_unit_source": "unknown",
            },
        ):
            with patch("app.api.predict.CardioWavePredictor.predict_from_array") as mock_infer:
                resp = self.client.post(
                    "/api/predict",
                    files={"file": ("ptb.csv", io.BytesIO(ptb_bytes), "text/csv")},
                    data=bad_data,
                )
                self.assertEqual(resp.status_code, 422, f"Expected 422 for {bad_data}, got {resp.text}")
                mock_infer.assert_not_called()

    def test_unsupported_rates_units_and_incompatible_or_false_provenance_blocked(self):
        ptb_bytes = _csv_bytes(PTB_HEADER)
        generic_bytes = _csv_bytes(GENERIC_HEADER)
        headerless_bytes = _csv_bytes(None)

        invalid_cases = [
            (
                ptb_bytes,
                {
                    "sampling_rate_hz": "500",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "user_confirmed",
                },
            ),
            (
                ptb_bytes,
                {
                    "sampling_rate_hz": "250",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "user_confirmed",
                },
            ),
            (
                ptb_bytes,
                {
                    "sampling_rate_hz": "100",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "uV",
                    "amplitude_unit_source": "user_confirmed",
                },
            ),
            (
                ptb_bytes,
                {
                    "sampling_rate_hz": "100",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "user_confirmed",
                    "lead_order": "incompatible",
                },
            ),
            # Falsely claiming source_verified on lead_0..11 or headerless files must be rejected
            (
                generic_bytes,
                {
                    "sampling_rate_hz": "100",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "user_confirmed",
                    "lead_order": "confirmed_ptbxl",
                    "lead_order_source": "source_verified",
                },
            ),
            (
                headerless_bytes,
                {
                    "sampling_rate_hz": "100",
                    "sampling_rate_source": "user_confirmed",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "user_confirmed",
                    "lead_order": "confirmed_ptbxl",
                    "lead_order_source": "source_verified",
                },
            ),
        ]

        for payload, form_data in invalid_cases:
            with patch("app.api.predict.CardioWavePredictor.predict_from_array") as mock_infer:
                r = self.client.post(
                    "/api/predict",
                    files={"file": ("check.csv", io.BytesIO(payload), "text/csv")},
                    data=form_data,
                )
                self.assertEqual(r.status_code, 422, f"Expected 422 for {form_data}, got {r.status_code}: {r.text}")
                mock_infer.assert_not_called()

    def test_confirmed_and_source_verified_provenance_preserved_end_to_end(self):
        # 1. Explicit I..V6 header with user-confirmed 100 Hz & mV
        ptb_bytes = _csv_bytes(PTB_HEADER)
        r1 = self.client.post(
            "/api/predict",
            files={"file": ("user_ptb.csv", io.BytesIO(ptb_bytes), "text/csv")},
            data={
                "sampling_rate_hz": "100",
                "sampling_rate_source": "user_confirmed",
                "amplitude_unit": "mV",
                "amplitude_unit_source": "user_confirmed",
            },
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        d1 = r1.json()
        try:
            p1 = d1["protocol_metadata"]
            self.assertEqual(p1["sampling_rate_provenance"], "user_confirmed")
            self.assertEqual(p1["amplitude_unit_provenance"], "user_confirmed")
            self.assertEqual(p1["lead_order_provenance"], "source_verified")
            self.assertEqual(p1["header_kind"], "explicit_ptbxl")
            self.assertEqual(p1["compatibility_mode"], "strict")

            # Persisted in GET /api/history/{id}
            hist = self.client.get(f"/api/history/{d1['id']}").json()
            self.assertEqual(hist["protocol_metadata"]["lead_order_provenance"], "source_verified")
            self.assertEqual(hist["protocol_metadata"]["sampling_rate_provenance"], "user_confirmed")
        finally:
            self.client.delete(f"/api/history/{d1['id']}")

        # 2. Generic lead_0..lead_11 explicitly confirmed as PTB-XL I..V6
        gen_bytes = _csv_bytes(GENERIC_HEADER)
        r2 = self.client.post(
            "/api/predict",
            files={"file": ("confirmed_gen.csv", io.BytesIO(gen_bytes), "text/csv")},
            data={
                "sampling_rate_hz": "100",
                "sampling_rate_source": "user_confirmed",
                "amplitude_unit": "mV",
                "amplitude_unit_source": "user_confirmed",
                "lead_order": "confirmed_ptbxl",
                "lead_order_source": "user_confirmed",
            },
        )
        self.assertEqual(r2.status_code, 200, r2.text)
        d2 = r2.json()
        try:
            p2 = d2["protocol_metadata"]
            self.assertEqual(p2["lead_order_provenance"], "user_confirmed")
            self.assertEqual(p2["header_kind"], "generic_numbered")
            self.assertEqual(p2["compatibility_mode"], "strict")
        finally:
            self.client.delete(f"/api/history/{d2['id']}")

    def test_isolated_legacy_compatibility_route_tags_assumed_metadata(self):
        headerless_bytes = _csv_bytes(None)
        r_leg = self.client.post(
            "/api/legacy/predict",
            files={"file": ("legacy_no_header.csv", io.BytesIO(headerless_bytes), "text/csv")},
        )
        self.assertEqual(r_leg.status_code, 200, r_leg.text)
        d_leg = r_leg.json()
        try:
            p_leg = d_leg["protocol_metadata"]
            self.assertEqual(p_leg["compatibility_mode"], "legacy_compatibility")
            self.assertEqual(p_leg["sampling_rate_provenance"], "legacy_compatibility_assumed")
            self.assertEqual(p_leg["amplitude_unit_provenance"], "legacy_compatibility_assumed")
            self.assertEqual(p_leg["lead_order_provenance"], "legacy_compatibility_assumed")
        finally:
            self.client.delete(f"/api/history/{d_leg['id']}")

        # Explicit conflicting protocol still fails on legacy route before inference
        with patch("app.api.predict.CardioWavePredictor.predict_from_array") as mock_infer:
            r_bad_leg = self.client.post(
                "/api/legacy/predict",
                files={"file": ("legacy_500hz.csv", io.BytesIO(headerless_bytes), "text/csv")},
                data={"sampling_rate_hz": "500"},
            )
            self.assertEqual(r_bad_leg.status_code, 422)
            mock_infer.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
