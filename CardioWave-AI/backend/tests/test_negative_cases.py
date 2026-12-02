"""
test_negative_cases.py — QA Engineer (Agent 5)
==============================================
Comprehensive error handling and negative test suite for CardioWave AI backend.
Validates:
  1. Empty CSV
  2. Invalid file extensions
  3. Incorrect column counts (8 cols, 16 cols)
  4. Incorrect row counts (500 rows, 2000 rows)
  5. Non-numeric values in signal
  6. NaN values in signal
  7. Infinite values in signal
  8. Corrupt binary bytes with .csv extension
  9. Non-existent record ID lookups (404)
 10. Non-existent record ID PDF generation (404)
 11. Non-existent record ID deletion (404)
"""

import io
import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent
_APP = _BACKEND / "app"
_REPO_ROOT = _BACKEND.parent

for p in [str(_REPO_ROOT), str(_BACKEND), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient
from app.main import app


class TestNegativeCasesAndErrorHandling(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_empty_csv_rejected(self):
        resp = self.client.post(
            "/api/predict",
            files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("empty", resp.json()["detail"].lower())

    def test_02_invalid_extension_rejected(self):
        for ext in [".txt", ".dat", ".pdf", ".bin", ".json"]:
            resp = self.client.post(
                "/api/predict",
                files={"file": (f"signal{ext}", io.BytesIO(b"0.1,0.2"), "application/octet-stream")}
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn(".csv", resp.json()["detail"].lower())

    def test_03_incorrect_col_count_8_rejected(self):
        # 1000 rows, but only 8 leads
        rows = [",".join(["0.05"] * 8) for _ in range(1000)]
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("8_leads.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("12 columns", resp.json()["detail"])

    def test_04_incorrect_col_count_16_rejected(self):
        # 1000 rows, but 16 leads
        rows = [",".join(["0.05"] * 16) for _ in range(1000)]
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("16_leads.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("12 columns", resp.json()["detail"])

    def test_05_incorrect_row_count_500_rejected(self):
        # 500 rows (5 seconds), expected 1000 rows (10 seconds)
        rows = [",".join(["0.05"] * 12) for _ in range(500)]
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("500_rows.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("1000 rows", resp.json()["detail"])

    def test_06_incorrect_row_count_2000_rejected(self):
        # 2000 rows (20 seconds), expected 1000 rows (10 seconds)
        rows = [",".join(["0.05"] * 12) for _ in range(2000)]
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("2000_rows.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("1000 rows", resp.json()["detail"])

    def test_07_non_numeric_values_rejected(self):
        # 1000 rows, 12 cols, but with string entries like 'CORRUPT'
        rows = [",".join(["0.05"] * 12) for _ in range(999)]
        rows.append(",".join(["CORRUPT"] * 12))
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("corrupt_tokens.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertTrue(
            "non-numeric" in resp.json()["detail"].lower() or 
            "could not convert" in resp.json()["detail"].lower()
        )

    def test_08_nan_values_rejected(self):
        # 1000 rows, 12 cols, but with 'nan'
        rows = [",".join(["0.05"] * 12) for _ in range(990)]
        rows.extend([",".join(["nan"] * 12) for _ in range(10)])
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("has_nans.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("nan", resp.json()["detail"].lower())

    def test_09_inf_values_rejected(self):
        # 1000 rows, 12 cols, with 'inf'
        rows = [",".join(["0.05"] * 12) for _ in range(995)]
        rows.extend([",".join(["inf"] * 12) for _ in range(5)])
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("has_inf.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("infinite", resp.json()["detail"].lower())

    def test_10_corrupted_raw_binary_csv_rejected(self):
        # Random non-UTF8 binary data named .csv
        corrupt_bytes = b"\x00\xff\xfe\x12\x34\x56\x78\x9a\xbc\xde\xf0" * 50
        resp = self.client.post(
            "/api/predict",
            files={"file": ("corrupted.csv", io.BytesIO(corrupt_bytes), "text/csv")}
        )
        self.assertIn(resp.status_code, [400, 422])

    def test_11_history_non_existent_id_404(self):
        fake_uuid = "00000000-0000-0000-0000-000000000000"
        resp = self.client.get(f"/api/history/{fake_uuid}")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_12_report_non_existent_id_404(self):
        fake_uuid = "00000000-0000-0000-0000-000000000000"
        resp = self.client.get(f"/api/report/{fake_uuid}")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_13_delete_non_existent_id_404(self):
        fake_uuid = "00000000-0000-0000-0000-000000000000"
        resp = self.client.delete(f"/api/history/{fake_uuid}")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_14_shuffled_lead_order_header_rejected(self):
        header = "V6,V5,V4,V3,V2,V1,aVF,aVL,aVR,III,II,I"
        rows = [",".join(["0.05"] * 12) for _ in range(1000)]
        content = (header + "\n" + "\n".join(rows)).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("shuffled_leads.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("lead column ordering", resp.json()["detail"].lower())

    def test_15_mixed_corrupt_first_row_not_treated_as_header(self):
        bad_row = ",".join(["0.05"] * 11 + ["CORRUPT"])
        rows = [bad_row] + [",".join(["0.05"] * 12) for _ in range(999)]
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("mixed_first_row.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)

    def test_16_ragged_csv_rejected(self):
        rows = [",".join(["0.05"] * 12) for _ in range(999)]
        rows.append(",".join(["0.05"] * 15))
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("ragged.csv", io.BytesIO(content), "text/csv")}
        )
        self.assertIn(resp.status_code, [400, 422])

    def test_17_oversized_csv_rejected_413(self):
        # > 10 MB payload
        big_payload = b"0.1," * (2_700_000)
        resp = self.client.post(
            "/api/predict",
            files={"file": ("huge.csv", io.BytesIO(big_payload), "text/csv")}
        )
        self.assertEqual(resp.status_code, 413)

    def test_18_path_traversal_filename_sanitized(self):
        rows = [",".join(["0.05"] * 12) for _ in range(1000)]
        content = "\n".join(rows).encode("utf-8")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("../../etc/passwd.csv", io.BytesIO(content), "text/csv")},
            data={
                "sampling_rate_hz": "100",
                "sampling_rate_source": "user_confirmed",
                "amplitude_unit": "mV",
                "amplitude_unit_source": "user_confirmed",
                "lead_order": "confirmed_ptbxl",
                "lead_order_source": "user_confirmed",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        try:
            self.assertEqual(data["filename"], "passwd.csv")
            self.assertNotIn("..", data["filename"])
            self.assertNotIn("/", data["filename"])
        finally:
            self.client.delete(f"/api/history/{data['id']}")

    def test_19_malformed_record_id_rejected_400(self):
        for method, url in [
            ("get", "/api/history/not-a-valid-uuid"),
            ("get", "/api/report/not-a-valid-uuid"),
            ("delete", "/api/history/not-a-valid-uuid"),
        ]:
            resp = getattr(self.client, method)(url)
            self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
