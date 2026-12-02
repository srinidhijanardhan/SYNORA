"""
test_api.py — End-to-End API Test Suite for CardioWave AI Backend.
Tests all endpoints:
  - GET /
  - GET /api/health
  - GET /api/model-info
  - GET /api/research-metrics
  - POST /api/predict (invalid file types, corrupted CSV, valid 1000x12 CSV)
  - GET /api/history
  - GET /api/history/{id}
  - GET /api/report/{id} (PDF generation and binary download)
  - DELETE /api/history/{id}
"""

import io
import sys
import unittest
from pathlib import Path

# Add backend and backend/app to path
_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent
_APP = _BACKEND / "app"
_REPO_ROOT = _BACKEND.parent

for p in [str(_REPO_ROOT), str(_BACKEND), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient
from app.main import app
from app.db.database import Base, engine, SessionLocal
from app.db.models import PredictionRecord


class TestCardioWaveAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Create database tables
        Base.metadata.create_all(bind=engine)
        cls.client = TestClient(app)

    def test_root_endpoint(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["service"], "SYNORA Backend API")
        self.assertEqual(data["status"], "online")

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["models_loaded"])
        self.assertIn("device", data)
        self.assertIn("timestamp", data)

    def test_model_info_endpoint(self):
        resp = self.client.get("/api/model-info")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["architecture"], "CWT2DCNN")
        self.assertEqual(data["num_classes"], 5)
        self.assertEqual(data["classes"], ["CD", "HYP", "MI", "NORM", "STTC"])
        self.assertEqual(data["sampling_rate_hz"], 100)
        self.assertEqual(data["signal_shape"], [1000, 12])
        self.assertEqual(data["wavelet"], "cmor2.0-1.0")
        self.assertEqual(data["scales"], 128)
        self.assertTrue(data["patient_disjoint"])
        self.assertGreater(data["num_parameters"], 11_000_000)

    def test_research_metrics_endpoint(self):
        resp = self.client.get("/api/research-metrics")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["test_records"], 71)
        self.assertIn("scalogram", data["models"])
        self.assertIn("phasogram", data["models"])
        self.assertIn("fusion_50_50", data["models"])
        # Check verified metrics from Phase 5 results
        self.assertAlmostEqual(data["models"]["phasogram"]["macro_roc_auc"], 0.80626, places=4)
        self.assertAlmostEqual(data["models"]["fusion_50_50"]["macro_roc_auc"], 0.76477, places=4)
        self.assertAlmostEqual(data["models"]["scalogram"]["macro_roc_auc"], 0.70184, places=4)
        self.assertAlmostEqual(data["models"]["phasogram"]["macro_f1_tuned"], 0.52004, places=4)
        self.assertAlmostEqual(data["models"]["fusion_50_50"]["macro_f1_tuned"], 0.47382, places=4)
        self.assertAlmostEqual(data["models"]["scalogram"]["macro_f1_tuned"], 0.43844, places=4)

        # Verify classwise_threshold_metrics carries real validation thresholds & non-zero test F1s
        ctm = data["classwise_threshold_metrics"]
        self.assertEqual(len(ctm), 15)
        fusion_mi = next(r for r in ctm if r["Model"] == "50:50 Fusion" and r["Class"] == "MI")
        self.assertAlmostEqual(fusion_mi["Threshold"], 0.15672445, places=5)
        self.assertAlmostEqual(fusion_mi["F1"], 0.32432432, places=5)
        self.assertEqual(fusion_mi["Support"], 12)

    def test_predict_rejects_non_csv(self):
        fake_txt = io.BytesIO(b"Not a CSV")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("test.txt", fake_txt, "text/plain")}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(".csv", resp.json()["detail"])

    def test_predict_rejects_empty_csv(self):
        empty_csv = io.BytesIO(b"")
        resp = self.client.post(
            "/api/predict",
            files={"file": ("empty.csv", empty_csv, "text/csv")}
        )
        self.assertEqual(resp.status_code, 400)

    def test_predict_rejects_wrong_column_count(self):
        # 1000 rows but only 8 columns
        lines = [",".join(["0.1"] * 8) for _ in range(1000)]
        csv_bytes = io.BytesIO("\n".join(lines).encode("utf-8"))
        resp = self.client.post(
            "/api/predict",
            files={"file": ("wrong_cols.csv", csv_bytes, "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("12 columns", resp.json()["detail"])

    def test_predict_rejects_wrong_row_count(self):
        # 500 rows instead of 1000
        lines = [",".join(["0.1"] * 12) for _ in range(500)]
        csv_bytes = io.BytesIO("\n".join(lines).encode("utf-8"))
        resp = self.client.post(
            "/api/predict",
            files={"file": ("wrong_rows.csv", csv_bytes, "text/csv")}
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("1000 rows", resp.json()["detail"])

    def test_predict_valid_csv_and_full_lifecycle(self):
        """
        Tests:
          1. Direct POST /api/predict rejects unconfirmed generic lead_0..lead_11
          2. POST /api/predict succeeds with explicit confirmed protocol metadata
          3. GET /api/history returns created record
          4. GET /api/history/{id} returns details & provenance
          5. GET /api/report/{id} returns valid SYNORA binary PDF
          6. DELETE /api/history/{id} removes record
        """
        # Create valid 1000x12 ECG CSV with generic lead_0..lead_11 headers
        header = ",".join([f"lead_{i}" for i in range(12)])
        rows = [",".join([f"{0.02 * (i + 1):.4f}" for i in range(12)]) for _ in range(1000)]
        csv_content = header + "\n" + "\n".join(rows)
        csv_bytes = io.BytesIO(csv_content.encode("utf-8"))

        # Unconfirmed generic lead_0..11 must fail strict backend protocol enforcement
        unconfirmed_resp = self.client.post(
            "/api/predict",
            files={"file": ("patient_test_record.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")},
        )
        self.assertEqual(unconfirmed_resp.status_code, 422)

        # 1. Post prediction with explicit researcher-confirmed protocol metadata
        resp = self.client.post(
            "/api/predict",
            files={"file": ("patient_test_record.csv", csv_bytes, "text/csv")},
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
        self.assertEqual(data["protocol_metadata"]["lead_order_provenance"], "user_confirmed")

        # Validate prediction response structure
        record_id = data["id"]
        self.assertTrue(len(record_id) > 10)
        self.assertEqual(data["classes"], ["CD", "HYP", "MI", "NORM", "STTC"])
        self.assertEqual(len(data["scalogram"]["probabilities"]), 5)
        self.assertEqual(len(data["phasogram"]["probabilities"]), 5)
        self.assertEqual(len(data["fusion"]["probabilities"]), 5)
        self.assertEqual(len(data["fusion"]["predictions"]), 5)
        self.assertTrue(len(data["scalogram_image_b64"]) > 100)
        self.assertTrue(len(data["phasogram_image_b64"]) > 100)
        self.assertGreater(data["processing_time_ms"], 0.0)
        self.assertIn("Research prototype", data["disclaimer"])

        # Validate 50:50 arithmetic
        for i in range(5):
            expected = 0.5 * data["scalogram"]["probabilities"][i] + 0.5 * data["phasogram"]["probabilities"][i]
            self.assertAlmostEqual(data["fusion"]["probabilities"][i], expected, places=5)

        # 2. Get history list
        hist_resp = self.client.get("/api/history")
        self.assertEqual(hist_resp.status_code, 200)
        hist_items = hist_resp.json()
        self.assertTrue(any(item["id"] == record_id for item in hist_items))

        # 3. Get history detail
        detail_resp = self.client.get(f"/api/history/{record_id}")
        self.assertEqual(detail_resp.status_code, 200)
        detail_data = detail_resp.json()
        self.assertEqual(detail_data["id"], record_id)
        self.assertEqual(detail_data["filename"], "patient_test_record.csv")

        # 4. Download PDF report
        report_resp = self.client.get(f"/api/report/{record_id}")
        self.assertEqual(report_resp.status_code, 200)
        self.assertEqual(report_resp.headers["content-type"], "application/pdf")
        self.assertTrue(report_resp.content.startswith(b"%PDF-"))
        self.assertGreater(len(report_resp.content), 1000)

        # 5. Delete record
        del_resp = self.client.delete(f"/api/history/{record_id}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.json()["status"], "deleted")

        # Verify 404 after deletion
        not_found_resp = self.client.get(f"/api/history/{record_id}")
        self.assertEqual(not_found_resp.status_code, 404)

    def test_real_ptbxl_test_record_00161_end_to_end(self):
        """
        Real PTB-XL patient-disjoint test record (ecg_id=161, patient_id=10634, GT=['MI'])
        end-to-end validation: predict -> verify fusion & thresholds -> history -> PDF -> delete.
        """
        csv_path = _REPO_ROOT / "data" / "PTB_XL_Test_Patient_00161_MI.csv"
        self.assertTrue(csv_path.exists(), f"Missing real test CSV: {csv_path}")

        with open(csv_path, "rb") as f:
            resp = self.client.post(
                "/api/predict",
                files={"file": ("PTB_XL_Test_Patient_00161_MI.csv", f, "text/csv")},
                data={
                    "sampling_rate_hz": "100",
                    "sampling_rate_source": "source_verified",
                    "amplitude_unit": "mV",
                    "amplitude_unit_source": "source_verified",
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["protocol_metadata"]["lead_order_provenance"], "source_verified")
        record_id = data["id"]

        try:
            # Verify 50:50 fusion arithmetic and MI detection (index 2)
            for i in range(5):
                expected = 0.5 * data["scalogram"]["probabilities"][i] + 0.5 * data["phasogram"]["probabilities"][i]
                self.assertAlmostEqual(data["fusion"]["probabilities"][i], expected, places=5)
                expected_pred = int(data["fusion"]["probabilities"][i] >= data["fusion"]["thresholds"][i])
                self.assertEqual(data["fusion"]["predictions"][i], expected_pred)

            self.assertEqual(data["fusion"]["predictions"][2], 1)  # MI positive
            self.assertAlmostEqual(data["fusion"]["thresholds"][2], 0.15672445, places=5)

            # History detail matches prediction exactly
            hist_detail = self.client.get(f"/api/history/{record_id}").json()
            self.assertEqual(hist_detail["fusion"]["probabilities"], data["fusion"]["probabilities"])
            self.assertEqual(hist_detail["fusion"]["predictions"], data["fusion"]["predictions"])
            self.assertEqual(len(hist_detail["ecg_signal_sample"]), 1000)

            # PDF downloads cleanly
            pdf_resp = self.client.get(f"/api/report/{record_id}")
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertEqual(pdf_resp.headers["content-type"], "application/pdf")
            self.assertTrue(pdf_resp.content.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_resp.content), 10_000)
        finally:
            self.client.delete(f"/api/history/{record_id}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
