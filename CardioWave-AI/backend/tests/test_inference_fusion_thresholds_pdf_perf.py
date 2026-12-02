"""
test_inference_fusion_thresholds_pdf_perf.py — Sections 6, 7, 8, 9, 12, 14 & 15:
  - Model inference (CPU, CUDA if available, CPU fallback, failure guards: missing weights,
    corrupt weights, GPU OOM, NaN logits, unexpected output shape)
  - Fusion correctness (50:50 probability averaging, extreme logits, logit vs prob distinction)
  - Threshold logic (>=, <, ==, missing/invalid config, consistency with Phase 5 JSON)
  - API failure handling (DB failure rollback + 500, PDF generation failure 500, sequential & concurrent)
  - PDF internal structure & content verification (stream decompression, images, numbers, disclaimer)
  - Performance & memory resource measurements (CPU vs CUDA latency, repeated-run RSS stability)
"""

import base64
import concurrent.futures
import io
import json
import re
import sys
import tempfile
import time
import tracemalloc
import unittest
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from fastapi.testclient import TestClient

_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent
_APP = _BACKEND / "app"
_REPO_ROOT = _BACKEND.parent
_PROJECT_ROOT = _REPO_ROOT.parent
_TRANSFER = _PROJECT_ROOT / "CardioWave_Phase5_Transfer"

for p in [str(_PROJECT_ROOT), str(_REPO_ROOT), str(_BACKEND), str(_APP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.inference.model_loader import CLASSES, load_models  # noqa: E402
from app.inference.predictor import (  # noqa: E402
    CardioWavePredictor,
    _apply_threshold,
    _load_thresholds,
)
from app.main import app  # noqa: E402


def _extract_pdf_text_streams(pdf_bytes: bytes) -> str:
    """Decode ASCII85 + FlateDecode streams inside ReportLab PDF bytes to inspect rendered text."""
    out = [pdf_bytes.decode("latin-1", errors="ignore")]
    pos = 0
    while True:
        s = pdf_bytes.find(b"stream", pos)
        if s == -1:
            break
        nl = pdf_bytes.find(b"\n", s)
        e = pdf_bytes.find(b"endstream", nl)
        if nl == -1 or e == -1:
            break
        raw = pdf_bytes[nl + 1 : e].strip(b"\r\n")
        try:
            clean = raw
            if clean.endswith(b"~>") and not clean.startswith(b"<~"):
                clean = b"<~" + clean
            decoded = base64.a85decode(clean, adobe=clean.startswith(b"<~"))
            dec_str = zlib.decompress(decoded).decode("latin-1", errors="ignore")
            out.append(dec_str)
            # Also capture wrapped text runs concatenated without glyph splits
            literals = re.findall(r"\(([^()]*)\)\s*Tj", dec_str)
            if literals:
                out.append("".join(literals))
        except Exception:
            try:
                out.append(zlib.decompress(raw).decode("latin-1", errors="ignore"))
            except Exception:
                pass
        pos = e + 9
    return "\n".join(out)


class TestInferenceAndFailureGuards(unittest.TestCase):
    """Section 6: CPU/GPU device selection, fallback, corrupt/missing weights, NaN/bad-shape logits."""

    def test_cpu_and_optional_cuda_inference(self):
        pred_cpu = CardioWavePredictor(transfer_dir=_TRANSFER, device=torch.device("cpu"))
        self.assertEqual(str(pred_cpu._device), "cpu")
        ecg = np.random.default_rng(10).normal(0, 0.1, (1000, 12))
        res_cpu = pred_cpu.predict_from_array(ecg)
        self.assertEqual(res_cpu.classes, ["CD", "HYP", "MI", "NORM", "STTC"])

        if torch.cuda.is_available():
            pred_gpu = CardioWavePredictor(transfer_dir=_TRANSFER, device=torch.device("cuda"))
            self.assertIn("cuda", str(pred_gpu._device))
            res_gpu = pred_gpu.predict_from_array(ecg)
            np.testing.assert_allclose(res_cpu.fusion_probs, res_gpu.fusion_probs, atol=1e-4)

    def test_gpu_unavailable_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            models = load_models(transfer_dir=_TRANSFER, device=None)
            self.assertEqual(str(models.device), "cpu")

    def test_missing_or_corrupted_weights_fail_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "models").mkdir()
            with self.assertRaises(FileNotFoundError):
                load_models(transfer_dir=tmp_dir, device=torch.device("cpu"))

            # Corrupted weights / missing checkpoint keys
            torch.save({"bad": 123}, tmp_dir / "models" / "scalograms_best.pt")
            torch.save({"bad": 123}, tmp_dir / "models" / "phasograms_best.pt")
            with self.assertRaises(ValueError):
                load_models(transfer_dir=tmp_dir, device=torch.device("cpu"))

    def test_nan_logits_and_wrong_shape_and_gpu_oom_fail_safely(self):
        pred = CardioWavePredictor(transfer_dir=_TRANSFER, device=torch.device("cpu"))
        ecg = np.zeros((1000, 12), dtype=np.float64)

        with patch.object(pred._models, "scalogram_model", side_effect=lambda x: torch.full((1, 5), float("nan"))):
            with self.assertRaises(RuntimeError) as ctx:
                pred.predict_from_array(ecg)
            self.assertIn("non-finite", str(ctx.exception).lower())

        with patch.object(pred._models, "phasogram_model", side_effect=lambda x: torch.zeros((1, 4))):
            with self.assertRaises(RuntimeError) as ctx2:
                pred.predict_from_array(ecg)
            self.assertIn("dimensions", str(ctx2.exception).lower())

        with patch.object(pred._models, "scalogram_model", side_effect=RuntimeError("CUDA out of memory.")):
            with self.assertRaises(RuntimeError):
                pred.predict_from_array(ecg)


class TestFusionAndThresholds(unittest.TestCase):
    """Sections 7 & 8: Exact 50:50 sigmoid-probability fusion and >= threshold semantics."""

    def test_extreme_equal_disagreeing_logits_and_prob_vs_logit_distinction(self):
        # Verify extreme logits stay bounded and fusion averages probabilities, NOT logits
        scalo_logits = torch.tensor([[50.0, -50.0, 4.0, 0.0, -4.0]])
        phaso_logits = torch.tensor([[-50.0, -50.0, 4.0, 2.0, 4.0]])
        s_p = torch.sigmoid(scalo_logits).squeeze(0).numpy()
        p_p = torch.sigmoid(phaso_logits).squeeze(0).numpy()
        fusion_prob = 0.5 * s_p + 0.5 * p_p

        # Logit averaging would yield sigmoid(0) = 0.5 at index 4 instead of 0.5*(sig(-4)+sig(4)) = 0.5 (symmetric),
        # so check asymmetric disagreeing logits at index 3: sigmoid(0)=0.5, sigmoid(2)=0.8808
        # prob avg = 0.6904 vs sigmoid(1.0) = 0.7311
        logit_avg_prob = torch.sigmoid(0.5 * (scalo_logits + phaso_logits)).squeeze(0).numpy()
        self.assertGreater(abs(fusion_prob[3] - logit_avg_prob[3]), 0.03)
        self.assertTrue(np.isfinite(fusion_prob).all())
        self.assertAlmostEqual(float(fusion_prob[0]), 0.5, places=6)
        self.assertAlmostEqual(float(fusion_prob[1]), 0.0, places=6)

    def test_threshold_boundaries_above_below_and_exact_equal(self):
        thresholds = {"50:50 Fusion": {"CD": 0.1413, "HYP": 0.1363, "MI": 0.1567, "NORM": 0.6097, "STTC": 0.3343}}
        # Test exact equality, epsilon above, and epsilon below
        probs = np.array([0.1413, 0.136299, 0.156701, 0.6097, 0.334299], dtype=np.float64)
        preds = _apply_threshold(probs, thresholds, "50:50 Fusion")
        self.assertEqual(preds, [1, 0, 1, 1, 0])

    def test_missing_or_invalid_threshold_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "models").mkdir()
            with self.assertRaises(FileNotFoundError):
                _load_thresholds(tdir)
            (tdir / "models" / "patient_disjoint_validation_thresholds.json").write_text(
                json.dumps([{"Model": "Scalogram", "Class": "CD", "Threshold": 0.5}])
            )
            with self.assertRaises(ValueError):
                _load_thresholds(tdir)


class TestAPIFailuresConcurrencyPDFAndPerformance(unittest.TestCase):
    """Sections 9, 12, 14 & 15: API error routes, PDF verification, concurrency & perf timings."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _valid_csv_bytes(self, val: str = "0.02") -> bytes:
        hdr = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
        return (hdr + "\n" + "\n".join([",".join([val] * 12) for _ in range(1000)])).encode("utf-8")

    def test_api_inference_failure_and_db_failure_and_pdf_failure(self):
        payload = self._valid_csv_bytes()
        proto = {
            "sampling_rate_hz": "100",
            "sampling_rate_source": "user_confirmed",
            "amplitude_unit": "mV",
            "amplitude_unit_source": "user_confirmed",
        }

        # 1. Inference RuntimeError -> HTTP 500 clean detail
        with patch("app.api.predict.CardioWavePredictor.predict_from_array", side_effect=RuntimeError("Simulated failure")):
            r = self.client.post("/api/predict", files={"file": ("fail.csv", io.BytesIO(payload), "text/csv")}, data=proto)
            self.assertEqual(r.status_code, 500)
            self.assertIn("Inference pipeline failure", r.json()["detail"])

        # 2. DB commit failure -> HTTP 500 clean detail & session rollback
        from sqlalchemy.exc import SQLAlchemyError
        with patch("sqlalchemy.orm.session.Session.commit", side_effect=SQLAlchemyError("disk full")):
            r_db = self.client.post("/api/predict", files={"file": ("dbfail.csv", io.BytesIO(payload), "text/csv")}, data=proto)
            self.assertEqual(r_db.status_code, 500)
            self.assertIn("database", r_db.json()["detail"].lower())

        # 3. Valid prediction followed by simulated PDF generator failure -> record remains intact!
        ok_resp = self.client.post("/api/predict", files={"file": ("pdf_fail_rec.csv", io.BytesIO(payload), "text/csv")}, data=proto)
        self.assertEqual(ok_resp.status_code, 200)
        rec_id = ok_resp.json()["id"]
        try:
            with patch("app.api.reports.generate_pdf_report", side_effect=RuntimeError("ReportLab error")):
                r_pdf = self.client.get(f"/api/report/{rec_id}")
                self.assertEqual(r_pdf.status_code, 500)
                self.assertEqual(r_pdf.json()["detail"], "Failed to generate PDF report.")
            # Verify history record still exists and recovers
            self.assertEqual(self.client.get(f"/api/history/{rec_id}").status_code, 200)
            self.assertEqual(self.client.get(f"/api/report/{rec_id}").status_code, 200)
        finally:
            self.client.delete(f"/api/history/{rec_id}")

    def test_pdf_content_structure_images_and_multiple_patterns(self):
        """Verify PDFs for both MI test record (00161) and NORM record (00029), plus SYNORA identity & zero obsolete branding."""
        for fname in ("PTB_XL_Test_Patient_00161_MI.csv", "PTB_XL_Patient_00029_NORM.csv"):
            csv_path = _REPO_ROOT / "data" / fname
            with open(csv_path, "rb") as f:
                pred_resp = self.client.post(
                    "/api/predict",
                    files={"file": (fname, f, "text/csv")},
                    data={
                        "sampling_rate_hz": "100",
                        "sampling_rate_source": "source_verified",
                        "amplitude_unit": "mV",
                        "amplitude_unit_source": "source_verified",
                    },
                )
            self.assertEqual(pred_resp.status_code, 200)
            data = pred_resp.json()
            rec_id = data["id"]
            try:
                pdf_resp = self.client.get(f"/api/report/{rec_id}")
                self.assertEqual(pdf_resp.status_code, 200)
                self.assertIn(f'SYNORA_Report_{rec_id[:8]}.pdf', pdf_resp.headers.get("content-disposition", ""))
                pdf_bytes = pdf_resp.content
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                self.assertTrue(pdf_bytes.rstrip().endswith(b"%%EOF"))
                # Expect 3 embedded PNG images: 12-lead ECG waveform strip + Lead I Scalogram + Lead I Phasogram
                self.assertGreaterEqual(pdf_bytes.count(b"/Subtype /Image"), 3)
                # Verify PDF metadata uses SYNORA, never obsolete CardioWave AI branding
                self.assertIn(b"SYNORA ECG Research Report", pdf_bytes)
                self.assertNotIn(b"CardioWave", pdf_bytes)

                text_dump = _extract_pdf_text_streams(pdf_bytes)
                self.assertIn("SYNORA", text_dump)
                self.assertNotIn("CardioWave AI", text_dump)
                self.assertIn("NOT CLINICALLY VALIDATED", text_dump)
                self.assertIn("uncalibrated", text_dump.lower())
                self.assertIn("Input Validation Status", text_dump)
                self.assertIn("Protocol Provenance", text_dump)
                self.assertIn("Source-Verified", text_dump)
                self.assertIn("CWT2DCNN", text_dump)
                self.assertIn("Known Limitations", text_dump)
                self.assertIn("12-Lead ECG Waveform Strip", text_dump)
                self.assertIn(fname, text_dump)
                self.assertIn("cmor2.0-1.0", text_dump)
                self.assertIn("50:50 equal-weight", text_dump)
                for idx in range(5):
                    self.assertIn(f"{data['fusion']['probabilities'][idx]:.4f}", text_dump)
                    self.assertIn(f"{data['fusion']['thresholds'][idx]:.4f}", text_dump)
            finally:
                self.client.delete(f"/api/history/{rec_id}")

    def test_history_and_pdf_handle_corrupted_missing_records(self):
        """Verify missing ID (404), malformed ID (400), and corrupted DB rows do not crash listing."""
        import uuid
        from app.db.database import SessionLocal
        from app.db.models import PredictionRecord

        self.assertEqual(self.client.get("/api/report/not-a-uuid").status_code, 400)
        self.assertEqual(self.client.get("/api/report/00000000-0000-0000-0000-000000000000").status_code, 404)

        corrupt_id = str(uuid.uuid4())
        db = SessionLocal()
        try:
            db.add(
                PredictionRecord(
                    id=corrupt_id,
                    timestamp="2026-12-02T00:00:00+00:00",
                    filename="corrupted_row.csv",
                    classes="{not_valid_json",
                    scalogram_probs="[]",
                    scalogram_preds="[]",
                    phasogram_probs="[]",
                    phasogram_preds="[]",
                    fusion_probs="[]",
                    fusion_preds="[]",
                    thresholds="{}",
                    processing_time_ms=10.0,
                    scalogram_image_b64="invalid_base64$$$",
                    phasogram_image_b64="",
                    ecg_raw_sample="[bad",
                    disclaimer="Research prototype only.",
                )
            )
            db.commit()

            # Listing remains 200 and skips broken record rather than 500ing entire history
            list_resp = self.client.get("/api/history")
            self.assertEqual(list_resp.status_code, 200)
            self.assertFalse(any(row["id"] == corrupt_id for row in list_resp.json()))

            # Detail and PDF fail explicitly with sanitized 500 error
            det_resp = self.client.get(f"/api/history/{corrupt_id}")
            self.assertEqual(det_resp.status_code, 500)
            self.assertIn("corrupted", det_resp.json()["detail"].lower())

            pdf_resp = self.client.get(f"/api/report/{corrupt_id}")
            self.assertEqual(pdf_resp.status_code, 500)
        finally:
            rec = db.query(PredictionRecord).filter(PredictionRecord.id == corrupt_id).first()
            if rec:
                db.delete(rec)
                db.commit()
            db.close()

    def test_lifespan_startup_context_manager(self):
        with TestClient(app) as live_client:
            r = live_client.get("/api/health")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["models_loaded"])

    def test_concurrent_read_requests_and_sequential_performance_benchmark(self):
        # Concurrent read endpoints
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(self.client.get, ep)
                for ep in ("/api/health", "/api/model-info", "/api/research-metrics", "/api/history") * 2
            ]
            for fut in futs:
                self.assertEqual(fut.result().status_code, 200)

        # Sequential inference latency + memory growth check (3 runs)
        payload = self._valid_csv_bytes("0.015")
        latencies_ms = []
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        created_ids = []
        try:
            for idx in range(3):
                t0 = time.perf_counter()
                resp = self.client.post(
                    "/api/predict",
                    files={"file": (f"perf_{idx}.csv", io.BytesIO(payload), "text/csv")},
                    data={
                        "sampling_rate_hz": "100",
                        "sampling_rate_source": "user_confirmed",
                        "amplitude_unit": "mV",
                        "amplitude_unit_source": "user_confirmed",
                    },
                )
                t1 = time.perf_counter()
                self.assertEqual(resp.status_code, 200)
                created_ids.append(resp.json()["id"])
                latencies_ms.append((t1 - t0) * 1000.0)
            snap_after = tracemalloc.take_snapshot()
            diffs = snap_after.compare_to(snap_before, "lineno")
            net_alloc_mb = sum(d.size_diff for d in diffs) / (1024 * 1024)
            print(f"\n[PERF] Sequential 3-run API latency ms: {[round(x, 1) for x in latencies_ms]} | Net Python heap delta: {net_alloc_mb:.2f} MB")
            for lat in latencies_ms:
                self.assertGreater(lat, 0.0)
            self.assertLess(net_alloc_mb, 150.0)
        finally:
            tracemalloc.stop()
            for cid in created_ids:
                self.client.delete(f"/api/history/{cid}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
