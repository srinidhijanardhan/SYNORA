"""
test_signal_numerical_regression.py — Sections 3, 4 & 5:
  - Signal dimensions (1000, 999, 1001, 0, short, long, 1D/3D, transposed, wrong channels, API no-silent-alter)
  - Numerical validation (finite, NaN, +Inf, -Inf, 1e6, 1e-12, constant, all-zero, clipped, overflow)
  - Preprocessing regression against frozen Phase 5 metadata.pkl & Phase 6 Track 2 Stage 2 logits/probs for record 00161_lr
"""

import io
import pickle
import sys
import unittest
from pathlib import Path

import numpy as np
import pywt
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

from app.inference.predictor import CardioWavePredictor  # noqa: E402
from app.inference.preprocessor import (  # noqa: E402
    ECGPreprocessor,
    FREQ_MAX,
    FREQ_MIN,
    IMAGE_SIZE,
    LEAD_NAMES,
    N_SCALES,
    NUM_LEADS,
    SAMPLING_RATE,
    SIGNAL_LENGTH,
    WAVELET,
)
from app.main import app  # noqa: E402


class TestSignalDimensionsAndNoSilentConversion(unittest.TestCase):
    """Section 3: Signal shape enforcement & no silent cropping/padding/resampling."""

    @classmethod
    def setUpClass(cls):
        cls.pre = ECGPreprocessor(transfer_dir=_TRANSFER)
        cls.client = TestClient(app)

    def test_exact_1000x12_accepted(self):
        arr = np.random.default_rng(1).normal(0, 0.2, size=(1000, 12))
        out = self.pre.validate_ecg(arr)
        self.assertEqual(out.shape, (1000, 12))

    def test_transposed_12x1000_explicitly_supported(self):
        arr = np.random.default_rng(2).normal(0, 0.2, size=(12, 1000))
        out = self.pre.validate_ecg(arr)
        self.assertEqual(out.shape, (1000, 12))
        np.testing.assert_allclose(out, arr.T)

    def test_invalid_lengths_rejected_without_crop_or_pad(self):
        for n_rows in (0, 1, 10, 999, 1001, 2500):
            with self.assertRaises(ValueError):
                self.pre.validate_ecg(np.zeros((n_rows, 12)))

            # API level: verify 999 and 1001 rows are rejected (not silently cropped/padded)
            if n_rows in (999, 1001, 10):
                header = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
                csv_bytes = (header + "\n" + "\n".join([",".join(["0.01"] * 12) for _ in range(n_rows)])).encode("utf-8")
                resp = self.client.post("/api/predict", files={"file": (f"len_{n_rows}.csv", io.BytesIO(csv_bytes), "text/csv")})
                self.assertEqual(resp.status_code, 422, f"Row count {n_rows} should be rejected, got {resp.status_code}")

    def test_invalid_ndim_and_channel_counts_rejected(self):
        with self.assertRaises(ValueError):
            self.pre.validate_ecg(np.zeros((1000,)))
        with self.assertRaises(ValueError):
            self.pre.validate_ecg(np.zeros((1, 1000, 12)))
        for ch in (1, 6, 8, 11, 13):
            with self.assertRaises(ValueError):
                self.pre.validate_ecg(np.zeros((1000, ch)))

    def test_unsupported_sampling_rate_metadata_rejected_by_api(self):
        """A CSV carrying a sampling-rate metadata row or unsupported sample duration (e.g. 500 Hz 10s = 5000 rows) is rejected."""
        header = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
        csv_500hz = (header + "\n" + "\n".join([",".join(["0.01"] * 12) for _ in range(5000)])).encode("utf-8")
        resp = self.client.post("/api/predict", files={"file": ("500hz_5000rows.csv", io.BytesIO(csv_500hz), "text/csv")})
        self.assertEqual(resp.status_code, 422)


class TestNumericalValidationAndStability(unittest.TestCase):
    """Section 4: Non-finite values, constants, zeros, clipped, extremes, overflow risks."""

    @classmethod
    def setUpClass(cls):
        cls.pre = ECGPreprocessor(transfer_dir=_TRANSFER)

    def test_nan_posinf_neginf_rejected(self):
        for bad_val in (np.nan, np.inf, -np.inf):
            arr = np.zeros((1000, 12), dtype=np.float64)
            arr[500, 6] = bad_val
            with self.assertRaises(ValueError):
                self.pre.validate_ecg(arr)

    def test_all_zero_and_constant_and_flat_signals_do_not_crash(self):
        for fill in (0.0, 0.25, -0.5, 1e-12):
            sig = np.full((1000, 12), fill, dtype=np.float64)
            ecg_std, scalo, phaso = self.pre.preprocess(sig)
            self.assertEqual(ecg_std.shape, (1000, 12))
            self.assertEqual(ecg_std.dtype, np.float32)
            self.assertEqual(scalo.shape, (12, 224, 224))
            self.assertEqual(phaso.shape, (12, 224, 224))
            self.assertEqual(scalo.dtype, np.float32)
            self.assertEqual(phaso.dtype, np.float32)
            self.assertTrue(np.isfinite(ecg_std).all())
            self.assertTrue(np.isfinite(scalo).all())
            self.assertTrue(np.isfinite(phaso).all())
            self.assertGreaterEqual(float(scalo.min()), 0.0)
            self.assertLessEqual(float(scalo.max()), 1.0 + 1e-5)
            self.assertGreaterEqual(float(phaso.min()), 0.0)
            self.assertLessEqual(float(phaso.max()), 1.0 + 1e-5)

    def test_clipped_and_large_abnormal_signals_stay_finite(self):
        rng = np.random.default_rng(7)
        clipped = np.clip(rng.normal(0, 1.0, (1000, 12)), -0.3, 0.3)
        large = rng.normal(0, 1e6, (1000, 12))
        for sig in (clipped, large):
            ecg_std, scalo, phaso = self.pre.preprocess(sig)
            self.assertTrue(np.isfinite(ecg_std).all())
            self.assertTrue(np.isfinite(scalo).all())
            self.assertTrue(np.isfinite(phaso).all())
            self.assertGreaterEqual(float(scalo.min()), 0.0)
            self.assertLessEqual(float(scalo.max()), 1.0 + 1e-5)

    def test_float32_overflow_token_rejected_by_csv_api(self):
        client = TestClient(app)
        header = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
        rows = [",".join(["0.01"] * 12) for _ in range(999)] + [",".join(["0.01"] * 11 + ["1e45"])]
        csv_bytes = (header + "\n" + "\n".join(rows)).encode("utf-8")
        resp = client.post("/api/predict", files={"file": ("overflow.csv", io.BytesIO(csv_bytes), "text/csv")})
        self.assertEqual(resp.status_code, 422)
        self.assertIn("infinite", resp.json()["detail"].lower())


class TestPreprocessingAndResearchRegression(unittest.TestCase):
    """Section 5: Verify preprocessing matches frozen research CWT specs & Phase 5/6 fixture 00161_lr."""

    def test_cwt_configuration_matches_research_constants(self):
        pre = ECGPreprocessor(transfer_dir=_TRANSFER)
        self.assertEqual(SAMPLING_RATE, 100)
        self.assertEqual(SIGNAL_LENGTH, 1000)
        self.assertEqual(NUM_LEADS, 12)
        self.assertEqual(IMAGE_SIZE, 224)
        self.assertEqual(WAVELET, "cmor2.0-1.0")
        self.assertEqual(N_SCALES, 128)
        self.assertEqual(FREQ_MIN, 0.5)
        self.assertEqual(FREQ_MAX, 40.0)
        self.assertEqual(LEAD_NAMES, ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])

        expected_freqs = np.logspace(np.log10(0.5), np.log10(40.0), 128)
        expected_scales = (pywt.central_frequency("cmor2.0-1.0") * 100) / expected_freqs
        np.testing.assert_allclose(pre._cwt_gen.scales, expected_scales, rtol=1e-6)

    def test_scaler_matches_frozen_metadata_pkl(self):
        pre = ECGPreprocessor(transfer_dir=_TRANSFER)
        with open(_TRANSFER / "preprocessing" / "metadata.pkl", "rb") as f:
            meta = pickle.load(f)
        np.testing.assert_allclose(pre._scaler.mean_, meta["scaler_mean"], atol=1e-12)
        np.testing.assert_allclose(pre._scaler.scale_, meta["scaler_std"], atol=1e-12)

    def test_regression_against_phase6_stage2_continuous_scores_for_00161(self):
        """
        End-to-end regression fixture: feed real patient-disjoint test CSV (00161_lr)
        through CardioWavePredictor and assert exact agreement with Phase 6 Track 2 Stage 2
        continuous probabilities and tuned binary decisions saved in continuous_scores_71.npz.
        """
        csv_path = _REPO_ROOT / "data" / "PTB_XL_Test_Patient_00161_MI.csv"
        npz_path = _PROJECT_ROOT / "CardioWave_Phase6_Track2" / "outputs" / "continuous_scores_71.npz"
        self.assertTrue(csv_path.exists())
        self.assertTrue(npz_path.exists())

        predictor = CardioWavePredictor(transfer_dir=_TRANSFER)
        res = predictor.predict_from_csv(str(csv_path))

        npz = np.load(npz_path, allow_pickle=False)
        idx_161 = int(np.where(npz["ecg_ids"] == 161)[0][0])

        np.testing.assert_allclose(res.scalogram_probs, npz["scalogram_probs"][idx_161], atol=1e-4)
        np.testing.assert_allclose(res.phasogram_probs, npz["phasogram_probs"][idx_161], atol=1e-4)
        np.testing.assert_allclose(res.fusion_probs, npz["fusion_probs"][idx_161], atol=1e-4)
        self.assertEqual(res.scalogram_preds, npz["scalogram_preds_tuned"][idx_161].tolist())
        self.assertEqual(res.phasogram_preds, npz["phasogram_preds_tuned"][idx_161].tolist())
        self.assertEqual(res.fusion_preds, npz["fusion_preds_tuned"][idx_161].tolist())


if __name__ == "__main__":
    unittest.main(verbosity=2)
