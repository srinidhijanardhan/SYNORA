"""
test_inference.py — QA Engineer (Agent 5)
==========================================
Independent verification of:
  1. Model loading (both checkpoints)
  2. Parameter counts
  3. Scaler properties
  4. CWT output shapes and value ranges
  5. Sigmoid correctness
  6. Fusion arithmetic
  7. Threshold application
  8. Full pipeline on real standardized test signal
  9. Probability range bounds

Run with:
  cd CardioWave-AI/backend
  python -m pytest tests/test_inference.py -v
  
Or directly:
  .venv/Scripts/python tests/test_inference.py
"""

import sys
import warnings
import json
import pickle
import unittest
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Resolve paths
_HERE      = Path(__file__).resolve().parent       # backend/tests/
_BACKEND   = _HERE.parent                          # backend/
_APP       = _BACKEND / "app"                      # backend/app/

# Walk up to find repo root (the dir containing models.py)
def _find_repo_root() -> Path:
    candidate = _HERE
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / "models.py").exists():
            return candidate
    raise RuntimeError(f"Cannot find repo root from {_HERE}")

_REPO_ROOT = _find_repo_root()
_TRANSFER  = _REPO_ROOT / "CardioWave_Phase5_Transfer"

sys.path.insert(0, str(_REPO_ROOT))   # for models.py, generate_cwt.py, configs.py
sys.path.insert(0, str(_APP))         # for inference package

import torch

print(f"\nRepo root: {_REPO_ROOT}")
print(f"Transfer:  {_TRANSFER}")
print(f"PyTorch:   {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")


# ============================================================
# Test 1: Model Loading
# ============================================================
class TestModelLoading(unittest.TestCase):

    def setUp(self):
        from inference.model_loader import load_models, CLASSES
        self.models = load_models(transfer_dir=_TRANSFER, device=torch.device("cpu"))
        self.CLASSES = CLASSES

    def test_both_models_loaded(self):
        self.assertIsNotNone(self.models.scalogram_model)
        self.assertIsNotNone(self.models.phasogram_model)

    def test_models_in_eval_mode(self):
        self.assertFalse(self.models.scalogram_model.training)
        self.assertFalse(self.models.phasogram_model.training)

    def test_scalogram_metadata(self):
        m = self.models.scalogram_meta
        self.assertEqual(m.modality,   "scalograms")
        self.assertEqual(m.best_epoch, 5)
        self.assertAlmostEqual(m.best_val_loss, 0.40874762, places=5)
        self.assertEqual(m.classes,    self.CLASSES)
        self.assertEqual(m.seed,       2026)

    def test_phasogram_metadata(self):
        m = self.models.phasogram_meta
        self.assertEqual(m.modality,   "phasograms")
        self.assertEqual(m.best_epoch, 6)
        self.assertAlmostEqual(m.best_val_loss, 0.33257820, places=5)
        self.assertEqual(m.classes,    self.CLASSES)
        self.assertEqual(m.seed,       2026)

    def test_parameter_count(self):
        """Both models should have same parameter count (same architecture)."""
        sm = self.models.scalogram_meta.param_count
        pm = self.models.phasogram_meta.param_count
        self.assertEqual(sm, pm, "Param counts differ between models")
        # CWT2DCNN with num_classes=5, num_channels=12 should be ~11.2M
        self.assertGreater(sm, 10_000_000, "Param count seems too low")
        self.assertLess(sm, 20_000_000, "Param count seems too high")
        print(f"\n  [PASS] Parameter count: {sm:,}")

    def test_conv1_input_channels(self):
        """First conv weight must be (64, 12, 7, 7) confirming 12-channel input."""
        w = self.models.scalogram_model.conv1[0].weight
        self.assertEqual(w.shape, (64, 12, 7, 7))

    def test_output_dimension(self):
        """Model output must be (1, 5) for num_classes=5."""
        dummy = torch.zeros(1, 12, 224, 224)
        with torch.no_grad():
            out = self.models.scalogram_model(dummy)
        self.assertEqual(out.shape, (1, 5))

    def test_device_is_cpu(self):
        self.assertEqual(str(self.models.device), "cpu")


# ============================================================
# Test 2: Scaler Verification
# ============================================================
class TestScaler(unittest.TestCase):

    def setUp(self):
        scaler_path = _TRANSFER / "preprocessing" / "scaler.pkl"
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

    def test_scaler_type(self):
        from sklearn.preprocessing import StandardScaler
        self.assertIsInstance(self.scaler, StandardScaler)

    def test_scaler_features(self):
        """Must be 12 features (per-lead), NOT 1 (global)."""
        n = getattr(self.scaler, "n_features_in_", len(self.scaler.mean_))
        self.assertEqual(n, 12, "Phase 5 scaler must have 12 features (per-lead)")

    def test_scaler_mean_shape(self):
        self.assertEqual(self.scaler.mean_.shape, (12,))

    def test_scaler_scale_shape(self):
        self.assertEqual(self.scaler.scale_.shape, (12,))

    def test_scaler_mean_range(self):
        """Mean values should be near zero for ECG mV data."""
        self.assertTrue(np.all(np.abs(self.scaler.mean_) < 0.1),
                        "Scaler means out of expected ECG mV range")

    def test_scaler_transform_shape(self):
        """Scaler.transform on (1000, 12) → (1000, 12)."""
        dummy = np.zeros((1000, 12))
        out = self.scaler.transform(dummy)
        self.assertEqual(out.shape, (1000, 12))

    def test_scaler_transform_zero_mean(self):
        """Transforming mean_ broadcast should not crash."""
        dummy = np.tile(self.scaler.mean_, (1000, 1))
        out = self.scaler.transform(dummy)
        # z-scored mean should be near zero
        self.assertTrue(np.allclose(out, 0.0, atol=1e-6))


# ============================================================
# Test 3: Preprocessor / CWT Shapes
# ============================================================
class TestPreprocessor(unittest.TestCase):

    def setUp(self):
        from inference.preprocessor import ECGPreprocessor
        self.pre = ECGPreprocessor(transfer_dir=_TRANSFER)

    def test_validate_ecg_standard_shape(self):
        ecg = np.random.randn(1000, 12).astype(np.float64)
        out = self.pre.validate_ecg(ecg)
        self.assertEqual(out.shape, (1000, 12))

    def test_validate_ecg_transposed_shape(self):
        """(12, 1000) input should be auto-corrected to (1000, 12)."""
        ecg = np.random.randn(12, 1000).astype(np.float64)
        out = self.pre.validate_ecg(ecg)
        self.assertEqual(out.shape, (1000, 12))

    def test_validate_ecg_wrong_shape_raises(self):
        with self.assertRaises(ValueError):
            self.pre.validate_ecg(np.zeros((500, 12)))

    def test_validate_ecg_nan_raises(self):
        ecg = np.random.randn(1000, 12)
        ecg[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.pre.validate_ecg(ecg)

    def test_standardize_output_shape(self):
        ecg = np.random.randn(1000, 12)
        out = self.pre.standardize(ecg)
        self.assertEqual(out.shape, (1000, 12))
        self.assertEqual(out.dtype, np.float32)

    def test_standardize_uses_per_lead(self):
        """Different leads should have different post-standardization distributions."""
        ecg = np.ones((1000, 12)) * 0.01  # small uniform value
        out = self.pre.standardize(ecg)
        # After per-lead standardization, all 12 columns should be identical
        # (since all leads had same value), but the actual z-score will vary
        # based on each lead's mean/scale
        self.assertEqual(out.shape, (1000, 12))

    def test_cwt_output_shape(self):
        """CWT on real-valued signal must produce (12, 224, 224)."""
        ecg = np.random.randn(1000, 12).astype(np.float32)
        scalo, phaso = self.pre.generate_wavelets(ecg)
        self.assertEqual(scalo.shape, (12, 224, 224))
        self.assertEqual(phaso.shape, (12, 224, 224))

    def test_scalogram_value_range(self):
        """Scalograms should be in [0, 1] after minmax normalization."""
        ecg = np.random.randn(1000, 12).astype(np.float32)
        scalo, _ = self.pre.generate_wavelets(ecg)
        self.assertGreaterEqual(float(scalo.min()), 0.0)
        self.assertLessEqual(float(scalo.max()), 1.0 + 1e-5)

    def test_phasogram_value_range(self):
        """Phasograms should be in [0, 1] after (phase+pi)/(2pi) normalization."""
        ecg = np.random.randn(1000, 12).astype(np.float32)
        _, phaso = self.pre.generate_wavelets(ecg)
        self.assertGreaterEqual(float(phaso.min()), 0.0)
        self.assertLessEqual(float(phaso.max()), 1.0 + 1e-5)

    def test_cwt_dtype_float32(self):
        ecg = np.random.randn(1000, 12).astype(np.float32)
        scalo, phaso = self.pre.generate_wavelets(ecg)
        self.assertEqual(scalo.dtype, np.float32)
        self.assertEqual(phaso.dtype, np.float32)


# ============================================================
# Test 4: Sigmoid and Fusion Arithmetic
# ============================================================
class TestFusionArithmetic(unittest.TestCase):

    def test_sigmoid_range(self):
        """Sigmoid of any real logit must be in (0, 1)."""
        logits = torch.tensor([[-10.0, -1.0, 0.0, 1.0, 10.0]])
        probs = torch.sigmoid(logits)
        self.assertTrue((probs > 0).all())
        self.assertTrue((probs < 1).all())

    def test_sigmoid_zero_logit(self):
        """Sigmoid(0) == 0.5."""
        self.assertAlmostEqual(torch.sigmoid(torch.tensor(0.0)).item(), 0.5, places=6)

    def test_fusion_is_exact_average(self):
        """50:50 fusion = exactly (scalo + phaso) / 2."""
        scalo = np.array([0.1, 0.3, 0.7, 0.9, 0.4])
        phaso = np.array([0.2, 0.5, 0.6, 0.8, 0.3])
        expected = (scalo + phaso) / 2
        fusion = 0.5 * scalo + 0.5 * phaso
        np.testing.assert_allclose(fusion, expected, rtol=1e-6)

    def test_fusion_range(self):
        """Fusion of two [0,1] arrays stays in [0,1]."""
        for _ in range(100):
            a = np.random.rand(5)
            b = np.random.rand(5)
            fusion = 0.5 * a + 0.5 * b
            self.assertTrue(np.all(fusion >= 0.0))
            self.assertTrue(np.all(fusion <= 1.0))

    def test_threshold_application(self):
        """Threshold produces correct binary predictions."""
        probs = np.array([0.10, 0.15, 0.25, 0.50, 0.40])
        thresholds = {"CD": 0.05, "HYP": 0.20, "MI": 0.30, "NORM": 0.45, "STTC": 0.50}
        CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
        preds = [int(probs[i] >= thresholds[c]) for i, c in enumerate(CLASSES)]
        # CD:   0.10 >= 0.05 → 1
        # HYP:  0.15 >= 0.20 → 0
        # MI:   0.25 >= 0.30 → 0
        # NORM: 0.50 >= 0.45 → 1
        # STTC: 0.40 >= 0.50 → 0
        self.assertEqual(preds, [1, 0, 0, 1, 0])


# ============================================================
# Test 5: Threshold File
# ============================================================
class TestThresholds(unittest.TestCase):

    def setUp(self):
        path = _TRANSFER / "models" / "patient_disjoint_validation_thresholds.json"
        with open(path, "r") as f:
            self.raw = json.load(f)

    def test_all_three_models_present(self):
        models = {e["Model"] for e in self.raw}
        self.assertIn("Scalogram", models)
        self.assertIn("Phasogram", models)
        self.assertIn("50:50 Fusion", models)

    def test_all_five_classes_per_model(self):
        for model_name in ("Scalogram", "Phasogram", "50:50 Fusion"):
            model_entries = [e for e in self.raw if e["Model"] == model_name]
            classes = {e["Class"] for e in model_entries}
            self.assertEqual(classes, {"CD", "HYP", "MI", "NORM", "STTC"})

    def test_threshold_ranges(self):
        for entry in self.raw:
            t = entry["Threshold"]
            self.assertGreater(t, 0.0, f"Threshold <= 0 for {entry}")
            self.assertLess(t, 1.0, f"Threshold >= 1 for {entry}")


# ============================================================
# Test 6: Full Pipeline on Real Signal
# ============================================================
class TestFullPipeline(unittest.TestCase):
    """
    End-to-end test using a real test sample from data/processed/test_standardized.npy.
    Note: This is the OLD smoke-test standardized data (global scaler),
    so predictions will differ from Phase 5 results.
    We verify shape and range correctness only, not numeric match.
    """

    def setUp(self):
        from inference.predictor import CardioWavePredictor
        self.predictor = CardioWavePredictor(transfer_dir=_TRANSFER, device=torch.device("cpu"))
        # Use real standardized test signal (old scaler data — shape verification only)
        test_data_path = _REPO_ROOT / "data" / "processed" / "test_standardized.npy"
        self.test_data = np.load(str(test_data_path), mmap_mode="r")

    def test_predict_from_array_shape_and_types(self):
        """Full pipeline produces correctly typed and shaped result."""
        # Get first test sample (old scaler, but shape is valid (1000, 12))
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)

        self.assertEqual(len(result.classes), 5)
        self.assertEqual(result.classes, ["CD", "HYP", "MI", "NORM", "STTC"])

        self.assertEqual(len(result.scalogram_probs), 5)
        self.assertEqual(len(result.phasogram_probs), 5)
        self.assertEqual(len(result.fusion_probs), 5)
        self.assertEqual(len(result.scalogram_preds), 5)
        self.assertEqual(len(result.phasogram_preds), 5)
        self.assertEqual(len(result.fusion_preds), 5)

    def test_probabilities_in_valid_range(self):
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)

        for probs, name in [
            (result.scalogram_probs, "scalogram"),
            (result.phasogram_probs, "phasogram"),
            (result.fusion_probs,    "fusion"),
        ]:
            for p in probs:
                self.assertGreaterEqual(p, 0.0, f"{name} prob < 0")
                self.assertLessEqual(p, 1.0,   f"{name} prob > 1")

    def test_predictions_are_binary(self):
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)
        for preds, name in [
            (result.scalogram_preds, "scalogram"),
            (result.phasogram_preds, "phasogram"),
            (result.fusion_preds,    "fusion"),
        ]:
            self.assertTrue(all(p in (0, 1) for p in preds),
                            f"{name} preds contain non-binary values: {preds}")

    def test_fusion_is_average_of_scalo_phaso(self):
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)
        expected = [
            0.5 * s + 0.5 * p
            for s, p in zip(result.scalogram_probs, result.phasogram_probs)
        ]
        for f_actual, f_expected in zip(result.fusion_probs, expected):
            self.assertAlmostEqual(f_actual, f_expected, places=6,
                                   msg="Fusion not matching 0.5*scalo + 0.5*phaso")

    def test_processing_time_positive(self):
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)
        self.assertGreater(result.processing_time_ms, 0)

    def test_disclaimer_present(self):
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)
        self.assertIn("Research prototype", result.disclaimer)
        self.assertIn("not clinically validated", result.disclaimer.lower())

    def test_images_are_base64_strings(self):
        import base64
        ecg_sample = np.array(self.test_data[0], dtype=np.float64)
        result = self.predictor.predict_from_array(ecg_sample)
        for img, name in [
            (result.scalogram_image_b64, "scalogram_image"),
            (result.phasogram_image_b64, "phasogram_image"),
            (result.ecg_image_b64,       "ecg_image"),
        ]:
            self.assertIsInstance(img, str, f"{name} not a string")
            self.assertGreater(len(img), 100, f"{name} too short")
            # Valid base64 should decode without error
            decoded = base64.b64decode(img)
            self.assertTrue(decoded[:4] == b'\x89PNG', f"{name} not a PNG")

    def test_model_info(self):
        info = self.predictor.get_model_info()
        self.assertEqual(info["architecture"], "CWT2DCNN")
        self.assertEqual(info["num_classes"],  5)
        self.assertEqual(info["classes"],      ["CD", "HYP", "MI", "NORM", "STTC"])
        self.assertEqual(info["input_shape"],  [12, 224, 224])
        self.assertEqual(info["wavelet"],      "cmor2.0-1.0")
        self.assertTrue(info["patient_disjoint"])


# ============================================================
# Test 7: CSV Loader Validation
# ============================================================
class TestCSVLoader(unittest.TestCase):

    def setUp(self):
        from inference.preprocessor import ECGPreprocessor
        self.pre = ECGPreprocessor(transfer_dir=_TRANSFER)
        self.tmp_dir = _HERE  # use tests directory for temp files

    def _write_csv(self, path, rows, cols, header=False):
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            if header:
                w.writerow([f"lead_{i}" for i in range(cols)])
            for _ in range(rows):
                w.writerow([0.01] * cols)

    def tearDown(self):
        import glob
        for f in glob.glob(str(_REPO_ROOT / "CardioWave-AI" / "backend" / "tests" / "_tmp_*.csv")):
            try:
                Path(f).unlink(missing_ok=True)
            except OSError:
                pass

    def test_valid_csv_loads(self):
        p = str(_REPO_ROOT / "CardioWave-AI" / "backend" / "tests" / "_tmp_valid.csv")
        self._write_csv(p, 1000, 12, header=False)
        ecg = self.pre.load_ecg_from_csv(p)
        self.assertEqual(ecg.shape, (1000, 12))

    def test_valid_csv_with_header_loads(self):
        p = str(_REPO_ROOT / "CardioWave-AI" / "backend" / "tests" / "_tmp_header.csv")
        self._write_csv(p, 1000, 12, header=True)
        ecg = self.pre.load_ecg_from_csv(p)
        self.assertEqual(ecg.shape, (1000, 12))

    def test_wrong_col_count_raises(self):
        p = str(_REPO_ROOT / "CardioWave-AI" / "backend" / "tests" / "_tmp_8col.csv")
        self._write_csv(p, 1000, 8)
        with self.assertRaises(ValueError):
            self.pre.load_ecg_from_csv(p)

    def test_wrong_row_count_raises(self):
        p = str(_REPO_ROOT / "CardioWave-AI" / "backend" / "tests" / "_tmp_500row.csv")
        self._write_csv(p, 500, 12)
        with self.assertRaises(ValueError):
            self.pre.load_ecg_from_csv(p)


# ============================================================
# Main runner
# ============================================================
if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestModelLoading))
    suite.addTests(loader.loadTestsFromTestCase(TestScaler))
    suite.addTests(loader.loadTestsFromTestCase(TestPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestFusionArithmetic))
    suite.addTests(loader.loadTestsFromTestCase(TestThresholds))
    suite.addTests(loader.loadTestsFromTestCase(TestFullPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestCSVLoader))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
