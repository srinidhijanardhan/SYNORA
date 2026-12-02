"""
predictor.py — ML Engineer (Agent 2)
======================================
Core inference pipeline: preprocessing → model → sigmoid → fusion → thresholds.

Fusion method confirmed from patient_disjoint_fusion_results.json:
  "method": "fixed_equal_weight_probability_average"
  "weights": {"scalograms": 0.5, "phasograms": 0.5}

This module is the ONLY entry point for inference.
Backend Engineer (Agent 3): import CardioWavePredictor from this module only.
Do NOT bypass this module or apply sigmoid elsewhere.
"""

import json
import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .model_loader import LoadedModels, load_models, CLASSES
from .preprocessor import ECGPreprocessor

def _find_repo_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / "models.py").exists():
            return candidate
    raise RuntimeError(f"Cannot find repo root from {Path(__file__).resolve()}")

_TRANSFER = _find_repo_root() / "CardioWave_Phase5_Transfer"

logger = logging.getLogger(__name__)


# Threshold loading
# ---------------------------------------------------------------------------

def _load_thresholds(transfer_dir: Path) -> dict:
    """
    Load per-class, per-model thresholds from patient_disjoint_validation_thresholds.json.

    Returns dict structure:
      {
        "Scalogram":  {"CD": 0.033, "HYP": 0.121, "MI": 0.233, "NORM": 0.322, "STTC": 0.411},
        "Phasogram":  {"CD": 0.182, "HYP": 0.150, "MI": 0.217, "NORM": 0.504, "STTC": 0.575},
        "50:50 Fusion": {"CD": 0.141, ...},
      }
    """
    path = transfer_dir / "models" / "patient_disjoint_validation_thresholds.json"
    if not path.exists():
        raise FileNotFoundError(f"Thresholds file not found: {path}")

    with open(path, "r") as f:
        raw = json.load(f)

    thresholds: dict[str, dict[str, float]] = {}
    for entry in raw:
        model = entry["Model"]
        cls   = entry["Class"]
        thresh = entry["Threshold"]
        thresholds.setdefault(model, {})[cls] = thresh

    expected_models = {"Scalogram", "Phasogram", "50:50 Fusion"}
    missing = expected_models - set(thresholds.keys())
    if missing:
        raise ValueError(f"Thresholds file missing entries for: {missing}")

    return thresholds


def _apply_threshold(probs: np.ndarray, thresholds_dict: dict, model_key: str) -> list[int]:
    """
    Apply per-class thresholds to probability array.

    Args:
        probs:           (5,) float array of sigmoid probabilities
        thresholds_dict: loaded threshold dict
        model_key:       one of "Scalogram", "Phasogram", "50:50 Fusion"

    Returns:
        list of binary predictions (0/1) in CLASSES order
    """
    thresh_map = thresholds_dict[model_key]
    return [
        int(probs[i] >= thresh_map[cls])
        for i, cls in enumerate(CLASSES)
    ]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PredictionResult:
    """
    Complete inference result for one ECG record.
    This is the public interface consumed by Agent 3 (Backend Engineer).
    """
    # Probabilities: sigmoid(logits), 0.0–1.0, per class
    scalogram_probs:  list[float]
    phasogram_probs:  list[float]
    fusion_probs:     list[float]   # 0.5 * scalo + 0.5 * phaso

    # Binary predictions: thresholded
    scalogram_preds:  list[int]
    phasogram_preds:  list[int]
    fusion_preds:     list[int]

    # Threshold values used (for reporting transparency)
    scalogram_thresholds: list[float]
    phasogram_thresholds: list[float]
    fusion_thresholds:    list[float]

    # Metadata
    classes:              list[str]    # always CLASSES
    processing_time_ms:   float

    # Base64 PNG images for API response
    scalogram_image_b64:  str          # lead 0 (Lead I) scalogram
    phasogram_image_b64:  str          # lead 0 (Lead I) phasogram
    ecg_image_b64:        str          # 12-lead ECG strip

    # Disclaimer — must be shown on every output
    disclaimer: str = (
        "⚠ Research prototype only. Not clinically validated. "
        "Do not use for medical diagnosis."
    )


# ---------------------------------------------------------------------------
# Main predictor class
# ---------------------------------------------------------------------------

class CardioWavePredictor:
    """
    Single-ECG inference using Phase 5 CWT2DCNN models.

    Usage (Backend Engineer / Agent 3):
        predictor = CardioWavePredictor()
        result = predictor.predict_from_csv("path/to/ecg.csv")
        result = predictor.predict_from_array(ecg_np_array)
    """

    def __init__(
        self,
        transfer_dir: Path = _TRANSFER,
        device: Optional[torch.device] = None,
    ):
        logger.info("Initializing CardioWavePredictor...")
        self._transfer_dir = transfer_dir
        self._models      = load_models(transfer_dir=transfer_dir, device=device)
        self._preprocessor = ECGPreprocessor(transfer_dir=transfer_dir)
        self._thresholds  = _load_thresholds(transfer_dir)
        self._metadata    = self._load_metadata(transfer_dir)
        self._device      = self._models.device
        logger.info(f"CardioWavePredictor ready on {self._device}")

    @staticmethod
    def _load_metadata(transfer_dir: Path) -> dict:
        meta_path = transfer_dir / "preprocessing" / "metadata.pkl"
        with open(meta_path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict_from_csv(self, csv_path: str) -> PredictionResult:
        """
        Load ECG from CSV and run full inference.
        CSV must be PTB-XL format: 1000 rows × 12 columns (mV, 100 Hz).
        """
        ecg_raw = self._preprocessor.load_ecg_from_csv(csv_path)
        return self._run_inference(ecg_raw)

    def predict_from_array(self, ecg_raw: np.ndarray) -> PredictionResult:
        """
        Run inference on a raw ECG array.
        ecg_raw: (1000, 12) float, millivolts, 100 Hz, PTB-XL lead order.
        """
        return self._run_inference(ecg_raw)

    # ------------------------------------------------------------------
    # Internal inference pipeline
    # ------------------------------------------------------------------

    def _run_inference(self, ecg_raw: np.ndarray) -> PredictionResult:
        t_start = time.perf_counter()

        # 1. Preprocess: validate → standardize → CWT
        ecg_std, scalogram, phasogram = self._preprocessor.preprocess(ecg_raw)
        logger.info(
            f"Preprocessing done. "
            f"scalogram={scalogram.shape}, phasogram={phasogram.shape}"
        )

        # 2. Convert to tensors: (1, 12, 224, 224)
        scalo_tensor = torch.from_numpy(scalogram).unsqueeze(0).to(self._device)
        phaso_tensor = torch.from_numpy(phasogram).unsqueeze(0).to(self._device)

        # 3. Forward pass — no gradient
        with torch.no_grad():
            scalo_logits = self._models.scalogram_model(scalo_tensor)  # (1, 5)
            phaso_logits = self._models.phasogram_model(phaso_tensor)  # (1, 5)

        expected_shape = (1, len(CLASSES))
        if scalo_logits.shape != expected_shape or phaso_logits.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected model output dimensions: scalogram={tuple(scalo_logits.shape)}, "
                f"phasogram={tuple(phaso_logits.shape)}, expected={expected_shape}"
            )
        if not (torch.isfinite(scalo_logits).all() and torch.isfinite(phaso_logits).all()):
            raise RuntimeError("Model inference produced non-finite (NaN/Inf) logits.")

        # 4. Sigmoid → probabilities
        scalo_probs_t = torch.sigmoid(scalo_logits).squeeze(0).cpu()   # (5,)
        phaso_probs_t = torch.sigmoid(phaso_logits).squeeze(0).cpu()   # (5,)

        scalo_probs = scalo_probs_t.numpy().tolist()
        phaso_probs = phaso_probs_t.numpy().tolist()

        # 5. Fusion: exact 50:50 probability average
        fusion_probs_np = 0.5 * scalo_probs_t.numpy() + 0.5 * phaso_probs_t.numpy()
        fusion_probs = fusion_probs_np.tolist()

        # 6. Apply per-class thresholds
        scalo_preds  = _apply_threshold(
            np.array(scalo_probs),  self._thresholds, "Scalogram"
        )
        phaso_preds  = _apply_threshold(
            np.array(phaso_probs),  self._thresholds, "Phasogram"
        )
        fusion_preds = _apply_threshold(
            fusion_probs_np,         self._thresholds, "50:50 Fusion"
        )

        # 7. Extract threshold lists in CLASSES order for transparency
        scalo_thresholds  = [self._thresholds["Scalogram"][c]    for c in CLASSES]
        phaso_thresholds  = [self._thresholds["Phasogram"][c]    for c in CLASSES]
        fusion_thresholds = [self._thresholds["50:50 Fusion"][c] for c in CLASSES]

        # 8. Generate visualization images
        scalo_img_b64 = self._preprocessor.wavelet_to_base64_png(
            scalogram, lead_idx=0, cmap="viridis"
        )
        phaso_img_b64 = self._preprocessor.wavelet_to_base64_png(
            phasogram, lead_idx=0, cmap="plasma"
        )
        ecg_img_b64 = self._preprocessor.ecg_to_base64_png(ecg_std)

        t_end = time.perf_counter()
        processing_ms = (t_end - t_start) * 1000.0

        logger.info(
            f"Inference complete in {processing_ms:.1f} ms | "
            f"Scalogram NORM prob: {scalo_probs[3]:.4f} | "
            f"Phasogram NORM prob: {phaso_probs[3]:.4f} | "
            f"Fusion NORM prob:    {fusion_probs[3]:.4f}"
        )

        return PredictionResult(
            scalogram_probs       = scalo_probs,
            phasogram_probs       = phaso_probs,
            fusion_probs          = fusion_probs,
            scalogram_preds       = scalo_preds,
            phasogram_preds       = phaso_preds,
            fusion_preds          = fusion_preds,
            scalogram_thresholds  = scalo_thresholds,
            phasogram_thresholds  = phaso_thresholds,
            fusion_thresholds     = fusion_thresholds,
            classes               = list(CLASSES),
            processing_time_ms    = processing_ms,
            scalogram_image_b64   = scalo_img_b64,
            phasogram_image_b64   = phaso_img_b64,
            ecg_image_b64         = ecg_img_b64,
        )

    # ------------------------------------------------------------------
    # Model metadata accessors (for /api/model-info endpoint)
    # ------------------------------------------------------------------

    def get_model_info(self) -> dict:
        """Return model architecture and training metadata from Phase 5 artifacts."""
        sm = self._models.scalogram_meta
        pm = self._models.phasogram_meta
        meta = self._metadata
        return {
            "architecture":    "CWT2DCNN",
            "num_parameters":  sm.param_count,
            "num_classes":     int(meta.get("num_classes", len(CLASSES))),
            "classes":         list(meta.get("classes", CLASSES)),
            "input_shape":     [12, 224, 224],
            "wavelet":         "cmor2.0-1.0",
            "scales":          128,
            "freq_range_hz":   [0.5, 40.0],
            "sampling_rate_hz": int(meta.get("sampling_rate", 100)),
            "signal_shape":    list(meta.get("signal_shape", [1000, 12])),
            "fusion_method":   "fixed_equal_weight_probability_average",
            "patient_disjoint": bool(meta.get("patient_disjoint", True)),
            "train_size":      int(meta["train_size"]),
            "val_size":        int(meta["val_size"]),
            "test_size":       int(meta["test_size"]),
            "device":          str(self._device),
            "checkpoints": {
                "scalogram": {
                    "file":       "scalograms_best.pt",
                    "best_epoch": sm.best_epoch,
                    "best_val_loss": sm.best_val_loss,
                    "seed":       sm.seed,
                },
                "phasogram": {
                    "file":       "phasograms_best.pt",
                    "best_epoch": pm.best_epoch,
                    "best_val_loss": pm.best_val_loss,
                    "seed":       pm.seed,
                },
            },
        }
