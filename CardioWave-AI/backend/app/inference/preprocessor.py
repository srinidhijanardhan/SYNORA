"""
preprocessor.py — ML Engineer (Agent 2)
=========================================
Wraps the original CWTGenerator from generate_cwt.py.

Confirmed facts from load_and_standardize.py + Phase 5 metadata:
─────────────────────────────────────────────────────────────────
  Raw ECG signal from wfdb.rdsamp:
    - Shape:          (1000, 12)  → 10 seconds at 100 Hz
    - Units:          millivolts (mV) — standard PTB-XL convention
    - Lead ordering:  I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
                      (PTB-XL standard 12-lead order from wfdb.rdsamp)
    - dtype:          float64

  Phase 5 StandardScaler (PER-LEAD, 12 features):
    - Fit on 348 patient-disjoint training records
    - Fitted on raw mV values per-lead independently
    - Transforms: (1000, 12) → z-score each column separately

  Old smoke-test scaler (GLOBAL, 1 feature) — DO NOT USE.

  After standardization:
    - ecg_12lead shape: (1000, 12)  [float32 recommended for CWT]
    - dtype: float64 from scaler → cast to float32 for CWT

  CWTGenerator.process_12_lead_ecg(ecg_12_lead):
    - Auto-transposes if shape[0] != 12
    - So (1000, 12) is accepted and transposed to (12, 1000) internally
    - Returns: scalogram (12, 224, 224), phasogram (12, 224, 224)

  For inference:
    - Model input: torch.Tensor (1, 12, 224, 224)   [batch of 1]
"""

import sys
import pickle
import warnings
import logging
import io
import base64
from pathlib import Path
from typing import Tuple

import numpy as np

# Suppress sklearn version warning (scaler saved on 1.6.1, venv has 1.9.1)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def _find_repo_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / "models.py").exists():
            return candidate
    raise RuntimeError(f"Cannot find repo root from {Path(__file__).resolve()}")

_REPO_ROOT = _find_repo_root()
_TRANSFER  = _REPO_ROOT / "CardioWave_Phase5_Transfer"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from generate_cwt import CWTGenerator  # noqa: E402 — original research file

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (confirmed from Phase 5 metadata.pkl)
# ---------------------------------------------------------------------------
SAMPLING_RATE      = 100       # Hz
SIGNAL_LENGTH      = 1000      # samples (10 seconds)
NUM_LEADS          = 12
IMAGE_SIZE         = 224       # pixels — CWT output per lead
WAVELET            = "cmor2.0-1.0"
N_SCALES           = 128
FREQ_MIN           = 0.5       # Hz
FREQ_MAX           = 40.0      # Hz

# Standard PTB-XL 12-lead ordering from wfdb.rdsamp
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]


class ECGPreprocessor:
    """
    Applies Phase 5 patient-disjoint preprocessing:
      1. Validate raw ECG shape and dtype
      2. Apply per-lead StandardScaler (from Phase 5 training)
      3. Generate scalograms and phasograms via original CWTGenerator
      4. Return tensors ready for CWT2DCNN inference
    """

    def __init__(self, transfer_dir: Path = _TRANSFER):
        self._scaler     = self._load_scaler(transfer_dir)
        self._cwt_gen    = CWTGenerator(
            sampling_rate = SAMPLING_RATE,
            image_size    = IMAGE_SIZE,
            wavelet       = WAVELET,
        )
        logger.info("ECGPreprocessor ready.")

    # ------------------------------------------------------------------
    # Loader helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _load_scaler(transfer_dir: Path):
        path = transfer_dir / "preprocessing" / "scaler.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Scaler not found: {path}")
        with open(path, "rb") as f:
            scaler = pickle.load(f)

        # Validate it is the Phase 5 per-lead scaler
        n_feat = getattr(scaler, "n_features_in_", len(scaler.mean_))
        if n_feat != NUM_LEADS:
            raise ValueError(
                f"Scaler has {n_feat} features; expected {NUM_LEADS}. "
                f"Are you using the old global scaler instead of Phase 5 per-lead scaler?"
            )
        logger.info(f"Loaded Phase 5 StandardScaler — {n_feat} features (per-lead)")
        return scaler

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate_ecg(self, ecg: np.ndarray) -> np.ndarray:
        """
        Validate and normalize ECG array shape to (1000, 12).

        Accepts:
          - (1000, 12)  standard
          - (12, 1000)  transposed — will be corrected

        Raises:
          - ValueError for wrong shape, wrong lead count, non-numeric
        """
        if not isinstance(ecg, np.ndarray):
            ecg = np.array(ecg, dtype=np.float64)

        if ecg.ndim != 2:
            raise ValueError(f"ECG must be 2D, got shape {ecg.shape}")

        # Accept (1000, 12) or (12, 1000)
        if ecg.shape == (NUM_LEADS, SIGNAL_LENGTH):
            ecg = ecg.T  # → (1000, 12)
        elif ecg.shape != (SIGNAL_LENGTH, NUM_LEADS):
            raise ValueError(
                f"ECG shape must be ({SIGNAL_LENGTH}, {NUM_LEADS}) or "
                f"({NUM_LEADS}, {SIGNAL_LENGTH}), got {ecg.shape}"
            )

        if not np.isfinite(ecg).all():
            n_bad = (~np.isfinite(ecg)).sum()
            raise ValueError(f"ECG contains {n_bad} non-finite values (NaN/Inf)")

        return ecg.astype(np.float64)

    # ------------------------------------------------------------------
    # Standardization
    # ------------------------------------------------------------------
    def standardize(self, ecg: np.ndarray) -> np.ndarray:
        """
        Apply Phase 5 per-lead StandardScaler.

        Input:  (1000, 12) raw mV
        Output: (1000, 12) z-scored per-lead, float32
        """
        # scaler.transform expects (n_samples, n_features)
        # Our ecg is (1000, 12) which is exactly (time_steps, leads)
        standardized = self._scaler.transform(ecg)  # (1000, 12) → (1000, 12)
        return standardized.astype(np.float32)

    # ------------------------------------------------------------------
    # CWT generation
    # ------------------------------------------------------------------
    def generate_wavelets(
        self,
        ecg_standardized: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run original CWTGenerator on a standardized (1000, 12) signal.

        Returns:
          scalogram: (12, 224, 224) float32
          phasogram: (12, 224, 224) float32
        """
        # CWTGenerator.process_12_lead_ecg auto-transposes (1000,12) → (12,1000)
        scalogram, phasogram = self._cwt_gen.process_12_lead_ecg(ecg_standardized)

        assert scalogram.shape == (NUM_LEADS, IMAGE_SIZE, IMAGE_SIZE), (
            f"Unexpected scalogram shape: {scalogram.shape}"
        )
        assert phasogram.shape == (NUM_LEADS, IMAGE_SIZE, IMAGE_SIZE), (
            f"Unexpected phasogram shape: {phasogram.shape}"
        )

        return scalogram, phasogram

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------
    def preprocess(
        self,
        ecg_raw: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full Phase 5 preprocessing pipeline.

        Input:
          ecg_raw: (1000, 12) or (12, 1000) raw mV values

        Returns:
          ecg_std:   (1000, 12) float32 — standardized signal
          scalogram: (12, 224, 224) float32
          phasogram: (12, 224, 224) float32
        """
        ecg_validated  = self.validate_ecg(ecg_raw)
        ecg_std        = self.standardize(ecg_validated)
        scalogram, phasogram = self.generate_wavelets(ecg_std)
        return ecg_std, scalogram, phasogram

    # ------------------------------------------------------------------
    # CSV loading
    # ------------------------------------------------------------------
    def load_ecg_from_csv(self, csv_path: str) -> np.ndarray:
        """
        Load ECG from CSV file.

        Expected format: 12 columns (one per lead), 1000 rows (time steps).
        Columns may optionally have header names.
        Units: millivolts (mV) as produced by wfdb / PTB-XL dataset.

        The CSV must NOT be arbitrary — it must match PTB-XL conventions:
          - Exactly 12 columns
          - Exactly 1000 rows of signal data
          - Numeric values only (no metadata columns)
        """
        import csv
        import pandas as pd

        raw_bytes = Path(csv_path).read_bytes()
        if len(raw_bytes) == 0:
            raise ValueError("CSV file is empty.")
        if b"\x00" in raw_bytes:
            raise ValueError("CSV contains binary null bytes.")
        text = raw_bytes.decode("utf-8-sig")
        trimmed = text.rstrip("\r\n")
        if not trimmed.strip():
            raise ValueError("CSV file contains no data rows.")
        raw_lines = trimmed.splitlines()
        if any(line.strip() == "" for line in raw_lines):
            raise ValueError("CSV contains blank rows.")

        first_line = raw_lines[0]
        delim = "\t" if "\t" in first_line else (";" if ";" in first_line else ",")
        tokens = [t.strip().strip('"').strip("'").strip() for t in next(csv.reader([first_line], delimiter=delim))]

        def _is_float(tok: str) -> bool:
            if tok == "":
                return False
            try:
                float(tok)
                return True
            except ValueError:
                return False

        has_header = bool(tokens) and all(not _is_float(t) for t in tokens)
        if has_header and len(tokens) == NUM_LEADS:
            expected_lower = [name.lower() for name in LEAD_NAMES]
            generic_lower = [f"lead_{i}" for i in range(NUM_LEADS)]
            lower_tokens = [t.lower() for t in tokens]
            if len(set(lower_tokens)) != len(lower_tokens):
                raise ValueError(f"CSV header contains duplicate lead columns: {tokens}")
            if lower_tokens not in (expected_lower, generic_lower):
                raise ValueError(
                    f"CSV lead order {tokens} does not match expected PTB-XL order {LEAD_NAMES}."
                )

        df = (
            pd.read_csv(io.StringIO(trimmed), sep=delim, skip_blank_lines=False, on_bad_lines="error")
            if has_header
            else pd.read_csv(io.StringIO(trimmed), sep=delim, header=None, skip_blank_lines=False, on_bad_lines="error")
        )

        if df.shape[1] != NUM_LEADS:
            raise ValueError(
                f"CSV must have exactly {NUM_LEADS} columns (one per lead). "
                f"Got {df.shape[1]} columns. "
                f"This system only accepts PTB-XL format ECG CSV files."
            )

        if df.shape[0] != SIGNAL_LENGTH:
            raise ValueError(
                f"CSV must have exactly {SIGNAL_LENGTH} rows (1000 time steps at 100 Hz). "
                f"Got {df.shape[0]} rows. "
                f"This system only accepts 10-second 100Hz ECG recordings."
            )

        try:
            ecg = df.to_numpy(dtype=np.float32)
        except (ValueError, TypeError) as e:
            raise ValueError(f"CSV contains non-numeric values: {e}")

        if not np.isfinite(ecg).all():
            raise ValueError("CSV contains non-finite values (NaN or Infinite).")

        return ecg.astype(np.float64)  # (1000, 12)

    # ------------------------------------------------------------------
    # Visualization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def wavelet_to_base64_png(
        wavelet_2d: np.ndarray,
        lead_idx: int = 0,
        cmap: str = "viridis",
    ) -> str:
        """
        Convert one lead of a wavelet array to a base64-encoded PNG.

        Args:
          wavelet_2d: (12, 224, 224) or (224, 224)
          lead_idx:   which lead to render (0 = Lead I)
          cmap:       matplotlib colormap name

        Returns:
          base64 string (no data: prefix)
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if wavelet_2d.ndim == 3:
            img = wavelet_2d[lead_idx]   # (224, 224)
        else:
            img = wavelet_2d

        fig, ax = plt.subplots(figsize=(4, 4), dpi=56)
        ax.imshow(img, aspect="auto", origin="lower", cmap=cmap)
        ax.axis("off")
        fig.tight_layout(pad=0)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    @staticmethod
    def ecg_to_base64_png(ecg_std: np.ndarray) -> str:
        """
        Render a 12-lead ECG strip as base64 PNG for API responses.
        ecg_std: (1000, 12) standardized signal.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(12, 1, figsize=(10, 8), sharex=True)
        for i, (ax, name) in enumerate(zip(axes, LEAD_NAMES)):
            ax.plot(ecg_std[:, i], linewidth=0.5, color="#1e90ff")
            ax.set_ylabel(name, fontsize=6, rotation=0, labelpad=20)
            ax.tick_params(labelsize=5)
            ax.set_xlim(0, SIGNAL_LENGTH)
        axes[-1].set_xlabel("Samples (100 Hz)", fontsize=7)
        fig.suptitle("12-Lead ECG (standardized)", fontsize=8)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
