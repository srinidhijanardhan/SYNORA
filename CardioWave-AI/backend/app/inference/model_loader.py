"""
model_loader.py — ML Engineer (Agent 2)
========================================
Loads CWT2DCNN checkpoints from CardioWave Phase 5 training.

Key facts confirmed by checkpoint inspection:
  - Checkpoint keys: model_state_dict, modality, best_epoch, best_val_loss, classes, seed
  - conv1.0.weight shape: [64, 12, 7, 7]  → confirms input_channels=12
  - 128 state_dict keys
  - Classes: ['CD', 'HYP', 'MI', 'NORM', 'STTC']

DO NOT retrain or modify weights. Read-only loading only.
"""

import sys
import warnings
import logging
from pathlib import Path
from dataclasses import dataclass

import torch

# ---------------------------------------------------------------------------
# Resolve path to the original research repository so we can import models.py
# ---------------------------------------------------------------------------
# Walk up from this file until we find the directory that contains models.py
def _find_repo_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / "models.py").exists():
            return candidate
    raise RuntimeError(
        f"Cannot find repo root (models.py) from {Path(__file__).resolve()}"
    )

_REPO_ROOT = _find_repo_root()
_TRANSFER  = _REPO_ROOT / "CardioWave_Phase5_Transfer"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Suppress sklearn version mismatch warning (scaler saved on 1.6.1)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from models import CWT2DCNN  # noqa: E402 — original research file

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
CLASSES         = ["CD", "HYP", "MI", "NORM", "STTC"]
NUM_CLASSES     = 5
NUM_CHANNELS    = 12
CHECKPOINT_KEYS = {"scalogram": "scalograms_best.pt", "phasogram": "phasograms_best.pt"}


@dataclass
class CheckpointMeta:
    """Metadata stored inside each .pt file."""
    modality:       str
    best_epoch:     int
    best_val_loss:  float
    classes:        list
    seed:           int
    param_count:    int


@dataclass
class LoadedModels:
    scalogram_model: CWT2DCNN
    phasogram_model: CWT2DCNN
    scalogram_meta:  CheckpointMeta
    phasogram_meta:  CheckpointMeta
    device:          torch.device


def _load_single_checkpoint(path: Path, device: torch.device) -> tuple[CWT2DCNN, CheckpointMeta]:
    """
    Load one CWT2DCNN checkpoint.

    The saved dict structure is:
        {
          'model_state_dict': OrderedDict(...),   # 128 keys
          'modality':         str,
          'best_epoch':       int,
          'best_val_loss':    float,
          'classes':          list,
          'seed':             int,
        }
    """
    logger.info(f"Loading checkpoint: {path}")
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)

    # Validate checkpoint structure
    required_keys = {"model_state_dict", "modality", "best_epoch", "best_val_loss", "classes"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint missing expected keys: {missing}")

    # Validate classes match expected
    ckpt_classes = checkpoint["classes"]
    if ckpt_classes != CLASSES:
        raise ValueError(
            f"Checkpoint classes {ckpt_classes} do not match expected {CLASSES}"
        )

    # Build model with correct architecture
    model = CWT2DCNN(num_classes=NUM_CLASSES, num_channels=NUM_CHANNELS)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Verify conv1 weight shape confirms 12-channel input
    first_weight = checkpoint["model_state_dict"]["conv1.0.weight"]
    assert first_weight.shape == (64, 12, 7, 7), (
        f"Unexpected conv1.0.weight shape: {first_weight.shape}. Expected (64, 12, 7, 7)"
    )

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        f"  Loaded {checkpoint['modality']} model — "
        f"{param_count:,} params, best epoch {checkpoint['best_epoch']}, "
        f"val_loss {checkpoint['best_val_loss']:.4f}"
    )

    meta = CheckpointMeta(
        modality      = checkpoint["modality"],
        best_epoch    = checkpoint["best_epoch"],
        best_val_loss = checkpoint["best_val_loss"],
        classes       = checkpoint["classes"],
        seed          = checkpoint.get("seed", -1),
        param_count   = param_count,
    )

    return model, meta


def load_models(
    transfer_dir: Path = _TRANSFER,
    device: torch.device | None = None,
) -> LoadedModels:
    """
    Load both Phase 5 CWT2DCNN checkpoints.

    Args:
        transfer_dir: Path to CardioWave_Phase5_Transfer/
        device:       torch.device. Defaults to CUDA if available, else CPU.

    Returns:
        LoadedModels dataclass with both models in eval() mode.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    models_dir = transfer_dir / "models"
    if not models_dir.exists():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    scalo_path = models_dir / CHECKPOINT_KEYS["scalogram"]
    phaso_path = models_dir / CHECKPOINT_KEYS["phasogram"]

    for p in (scalo_path, phaso_path):
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    scalo_model, scalo_meta = _load_single_checkpoint(scalo_path, device)
    phaso_model, phaso_meta = _load_single_checkpoint(phaso_path, device)

    # Cross-validate that both checkpoints agree on classes
    assert scalo_meta.classes == phaso_meta.classes == CLASSES, (
        "Class mismatch between checkpoints"
    )

    return LoadedModels(
        scalogram_model = scalo_model,
        phasogram_model = phaso_model,
        scalogram_meta  = scalo_meta,
        phasogram_meta  = phaso_meta,
        device          = device,
    )
