"""
FastAPI dependency providers for SYNORA backend.
Provides singleton Phase 5 predictor engine and database session.
"""

from pathlib import Path
from typing import Optional
from ..db.database import get_db
from ..inference.predictor import CardioWavePredictor

_predictor_instance: Optional[CardioWavePredictor] = None


def get_predictor() -> CardioWavePredictor:
    """
    Returns the singleton CardioWavePredictor instance.
    Initializes models on first call if not already loaded.
    """
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = CardioWavePredictor()
    return _predictor_instance


def set_predictor(predictor: CardioWavePredictor) -> None:
    """Allows pre-warming or setting a mock predictor during testing."""
    global _predictor_instance
    _predictor_instance = predictor
