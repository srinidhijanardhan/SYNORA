"""
SQLite database engine and session configuration for SYNORA backend.
Stores prediction records, protocol metadata provenance, and audit history.
"""

import os
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker


def _find_repo_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(8):
        if (candidate / "CardioWave_Phase5_Transfer").exists():
            return candidate
        candidate = candidate.parent
    return Path(__file__).resolve().parents[3]


_REPO_ROOT = _find_repo_root()
_DB_DIR = _REPO_ROOT / "CardioWave-AI" / "database"
_DB_DIR.mkdir(parents=True, exist_ok=True)
_DB_PATH = _DB_DIR / "cardiowave.db"

DATABASE_URL = f"sqlite:///{_DB_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
_SCHEMA_INITIALIZED = False


def init_db():
    """Create database tables and apply non-destructive schema migrations."""
    global _SCHEMA_INITIALIZED
    from . import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(prediction_records)")).fetchall()}
        if "protocol_metadata" not in cols:
            conn.execute(text("ALTER TABLE prediction_records ADD COLUMN protocol_metadata TEXT"))
    _SCHEMA_INITIALIZED = True


def get_db():
    """FastAPI dependency yielding a database session."""
    if not _SCHEMA_INITIALIZED:
        init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
