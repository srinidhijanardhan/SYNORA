"""
main.py — FastAPI Application Entrypoint for SYNORA.
Serves protocol-enforced multimodal ECG research inference, SQLite audit history,
Phase 5 benchmark metrics, and ReportLab PDF reporting.
"""

from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import api_router
from .api.deps import get_predictor
from .db.database import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("synora.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    logger.info("Initializing SYNORA SQLite database schema...")
    init_db()

    logger.info("Pre-warming Phase 5 CWT2DCNN inference engine...")
    predictor = get_predictor()
    logger.info(f"SYNORA Phase 5 inference engine ready on device: {predictor._device}")

    yield

    logger.info("Shutting down SYNORA backend.")


app = FastAPI(
    title="SYNORA API",
    description="SYNORA Multimodal ECG Research & Education API — Dual-Branch CWT2DCNN Ensemble (Phase 5 Research Engine)",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS configuration for Vite React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Global exception handler for unhandled value errors
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc)},
    )


# Mount all API routes under /api
app.include_router(api_router, prefix="/api")


@app.get("/", tags=["Root"])
def root():
    return {
        "service": "SYNORA Backend API",
        "version": "1.0.0",
        "status": "online",
        "docs": "/docs",
        "disclaimer": "Academic research prototype. Not clinically validated."
    }
