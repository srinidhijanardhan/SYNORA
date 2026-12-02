from fastapi import APIRouter
from .health import router as health_router
from .predict import router as predict_router
from .model_info import router as model_info_router
from .metrics import router as metrics_router
from .history import router as history_router
from .reports import router as reports_router

api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(predict_router)
api_router.include_router(model_info_router)
api_router.include_router(metrics_router)
api_router.include_router(history_router)
api_router.include_router(reports_router)

__all__ = ["api_router"]
