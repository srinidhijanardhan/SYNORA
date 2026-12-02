"""
Research metrics endpoint for SYNORA backend.
Serves Phase 5 patient-disjoint benchmark results, ROC-AUC, Macro-F1,
classwise breakdowns, and threshold test comparisons.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List
from fastapi import APIRouter
from ..schemas.api_schemas import ResearchMetricsResponse

router = APIRouter(tags=["Research Metrics"])


def _find_repo_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / "CardioWave_Phase5_Transfer").exists():
            return candidate
    return Path(__file__).resolve().parents[4]


_RESULTS_DIR = _find_repo_root() / "CardioWave_Phase5_Transfer" / "results"

_cached_metrics: Dict[str, Any] = {}


def _load_research_metrics() -> Dict[str, Any]:
    global _cached_metrics
    if _cached_metrics:
        return _cached_metrics

    # 1. Base test results (Scalograms & Phasograms)
    test_results_path = _RESULTS_DIR / "patient_disjoint_test_results.json"
    with open(test_results_path, "r") as f:
        test_results = json.load(f)

    # 2. Fusion results
    fusion_results_path = _RESULTS_DIR / "patient_disjoint_fusion_results.json"
    with open(fusion_results_path, "r") as f:
        fusion_results = json.load(f)

    # 3. Training summary
    train_summary_path = _RESULTS_DIR / "training_summary.json"
    with open(train_summary_path, "r") as f:
        training_summary = json.load(f)

    # 4. Load validation-selected per-class thresholds
    thresholds_path = _RESULTS_DIR.parent / "models" / "patient_disjoint_validation_thresholds.json"
    threshold_lookup: Dict[tuple, float] = {}
    if thresholds_path.exists():
        with open(thresholds_path, "r") as f:
            for item in json.load(f):
                threshold_lookup[(item.get("Model"), item.get("Class"))] = float(item["Threshold"])

    # 5. Classwise threshold metrics CSV (joined with validation-selected thresholds)
    classwise_threshold_path = _RESULTS_DIR / "patient_disjoint_classwise_threshold_metrics.csv"
    classwise_threshold_metrics: List[Dict[str, Any]] = []
    if classwise_threshold_path.exists():
        with open(classwise_threshold_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                model_name = row.get("Model")
                cls_name = row.get("Class")
                f1_raw = row.get("F1_Score") if row.get("F1_Score") is not None else row.get("F1")
                thresh_val = row.get("Threshold")
                resolved_thresh = (
                    float(thresh_val)
                    if thresh_val is not None and thresh_val != ""
                    else threshold_lookup[(model_name, cls_name)]
                )
                classwise_threshold_metrics.append({
                    "Model": model_name,
                    "Class": cls_name,
                    "Threshold": resolved_thresh,
                    "F1": float(f1_raw) if f1_raw not in (None, "") else 0.0,
                    "Precision": float(row["Precision"]) if row.get("Precision") not in (None, "") else 0.0,
                    "Recall": float(row["Recall"]) if row.get("Recall") not in (None, "") else 0.0,
                    "Support": int(row["Support"]) if row.get("Support") not in (None, "") else 0,
                })

    # 6. Overall threshold metrics CSV for exact validation-tuned macro F1
    overall_threshold_path = _RESULTS_DIR / "patient_disjoint_overall_threshold_metrics.csv"
    overall_tuned: Dict[str, Dict[str, float]] = {}
    if overall_threshold_path.exists():
        with open(overall_threshold_path, "r") as f:
            for row in csv.DictReader(f):
                overall_tuned[row["Model"]] = {
                    "Macro_F1": float(row["Macro_F1"]),
                    "Macro_Precision": float(row["Macro_Precision"]),
                    "Macro_Recall": float(row["Macro_Recall"]),
                }

    # 7. Classwise metrics CSV
    classwise_path = _RESULTS_DIR / "patient_disjoint_classwise_metrics.csv"
    classwise_metrics: List[Dict[str, Any]] = []
    if classwise_path.exists():
        with open(classwise_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                classwise_metrics.append(dict(row))

    # Assemble models dictionary directly from saved Phase 5 artifacts
    models_dict = {
        "scalogram": {
            "macro_roc_auc": test_results["scalograms"]["macro_roc_auc"],
            "micro_roc_auc": test_results["scalograms"]["micro_roc_auc"],
            "macro_f1_fixed_0_5": test_results["scalograms"]["macro_f1_threshold_0.5"],
            "macro_f1_tuned": overall_tuned["Scalogram"]["Macro_F1"],
            "best_epoch": test_results["scalograms"]["best_epoch_selected_on_validation"],
            "test_bce_loss": test_results["scalograms"]["test_bce_loss"],
        },
        "phasogram": {
            "macro_roc_auc": test_results["phasograms"]["macro_roc_auc"],
            "micro_roc_auc": test_results["phasograms"]["micro_roc_auc"],
            "macro_f1_fixed_0_5": test_results["phasograms"]["macro_f1_threshold_0.5"],
            "macro_f1_tuned": overall_tuned["Phasogram"]["Macro_F1"],
            "best_epoch": test_results["phasograms"]["best_epoch_selected_on_validation"],
            "test_bce_loss": test_results["phasograms"]["test_bce_loss"],
        },
        "fusion_50_50": {
            "macro_roc_auc": fusion_results["macro_roc_auc"],
            "micro_roc_auc": fusion_results["micro_roc_auc"],
            "macro_f1_fixed_0_5": fusion_results["macro_f1_threshold_0.5"],
            "macro_f1_tuned": overall_tuned["50:50 Fusion"]["Macro_F1"],
            "best_epoch": None,
            "weights": fusion_results["weights"],
        },
    }

    _cached_metrics = {
        "test_records": int(fusion_results.get("test_records", 71)),
        "models": models_dict,
        "classwise_threshold_metrics": classwise_threshold_metrics,
        "classwise_metrics": classwise_metrics,
        "training_summary": training_summary,
    }
    return _cached_metrics


@router.get("/research-metrics", response_model=ResearchMetricsResponse)
def get_research_metrics():
    """
    Returns verified Phase 5 benchmark metrics for the dual-branch CNN and fusion model.
    """
    data = _load_research_metrics()
    return ResearchMetricsResponse(**data)
