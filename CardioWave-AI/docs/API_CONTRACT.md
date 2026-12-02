# SYNORA — Backend API Contract

**Version:** 1.0.0  
**Base URL:** `http://127.0.0.1:8000/api`  
**Frontend Proxy Target:** `http://127.0.0.1:5173/api`  
**Implementation Source:** `CardioWave-AI/backend/app/main.py` & `CardioWave-AI/backend/app/api/`  

---

## 1. System Overview

SYNORA serves an academic ECG research and education workbench around the frozen **Phase 5 Dual-Branch CWT 2D-CNN** architecture trained on the PhysioNet PTB-XL database under a strict patient-disjoint split.
The backend exposes endpoints for health checks, model introspection, benchmark retrieval, protocol-enforced inference execution (plus an isolated legacy compatibility route), SQLite audit history, and ReportLab PDF research report generation.

---

## 2. Global Conventions

- **Content Types:** All standard JSON endpoints accept and return `application/json; charset=utf-8`.
- **Inference Ingestion:** `POST /api/predict` accepts `multipart/form-data` with key `file`.
- **Timestamps:** ISO 8601 UTC with explicit timezone designation (e.g. `2026-11-02T11:49:07.954518+00:00`).
- **Signal Dimensionality:** Standard 12-lead ECG, exactly 1000 time steps (10 seconds at 100 Hz), float values in physical units (mV).
- **Lead Ordering:** Standard PTB-XL order: `['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']`.
- **Diagnostic Classes:** Exactly 5 classes in fixed order: `['CD', 'HYP', 'MI', 'NORM', 'STTC']`.
- **Fusion Formula:** Exact 50:50 equal-weight probability average:  
  $$P_{\text{fusion}}(c) = 0.5 \cdot \sigma(\text{logit}_{\text{scalo}}(c)) + 0.5 \cdot \sigma(\text{logit}_{\text{phaso}}(c))$$
- **Thresholding:** Binary classification $1$ if $P \ge \text{threshold}$, else $0$. Thresholds are loaded from Phase 5 patient-disjoint validation tuning.

---

## 3. API Endpoints

### 3.1 Health Check
- **Route:** `GET /api/health`
- **Description:** Verifies service availability, active PyTorch compute device, and loaded model weights.
- **Response `200 OK`:**
  ```json
  {
    "status": "healthy",
    "models_loaded": true,
    "device": "cuda",
    "timestamp": "2026-11-02T11:49:07.954518+00:00",
    "environment": "academic_research_local"
  }
  ```

---

### 3.2 Model Metadata
- **Route:** `GET /api/model-info`
- **Description:** Returns structural specifications of the dual-branch CWT2DCNN ensemble, wavelet parameters, and checkpoint filenames.
- **Response `200 OK`:**
  ```json
  {
    "architecture": "CWT2DCNN",
    "num_parameters": 11469381,
    "num_classes": 5,
    "classes": ["CD", "HYP", "MI", "NORM", "STTC"],
    "input_shape": [12, 224, 224],
    "wavelet": "cmor2.0-1.0",
    "scales": 128,
    "freq_range_hz": [0.5, 40.0],
    "sampling_rate_hz": 100,
    "signal_shape": [1000, 12],
    "fusion_method": "fixed_equal_weight_probability_average",
    "patient_disjoint": true,
    "train_size": 348,
    "val_size": 70,
    "test_size": 71,
    "checkpoints": {
      "scalogram": "scalograms_best.pt",
      "phasogram": "phasograms_best.pt"
    }
  }
  ```

---

### 3.3 Research Benchmark Metrics
- **Route:** `GET /api/research-metrics`
- **Description:** Serves genuine Phase 5 evaluation results derived from 71 unseen patient test records.
- **Response `200 OK`:**
  ```json
  {
    "test_records": 71,
    "models": {
      "scalogram": {
        "macro_roc_auc": 0.7018448294560434,
        "micro_roc_auc": 0.8068880688806889,
        "macro_f1_fixed_0_5": 0.20666666666666664,
        "macro_f1_tuned": 0.4384,
        "best_epoch": 5,
        "test_bce_loss": 0.45505652797054236
      },
      "phasogram": {
        "macro_roc_auc": 0.8062600568815895,
        "micro_roc_auc": 0.8649182920400633,
        "macro_f1_fixed_0_5": 0.30171052631578943,
        "macro_f1_tuned": 0.5200,
        "best_epoch": 6,
        "test_bce_loss": 0.43601244205320383
      },
      "fusion_50_50": {
        "macro_roc_auc": 0.7647721836863457,
        "micro_roc_auc": 0.8523545949745212,
        "macro_f1_fixed_0_5": 0.2985507246376812,
        "macro_f1_tuned": 0.4738,
        "best_epoch": null,
        "weights": { "scalograms": 0.5, "phasograms": 0.5 }
      }
    },
    "classwise_threshold_metrics": [ ... ],
    "classwise_metrics": [ ... ],
    "training_summary": { ... }
  }
  ```

---

### 3.4 ECG Inference Execution (Strict Protocol Mode & Isolated Legacy Compatibility)
- **Primary Route:** `POST /api/predict`
- **Content-Type:** `multipart/form-data`
- **Form Fields:**
  - `file` (required): `.csv` file, exactly 1000 rows × 12 finite float32 columns
  - `sampling_rate_hz` (required): `"100"`
  - `sampling_rate_source` (optional/explicit): `"source_verified"` | `"user_confirmed"` (omitted/unknown rejects `422`)
  - `amplitude_unit` (required): `"mV"`
  - `amplitude_unit_source` (optional/explicit): `"source_verified"` | `"user_confirmed"` (omitted/unknown rejects `422`)
  - `lead_order` (required for `lead_0..lead_11` or headerless CSVs): `"confirmed_ptbxl"` (explicit `I–V6` CSV headers are verified directly as `"source_verified"`)
  - `lead_order_source`: `"source_verified"` | `"user_confirmed"` (`"source_verified"` is rejected `422` if CSV lacks anatomical `I–V6` headers)
- **Legacy Compatibility Route:** `POST /api/legacy/predict` (`deprecated=True`, isolated compatibility mode for legacy file-only callers; omitted protocol fields are stamped `"legacy_compatibility_assumed"`, while explicitly invalid rates/units/lead-order still return `422`)
- **Response `200 OK`:** Includes `protocol_metadata` alongside branch & 50:50 fusion predictions:
  ```json
  {
    "id": "984a0a9c-3eac-4011-be10-765bff854b3f",
    "timestamp": "2026-11-02T11:51:42.588832+00:00",
    "filename": "PTB_XL_Patient_Sample_100Hz.csv",
    "classes": ["CD", "HYP", "MI", "NORM", "STTC"],
    "scalogram": {
      "probabilities": [0.1876, 0.0541, 0.2312, 0.8412, 0.1983],
      "predictions": [1, 0, 0, 1, 0],
      "thresholds": [0.033, 0.121, 0.233, 0.322, 0.411]
    },
    "phasogram": {
      "probabilities": [0.0173, 0.1205, 0.1843, 0.9122, 0.3341],
      "predictions": [0, 0, 0, 1, 0],
      "thresholds": [0.182, 0.150, 0.217, 0.504, 0.575]
    },
    "fusion": {
      "probabilities": [0.1025, 0.0873, 0.2078, 0.8767, 0.2662],
      "predictions": [0, 0, 1, 1, 0],
      "thresholds": [0.141, 0.136, 0.157, 0.610, 0.334]
    },
    "scalogram_image_b64": "iVBORw0KGgo...",
    "phasogram_image_b64": "iVBORw0KGgo...",
    "processing_time_ms": 3903.6,
    "disclaimer": "Research prototype. Not clinically validated.",
    "ecg_signal_sample": [ [ ... ], ... ],
    "protocol_metadata": {
      "sampling_rate_hz": 100,
      "sampling_rate_provenance": "source_verified",
      "amplitude_unit": "mV",
      "amplitude_unit_provenance": "source_verified",
      "lead_order": "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6",
      "lead_order_provenance": "source_verified",
      "header_kind": "explicit_ptbxl",
      "compatibility_mode": "strict"
    }
  }
  ```
- **Error Responses:**
  - `400 Bad Request`: Invalid file extension, empty file, non-UTF8 encoding.
  - `422 Unprocessable Content`: Incorrect lead count (not 12), incorrect time steps (not 1000), non-numeric entries, NaN/Inf values, unconfirmed `lead_0..lead_11`/headerless lead order, omitted/unknown or incompatible sampling rate (`!= 100 Hz`) or units (`!= mV`).
  - `500 Internal Server Error`: GPU/CUDA execution error or model forward pass crash.

---

### 3.5 Analysis History
- **Route:** `GET /api/history`
- **Response `200 OK`:** Array of `HistoryItemResponse` objects sorted descending by timestamp.
- **Route:** `GET /api/history/{id}`
- **Response `200 OK`:** Full `PredictionResponse` matching the original inference payload.
- **Route:** `DELETE /api/history/{id}`
- **Response `200 OK`:** `{"status": "deleted", "id": "<id>"}`

---

### 3.6 PDF Report Download
- **Route:** `GET /api/report/{id}`
- **Response `200 OK`:**
  - Content-Type: `application/pdf`
  - Header: `Content-Disposition: attachment; filename="SYNORA_Report_<id[:8]>.pdf"`
  - Body: Binary PDF stream starting with `%PDF-`
