# SYNORA — Multimodal ECG Research & Education Workbench

> **Academic Research Prototype Only — Not Clinically Validated.**  
> SYNORA is an experimental ECG signal inspection and dual-branch deep learning evaluation workbench. Model outputs represent **uncalibrated neural-network sigmoid scores** evaluated against fixed Phase 5 validation cutoffs and **must not** be used for clinical diagnosis, patient screening, triage, or medical decision-making.

---

## Overview

**SYNORA** provides an interactive research and education workbench built on **FastAPI** and **React 18 + TypeScript + Vite** for inspecting 12-lead ECG recordings (`1000 samples × 12 leads @ 100 Hz`, physical millivolts `mV`, canonical PTB-XL anatomical order `I, II, III, aVR, aVL, aVF, V1–V6`) alongside outputs from a frozen **Dual-Branch Continuous Wavelet Transform 2D-CNN** ensemble (**CWT Scalogram** + **CWT Phasogram**, fixed **50:50** probability average fusion across five PTB-XL superclasses: `CD`, `HYP`, `MI`, `NORM`, `STTC`).

---

## Core Features & Scientific Safeguards

- **Six-Stage Gated Workflow (`Import → Validate → Review Signal → Analyze → Results → Export PDF`):**
  - Enforces prerequisite completion and exposes explicit reasons when downstream stages are blocked.
- **Backend-Enforced Protocol Boundary (`POST /api/predict`):**
  - Rejects (`HTTP 422`) non-`100 Hz` signals, non-`mV` amplitude units, non-`1000 × 12` shapes, non-finite values, shuffled lead headers, and unconfirmed generic (`lead_0..lead_11`) or headerless CSV files **before** inference runs.
  - Preserves explicit metadata provenance (`source_verified` vs `user_confirmed` vs `unknown`), isolating un-annotated file-only compatibility behind deprecated `POST /api/legacy/predict`.
  - Performs **zero silent resampling, amplitude rescaling, cropping, padding, or lead reordering**.
- **Interactive Calibrated Logical ECG Viewer:**
  - Displays all 12 leads or single-lead zoomed views with aligned `0.2 s` major / `0.04 s` minor time divisions, `0.5 mV` / `0.1 mV` amplitude guides, proportional `1.0 mV × 0.2 s` square calibration pulses, and keyboard `ArrowLeft`/`ArrowRight` sample cursor inspection.
  - Explicitly discloses logical grid divisions (not monitor-DPI calibrated physical millimeter scaling).
- **Synthetic ECG Demonstration Workflow (Zero External Patient Data Required):**
  - Includes a built-in client-side mathematical sinus waveform generator (`SYNORA_Synthetic_Demo_NOT_A_PATIENT.csv`) to test validation, waveform inspection, inference, history persistence, and PDF export without any patient data.
- **Transparent Wavelet Inspection & ReportLab PDF Export:**
  - Renders actual backend-computed Lead I Scalogram and Phasogram PNGs tied to the active session UUID (`#/analysis?record=<uuid>` persisted in local SQLite).
  - Generates multi-page SYNORA PDF reports (`SYNORA_Report_<id>.pdf`) documenting validation status, protocol provenance, model specs, per-branch & fusion outputs, figures, limitations, and non-diagnostic warnings.

---

## Repository Architecture

```text
SYNORA/
├── README.md
├── .gitignore
├── requirements_relaxed.txt                # Scientific Python dependencies (PyTorch, PyWavelets, etc.)
├── download_ptbxl.py                       # Helper to download PhysioNet PTB-XL v1.0.3 directly
├── CardioWave-AI/                          # SYNORA Web Workbench & Backend Application
│   ├── backend/
│   │   ├── requirements.txt                # FastAPI, Uvicorn, SQLAlchemy, ReportLab, pytest
│   │   ├── app/
│   │   │   ├── api/                        # predict (/predict, /legacy/predict), history, reports, metrics, health
│   │   │   ├── db/                         # SQLite ORM models & schema migration
│   │   │   ├── inference/                  # Preprocessor, model loader & predictor wrapper
│   │   │   ├── schemas/                    # Typed Pydantic API & protocol provenance contracts
│   │   │   └── utils/                      # CSV validator, strict protocol gate, ReportLab PDF builder
│   │   └── tests/                          # 129 backend verification, security, PDF & protocol tests
│   ├── frontend/
│   │   ├── src/                            # React 18 + TypeScript + Vite application
│   │   └── tests/                          # CSV/workflow unit tests & headless Chromium E2E test
│   ├── database/                           # Local runtime SQLite directory (DB files gitignored)
│   └── docs/                               # API_CONTRACT.md, POST_IMPLEMENTATION_AUDIT_REPORT.md, weight plan
├── CardioWave_Phase5_Transfer/             # Validation cutoffs & aggregate Phase 5 test benchmarks
└── CardioWave_Phase6_FinalResearch/        # Summary synthesis figures & clean evaluation manuscripts
```

---

## Licensing & Excluded Materials Notice

**This repository is NOT released under an umbrella MIT or OSI open-source license.** Look carefully at what is included vs excluded:

1. **Unresolved Upstream Code (`kagozi/MultiModal-EC`) Excluded:**
   - The underlying model architecture (`models.py`), CWT generator (`generate_cwt.py`), and training scripts (`configs.py`, `train_models.py`, `benchmark.py`, `focal_loss.py`, `load_and_standardize.py`, `tests_ensemble.py`, `estimate_training_cost.py`, `extra-resources/`) originated from [`kagozi/MultiModal-EC`](https://github.com/kagozi/MultiModal-EC), which currently has **no license file (`license: None` on GitHub)** despite a broken badge in its README.
   - Until upstream licensing terms are explicitly clarified by the original author, those inherited files are **excluded from this public repository**.
2. **Frozen Model Weights Excluded from Git Commits:**
   - `scalograms_best.pt` (`43.83 MiB`), `phasograms_best.pt` (`43.83 MiB`), and scikit-learn `.pkl` files (`scaler.pkl`, `label_encoder.pkl`, `metadata.pkl`) are not stored in Git history. See [MODEL_WEIGHTS_DISTRIBUTION.md](CardioWave-AI/docs/MODEL_WEIGHTS_DISTRIBUTION.md) for checksums and separate artifact distribution instructions.
3. **PTB-XL Dataset & Patient-Derived Sample CSVs Excluded:**
   - Raw PhysioNet PTB-XL waveform/metadata files (`datasets/`), `CardioWave_Phase6_Track2/raw_wfdb/`, individual patient-ID/record-ID manifests, and sample CSV exports (`PTB_XL_*.csv`) are excluded pending attribution setup. Use the built-in **Synthetic Demo** workflow or supply your own compliant 1000 × 12 CSV files.

---

## Setup & Installation

### Prerequisites
Verified runtime stack:
- **Python:** `3.13.3` (`PyTorch 2.6.0+cu124` or CPU, `PyWavelets 1.8.0`, `scikit-learn 1.9.1`, `FastAPI 0.162.0`, `ReportLab 5.1.0`, `numpy 2.5.3`, `pandas 3.0.6`)
- **Node.js / npm:** Node `v24.19.0`, npm `11.17.0` (`React 18.3.1`, `Vite 6.1.0`, `TypeScript 5.7.3`)

### 1. Clone the Repository
```bash
git clone https://github.com/srinidhijanardhan/SYNORA.git
cd SYNORA
```

### 2. Install Python Environment
```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements_relaxed.txt
pip install -r CardioWave-AI/backend/requirements.txt
```

### 3. External Research Prerequisites (Required for Live Model Inference)
To execute real Phase 5 neural-network inference locally:
1. Obtain/authorize compatible `models.py` (`CWT2DCNN`) and `generate_cwt.py` (`CWTGenerator`) implementations at the repository root (refer to Upstream Licensing Notice above).
2. Download the frozen Phase 5 weights and `.pkl` preprocessing files per [CardioWave-AI/docs/MODEL_WEIGHTS_DISTRIBUTION.md](CardioWave-AI/docs/MODEL_WEIGHTS_DISTRIBUTION.md) and verify SHA-256 checksums against [qa_research_hashes_before.json](CardioWave-AI/docs/qa_research_hashes_before.json).

### 4. Install Frontend Dependencies
```bash
cd CardioWave-AI/frontend
npm install
```

---

## Running SYNORA Locally

### Start Backend API (`http://127.0.0.1:8000`)
From `CardioWave-AI/backend/`:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Health status: `GET http://127.0.0.1:8000/api/health`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### Start Frontend Workbench (`http://127.0.0.1:5173`)
From `CardioWave-AI/frontend/`:
```bash
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## Using the Synthetic Demo Workflow

Even without external ECG CSV files or redistributed patient samples, you can exercise the complete SYNORA analysis pipeline (when the local model dependencies are installed):
1. Open `http://127.0.0.1:5173` and click **Open Workbench**.
2. Under **1. Signal Import**, select **Synthetic Demo (Not Patient Data)** to generate `SYNORA_Synthetic_Demo_NOT_A_PATIENT.csv` (`1000 × 12` sinusoidal ECG-shaped waveform @ `100 Hz`, `mV`, `I–V6`).
3. Review **2. Protocol Validation** checks (source-verified protocol passes automatically for the generated demo signal; external uploads require explicit confirmation of `100 Hz`, `mV`, and anatomical lead order).
4. Inspect waveforms in **3. Signal Review** (12-lead or zoomed single-lead view with `ArrowLeft`/`ArrowRight` cursor readout).
5. Click **Execute AI Inference**, inspect uncalibrated branch/fusion outputs and Lead I CWT scalogram/phasogram images, and click **Export PDF Report**.

*(Note: Clicking the built-in PTB-XL quick-sample buttons on a clean clone where sample CSVs are excluded displays a clear notice directing you to the Synthetic Demo or local CSV upload.)*

---

## Verification & Testing

### Frontend Production Build & Unit Tests
```bash
cd CardioWave-AI/frontend
npm run build
npx esbuild tests/workflowAndCsvValidation.test.ts --bundle --platform=node --format=esm --outfile=/tmp/synora_unit.mjs
node --test /tmp/synora_unit.mjs
```

### Backend Suite (requires research engine artifacts present locally)
```bash
cd CardioWave-AI/backend
python -B -m pytest tests -v --tb=short
```

---

## Research Methodology & Known Limitations

- **Preprocessing:** Per-lead `StandardScaler` fitted strictly on the Phase 5 training split (`348` records), followed by Complex Morlet CWT (`cmor2.0-1.0`, `128` scales spanning `0.5–40.0 Hz`) resized to `(12, 224, 224)` `float32` tensors.
- **Dual-Branch Architecture & Ensemble:** Two `CWT2DCNN` CNN branches (`11,469,381` parameters per branch) combined by fixed equal-weight probability averaging:
  $$P_{\text{fusion}}(c) = 0.5\,\sigma(\text{logit}_{\text{scalo}}(c)) + 0.5\,\sigma(\text{logit}_{\text{phaso}}(c))$$
- **Phase 5 Patient-Disjoint Benchmark (`n = 71` test records / `70` unique patients, `348` train / `70` val):**
  - **Phasogram 2D-CNN:** `0.8063` Macro ROC-AUC · `0.8649` Micro ROC-AUC · `0.5200` Val-Tuned Macro F1
  - **50:50 Equal-Weight Fusion:** `0.7648` Macro ROC-AUC · `0.8524` Micro ROC-AUC · `0.4738` Val-Tuned Macro F1
  - **Scalogram 2D-CNN:** `0.7018` Macro ROC-AUC · `0.8069` Micro ROC-AUC · `0.4384` Val-Tuned Macro F1

### Critical Limitations
1. **Small Single-Cohort Evaluation:** `71` test records (`HYP` `n = 5`, `CD` `n = 10`, `MI` `n = 12`, `STTC` `n = 13`, `NORM` `n = 44`); no multi-center external clinical validation has been conducted.
2. **Unweighted Fusion Underperformed Phasogram Alone:** Fixed `50:50` averaging lowered Macro ROC-AUC (`0.7648` vs `0.8063`) relative to the Phasogram branch alone on this split.
3. **Uncalibrated Outputs:** Sigmoid scores are raw model outputs thresholded against validation-selected cutoffs, not calibrated clinical probabilities.
4. **Non-Diagnostic Scope:** Strictly for academic research and educational inspection.

---

## Citations & Acknowledgements

- **Dataset Reference:** PTB-XL ECG dataset (`v1.0.3`, PhysioNet: `https://physionet.org/content/ptb-xl/1.0.3/`, published under Creative Commons Attribution 4.0 International — `CC BY 4.0`). Raw dataset files are not bundled in this repository; users downloading PTB-XL must follow PhysioNet attribution and citation requirements.
- **Upstream Code Heritage:** Root model and wavelet pipeline components originally derive from `https://github.com/kagozi/MultiModal-EC` (excluded here due to missing upstream license file).
- **SYNORA Workbench:** Authorship, institutional metadata, and licensing declarations to be added by the repository maintainer once upstream terms are confirmed.
