# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Three overlapping audiences, all confirmed:

1. **Researchers / ML engineers** running ECG inference for academic study or paper writing — the primary audience. They understand the model internals, need to trust the outputs, and want to cite the Phase 5 results.
2. **Clinical students** learning ECG pattern recognition and exploring time-frequency representations alongside diagnostic labels.
3. **Developers / demonstrators** evaluating or showcasing the system to others (advisors, conference demos, project submissions).

All users bring their own ECG CSV files or use the provided real PTB-XL records; none require clinical-grade certification.

## Product Purpose

SYNORA runs dual-branch CWT 2D-CNN inference — Scalogram (spectral magnitude) and Phasogram (phase angle) — on 12-lead 100 Hz ECG recordings and fuses the branches with a fixed 50:50 probability ensemble, applying Phase 5 patient-disjoint validation-tuned thresholds to produce per-class diagnostic decisions across five superclasses: CD, HYP, MI, NORM, STTC.

Success means: a user imports a CSV, sees the signal, runs inference, reads the results, understands the per-class probabilities and model agreement, and optionally downloads a clinical-style PDF — all in a single coherent Analysis workflow, without leaving the application, without backend restarts, and without confusion about what the system does and does not claim.

## Positioning

An academic research prototype that shows full pipeline transparency: the CWT wavelet representations that feed the CNNs are visible alongside the probabilistic decisions, the fusion arithmetic is documented inline, and the Phase 5 test-set metrics are accessible as evidence. No commercial ECG tool exposes this level of end-to-end interpretability in a single local application.

## Operating Context

- **Local desktop application** running FastAPI (port 8000) + Vite/React (port 5173) on a researcher's machine.
- **Input:** 12-lead ECG CSV, 1000 rows × 12 columns, 100 Hz, PTB-XL lead order (I, II, III, aVR, aVL, aVF, V1–V6). Exactly 1000 samples required; no resampling.
- **Workflow:** Single unified linear flow: Import file → validate format → review 12-lead waveform → run inference → read full results (per-class probabilities, Scalogram/Phasogram comparison, wavelet images, fusion breakdown) → export PDF report.
- **Navigation:** Simplified to three primary destinations: Analysis (default entry), History (audit trail), About (methodology and research benchmarks).
- **History:** All inference sessions persisted in local SQLite; retrievable for re-inspection.
- **Research context:** Phase 5 patient-disjoint test results (71 records, PTB-XL v1.0.3) are locked. Models, thresholds, fusion weights, and preprocessing cannot be modified through the UI.

## Capabilities and Constraints

- **Supported input:** `.csv` files only. No raw-data paste. No resampling. No extra metadata columns. Must be exactly 1000 × 12 (or 1001 × 12 with a valid header row).
- **Inference device:** GPU (NVIDIA) if available, CPU fallback. ~915 ms warm CUDA, ~985 ms CPU.
- **Five diagnostic classes:** CD (Conduction Disturbance), HYP (Hypertrophy), MI (Myocardial Infarction), NORM (Normal ECG), STTC (ST/T-Change). Multi-label: multiple classes can be positive.
- **Fixed fusion:** 50:50 probability average of Scalogram and Phasogram sigmoid outputs. Not tunable from UI.
- **Thresholds:** Validation-selected per-class cutoffs. Not tunable from UI.
- **No authentication:** single-user local research tool.
- **PDF report:** generated server-side by ReportLab; includes 12-lead waveform strip, Lead I Scalogram and Phasogram images, per-class probability table.
- **Mandatory disclaimer:** all outputs are from an experimental academic model; not certified for clinical diagnosis.
- **Sample ECGs:** real PTB-XL record `00161` (MI, patient-disjoint test split) and `00029` (NORM, training split) served from `/public`. A synthetic sinus-rhythm waveform generator is also available, clearly marked synthetic.

## Brand Commitments

- Name: **SYNORA**
- Visual world: **Calibrated Instrument Grid** (mineral-slate `#132a32`, mineral ground `#f6f7f5`, hairline rules `#d8e0df`, precision teal accent `#0d7a78` / `#2dd4bf`)
- Voice: precise, plainspoken, and transparently academic; no clinical authority claimed; no AI mysticism
- The research methodology (Phase 5, PTB-XL, patient-disjoint split, CWT, 2D-CNN) is factual and represented accurately
- Mandatory disclaimer text is non-negotiable product copy

## Evidence on Hand

- Phase 5 patient-disjoint test results: 71 records, confirmed metrics in `/api/research-metrics`
- Real ECG samples: `PTB_XL_Test_Patient_00161_MI.csv` (MI), `PTB_XL_Patient_00029_NORM.csv` (NORM) in `/public`
- Backend: FastAPI at `http://127.0.0.1:8000`, endpoints `/api/predict`, `/api/history`, `/api/research-metrics`, `/api/model-info`, `/api/health`, `/api/report/{id}`
- Frozen model checkpoints: `scalograms_best.pt`, `phasograms_best.pt` (11.47M params each)
- Phase 5 benchmark: Phasogram Macro ROC-AUC leads, Fusion is published ensemble; exact numbers from `/api/research-metrics`
- No invented testimonials, clinical endorsements, or deployment claims

## Product Principles

1. **Workflow first.** The linear analysis flow (import → validate → review → infer → results → report) is the product. Everything else is secondary.
2. **Transparency without clutter.** Show the model's reasoning (wavelet images, per-class probabilities, fusion arithmetic) where they serve understanding — not everywhere they can fit.
3. **Honest representation.** The disclaimer is not a footnote; it is part of the interface. No output is presented as clinical certainty.
4. **Restraint over decoration.** Interface complexity that does not help the user complete the analysis workflow is removed, not styled.
5. **Evidence-grounded.** Every metric, benchmark, and claim shown in the UI must trace to a real artifact — Phase 5 results, actual model outputs, or the PTB-XL database. Nothing is fabricated.

## Accessibility & Inclusion

- Keyboard navigability required for all interactive controls (upload, run inference, navigate leads, download report)
- Error states legible at standard contrast ratios (≥4.5:1)
- Explicit `prefers-reduced-motion` compliance
