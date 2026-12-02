import React, { useState, useRef, useEffect, useMemo } from 'react';
import {
  UploadCloud,
  FileCheck,
  AlertCircle,
  Play,
  RotateCcw,
  Download,
  FileDown,
  CheckCircle2,
  XCircle,
  ShieldAlert,
  Percent,
  TrendingUp,
  Layers,
  Lock,
  Loader2,
  Eye,
  FlaskConical,
} from 'lucide-react';
import {
  CLASS_DETAILS,
  DeclaredAmplitudeUnit,
  DeclaredLeadOrder,
  DeclaredSamplingRate,
  DiagnosticClass,
  PageId,
  PredictionResponse,
  SignalSourceKind,
  ValidationSummary,
  WorkflowStageId,
} from '../types';
import { api, ApiError } from '../services/api';
import {
  createSyntheticDemonstrationCsv,
  deriveProtocolSubmissionMetadata,
  parseAndValidateEcgCsvText,
  updateSummaryProtocol,
} from '../utils/csvValidation';
import { computeWorkflowStages } from '../utils/workflow';
import { WaveformViewer } from '../components/WaveformViewer';

interface ECGAnalysisProps {
  onNavigate: (page: PageId) => void;
  onPredictionComplete: (prediction: PredictionResponse) => void;
  currentPrediction: PredictionResponse | null;
  onClearPrediction: () => void;
}

export const ECGAnalysis: React.FC<ECGAnalysisProps> = ({
  onNavigate,
  onPredictionComplete,
  currentPrediction,
  onClearPrediction,
}) => {
  const [file, setFile] = useState<File | null>(null);
  const [sourceKind, setSourceKind] = useState<SignalSourceKind>('upload');
  const [parsedData, setParsedData] = useState<number[][] | null>(
    currentPrediction?.ecg_signal_sample || null
  );
  const [validationSummary, setValidationSummary] = useState<ValidationSummary | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [inferenceError, setInferenceError] = useState<string | null>(null);
  const [isExportingPdf, setIsExportingPdf] = useState<boolean>(false);
  const [pdfExportError, setPdfExportError] = useState<string | null>(null);
  const [pdfExportedForId, setPdfExportedForId] = useState<string | null>(null);
  const [signalReviewed, setSignalReviewed] = useState<boolean>(false);
  const [showSampleSelector, setShowSampleSelector] = useState<boolean>(false);
  const [showValidationPanel, setShowValidationPanel] = useState<boolean>(true);
  const [focusedStage, setFocusedStage] = useState<WorkflowStageId | null>(null);
  const [stageNotice, setStageNotice] = useState<{
    tone: 'info' | 'blocked' | 'error';
    message: string;
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const importRef = useRef<HTMLElement | null>(null);
  const validateRef = useRef<HTMLDivElement | null>(null);
  const reviewRef = useRef<HTMLDivElement | null>(null);
  const resultsRef = useRef<HTMLDivElement | null>(null);

  // Sync historical record when opened from History page or restored via URL hash
  useEffect(() => {
    if (currentPrediction && !file) {
      const histMatrix = currentPrediction.ecg_signal_sample || null;
      const isSynthHistory = currentPrediction.filename.toLowerCase().includes('synthetic');
      setParsedData(histMatrix);
      setSourceKind(isSynthHistory ? 'synthetic' : 'history');
      const proto = currentPrediction.protocol_metadata;
      const protoDesc = proto
        ? `Rate: ${proto.sampling_rate_provenance} · Units: ${proto.amplitude_unit_provenance} · Leads: ${proto.lead_order_provenance} (${proto.compatibility_mode})`
        : 'Historical record stored prior to strict API metadata persistence (1000 × 12 array).';
      setValidationSummary({
        filename: currentPrediction.filename,
        fileSizeBytes: histMatrix ? histMatrix.length * 12 * 8 : 0,
        sourceKind: isSynthHistory ? 'synthetic' : 'history',
        delimiter: ',',
        hasHeader: proto ? proto.header_kind !== 'headerless' : true,
        detectedHeaders: null,
        rowCount: histMatrix ? histMatrix.length : 1000,
        colCount: histMatrix ? histMatrix[0]?.length ?? 12 : 12,
        numericFinite: true,
        protocol: {
          samplingRateHz: proto?.sampling_rate_hz === 100 ? '100' : 'unknown',
          amplitudeUnit: proto?.amplitude_unit === 'mV' ? 'mV' : 'unknown',
          leadOrder:
            proto?.lead_order_provenance === 'source_verified'
              ? 'explicit_ptbxl'
              : proto?.lead_order_provenance === 'user_confirmed' ||
                  proto?.lead_order_provenance === 'legacy_compatibility_assumed'
                ? 'confirmed_ptbxl'
                : 'unspecified',
        },
        checks: [
          {
            id: 'format',
            label: 'Persisted Session Audit Record',
            status: 'pass',
            detail: `Loaded stored SQLite session ${currentPrediction.id.slice(0, 8)} (${currentPrediction.filename}).`,
          },
          {
            id: 'dimensions',
            label: 'Validated Input Geometry & Provenance',
            status: 'pass',
            detail: histMatrix ? protoDesc : `Raw sample array omitted in legacy DB row · ${protoDesc}`,
          },
        ],
        valid: true,
        structuralValid: true,
        errorMessage: null,
      });
      setSignalReviewed(Boolean(histMatrix));
      setFocusedStage('results');
    }
  }, [currentPrediction, file]);

  // Process a loaded File + known provenance sourceKind
  const ingestFile = (uploadedFile: File, kind: SignalSourceKind) => {
    // Strictly clear prior prediction, images, and PDF status to guarantee zero stale results
    onClearPrediction();
    setInferenceError(null);
    setPdfExportError(null);
    setPdfExportedForId(null);
    setSignalReviewed(false);
    setStageNotice(null);
    setFocusedStage(null);
    setShowValidationPanel(true);
    setSourceKind(kind);
    setFile(uploadedFile);
    setParsedData(null);

    if (!uploadedFile.name.toLowerCase().endsWith('.csv') || uploadedFile.size === 0) {
      const quickResult = parseAndValidateEcgCsvText('', {
        filename: uploadedFile.name,
        fileSizeBytes: uploadedFile.size,
        sourceKind: kind,
      });
      setValidationSummary(quickResult.summary);
      setStageNotice({
        tone: 'error',
        message: quickResult.summary.errorMessage || 'Invalid CSV file.',
      });
      return;
    }

    const reader = new FileReader();
    reader.onerror = () => {
      setStageNotice({
        tone: 'error',
        message: `Failed to read uploaded file '${uploadedFile.name}' from disk.`,
      });
    };
    reader.onload = (ev) => {
      const text = typeof ev.target?.result === 'string' ? ev.target.result : '';
      const result = parseAndValidateEcgCsvText(text, {
        filename: uploadedFile.name,
        fileSizeBytes: uploadedFile.size,
        sourceKind: kind,
      });
      setParsedData(result.matrix);
      setValidationSummary(result.summary);

      if (result.summary.errorMessage) {
        setStageNotice({ tone: 'error', message: result.summary.errorMessage });
      } else if (!result.summary.valid) {
        const needsLead =
          result.summary.protocol.leadOrder === 'unspecified';
        setStageNotice({
          tone: 'info',
          message: needsLead
            ? 'Structure is 1000 × 12. Explicitly confirm anatomical lead order (I–V6), sampling rate (100 Hz), and units (mV) in Step 02 Validation.'
            : 'Structure valid (1000 × 12, I–V6). Confirm sampling frequency (100 Hz) and units (mV) in Step 02 Validation before inspecting calibrated waveforms.',
        });
      } else {
        setStageNotice(null);
      }
    };
    reader.readAsText(uploadedFile);
  };

  const handleLoadRealPtbxl = async (
    url: string,
    filename: string,
    kind: 'ptbxl_test' | 'ptbxl_train'
  ) => {
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        if (resp.status === 404) {
          throw new Error(
            'Sample PTB-XL CSV files are omitted from the public repository pending dataset attribution confirmation. Use "Synthetic Demo (Not Patient Data)" or upload your own 1000 × 12 ECG CSV.'
          );
        }
        throw new Error(`HTTP ${resp.status}`);
      }
      const text = await resp.text();
      const blob = new Blob([text], { type: 'text/csv' });
      const loadedFile = new File([blob], filename, { type: 'text/csv' });
      ingestFile(loadedFile, kind);
      setShowSampleSelector(false);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setInferenceError(`Failed to load sample ${filename}: ${msg}`);
    }
  };

  const handleLoadSyntheticDemo = () => {
    const { file: demoFile } = createSyntheticDemonstrationCsv();
    ingestFile(demoFile, 'synthetic');
    setShowSampleSelector(false);
  };

  const handleProtocolChange = (
    nextRate: DeclaredSamplingRate,
    nextUnit: DeclaredAmplitudeUnit,
    nextLeadOrder?: DeclaredLeadOrder
  ) => {
    if (!validationSummary) return;
    const updated = updateSummaryProtocol(
      validationSummary,
      nextRate,
      nextUnit,
      nextLeadOrder
    );
    setValidationSummary(updated);
    onClearPrediction();
    setInferenceError(null);
    if (updated.errorMessage) {
      setStageNotice({ tone: 'error', message: updated.errorMessage });
    } else if (updated.valid) {
      setStageNotice(null);
    }
  };

  const handleRunInference = async () => {
    if (!file || !validationSummary?.valid) {
      setStageNotice({
        tone: 'blocked',
        message:
          'Execute AI Inference requires a validated 1000 × 12 ECG CSV confirmed at 100 Hz, mV units, and PTB-XL lead ordering (I–V6).',
      });
      return;
    }

    // Clear any prior prediction before running so an error cannot leave stale images/scores visible
    onClearPrediction();
    setIsAnalyzing(true);
    setInferenceError(null);
    setPdfExportError(null);
    setStageNotice(null);
    setSignalReviewed(true);

    try {
      const protocolPayload = deriveProtocolSubmissionMetadata(validationSummary);
      const result = await api.predictECG(file, protocolPayload);
      onPredictionComplete(result);
      setFocusedStage('results');
      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: 'smooth' });
      }, 80);
    } catch (err: unknown) {
      const detail =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : 'Unexpected inference pipeline error.';
      setInferenceError(detail);
      setStageNotice({ tone: 'error', message: detail });
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleExportPdf = async () => {
    if (!currentPrediction) {
      setStageNotice({
        tone: 'blocked',
        message: 'Export PDF unlocks after completing Step 04 (Analyze) and viewing Results.',
      });
      return;
    }

    setIsExportingPdf(true);
    setPdfExportError(null);
    setStageNotice(null);

    try {
      const { blob, filename } = await api.downloadPdfReport(currentPrediction.id);
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = objectUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      URL.revokeObjectURL(objectUrl);
      setPdfExportedForId(currentPrediction.id);
    } catch (err: unknown) {
      const msg =
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : 'PDF export failed.';
      setPdfExportError(msg);
      setStageNotice({ tone: 'error', message: msg });
    } finally {
      setIsExportingPdf(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setParsedData(null);
    setValidationSummary(null);
    setInferenceError(null);
    setPdfExportError(null);
    setPdfExportedForId(null);
    setSignalReviewed(false);
    setFocusedStage(null);
    setStageNotice(null);
    setSourceKind('upload');
    onClearPrediction();
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleDownloadImage = (b64: string, name: string) => {
    if (!currentPrediction) return;
    const link = document.createElement('a');
    link.href = `data:image/png;base64,${b64}`;
    link.download = `${name}_${currentPrediction.id.slice(0, 8)}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const stages = useMemo(
    () =>
      computeWorkflowStages({
        hasFileOrRecord: Boolean(file || currentPrediction),
        hasRawSignal: Boolean(parsedData && parsedData.length > 0),
        validationSummary,
        activePrediction: currentPrediction,
        hasAnalyzableFile: Boolean(file),
        isAnalyzing,
        inferenceError,
        isExportingPdf,
        pdfExportError,
        pdfExportedForCurrent: Boolean(
          currentPrediction && pdfExportedForId === currentPrediction.id
        ),
        signalReviewed,
        focusedStage,
      }),
    [
      file,
      parsedData,
      validationSummary,
      currentPrediction,
      isAnalyzing,
      inferenceError,
      isExportingPdf,
      pdfExportError,
      pdfExportedForId,
      signalReviewed,
      focusedStage,
    ]
  );

  // Interactive Workflow Stage Click Handler
  const handleStageClick = (stageId: WorkflowStageId) => {
    const stage = stages.find((s) => s.id === stageId);
    if (!stage) return;

    if (!stage.interactive || stage.state === 'blocked') {
      setStageNotice({
        tone: 'blocked',
        message:
          stage.blockedReason ||
          `Stage ${stage.stepNumber} (${stage.label}) is currently locked.`,
      });
      return;
    }

    setStageNotice(null);
    setFocusedStage(stageId);

    switch (stageId) {
      case 'import':
        importRef.current?.scrollIntoView({ behavior: 'smooth' });
        setShowSampleSelector(true);
        break;
      case 'validate':
        setShowValidationPanel(true);
        setTimeout(() => {
          validateRef.current?.scrollIntoView({ behavior: 'smooth' });
        }, 40);
        break;
      case 'review':
        setSignalReviewed(true);
        reviewRef.current?.scrollIntoView({ behavior: 'smooth' });
        break;
      case 'analyze':
        if (!currentPrediction && file) {
          handleRunInference();
        } else {
          resultsRef.current?.scrollIntoView({ behavior: 'smooth' });
        }
        break;
      case 'results':
        resultsRef.current?.scrollIntoView({ behavior: 'smooth' });
        break;
      case 'export':
        handleExportPdf();
        break;
    }
  };

  // Compute neutral threshold-flag summary for results header
  let abnormalAboveCutoff: string[] = [];
  let isNormOnlyAboveCutoff = false;
  if (currentPrediction) {
    abnormalAboveCutoff = currentPrediction.classes.filter(
      (c, i) => c !== 'NORM' && currentPrediction.fusion.predictions[i] === 1
    );
    const normIdx = currentPrediction.classes.indexOf('NORM');
    isNormOnlyAboveCutoff =
      normIdx !== -1 &&
      currentPrediction.fusion.predictions[normIdx] === 1 &&
      abnormalAboveCutoff.length === 0;
  }

  const isSignalReadyToReview = Boolean(
    parsedData && parsedData.length > 0 && validationSummary?.valid
  );
  const needsLeadOrderConfirmation = Boolean(
    validationSummary &&
    sourceKind === 'upload' &&
    validationSummary.structuralValid &&
    validationSummary.protocol.leadOrder !== 'explicit_ptbxl'
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
      {/* Interactive Six-Stage Workflow Rail */}
      <div className="workflow-shell">
        <nav className="workflow-rail" aria-label="ECG Analysis Workflow Stages">
          {stages.map((st) => {
            const isBlocked = st.state === 'blocked';
            return (
              <button
                key={st.id}
                type="button"
                id={`workflow-stage-${st.id}`}
                onClick={() => handleStageClick(st.id)}
                aria-disabled={isBlocked}
                aria-current={st.state === 'current' ? 'step' : undefined}
                title={isBlocked ? st.blockedReason || 'Stage locked' : st.description}
                className={`workflow-step-btn workflow-step-btn--${st.state}`}
              >
                <div className="workflow-step-top">
                  <span>STEP {st.stepNumber}</span>
                  <span
                    className="workflow-step-state"
                    style={{ display: 'inline-flex', alignItems: 'center', gap: '0.25rem' }}
                  >
                    {st.state === 'completed' && (
                      <CheckCircle2 size={12} color="var(--status-norm)" aria-hidden="true" />
                    )}
                    {st.state === 'error' && (
                      <AlertCircle size={12} color="var(--status-alert)" aria-hidden="true" />
                    )}
                    {st.state === 'processing' && (
                      <Loader2 size={12} className="spin" aria-hidden="true" />
                    )}
                    {st.state === 'blocked' && <Lock size={11} aria-hidden="true" />}
                    <span>{st.state}</span>
                  </span>
                </div>
                <span className="workflow-step-label">{st.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Live Accessible Status / Prerequisite Strip */}
        <div
          role="status"
          aria-live="polite"
          className={`workflow-prereq-bar ${stageNotice?.tone === 'error'
            ? 'workflow-prereq-bar--error'
            : stageNotice?.tone === 'blocked'
              ? 'workflow-prereq-bar--blocked'
              : ''
            }`}
        >
          <span>
            {stageNotice
              ? stageNotice.message
              : currentPrediction
                ? 'Analysis complete. Review uncalibrated model scores below or trigger Step 06 (Export PDF).'
                : validationSummary?.valid
                  ? 'Signal validated (1000 × 12 @ 100 Hz, mV, leads I–V6). Review waveforms below, then run Step 04 (Analyze).'
                  : 'Step 01 (Import): Select a 12-lead CSV file or load a reference sample.'}
          </span>
          {currentPrediction && (
            <button
              type="button"
              onClick={handleExportPdf}
              disabled={isExportingPdf}
              className="btn btn-secondary btn-sm"
            >
              <FileDown size={13} aria-hidden="true" />
              <span>{isExportingPdf ? 'Exporting PDF...' : 'Export PDF'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Heading Band */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-end',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '1rem',
        }}
      >
        <div>
          <h1>Analyze an ECG</h1>
          <p style={{ marginTop: '0.3rem' }}>
            Import a 10-second 12-lead recording, verify protocol requirements, inspect waveforms, and run frozen Phase 5 Scalogram–Phasogram inference.
          </p>
        </div>

        <div
          className="font-mono"
          style={{
            fontSize: '0.78rem',
            padding: '0.45rem 0.85rem',
            background: 'var(--bg-surface)',
            border: '1px solid var(--border-hairline)',
            borderRadius: 'var(--radius-sm)',
            color: 'var(--text-secondary)',
          }}
        >
          PROTOCOL: 1000 × 12 · 100 HZ · MILLIVOLTS (MV)
        </div>
      </div>

      {/* Section 1 & 2: Import + Inspectable Validation Summary */}
      <section ref={importRef} className="instrument-panel" aria-labelledby="import-section-heading">
        <div className="panel-header">
          <div>
            <h2 id="import-section-heading" className="panel-title">
              1. Signal Import & 2. Protocol Validation
            </h2>
            <p className="panel-desc">
              UTF-8 CSV containing 1000 contiguous rows in PTB-XL order: I, II, III, aVR, aVL, aVF, and V1–V6.
            </p>
          </div>

          <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={() => setShowSampleSelector((s) => !s)}
              className="btn btn-secondary btn-sm"
              aria-expanded={showSampleSelector}
              aria-controls="sample-selector-tray"
            >
              <span>{showSampleSelector ? 'Hide Sample Downloads' : 'Sample Library & Downloads'}</span>
            </button>

            <button
              type="button"
              onClick={() =>
                handleLoadRealPtbxl(
                  '/PTB_XL_Test_Patient_00161_MI.csv',
                  'PTB_XL_Test_Patient_00161_MI.csv',
                  'ptbxl_test'
                )
              }
              disabled={isAnalyzing}
              className="btn btn-secondary btn-sm"
              id="load-real-test-btn"
              title="Load real patient-disjoint PTB-XL test record #00161 (MI reference label)"
            >
              <span>Load PTB-XL 00161 (MI)</span>
            </button>

            <button
              type="button"
              onClick={() =>
                handleLoadRealPtbxl(
                  '/PTB_XL_Patient_00029_NORM.csv',
                  'PTB_XL_Patient_00029_NORM.csv',
                  'ptbxl_train'
                )
              }
              disabled={isAnalyzing}
              className="btn btn-secondary btn-sm"
              id="load-real-norm-btn"
              title="Load real PTB-XL record #00029 (NORM reference label)"
            >
              <span>Load PTB-XL 00029 (NORM)</span>
            </button>

            <button
              type="button"
              onClick={handleLoadSyntheticDemo}
              disabled={isAnalyzing}
              className="btn btn-secondary btn-sm"
              id="load-sample-btn"
              title="Load mathematical synthetic sinus demonstration (NOT a real patient ECG)"
            >
              <FlaskConical size={13} aria-hidden="true" />
              <span>Synthetic Demo (Not Patient Data)</span>
            </button>
          </div>
        </div>

        {/* Expandable Sample Download / Selection Tray */}
        {showSampleSelector && (
          <div
            id="sample-selector-tray"
            style={{
              padding: '1rem 1.5rem',
              borderBottom: '1px solid var(--border-hairline)',
              background: 'var(--bg-surface-tinted)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '0.85rem',
            }}
          >
            <div style={{ fontSize: '0.84rem', color: 'var(--text-primary)' }}>
              <strong>Reference CSVs:</strong> Download or load formatted 1000 × 12 CSV files conforming to PTB-XL lead order (`100 Hz`, `mV`).
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <a
                href="/PTB_XL_Test_Patient_00161_MI.csv"
                download="PTB_XL_Test_Patient_00161_MI.csv"
                className="btn btn-secondary btn-sm"
              >
                <Download size={13} aria-hidden="true" />
                <span>Download 00161 (MI) CSV</span>
              </a>
              <a
                href="/PTB_XL_Patient_00029_NORM.csv"
                download="PTB_XL_Patient_00029_NORM.csv"
                className="btn btn-secondary btn-sm"
              >
                <Download size={13} aria-hidden="true" />
                <span>Download 00029 (NORM) CSV</span>
              </a>
            </div>
          </div>
        )}

        <div className="panel-split">
          {/* Left Pane: CSV File Dropzone */}
          <div className="panel-split-pane" style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
            <div
              className={`calibrated-dropzone ${isDragging ? 'calibrated-dropzone--dragging' : ''} ${isAnalyzing ? 'disabled' : ''
                }`}
              onClick={() => {
                if (!isAnalyzing) fileInputRef.current?.click();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                if (!isAnalyzing) setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                if (!isAnalyzing && e.dataTransfer.files?.[0]) {
                  ingestFile(e.dataTransfer.files[0], 'upload');
                }
              }}
              tabIndex={0}
              role="button"
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  if (!isAnalyzing) fileInputRef.current?.click();
                }
              }}
              aria-label="Choose or drag and drop 12-lead ECG CSV file"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv"
                style={{ display: 'none' }}
                onChange={(e) => {
                  if (e.target.files?.[0]) {
                    ingestFile(e.target.files[0], 'upload');
                  }
                }}
              />

              <div className="dropzone-icon" aria-hidden="true">
                <UploadCloud size={22} />
              </div>

              <div className="dropzone-label">
                {file
                  ? file.name
                  : currentPrediction
                    ? `Loaded SQLite Record: ${currentPrediction.filename}`
                    : 'Select or drop a 12-lead ECG .csv file'}
              </div>
              <div className="dropzone-sub">
                Exact 1000 rows × 12 columns required. Incompatible units, sample rates, lead orders, or metadata columns are rejected without resampling or rescaling.
              </div>

              {validationSummary && (
                <div
                  className={`badge ${validationSummary.valid
                    ? 'badge-emerald'
                    : validationSummary.errorMessage
                      ? 'badge-crimson'
                      : 'badge-amber'
                    }`}
                >
                  {validationSummary.valid ? (
                    <FileCheck size={12} aria-hidden="true" />
                  ) : (
                    <AlertCircle size={12} aria-hidden="true" />
                  )}
                  <span>
                    {validationSummary.valid
                      ? `Validated · ${validationSummary.rowCount}×${validationSummary.colCount}`
                      : validationSummary.errorMessage
                        ? 'Validation Failed'
                        : 'Confirm Protocol'}
                  </span>
                </div>
              )}
            </div>

            {sourceKind === 'synthetic' && (
              <div className="academic-disclaimer" role="note">
                <FlaskConical size={16} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
                <div>
                  <strong>SYNTHETIC DEMONSTRATION WAVEFORM:</strong> Generated mathematically (60 bpm idealized PQRST waves) strictly for UI and pipeline verification. It does <strong>not</strong> represent a real patient ECG recording.
                </div>
              </div>
            )}

            <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              <strong>Supported Input Format:</strong> UTF-8 <code>.csv</code> (up to 10 MB), optional single header row (<code>I, II, III, aVR, aVL, aVF, V1..V6</code> or explicitly confirmed <code>lead_0..lead_11</code>), and 1000 contiguous samples spanning 10.0 s at 100 Hz in millivolts (mV).
            </div>
          </div>

          {/* Right Pane: Inspectable Validation Summary */}
          <div ref={validateRef} className="panel-split-pane" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span
                className="font-mono"
                style={{
                  fontSize: '0.78rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  color: 'var(--text-secondary)',
                }}
              >
                Inspectable Validation Summary
              </span>
              {validationSummary && (
                <button
                  type="button"
                  onClick={() => setShowValidationPanel((v) => !v)}
                  className="btn btn-secondary btn-sm"
                  aria-expanded={showValidationPanel}
                >
                  <Eye size={13} aria-hidden="true" />
                  <span>{showValidationPanel ? 'Collapse' : 'Inspect'}</span>
                </button>
              )}
            </div>

            {!validationSummary ? (
              <div style={{ padding: '1.5rem 0', color: 'var(--text-muted)', fontSize: '0.86rem' }}>
                Import a CSV file or select a sample on the left to inspect structural checks, anatomical lead ordering, numeric finiteness, sampling frequency, and physical voltage units.
              </div>
            ) : (
              showValidationPanel && (
                <>
                  {/* Explicit Protocol Confirmations for External Uploads (Never Silently Inferred) */}
                  {sourceKind === 'upload' && (
                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: needsLeadOrderConfirmation ? '1fr' : '1fr 1fr',
                        gap: '0.75rem',
                        paddingBottom: '0.9rem',
                        borderBottom: '1px solid var(--border-hairline)',
                      }}
                    >
                      <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.78rem', fontWeight: 600 }}>
                        <span>Declared Sampling Rate</span>
                        <select
                          aria-label="Declared Sampling Rate"
                          className="protocol-select"
                          value={validationSummary.protocol.samplingRateHz}
                          disabled={isAnalyzing}
                          onChange={(e) =>
                            handleProtocolChange(
                              e.target.value as DeclaredSamplingRate,
                              validationSummary.protocol.amplitudeUnit
                            )
                          }
                        >
                          <option value="unknown">Unspecified (Unknown)</option>
                          <option value="100">100 Hz (PTB-XL Standard)</option>
                          <option value="250">250 Hz (Incompatible)</option>
                          <option value="500">500 Hz (Incompatible)</option>
                          <option value="other">Other Rate (Incompatible)</option>
                        </select>
                      </label>

                      <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.78rem', fontWeight: 600 }}>
                        <span>Declared Amplitude Units</span>
                        <select
                          aria-label="Declared Amplitude Units"
                          className="protocol-select"
                          value={validationSummary.protocol.amplitudeUnit}
                          disabled={isAnalyzing}
                          onChange={(e) =>
                            handleProtocolChange(
                              validationSummary.protocol.samplingRateHz,
                              e.target.value as DeclaredAmplitudeUnit
                            )
                          }
                        >
                          <option value="unknown">Unspecified (Unknown)</option>
                          <option value="mV">Millivolts (mV)</option>
                          <option value="uV">Microvolts (µV — Incompatible)</option>
                          <option value="adc_or_other">Raw ADC Counts / Other (Incompatible)</option>
                        </select>
                      </label>

                      {needsLeadOrderConfirmation && (
                        <label style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.78rem', fontWeight: 600 }}>
                          <span>Declared Anatomical Lead Order (Columns 1–12)</span>
                          <select
                            aria-label="Declared Anatomical Lead Order"
                            className="protocol-select"
                            value={validationSummary.protocol.leadOrder}
                            disabled={isAnalyzing}
                            onChange={(e) =>
                              handleProtocolChange(
                                validationSummary.protocol.samplingRateHz,
                                validationSummary.protocol.amplitudeUnit,
                                e.target.value as DeclaredLeadOrder
                              )
                            }
                          >
                            <option value="unspecified">Unspecified (Confirm Anatomy Before Proceeding)</option>
                            <option value="confirmed_ptbxl">Confirmed PTB-XL Order (I, II, III, aVR, aVL, aVF, V1–V6)</option>
                            <option value="incompatible">Different / Mixed Lead Order (Incompatible — Do Not Reorder)</option>
                          </select>
                        </label>
                      )}
                    </div>
                  )}

                  {/* Rule-by-rule Validation List */}
                  <div className="checklist-list">
                    {validationSummary.checks.map((chk) => (
                      <div key={chk.id} className="checklist-row">
                        <div>
                          <div className="checklist-title">{chk.label}</div>
                          <div className="checklist-detail">{chk.detail}</div>
                        </div>
                        <span
                          className={`badge ${chk.status === 'pass'
                            ? 'badge-emerald'
                            : chk.status === 'fail'
                              ? 'badge-crimson'
                              : 'badge-amber'
                            }`}
                        >
                          {chk.status === 'pass' ? 'PASS' : chk.status === 'fail' ? 'FAIL' : 'CONFIRM'}
                        </span>
                      </div>
                    ))}
                  </div>
                </>
              )
            )}
          </div>
        </div>

        {/* Footer Execution Strip */}
        <div
          style={{
            padding: '1rem 1.5rem',
            borderTop: '1px solid var(--border-hairline)',
            background: 'var(--bg-surface-subtle)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '0.85rem',
          }}
        >
          <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              id="run-inference-btn"
              onClick={handleRunInference}
              disabled={!file || !validationSummary?.valid || isAnalyzing}
              className="btn btn-primary"
              aria-label="Execute AI Inference"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 size={15} className="spin" aria-hidden="true" />
                  <span>Computing CWT & Dual CNNs...</span>
                </>
              ) : (
                <>
                  <Play size={15} fill="currentColor" aria-hidden="true" />
                  <span>Execute AI Inference</span>
                </>
              )}
            </button>

            {(file || currentPrediction) && (
              <button
                type="button"
                onClick={handleReset}
                disabled={isAnalyzing}
                className="btn btn-secondary"
                aria-label="Clear current ECG session"
              >
                <RotateCcw size={14} aria-hidden="true" />
                <span>Clear Session</span>
              </button>
            )}
          </div>

          <span className="font-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            50:50 Scalogram + Phasogram Fusion · Validation Cutoffs Locked
          </span>
        </div>

        {(validationSummary?.errorMessage || inferenceError || pdfExportError) && (
          <div style={{ padding: '0 1.5rem 1.25rem' }}>
            <div className="error-banner" role="alert">
              <AlertCircle size={17} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
              <span>{inferenceError || pdfExportError || validationSummary?.errorMessage}</span>
            </div>
          </div>
        )}
      </section>

      {/* Section 3: Signal Review */}
      <div ref={reviewRef}>
        {isSignalReadyToReview && parsedData ? (
          <WaveformViewer
            ecgData={parsedData}
            samplingRate={100}
            unitLabel="mV"
            title={`3. Signal Review: ${file?.name || currentPrediction?.filename || 'ECG Recording'} (${parsedData.length} × 12)`}
          />
        ) : currentPrediction && !parsedData ? (
          <section className="instrument-panel" style={{ padding: '1.75rem 1.5rem', textAlign: 'center' }}>
            <h3>3. Raw Waveform Unavailable for Stored Record</h3>
            <p style={{ margin: '0.4rem auto 0', fontSize: '0.86rem' }}>
              This persisted SQLite entry predates raw-array storage or contains an unreadable waveform sample array; model scores and stored CWT maps remain intact below.
            </p>
          </section>
        ) : (
          <section className="instrument-panel" style={{ padding: '2.25rem 1.5rem', textAlign: 'center' }}>
            <div style={{ display: 'inline-flex', flexDirection: 'column', alignItems: 'center', gap: '0.6rem', maxWidth: '50ch' }}>
              <Layers size={28} color="var(--text-muted)" aria-hidden="true" />
              <h3>3. Signal Review Locked</h3>
              <p style={{ fontSize: '0.86rem' }}>
                {!validationSummary
                  ? 'Import a 12-lead ECG CSV file in Step 01 to inspect signals on the calibrated grid.'
                  : validationSummary.errorMessage
                    ? 'Signal review is disabled because validation failed. Resolve the validation error above or choose another file.'
                    : 'Confirm declared sampling rate (100 Hz), units (mV), and anatomical lead order (I–V6) in Step 02 Validation to unlock the waveform viewer.'}
              </p>
            </div>
          </section>
        )}
      </div>

      {/* Section 5 & 6: Cohesive Scrollable Research Results & PDF Export */}
      {currentPrediction && (
        <div
          ref={resultsRef}
          id="analysis-results"
          style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}
        >
          {/* Mandatory Non-Clinical Research Disclaimer */}
          <div className="academic-disclaimer" role="note">
            <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
            <div>
              <strong>RESEARCH &amp; EDUCATION PROTOTYPE OUTPUT:</strong> {currentPrediction.disclaimer}{' '}
              Scores shown below are uncalibrated dual-branch CNN outputs trained on PTB-XL under patient-disjoint splits; they are not clinical diagnoses or calibrated post-test probabilities.
            </div>
          </div>

          {/* Results Summary Header */}
          <section
            className="instrument-panel"
            style={{
              padding: '1.25rem 1.5rem',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '1rem',
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
                <h2 style={{ fontSize: '1.22rem', overflowWrap: 'anywhere' }}>
                  5. Ensemble Output Summary: {currentPrediction.filename}
                </h2>

                {isNormOnlyAboveCutoff ? (
                  <span className="badge badge-emerald">Threshold Flag: NORM Only (≥ Cutoff)</span>
                ) : abnormalAboveCutoff.length > 0 ? (
                  <span className="badge badge-crimson">
                    Above Model Cutoff: {abnormalAboveCutoff.join(', ')}
                  </span>
                ) : (
                  <span className="badge badge-neutral">Below All Model Cutoffs</span>
                )}

                {sourceKind === 'synthetic' && (
                  <span className="badge badge-amber">SYNTHETIC DEMO INPUT</span>
                )}

                <span className="badge badge-teal">
                  {currentPrediction.processing_time_ms.toFixed(0)} ms
                </span>
              </div>

              <div
                className="font-mono"
                style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: '0.35rem' }}
              >
                Session Audit ID: <strong>{currentPrediction.id}</strong> • Persisted in local SQLite
                {currentPrediction.protocol_metadata && (
                  <>
                    {' '}
                    • Protocol:{' '}
                    <code>
                      rate={currentPrediction.protocol_metadata.sampling_rate_provenance}, unit=
                      {currentPrediction.protocol_metadata.amplitude_unit_provenance}, leads=
                      {currentPrediction.protocol_metadata.lead_order_provenance}
                    </code>
                  </>
                )}
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
              <button
                type="button"
                onClick={() => onNavigate('history')}
                className="btn btn-secondary"
              >
                <span>Open Audit History</span>
              </button>

              <button
                type="button"
                id="export-pdf-report-btn"
                onClick={handleExportPdf}
                disabled={isExportingPdf}
                className="btn btn-primary"
                aria-label="Export Research Summary PDF Report"
              >
                {isExportingPdf ? (
                  <Loader2 size={15} className="spin" aria-hidden="true" />
                ) : (
                  <FileDown size={15} aria-hidden="true" />
                )}
                <span>{isExportingPdf ? 'Generating PDF...' : '6. Export PDF Report'}</span>
              </button>
            </div>
          </section>

          {/* Per-Class Model Output Scores & Cutoffs Table */}
          <section className="instrument-panel" aria-labelledby="ensemble-table-title">
            <div className="panel-header">
              <div>
                <h3 id="ensemble-table-title" className="panel-title">
                  Branch Output Scores &amp; Phase 5 Threshold Evaluation
                </h3>
                <p className="panel-desc">
                  Scalogram CNN, Phasogram CNN, and exact 50:50 fusion sigmoid scores (uncalibrated outputs compared against frozen validation cutoffs; not clinical probabilities)
                </p>
              </div>
              <span className="badge badge-emerald">Phase 5 Fixed Cutoffs</span>
            </div>

            <div className="table-wrap">
              <table className="synora-table">
                <thead>
                  <tr>
                    <th style={{ width: '25%' }}>PTB-XL Superclass</th>
                    <th style={{ width: '13%' }}>Scalogram Score</th>
                    <th style={{ width: '13%' }}>Phasogram Score</th>
                    <th style={{ width: '23%' }}>50:50 Fusion Score</th>
                    <th style={{ width: '13%' }}>Val Cutoff</th>
                    <th style={{ width: '13%' }}>Threshold Flag</th>
                  </tr>
                </thead>
                <tbody>
                  {currentPrediction.classes.map((cls, idx) => {
                    const sProb = currentPrediction.scalogram.probabilities[idx];
                    const pProb = currentPrediction.phasogram.probabilities[idx];
                    const fProb = currentPrediction.fusion.probabilities[idx];
                    const thresh = currentPrediction.fusion.thresholds[idx];
                    const isPos = currentPrediction.fusion.predictions[idx] === 1;
                    const details = CLASS_DETAILS[cls as DiagnosticClass];

                    return (
                      <tr
                        key={cls}
                        style={{
                          background: isPos
                            ? cls === 'NORM'
                              ? 'rgba(4, 120, 87, 0.04)'
                              : 'rgba(185, 28, 28, 0.04)'
                            : undefined,
                        }}
                      >
                        <td>
                          <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.65rem' }}>
                            <span
                              className="font-mono"
                              style={{
                                fontWeight: 700,
                                color: details ? details.color : 'inherit',
                                fontSize: '0.94rem',
                              }}
                            >
                              {cls}
                            </span>
                            <div>
                              <div style={{ fontWeight: 600, fontSize: '0.86rem' }}>
                                {details ? details.name : cls}
                              </div>
                              <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                                {details ? details.description : ''}
                              </div>
                            </div>
                          </div>
                        </td>

                        <td className="font-mono">{(sProb * 100).toFixed(1)}%</td>
                        <td className="font-mono">{(pProb * 100).toFixed(1)}%</td>

                        <td>
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                            <div
                              className="font-mono"
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                fontSize: '0.84rem',
                                maxWidth: '170px',
                              }}
                            >
                              <strong
                                style={{
                                  color: isPos
                                    ? cls === 'NORM'
                                      ? 'var(--status-norm)'
                                      : 'var(--status-alert)'
                                    : 'var(--text-primary)',
                                }}
                              >
                                {(fProb * 100).toFixed(2)}%
                              </strong>
                              <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                                T:{(thresh * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div
                              className="prob-track"
                              title={`Fusion Score ${(fProb * 100).toFixed(1)}% vs Cutoff ${(thresh * 100).toFixed(1)}%`}
                            >
                              <div
                                className="prob-fill"
                                style={{
                                  width: `${Math.min(fProb * 100, 100)}%`,
                                  background: isPos
                                    ? cls === 'NORM'
                                      ? 'var(--status-norm)'
                                      : 'var(--status-alert)'
                                    : 'var(--accent-teal)',
                                }}
                              />
                              <div
                                className="prob-cutoff-tick"
                                style={{ left: `${Math.min(Math.max(thresh * 100, 0), 100)}%` }}
                              />
                            </div>
                          </div>
                        </td>

                        <td className="font-mono" style={{ color: 'var(--text-secondary)' }}>
                          {thresh.toFixed(4)}
                        </td>

                        <td>
                          {isPos ? (
                            <span
                              className={`badge ${cls === 'NORM' ? 'badge-emerald' : 'badge-crimson'
                                }`}
                            >
                              <CheckCircle2 size={12} aria-hidden="true" />
                              <span>≥ Cutoff</span>
                            </span>
                          ) : (
                            <span className="badge badge-neutral">
                              <XCircle size={12} aria-hidden="true" />
                              <span>&lt; Cutoff</span>
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Bilateral Actual Model CWT Wavelet Evidence */}
          <div className="grid-bilateral">
            <section className="instrument-panel">
              <div className="panel-header">
                <div>
                  <h3 className="panel-title">CWT Scalogram (Spectral Energy)</h3>
                  <p className="panel-desc">
                    Actual backend model tensor for Lead I (Channel 0) · {currentPrediction.filename}
                  </p>
                </div>
                {currentPrediction.scalogram_image_b64 && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownloadImage(currentPrediction.scalogram_image_b64, 'Scalogram_Lead_I')
                    }
                    className="btn btn-secondary btn-sm"
                  >
                    <Download size={13} aria-hidden="true" />
                    <span>PNG</span>
                  </button>
                )}
              </div>

              <div style={{ padding: '1rem', display: 'flex', justifyContent: 'center' }}>
                {currentPrediction.scalogram_image_b64 ? (
                  <img
                    src={`data:image/png;base64,${currentPrediction.scalogram_image_b64}`}
                    alt={`Lead I Continuous Wavelet Transform Scalogram for ${currentPrediction.filename}`}
                    style={{
                      width: '100%',
                      maxWidth: '460px',
                      height: 'auto',
                      border: '1px solid var(--border-hairline)',
                    }}
                  />
                ) : (
                  <div style={{ padding: '2rem', color: 'var(--text-muted)' }}>
                    Scalogram image unavailable
                  </div>
                )}
              </div>

              <div
                style={{
                  padding: '0.9rem 1.25rem',
                  borderTop: '1px solid var(--border-hairline)',
                  fontSize: '0.82rem',
                  color: 'var(--text-secondary)',
                }}
              >
                <strong>Axes &amp; Pipeline:</strong> X-axis = 0.0–10.0 s (1000 samples @ 100 Hz); Y-axis = log-spaced cmor2.0-1.0 scales (0.5–40.0 Hz, lower=low freq) computed after per-lead StandardScaler on Record <code>{currentPrediction.id.slice(0, 8)}</code>. Note: CNN ingests all 12 leads; thumbnail renders Lead I.
              </div>
            </section>

            <section className="instrument-panel">
              <div className="panel-header">
                <div>
                  <h3 className="panel-title">CWT Phasogram (Instantaneous Phase)</h3>
                  <p className="panel-desc">
                    Actual backend model tensor for Lead I (Channel 0) · {currentPrediction.filename}
                  </p>
                </div>
                {currentPrediction.phasogram_image_b64 && (
                  <button
                    type="button"
                    onClick={() =>
                      handleDownloadImage(currentPrediction.phasogram_image_b64, 'Phasogram_Lead_I')
                    }
                    className="btn btn-secondary btn-sm"
                  >
                    <Download size={13} aria-hidden="true" />
                    <span>PNG</span>
                  </button>
                )}
              </div>

              <div style={{ padding: '1rem', display: 'flex', justifyContent: 'center' }}>
                {currentPrediction.phasogram_image_b64 ? (
                  <img
                    src={`data:image/png;base64,${currentPrediction.phasogram_image_b64}`}
                    alt={`Lead I Continuous Wavelet Transform Phasogram for ${currentPrediction.filename}`}
                    style={{
                      width: '100%',
                      maxWidth: '460px',
                      height: 'auto',
                      border: '1px solid var(--border-hairline)',
                    }}
                  />
                ) : (
                  <div style={{ padding: '2rem', color: 'var(--text-muted)' }}>
                    Phasogram image unavailable
                  </div>
                )}
              </div>

              <div
                style={{
                  padding: '0.9rem 1.25rem',
                  borderTop: '1px solid var(--border-hairline)',
                  fontSize: '0.82rem',
                  color: 'var(--text-secondary)',
                }}
              >
                <strong>Axes &amp; Pipeline:</strong> X-axis = 0.0–10.0 s (1000 samples @ 100 Hz); Y-axis = normalized phase arg(W(s, τ)) ∈ [0, 1] across 0.5–40.0 Hz paired with Scalogram for Record <code>{currentPrediction.id.slice(0, 8)}</code>.
              </div>
            </section>
          </div>

          {/* Modality Agreement & Mathematical Formula */}
          <div className="grid-bilateral">
            <section className="instrument-panel">
              <div className="panel-header">
                <h3 className="panel-title">
                  <TrendingUp size={16} color="var(--accent-teal)" aria-hidden="true" />
                  <span>Modality Branch Consensus</span>
                </h3>
              </div>
              <div className="panel-body">
                <div className="checklist-list">
                  {currentPrediction.classes.map((cls, idx) => {
                    const scaloPos = currentPrediction.scalogram.predictions[idx] === 1;
                    const phasoPos = currentPrediction.phasogram.predictions[idx] === 1;
                    const fusionPos = currentPrediction.fusion.predictions[idx] === 1;
                    const isNorm = cls === 'NORM';

                    let consensusText = 'Agreement';
                    let badgeClass = 'badge-neutral';
                    if (scaloPos && phasoPos) {
                      consensusText = 'Both ≥ Cutoff';
                      badgeClass = isNorm ? 'badge-emerald' : 'badge-crimson';
                    } else if (!scaloPos && !phasoPos) {
                      consensusText = 'Both < Cutoff';
                      badgeClass = isNorm ? 'badge-neutral' : 'badge-emerald';
                    } else {
                      consensusText = scaloPos ? 'Scalogram Only ≥ Cutoff' : 'Phasogram Only ≥ Cutoff';
                      badgeClass = 'badge-amber';
                    }

                    return (
                      <div key={cls} className="checklist-row" style={{ alignItems: 'center' }}>
                        <span className="font-mono" style={{ fontWeight: 700 }}>
                          {cls}
                        </span>
                        <span className={`badge ${badgeClass}`}>{consensusText}</span>
                        <span
                          className="font-mono"
                          style={{
                            fontSize: '0.78rem',
                            fontWeight: 600,
                            color: fusionPos
                              ? isNorm
                                ? 'var(--status-norm)'
                                : 'var(--status-alert)'
                              : 'var(--text-secondary)',
                          }}
                        >
                          Fusion: {fusionPos ? '≥ CUTOFF' : '< CUTOFF'}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </section>

            <section className="instrument-panel">
              <div className="panel-header">
                <h3 className="panel-title">
                  <Percent size={16} color="var(--accent-teal)" aria-hidden="true" />
                  <span>Fixed 50:50 Ensemble Specification</span>
                </h3>
              </div>
              <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <div
                  className="font-mono"
                  style={{
                    padding: '0.85rem 1rem',
                    background: 'var(--bg-surface-tinted)',
                    border: '1px solid var(--border-hairline)',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.84rem',
                    color: 'var(--accent-teal)',
                  }}
                >
                  Score_fusion(c) = 0.5 × σ(Logits_scalo) + 0.5 × σ(Logits_phaso)
                </div>

                <div className="checklist-list">
                  <div className="checklist-row">
                    <span>Scalogram Branch Weight</span>
                    <strong className="font-mono">50.0% (Frozen)</strong>
                  </div>
                  <div className="checklist-row">
                    <span>Phasogram Branch Weight</span>
                    <strong className="font-mono">50.0% (Frozen)</strong>
                  </div>
                  <div className="checklist-row">
                    <span>Threshold Policy</span>
                    <strong className="font-mono">Phase 5 Val-Tuned</strong>
                  </div>
                </div>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
};
