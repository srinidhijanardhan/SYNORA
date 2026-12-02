/**
 * SYNORA — Six-Stage ECG Analysis Workflow State Machine
 *
 * Explicit states:
 *   - pending
 *   - current
 *   - completed
 *   - blocked
 *   - error
 *   - processing
 *
 * Stages:
 *   Import -> Validate -> Review Signal -> Analyze -> Results -> Export PDF
 */

import { PredictionResponse, ValidationSummary, WorkflowStageDescriptor } from '../types';

export interface WorkflowContext {
  hasFileOrRecord: boolean;
  hasRawSignal: boolean;
  validationSummary: ValidationSummary | null;
  activePrediction: PredictionResponse | null;
  hasAnalyzableFile: boolean;
  isAnalyzing: boolean;
  inferenceError: string | null;
  isExportingPdf: boolean;
  pdfExportError: string | null;
  pdfExportedForCurrent: boolean;
  signalReviewed: boolean;
  focusedStage: 'import' | 'validate' | 'review' | 'analyze' | 'results' | 'export' | null;
}

export function computeWorkflowStages(ctx: WorkflowContext): WorkflowStageDescriptor[] {
  const {
    hasFileOrRecord,
    hasRawSignal,
    validationSummary,
    activePrediction,
    hasAnalyzableFile,
    isAnalyzing,
    inferenceError,
    isExportingPdf,
    pdfExportError,
    pdfExportedForCurrent,
    signalReviewed,
    focusedStage,
  } = ctx;

  const isValidated = Boolean(validationSummary?.valid);
  const hasValidationError = Boolean(validationSummary && validationSummary.errorMessage);
  const needsProtocolConfirm = Boolean(
    validationSummary &&
      validationSummary.structuralValid &&
      !validationSummary.valid &&
      !validationSummary.errorMessage
  );
  const hasResults = Boolean(activePrediction && !isAnalyzing);

  // 1. IMPORT
  const importStage: WorkflowStageDescriptor = {
    id: 'import',
    stepNumber: '01',
    label: 'Import',
    state: !hasFileOrRecord
      ? 'current'
      : focusedStage === 'import'
      ? 'current'
      : 'completed',
    interactive: !isAnalyzing,
    description: hasFileOrRecord
      ? 'Select another CSV file or load a PTB-XL sample.'
      : 'Open file chooser or select a PTB-XL sample recording.',
    blockedReason: isAnalyzing ? 'Cannot switch input while inference is running.' : null,
  };

  // 2. VALIDATE
  let validateState: WorkflowStageDescriptor['state'] = 'blocked';
  let validateBlockedReason: string | null = null;
  if (!hasFileOrRecord || !validationSummary) {
    validateState = 'blocked';
    validateBlockedReason = 'Select a 12-lead ECG CSV file or sample in Step 01 (Import) first.';
  } else if (hasValidationError) {
    validateState = 'error';
  } else if (needsProtocolConfirm) {
    validateState = 'current';
  } else if (isValidated) {
    validateState = focusedStage === 'validate' ? 'current' : 'completed';
  }

  const validateStage: WorkflowStageDescriptor = {
    id: 'validate',
    stepNumber: '02',
    label: 'Validate',
    state: validateState,
    interactive: Boolean(hasFileOrRecord && validationSummary),
    description: isValidated
      ? 'Inspect verified CSV schema, 100 Hz rate, and mV unit checks.'
      : hasValidationError
      ? 'Inspect failed validation diagnostics.'
      : 'Confirm sampling frequency (100 Hz) and voltage units (mV).',
    blockedReason: validateBlockedReason,
  };

  // 3. REVIEW SIGNAL
  let reviewState: WorkflowStageDescriptor['state'] = 'blocked';
  let reviewBlockedReason: string | null = null;
  if (!isValidated || !hasRawSignal) {
    reviewState = 'blocked';
    reviewBlockedReason = !hasFileOrRecord
      ? 'Signal review requires importing and validating a 1000 × 12 ECG CSV.'
      : hasValidationError
      ? 'Signal review is blocked until validation errors in Step 02 are resolved.'
      : 'Confirm sampling frequency (100 Hz) and mV units in Step 02 before reviewing signal.';
  } else if (hasResults) {
    reviewState = focusedStage === 'review' ? 'current' : 'completed';
  } else if (focusedStage === 'review' || !signalReviewed) {
    reviewState = 'current';
  } else {
    reviewState = 'completed';
  }

  const reviewStage: WorkflowStageDescriptor = {
    id: 'review',
    stepNumber: '03',
    label: 'Review Signal',
    state: reviewState,
    interactive: isValidated && hasRawSignal,
    description: 'Jump to the calibrated 12-lead ECG signal viewer.',
    blockedReason: reviewBlockedReason,
  };

  // 4. ANALYZE
  let analyzeState: WorkflowStageDescriptor['state'] = 'blocked';
  let analyzeBlockedReason: string | null = null;
  if (isAnalyzing) {
    analyzeState = 'processing';
    analyzeBlockedReason = 'Dual-branch CWT inference is currently running.';
  } else if (inferenceError) {
    analyzeState = 'error';
  } else if (!isValidated) {
    analyzeState = 'blocked';
    analyzeBlockedReason = !hasFileOrRecord
      ? 'Import and validate an ECG signal before running inference.'
      : hasValidationError
      ? 'Fix CSV or protocol validation errors in Step 02 before running inference.'
      : 'Confirm 100 Hz sampling frequency and mV units in Step 02 before analyzing.';
  } else if (hasResults) {
    analyzeState = 'completed';
  } else if (signalReviewed) {
    analyzeState = 'current';
  } else {
    analyzeState = 'pending';
  }

  const analyzeStage: WorkflowStageDescriptor = {
    id: 'analyze',
    stepNumber: '04',
    label: 'Analyze',
    state: analyzeState,
    interactive: isValidated && !isAnalyzing && (hasAnalyzableFile || Boolean(activePrediction)),
    description: isAnalyzing
      ? 'Running CWT and dual 2D-CNN inference...'
      : hasResults && !hasAnalyzableFile
      ? 'Loaded historical analysis record.'
      : 'Execute CWT Scalogram + Phasogram 50:50 fusion pipeline.',
    blockedReason: analyzeBlockedReason,
  };

  // 5. RESULTS
  let resultsState: WorkflowStageDescriptor['state'] = 'blocked';
  let resultsBlockedReason: string | null = null;
  if (isAnalyzing) {
    resultsState = 'blocked';
    resultsBlockedReason = 'Waiting for Step 04 (Analyze) inference pipeline to complete.';
  } else if (!hasResults) {
    resultsState = 'blocked';
    resultsBlockedReason = !isValidated
      ? 'Results unlock after importing, validating, and analyzing a recording.'
      : 'Execute Step 04 (Analyze) to generate multimodal model predictions.';
  } else {
    resultsState = focusedStage === 'results' || !pdfExportedForCurrent ? 'current' : 'completed';
  }

  const resultsStage: WorkflowStageDescriptor = {
    id: 'results',
    stepNumber: '05',
    label: 'Results',
    state: resultsState,
    interactive: hasResults,
    description: 'Inspect per-class probabilities, thresholds, wavelets, and fusion breakdown.',
    blockedReason: resultsBlockedReason,
  };

  // 6. EXPORT PDF
  let exportState: WorkflowStageDescriptor['state'] = 'blocked';
  let exportBlockedReason: string | null = null;
  if (isExportingPdf) {
    exportState = 'processing';
    exportBlockedReason = 'Generating PDF report stream...';
  } else if (pdfExportError) {
    exportState = 'error';
  } else if (!hasResults) {
    exportState = 'blocked';
    exportBlockedReason = 'PDF export unlocks after Step 05 (Results) becomes available.';
  } else if (pdfExportedForCurrent) {
    exportState = 'completed';
  } else {
    exportState = 'pending';
  }

  const exportStage: WorkflowStageDescriptor = {
    id: 'export',
    stepNumber: '06',
    label: 'Export PDF',
    state: exportState,
    interactive: hasResults && !isExportingPdf,
    description: 'Generate and download the ReportLab analysis PDF.',
    blockedReason: exportBlockedReason,
  };

  return [
    importStage,
    validateStage,
    reviewStage,
    analyzeStage,
    resultsStage,
    exportStage,
  ];
}
