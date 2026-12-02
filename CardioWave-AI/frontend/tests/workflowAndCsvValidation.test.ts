import assert from 'node:assert/strict';
import test from 'node:test';

import {
  computeLeadStatistics,
  createSyntheticDemonstrationCsv,
  deriveProtocolSubmissionMetadata,
  parseAndValidateEcgCsvText,
  updateSummaryProtocol,
} from '../src/utils/csvValidation';
import { computeWorkflowStages } from '../src/utils/workflow';
import type { PredictionResponse } from '../src/types';

function makeValidCsvText(header = 'I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6', rows = 1000): string {
  const lines: string[] = [];
  if (header) lines.push(header);
  for (let r = 0; r < rows; r++) {
    lines.push('0.1,0.2,0.1,-0.15,0.0,0.15,-0.05,0.02,0.1,0.18,0.12,0.05');
  }
  return lines.join('\n');
}

const dummyPrediction: PredictionResponse = {
  id: '11111111-1111-1111-1111-111111111111',
  timestamp: '2026-12-02T00:00:00Z',
  filename: 'PTB_XL_Test_Patient_00161_MI.csv',
  classes: ['CD', 'HYP', 'MI', 'NORM', 'STTC'],
  scalogram: {
    probabilities: [0.1, 0.1, 0.8, 0.1, 0.2],
    predictions: [0, 0, 1, 0, 0],
    thresholds: [0.4, 0.4, 0.4, 0.4, 0.4],
  },
  phasogram: {
    probabilities: [0.1, 0.1, 0.9, 0.1, 0.2],
    predictions: [0, 0, 1, 0, 0],
    thresholds: [0.4, 0.4, 0.4, 0.4, 0.4],
  },
  fusion: {
    probabilities: [0.1, 0.1, 0.85, 0.1, 0.2],
    predictions: [0, 0, 1, 0, 0],
    thresholds: [0.4, 0.4, 0.4, 0.4, 0.4],
  },
  scalogram_image_b64: '',
  phasogram_image_b64: '',
  processing_time_ms: 850,
  disclaimer: 'Research prototype only.',
};

test('uploaded CSV never silently infers unknown sampling rate or units', () => {
  const csv = makeValidCsvText();
  const parsed = parseAndValidateEcgCsvText(csv, {
    filename: 'external_patient.csv',
    fileSizeBytes: csv.length,
    sourceKind: 'upload',
  });

  assert.equal(parsed.summary.structuralValid, true);
  assert.equal(parsed.summary.valid, false);
  assert.equal(parsed.summary.protocol.samplingRateHz, 'unknown');
  assert.equal(parsed.summary.protocol.amplitudeUnit, 'unknown');

  // Incompatible 500 Hz must fail explicitly without silent resampling
  const wrongRate = updateSummaryProtocol(parsed.summary, '500', 'mV');
  assert.equal(wrongRate.valid, false);
  assert.match(wrongRate.errorMessage ?? '', /NOT be resampled/i);

  // Incompatible microvolts must fail explicitly without silent rescaling
  const wrongUnit = updateSummaryProtocol(parsed.summary, '100', 'uV');
  assert.equal(wrongUnit.valid, false);
  assert.match(wrongUnit.errorMessage ?? '', /NOT be silently rescaled/i);

  // Confirmed 100 Hz + mV unlocks validation cleanly when explicit I..V6 header is present
  const confirmed = updateSummaryProtocol(parsed.summary, '100', 'mV');
  assert.equal(confirmed.valid, true);
  assert.equal(confirmed.errorMessage, null);
});

test('generic lead_0..11 and headerless CSVs never silently assume anatomical I..V6 order', () => {
  const genericHeader = Array.from({ length: 12 }, (_, i) => `lead_${i}`).join(',');
  const genericCsv = makeValidCsvText(genericHeader, 1000);
  const parsedGeneric = parseAndValidateEcgCsvText(genericCsv, {
    filename: 'generic_channels.csv',
    fileSizeBytes: genericCsv.length,
    sourceKind: 'upload',
  });
  assert.equal(parsedGeneric.summary.structuralValid, true);
  assert.equal(parsedGeneric.summary.protocol.leadOrder, 'unspecified');
  assert.equal(parsedGeneric.summary.valid, false);

  // Even after confirming 100 Hz + mV, leadOrder unspecified must block validation
  const partialConfirm = updateSummaryProtocol(parsedGeneric.summary, '100', 'mV');
  assert.equal(partialConfirm.valid, false);

  // Incompatible lead order rejected cleanly without silent column reordering
  const badLeadOrder = updateSummaryProtocol(partialConfirm, '100', 'mV', 'incompatible');
  assert.equal(badLeadOrder.valid, false);
  assert.match(badLeadOrder.errorMessage ?? '', /will NOT be silently reordered/i);

  // Explicit anatomical confirmation unlocks validation & yields user_confirmed provenance
  const fullConfirm = updateSummaryProtocol(partialConfirm, '100', 'mV', 'confirmed_ptbxl');
  assert.equal(fullConfirm.valid, true);
  const uploadProto = deriveProtocolSubmissionMetadata(fullConfirm);
  assert.deepEqual(uploadProto, {
    sampling_rate_hz: '100',
    sampling_rate_source: 'user_confirmed',
    amplitude_unit: 'mV',
    amplitude_unit_source: 'user_confirmed',
    lead_order: 'confirmed_ptbxl',
    lead_order_source: 'user_confirmed',
  });

  // Curated built-in PTB-XL source preserves source_verified provenance
  const ptbCsv = makeValidCsvText('I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6', 1000);
  const parsedSample = parseAndValidateEcgCsvText(ptbCsv, {
    filename: 'PTB_XL_Test_Patient_00161_MI.csv',
    fileSizeBytes: ptbCsv.length,
    sourceKind: 'ptbxl_test',
  });
  assert.deepEqual(deriveProtocolSubmissionMetadata(parsedSample.summary), {
    sampling_rate_hz: '100',
    sampling_rate_source: 'source_verified',
    amplitude_unit: 'mV',
    amplitude_unit_source: 'source_verified',
    lead_order: 'explicit_ptbxl',
    lead_order_source: 'source_verified',
  });
});

test('CSV validation rejects shuffled lead headers, blank rows, NaN, and wrong sample counts', () => {
  const shuffled = makeValidCsvText('II,I,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6', 1000);
  const resShuffled = parseAndValidateEcgCsvText(shuffled, {
    filename: 'shuffled.csv',
    fileSizeBytes: shuffled.length,
    sourceKind: 'ptbxl_test',
  });
  assert.equal(resShuffled.summary.valid, false);
  assert.match(resShuffled.summary.errorMessage ?? '', /never silently reorder columns/i);

  const shortSignal = makeValidCsvText('I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6', 500);
  const resShort = parseAndValidateEcgCsvText(shortSignal, {
    filename: 'short.csv',
    fileSizeBytes: shortSignal.length,
    sourceKind: 'ptbxl_test',
  });
  assert.equal(resShort.summary.valid, false);
  assert.match(resShort.summary.errorMessage ?? '', /never padded, sliced, or resampled/i);

  const blankRows = `${makeValidCsvText('I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6', 5)}\n\n0.1,0.2,0.1,-0.15,0.0,0.15,-0.05,0.02,0.1,0.18,0.12,0.05`;
  const resBlank = parseAndValidateEcgCsvText(blankRows, {
    filename: 'blank.csv',
    fileSizeBytes: blankRows.length,
    sourceKind: 'ptbxl_test',
  });
  assert.equal(resBlank.summary.valid, false);
  assert.match(resBlank.summary.errorMessage ?? '', /blank row/i);

  const nanCsv = `${makeValidCsvText('I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6', 2)}\n0.1,NaN,0.1,-0.15,0.0,0.15,-0.05,0.02,0.1,0.18,0.12,0.05`;
  const resNan = parseAndValidateEcgCsvText(nanCsv, {
    filename: 'nan.csv',
    fileSizeBytes: nanCsv.length,
    sourceKind: 'ptbxl_test',
  });
  assert.equal(resNan.summary.valid, false);
  assert.match(resNan.summary.errorMessage ?? '', /non-numeric, or non-finite/i);
});

test('workflow state machine enforces prerequisite locking across all 6 stages', () => {
  // 1. Initial idle state: import current, others blocked
  const idleStages = computeWorkflowStages({
    hasFileOrRecord: false,
    hasRawSignal: false,
    validationSummary: null,
    activePrediction: null,
    hasAnalyzableFile: false,
    isAnalyzing: false,
    inferenceError: null,
    isExportingPdf: false,
    pdfExportError: null,
    pdfExportedForCurrent: false,
    signalReviewed: false,
    focusedStage: null,
  });
  assert.equal(idleStages.find((s) => s.id === 'import')?.state, 'current');
  assert.equal(idleStages.find((s) => s.id === 'validate')?.state, 'blocked');
  assert.equal(idleStages.find((s) => s.id === 'review')?.state, 'blocked');
  assert.equal(idleStages.find((s) => s.id === 'analyze')?.state, 'blocked');
  assert.equal(idleStages.find((s) => s.id === 'results')?.state, 'blocked');
  assert.equal(idleStages.find((s) => s.id === 'export')?.state, 'blocked');

  // 2. Uploaded CSV awaiting Hz/mV confirmation: validate=current, review/analyze/results/export blocked
  const csv = makeValidCsvText();
  const pendingValidation = parseAndValidateEcgCsvText(csv, {
    filename: 'user.csv',
    fileSizeBytes: csv.length,
    sourceKind: 'upload',
  });
  const confirmWaitStages = computeWorkflowStages({
    hasFileOrRecord: true,
    hasRawSignal: Boolean(pendingValidation.matrix),
    validationSummary: pendingValidation.summary,
    activePrediction: null,
    hasAnalyzableFile: true,
    isAnalyzing: false,
    inferenceError: null,
    isExportingPdf: false,
    pdfExportError: null,
    pdfExportedForCurrent: false,
    signalReviewed: false,
    focusedStage: null,
  });
  assert.equal(confirmWaitStages.find((s) => s.id === 'import')?.state, 'completed');
  assert.equal(confirmWaitStages.find((s) => s.id === 'validate')?.state, 'current');
  assert.equal(confirmWaitStages.find((s) => s.id === 'review')?.state, 'blocked');
  assert.equal(confirmWaitStages.find((s) => s.id === 'analyze')?.state, 'blocked');

  // 3. After confirming 100 Hz & mV: review unlocked, analyze pending, results still blocked
  const confirmedSummary = updateSummaryProtocol(pendingValidation.summary, '100', 'mV');
  const readyStages = computeWorkflowStages({
    hasFileOrRecord: true,
    hasRawSignal: true,
    validationSummary: confirmedSummary,
    activePrediction: null,
    hasAnalyzableFile: true,
    isAnalyzing: false,
    inferenceError: null,
    isExportingPdf: false,
    pdfExportError: null,
    pdfExportedForCurrent: false,
    signalReviewed: true,
    focusedStage: null,
  });
  assert.equal(readyStages.find((s) => s.id === 'review')?.state, 'completed');
  assert.equal(readyStages.find((s) => s.id === 'analyze')?.state, 'current');
  assert.equal(readyStages.find((s) => s.id === 'results')?.state, 'blocked');

  // 4. During inference: analyze=processing
  const runningStages = computeWorkflowStages({
    hasFileOrRecord: true,
    hasRawSignal: true,
    validationSummary: confirmedSummary,
    activePrediction: null,
    hasAnalyzableFile: true,
    isAnalyzing: true,
    inferenceError: null,
    isExportingPdf: false,
    pdfExportError: null,
    pdfExportedForCurrent: false,
    signalReviewed: true,
    focusedStage: null,
  });
  assert.equal(runningStages.find((s) => s.id === 'analyze')?.state, 'processing');
  assert.equal(runningStages.find((s) => s.id === 'results')?.state, 'blocked');

  // 5. After analysis + PDF export: results unlocked, export completed
  const doneStages = computeWorkflowStages({
    hasFileOrRecord: true,
    hasRawSignal: true,
    validationSummary: confirmedSummary,
    activePrediction: dummyPrediction,
    hasAnalyzableFile: true,
    isAnalyzing: false,
    inferenceError: null,
    isExportingPdf: false,
    pdfExportError: null,
    pdfExportedForCurrent: true,
    signalReviewed: true,
    focusedStage: 'results',
  });
  assert.equal(doneStages.find((s) => s.id === 'results')?.state, 'current');
  assert.equal(doneStages.find((s) => s.id === 'export')?.state, 'completed');
});

test('synthetic demo signal builds valid 1000x12 matrix and non-patient filename marker', () => {
  const demo = createSyntheticDemonstrationCsv();
  assert.equal(demo.matrix.length, 1000);
  assert.equal(demo.matrix[0]?.length, 12);
  assert.match(demo.file.name, /SYNTHETIC_DEMO_NOT_A_PATIENT/i);
  const stats = computeLeadStatistics(demo.matrix);
  assert.equal(stats.length, 12);
  assert.ok(stats[0].peakToPeakMv > 0.5);
});
