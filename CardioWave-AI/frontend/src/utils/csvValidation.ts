/**
 * SYNORA — Strict ECG CSV Parser & Protocol Validation Utility
 *
 * Scientific Safeguards:
 *   - Enforces exact 1000 x 12 matrix and PTB-XL lead order (I..V6).
 *   - Validates finite numeric float32 values (no NaN, Inf, blank rows, or overflow).
 *   - Never silently infers unknown sampling frequency or units for external CSV uploads.
 *   - Never assumes generic lead_0..lead_11 or headerless columns represent I..V6 without explicit confirmation.
 *   - Never silently resamples, filters, interpolates, or reorders incompatible signals.
 */

import {
  DeclaredAmplitudeUnit,
  DeclaredLeadOrder,
  DeclaredSamplingRate,
  LEAD_NAMES,
  ProtocolDeclaration,
  SignalSourceKind,
  ValidationCheckItem,
  ValidationSummary,
} from '../types';

export const EXPECTED_ROWS = 1000;
export const EXPECTED_COLS = 12;
export const EXPECTED_SAMPLING_HZ = 100;
export const MAX_CSV_BYTES = 10 * 1024 * 1024; // 10 MB

export const EXPECTED_LEAD_ORDER = [
  'i',
  'ii',
  'iii',
  'avr',
  'avl',
  'avf',
  'v1',
  'v2',
  'v3',
  'v4',
  'v5',
  'v6',
];
export const GENERIC_LEAD_ORDER = Array.from({ length: 12 }, (_, idx) => `lead_${idx}`);

export interface ParsedCsvResult {
  matrix: number[][] | null;
  summary: ValidationSummary;
}

export interface LeadStat {
  lead: string;
  minMv: number;
  maxMv: number;
  peakToPeakMv: number;
}

function splitCsvRow(line: string, delim: string): string[] {
  const cells: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delim && !inQuotes) {
      cells.push(current.trim().replace(/^["']|["']$/g, '').trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim().replace(/^["']|["']$/g, '').trim());
  return cells;
}

function isStrictNumericToken(tok: string): boolean {
  if (!tok) return false;
  const num = Number(tok);
  return Number.isFinite(num);
}

/**
 * Evaluate protocol rules (Sampling Rate = 100 Hz, Amplitude Units = mV, Lead Ordering = PTB-XL I..V6)
 * alongside structural CSV checks.
 */
export function evaluateValidationSummary(
  base: Omit<ValidationSummary, 'checks' | 'valid' | 'errorMessage' | 'protocol'>,
  structuralError: string | null,
  protocol: ProtocolDeclaration
): ValidationSummary {
  const structuralValid = base.structuralValid && !structuralError;

  const rateStatus: ValidationCheckItem['status'] =
    protocol.samplingRateHz === '100'
      ? 'pass'
      : protocol.samplingRateHz === 'unknown'
      ? 'pending'
      : 'fail';

  const rateDetail =
    protocol.samplingRateHz === '100'
      ? 'Confirmed 100 Hz (1000 samples = 10.0 s window).'
      : protocol.samplingRateHz === 'unknown'
      ? 'Sampling frequency unspecified in raw CSV. Explicit researcher confirmation (100 Hz) required — SYNORA will not silently assume or resample.'
      : `Incompatible sampling frequency (${protocol.samplingRateHz} Hz). Frozen Phase 5 models require exactly 100 Hz; signal will NOT be resampled or interpolated.`;

  const unitStatus: ValidationCheckItem['status'] =
    protocol.amplitudeUnit === 'mV'
      ? 'pass'
      : protocol.amplitudeUnit === 'unknown'
      ? 'pending'
      : 'fail';

  const unitDetail =
    protocol.amplitudeUnit === 'mV'
      ? 'Confirmed physical millivolts (mV) matching Phase 5 StandardScaler.'
      : protocol.amplitudeUnit === 'unknown'
      ? 'Physical voltage units unspecified in raw CSV. Explicit confirmation (mV) required — SYNORA will not silently infer scaling.'
      : `Incompatible voltage units (${protocol.amplitudeUnit}). Phase 5 scaler requires physical millivolts (mV); signal will NOT be silently rescaled.`;

  const formatCheck: ValidationCheckItem = {
    id: 'format',
    label: 'File Type & Encoding',
    status:
      base.filename.toLowerCase().endsWith('.csv') && base.fileSizeBytes > 0 && base.fileSizeBytes <= MAX_CSV_BYTES
        ? structuralError &&
          (structuralError.includes('UTF-8') ||
            structuralError.includes('binary') ||
            structuralError.includes('delimiter'))
          ? 'fail'
          : 'pass'
        : 'fail',
    detail:
      base.fileSizeBytes === 0
        ? 'File is empty (0 bytes).'
        : base.delimiter
        ? `Valid UTF-8 CSV (${(base.fileSizeBytes / 1024).toFixed(1)} KB, delimiter: ${
            base.delimiter === '\t' ? 'TAB' : `"${base.delimiter}"`
          }).`
        : structuralError || 'Invalid file format or size.',
  };

  const hasStructuralLeadErr = Boolean(
    structuralError &&
      (structuralError.includes('lead') ||
        structuralError.includes('header') ||
        structuralError.includes('ordering') ||
        structuralError.includes('Duplicate') ||
        structuralError.includes('columns'))
  );

  let leadStatus: ValidationCheckItem['status'] = 'pending';
  let leadDetail = 'Requires 12 leads in anatomical PTB-XL order (I, II, III, aVR, aVL, aVF, V1–V6).';

  if (hasStructuralLeadErr) {
    leadStatus = 'fail';
    leadDetail = structuralError as string;
  } else if (base.colCount === EXPECTED_COLS) {
    if (protocol.leadOrder === 'explicit_ptbxl') {
      leadStatus = 'pass';
      leadDetail = base.detectedHeaders
        ? `Explicit PTB-XL header verified (${base.detectedHeaders.join(', ')}).`
        : 'Verified 12-lead PTB-XL ordering.';
    } else if (protocol.leadOrder === 'confirmed_ptbxl') {
      leadStatus = 'pass';
      leadDetail = base.hasHeader
        ? 'Generic lead_0–lead_11 order explicitly confirmed as PTB-XL (I–V6).'
        : 'Headerless 12-column order explicitly confirmed as PTB-XL (I–V6).';
    } else if (protocol.leadOrder === 'incompatible') {
      leadStatus = 'fail';
      leadDetail =
        'Incompatible anatomical lead order declared. Phase 5 models require exact I, II, III, aVR, aVL, aVF, V1–V6 ordering; columns will NOT be silently reordered.';
    } else {
      leadStatus = 'pending';
      leadDetail = base.hasHeader
        ? 'Generic labels (lead_0..lead_11) do not identify anatomy. Explicitly confirm whether columns match I–V6 order.'
        : 'Headerless 12-column CSV. Explicitly confirm whether columns correspond to I, II, III, aVR, aVL, aVF, V1–V6.';
    }
  } else if (structuralError) {
    leadStatus = 'fail';
    leadDetail = structuralError;
  }

  const leadCheck: ValidationCheckItem = {
    id: 'leads',
    label: 'Lead Structure & Anatomical Order (12 Channels)',
    status: leadStatus,
    detail: leadDetail,
  };

  const hasDimensionErr = Boolean(
    structuralError &&
      (structuralError.includes('duration') ||
        structuralError.includes('rows') ||
        structuralError.includes('non-numeric') ||
        structuralError.includes('non-finite') ||
        structuralError.includes('blank') ||
        structuralError.includes('overflow'))
  );

  const durationCheck: ValidationCheckItem = {
    id: 'dimensions',
    label: 'Signal Length & Numeric Finiteness',
    status:
      structuralValid && base.rowCount === EXPECTED_ROWS && base.numericFinite
        ? 'pass'
        : hasDimensionErr || Boolean(structuralError)
        ? 'fail'
        : 'pending',
    detail:
      base.rowCount === EXPECTED_ROWS && base.numericFinite && !structuralError
        ? 'Verified 1000 contiguous time steps; all 12,000 samples numeric & float32-finite.'
        : structuralError || `Found ${base.rowCount ?? 0} rows (expected 1000 numeric samples).`,
  };

  const checks: ValidationCheckItem[] = [
    formatCheck,
    leadCheck,
    durationCheck,
    {
      id: 'sampling_rate',
      label: 'Sampling Frequency (100 Hz)',
      status: rateStatus,
      detail: rateDetail,
    },
    {
      id: 'units',
      label: 'Amplitude Calibration Units (mV)',
      status: unitStatus,
      detail: unitDetail,
    },
  ];

  let errorMessage: string | null = structuralError;
  if (!errorMessage && leadStatus === 'fail') {
    errorMessage = leadDetail;
  } else if (!errorMessage && rateStatus === 'fail') {
    errorMessage = rateDetail;
  } else if (!errorMessage && unitStatus === 'fail') {
    errorMessage = unitDetail;
  }

  const valid =
    structuralValid &&
    leadStatus === 'pass' &&
    rateStatus === 'pass' &&
    unitStatus === 'pass' &&
    !errorMessage;

  return {
    ...base,
    structuralValid,
    protocol,
    checks,
    valid,
    errorMessage,
  };
}

/**
 * Parse and validate CSV raw text content synchronously on client side.
 */
export function parseAndValidateEcgCsvText(
  text: string,
  meta: {
    filename: string;
    fileSizeBytes: number;
    sourceKind: SignalSourceKind;
    initialProtocol?: ProtocolDeclaration;
  }
): ParsedCsvResult {
  const defaultProtocol: ProtocolDeclaration =
    meta.initialProtocol ||
    (meta.sourceKind === 'upload'
      ? { samplingRateHz: 'unknown', amplitudeUnit: 'unknown', leadOrder: 'unspecified' }
      : { samplingRateHz: '100', amplitudeUnit: 'mV', leadOrder: 'explicit_ptbxl' });

  const makeFailure = (
    err: string,
    partial?: Partial<{
      delimiter: string | null;
      hasHeader: boolean | null;
      detectedHeaders: string[] | null;
      rowCount: number | null;
      colCount: number | null;
      numericFinite: boolean;
    }>
  ): ParsedCsvResult => ({
    matrix: null,
    summary: evaluateValidationSummary(
      {
        filename: meta.filename,
        fileSizeBytes: meta.fileSizeBytes,
        sourceKind: meta.sourceKind,
        delimiter: partial?.delimiter ?? null,
        hasHeader: partial?.hasHeader ?? null,
        detectedHeaders: partial?.detectedHeaders ?? null,
        rowCount: partial?.rowCount ?? null,
        colCount: partial?.colCount ?? null,
        numericFinite: partial?.numericFinite ?? false,
        structuralValid: false,
      },
      err,
      defaultProtocol
    ),
  });

  if (!meta.filename.toLowerCase().endsWith('.csv')) {
    return makeFailure(`Invalid file type '${meta.filename}'. Only standard .csv files are supported.`);
  }
  if (meta.fileSizeBytes === 0) {
    return makeFailure('Uploaded CSV file is empty (0 bytes).');
  }
  if (meta.fileSizeBytes > MAX_CSV_BYTES) {
    return makeFailure(`File exceeds maximum allowed size of ${MAX_CSV_BYTES / (1024 * 1024)} MB.`);
  }
  if (text.includes('\u0000')) {
    return makeFailure('Unable to parse CSV: binary null bytes detected.');
  }

  const cleanText = text.replace(/^\uFEFF/, '').replace(/[\r\n]+$/, '');
  if (!cleanText.trim()) {
    return makeFailure('CSV file contains no data rows.');
  }

  const rawLines = cleanText.split(/\r?\n/);
  const blankIdx = rawLines.findIndex((line) => line.trim().length === 0);
  if (blankIdx !== -1) {
    return makeFailure(
      `CSV contains an internal blank row at line ${blankIdx + 1}. All 1000 time-step rows must be contiguous.`
    );
  }

  const firstLine = rawLines[0];
  const delim = firstLine.includes('\t') ? '\t' : firstLine.includes(';') ? ';' : ',';
  const firstTokens = splitCsvRow(firstLine, delim);

  const hasHeader = firstTokens.length > 0 && firstTokens.every((t) => !isStrictNumericToken(t));
  let resolvedProtocol: ProtocolDeclaration = { ...defaultProtocol };

  if (hasHeader) {
    if (firstTokens.length !== EXPECTED_COLS) {
      return makeFailure(
        `Invalid ECG lead header count: expected 12 columns (I–V6), found ${firstTokens.length}. Extra metadata columns are not permitted and will not be stripped.`,
        { delimiter: delim, hasHeader: true, detectedHeaders: firstTokens, colCount: firstTokens.length }
      );
    }
    if (firstTokens.some((t) => t === '')) {
      return makeFailure(
        'CSV header contains blank column names. Expected 12 named ECG leads (I–V6).',
        { delimiter: delim, hasHeader: true, detectedHeaders: firstTokens, colCount: firstTokens.length }
      );
    }

    const lower = firstTokens.map((t) => t.toLowerCase());
    if (new Set(lower).size !== lower.length) {
      return makeFailure(
        'Duplicate ECG lead columns detected in CSV header. Expected 12 unique leads: I, II, III, aVR, aVL, aVF, V1–V6.',
        { delimiter: delim, hasHeader: true, detectedHeaders: firstTokens, colCount: firstTokens.length }
      );
    }

    const matchesExpected = lower.every((v, idx) => v === EXPECTED_LEAD_ORDER[idx]);
    const matchesGeneric = lower.every((v, idx) => v === GENERIC_LEAD_ORDER[idx]);

    if (!matchesExpected && !matchesGeneric) {
      const sameSet =
        lower.length === EXPECTED_LEAD_ORDER.length &&
        EXPECTED_LEAD_ORDER.every((lead) => lower.includes(lead));
      if (sameSet) {
        return makeFailure(
          'Invalid 12-lead column ordering. Expected PTB-XL order: I, II, III, aVR, aVL, aVF, V1–V6. SYNORA will never silently reorder columns.',
          { delimiter: delim, hasHeader: true, detectedHeaders: firstTokens, colCount: firstTokens.length }
        );
      }
      const missing = EXPECTED_LEAD_ORDER.filter((l) => !lower.includes(l)).map((l) => l.toUpperCase());
      return makeFailure(
        `Invalid ECG lead header names. Expected I, II, III, aVR, aVL, aVF, V1–V6${
          missing.length ? `; missing: ${missing.join(', ')}` : ''
        }.`,
        { delimiter: delim, hasHeader: true, detectedHeaders: firstTokens, colCount: firstTokens.length }
      );
    }

    if (matchesExpected) {
      resolvedProtocol.leadOrder = 'explicit_ptbxl';
    } else if (matchesGeneric && !meta.initialProtocol?.leadOrder) {
      // Generic lead_0..lead_11 must never silently assume I..V6 order
      resolvedProtocol.leadOrder = 'unspecified';
    }
  } else {
    // Headerless CSV must not silently assume anatomical ordering
    if (!meta.initialProtocol?.leadOrder && meta.sourceKind === 'upload') {
      resolvedProtocol.leadOrder = 'unspecified';
    }
  }

  const dataLines = hasHeader ? rawLines.slice(1) : rawLines;
  if (dataLines.length === 0) {
    return makeFailure('CSV contains header row only and zero signal samples.', {
      delimiter: delim,
      hasHeader,
      detectedHeaders: hasHeader ? firstTokens : null,
      rowCount: 0,
      colCount: firstTokens.length,
    });
  }

  const matrix: number[][] = [];
  for (let i = 0; i < dataLines.length; i++) {
    const cells = splitCsvRow(dataLines[i], delim);
    if (cells.length !== EXPECTED_COLS) {
      return makeFailure(
        `Invalid ECG lead count on signal row ${i + 1}: expected ${EXPECTED_COLS} columns, found ${cells.length}.`,
        {
          delimiter: delim,
          hasHeader,
          detectedHeaders: hasHeader ? firstTokens : null,
          rowCount: dataLines.length,
          colCount: cells.length,
        }
      );
    }

    const rowNums: number[] = [];
    for (let c = 0; c < cells.length; c++) {
      const cell = cells[c];
      const num = cell === '' ? NaN : Number(cell);
      const f32 = Math.fround(num);
      if (!Number.isFinite(num) || !Number.isFinite(f32)) {
        return makeFailure(
          `CSV contains missing, non-numeric, or non-finite value ('${cell || 'blank'}') at row ${i + 1}, column ${
            hasHeader ? firstTokens[c] : c + 1
          }.`,
          {
            delimiter: delim,
            hasHeader,
            detectedHeaders: hasHeader ? firstTokens : null,
            rowCount: dataLines.length,
            colCount: EXPECTED_COLS,
            numericFinite: false,
          }
        );
      }
      rowNums.push(num);
    }
    matrix.push(rowNums);
  }

  if (matrix.length !== EXPECTED_ROWS) {
    return {
      matrix,
      summary: evaluateValidationSummary(
        {
          filename: meta.filename,
          fileSizeBytes: meta.fileSizeBytes,
          sourceKind: meta.sourceKind,
          delimiter: delim,
          hasHeader,
          detectedHeaders: hasHeader ? firstTokens : null,
          rowCount: matrix.length,
          colCount: EXPECTED_COLS,
          numericFinite: true,
          structuralValid: false,
        },
        `Invalid signal duration: expected ${EXPECTED_ROWS} rows (10.0 seconds at 100 Hz), found ${matrix.length} rows. Non-10-second signals cannot be processed and are never padded, sliced, or resampled.`,
        resolvedProtocol
      ),
    };
  }

  return {
    matrix,
    summary: evaluateValidationSummary(
      {
        filename: meta.filename,
        fileSizeBytes: meta.fileSizeBytes,
        sourceKind: meta.sourceKind,
        delimiter: delim,
        hasHeader,
        detectedHeaders: hasHeader ? firstTokens : null,
        rowCount: matrix.length,
        colCount: EXPECTED_COLS,
        numericFinite: true,
        structuralValid: true,
      },
      null,
      resolvedProtocol
    ),
  };
}

/** Re-evaluate ValidationSummary when researcher updates Hz, units, or anatomical lead-order confirmation. */
export function updateSummaryProtocol(
  prev: ValidationSummary,
  nextRate: DeclaredSamplingRate,
  nextUnit: DeclaredAmplitudeUnit,
  nextLeadOrder?: DeclaredLeadOrder
): ValidationSummary {
  const baseStructuralError = prev.structuralValid ? null : prev.errorMessage;
  return evaluateValidationSummary(
    {
      filename: prev.filename,
      fileSizeBytes: prev.fileSizeBytes,
      sourceKind: prev.sourceKind,
      delimiter: prev.delimiter,
      hasHeader: prev.hasHeader,
      detectedHeaders: prev.detectedHeaders,
      rowCount: prev.rowCount,
      colCount: prev.colCount,
      numericFinite: prev.numericFinite,
      structuralValid: prev.structuralValid,
    },
    baseStructuralError,
    {
      samplingRateHz: nextRate,
      amplitudeUnit: nextUnit,
      leadOrder: nextLeadOrder ?? prev.protocol.leadOrder,
    }
  );
}

/** Generate mathematical synthetic demonstration waveform (strictly marked non-patient demo). */
export function createSyntheticDemonstrationCsv(): {
  file: File;
  matrix: number[][];
  csvText: string;
} {
  const header = 'I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6';
  const lines: string[] = [header];
  const matrix: number[][] = [];
  const leadMultipliers = [1.0, 1.2, 0.4, -1.1, 0.3, 0.8, -0.4, 0.2, 0.9, 1.4, 1.1, 0.7];

  for (let t = 0; t < EXPECTED_ROWS; t++) {
    const timeSec = t / EXPECTED_SAMPLING_HZ;
    const phase = (timeSec % 1.0) * 2 * Math.PI;

    const p = 0.15 * Math.exp(-Math.pow((phase - 1.2) / 0.15, 2));
    const q = -0.15 * Math.exp(-Math.pow((phase - 1.9) / 0.05, 2));
    const r = 1.2 * Math.exp(-Math.pow((phase - 2.1) / 0.08, 2));
    const s = -0.35 * Math.exp(-Math.pow((phase - 2.3) / 0.06, 2));
    const tw = 0.3 * Math.exp(-Math.pow((phase - 3.2) / 0.35, 2));

    const baselineEcg = p + q + r + s + tw;
    const rowValues: number[] = [];

    for (let lead = 0; lead < EXPECTED_COLS; lead++) {
      const noise = Math.sin(timeSec * 50 + lead) * 0.02;
      rowValues.push(Number((baselineEcg * leadMultipliers[lead] + noise).toFixed(4)));
    }
    matrix.push(rowValues);
    lines.push(rowValues.join(','));
  }

  const csvText = lines.join('\n');
  const blob = new Blob([csvText], { type: 'text/csv' });
  const file = new File([blob], 'SYNORA_Synthetic_Demo_NOT_A_PATIENT.csv', { type: 'text/csv' });

  return { file, matrix, csvText };
}

export interface ProtocolSubmissionPayload {
  sampling_rate_hz: string;
  sampling_rate_source: 'source_verified' | 'user_confirmed';
  amplitude_unit: string;
  amplitude_unit_source: 'source_verified' | 'user_confirmed';
  lead_order: string;
  lead_order_source: 'source_verified' | 'user_confirmed';
}

/**
 * Derive explicit protocol + provenance payload for strict POST /api/predict enforcement.
 * Preserves distinction between source-verified built-in/header fields and researcher-confirmed fields.
 */
export function deriveProtocolSubmissionMetadata(summary: ValidationSummary): ProtocolSubmissionPayload {
  const isBuiltinVerifiedSource =
    summary.sourceKind === 'ptbxl_test' ||
    summary.sourceKind === 'ptbxl_train' ||
    summary.sourceKind === 'synthetic';

  return {
    sampling_rate_hz: summary.protocol.samplingRateHz,
    sampling_rate_source: isBuiltinVerifiedSource ? 'source_verified' : 'user_confirmed',
    amplitude_unit: summary.protocol.amplitudeUnit,
    amplitude_unit_source: isBuiltinVerifiedSource ? 'source_verified' : 'user_confirmed',
    lead_order: summary.protocol.leadOrder,
    lead_order_source:
      summary.protocol.leadOrder === 'explicit_ptbxl' ? 'source_verified' : 'user_confirmed',
  };
}

/** Compute true min/max/peak-to-peak millivolt range per lead from loaded signal matrix. */
export function computeLeadStatistics(matrix: number[][]): LeadStat[] {
  return LEAD_NAMES.map((lead, colIdx) => {
    let minMv = Infinity;
    let maxMv = -Infinity;
    for (let row = 0; row < matrix.length; row++) {
      const val = matrix[row]?.[colIdx];
      if (typeof val === 'number' && Number.isFinite(val)) {
        if (val < minMv) minMv = val;
        if (val > maxMv) maxMv = val;
      }
    }
    if (!Number.isFinite(minMv) || !Number.isFinite(maxMv)) {
      return { lead, minMv: 0, maxMv: 0, peakToPeakMv: 0 };
    }
    return {
      lead,
      minMv,
      maxMv,
      peakToPeakMv: maxMv - minMv,
    };
  });
}
