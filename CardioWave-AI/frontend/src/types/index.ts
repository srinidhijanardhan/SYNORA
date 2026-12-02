/**
 * SYNORA — Shared TypeScript Type Definitions & Workflow State Types
 * Adheres strictly to FastAPI backend schemas in backend/app/schemas/api_schemas.py.
 */

export type DiagnosticClass = 'CD' | 'HYP' | 'MI' | 'NORM' | 'STTC';

export const CLASS_DETAILS: Record<DiagnosticClass, { name: string; description: string; color: string }> = {
  CD: {
    name: 'Conduction Disturbance',
    description: 'Impaired electrical conduction through the heart muscle (e.g., bundle branch blocks, AV block).',
    color: '#b45309',
  },
  HYP: {
    name: 'Hypertrophy',
    description: 'Abnormal enlargement or thickening of heart muscle (ventricular hypertrophy).',
    color: '#6d28d9',
  },
  MI: {
    name: 'Myocardial Infarction',
    description: 'Myocardial ischemic injury or necrosis patterns associated with coronary occlusion.',
    color: '#dc2626',
  },
  NORM: {
    name: 'Normal ECG',
    description: 'Standard sinus rhythm without pathological abnormalities across all 12 leads.',
    color: '#059669',
  },
  STTC: {
    name: 'ST/T-Change',
    description: 'Repolarization changes in the ST segment or T wave (ischemia, strain, or metabolic shifts).',
    color: '#0e7490',
  },
};

export const LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'] as const;

export interface ModelPredictionBreakdown {
  probabilities: number[];
  predictions: number[];
  thresholds: number[];
}

export type MetadataProvenance =
  | 'source_verified'
  | 'user_confirmed'
  | 'unknown'
  | 'legacy_compatibility_assumed';

export interface ProtocolMetadataResponse {
  sampling_rate_hz: number | null;
  sampling_rate_provenance: MetadataProvenance;
  amplitude_unit: string | null;
  amplitude_unit_provenance: MetadataProvenance;
  lead_order: string;
  lead_order_provenance: MetadataProvenance;
  header_kind: string;
  compatibility_mode: string;
}

export interface PredictionResponse {
  id: string;
  timestamp: string;
  filename: string;
  classes: string[];
  scalogram: ModelPredictionBreakdown;
  phasogram: ModelPredictionBreakdown;
  fusion: ModelPredictionBreakdown;
  scalogram_image_b64: string;
  phasogram_image_b64: string;
  processing_time_ms: number;
  disclaimer: string;
  ecg_signal_sample?: number[][];
  protocol_metadata?: ProtocolMetadataResponse | null;
}

export interface CheckpointInfo {
  scalogram: string;
  phasogram: string;
}

export interface ModelInfoResponse {
  architecture: string;
  num_parameters: number;
  num_classes: number;
  classes: string[];
  input_shape: number[];
  wavelet: string;
  scales: number;
  freq_range_hz: [number, number];
  sampling_rate_hz: number;
  signal_shape: [number, number];
  fusion_method: string;
  patient_disjoint: boolean;
  train_size: number;
  val_size: number;
  test_size: number;
  checkpoints: CheckpointInfo;
}

export interface ModelMetricSummary {
  macro_roc_auc: number;
  micro_roc_auc: number;
  macro_f1_fixed_0_5: number;
  macro_f1_tuned: number;
  best_epoch?: number | null;
  test_bce_loss?: number;
  weights?: { scalograms: number; phasograms: number };
}

export interface ClasswiseThresholdMetric {
  Model: string;
  Class: string;
  Threshold: number;
  F1: number;
  Precision: number;
  Recall: number;
  Support: number;
}

export interface ResearchMetricsResponse {
  test_records: number;
  models: {
    scalogram: ModelMetricSummary;
    phasogram: ModelMetricSummary;
    fusion_50_50: ModelMetricSummary;
  };
  classwise_threshold_metrics: ClasswiseThresholdMetric[];
  classwise_metrics: Record<string, string>[];
  training_summary: Record<string, unknown>;
}

export interface HistoryItemResponse {
  id: string;
  timestamp: string;
  filename: string;
  classes: string[];
  fusion_predictions: number[];
  fusion_probabilities: number[];
  processing_time_ms: number;
}

export interface HealthResponse {
  status: string;
  models_loaded: boolean;
  device: string;
  timestamp: string;
  environment: string;
}

/** Primary application destinations (landing at root + 3 primary nav routes). */
export type PageId = 'landing' | 'analysis' | 'history' | 'about';

export type SignalSourceKind = 'upload' | 'ptbxl_test' | 'ptbxl_train' | 'synthetic' | 'history';

export type DeclaredSamplingRate = 'unknown' | '100' | '250' | '500' | 'other';
export type DeclaredAmplitudeUnit = 'unknown' | 'mV' | 'uV' | 'adc_or_other';
export type DeclaredLeadOrder = 'unspecified' | 'explicit_ptbxl' | 'confirmed_ptbxl' | 'incompatible';

export interface ProtocolDeclaration {
  samplingRateHz: DeclaredSamplingRate;
  amplitudeUnit: DeclaredAmplitudeUnit;
  leadOrder: DeclaredLeadOrder;
}

export interface ValidationCheckItem {
  id: string;
  label: string;
  status: 'pass' | 'fail' | 'pending';
  detail: string;
}

export interface ValidationSummary {
  filename: string;
  fileSizeBytes: number;
  sourceKind: SignalSourceKind;
  delimiter: string | null;
  hasHeader: boolean | null;
  detectedHeaders: string[] | null;
  rowCount: number | null;
  colCount: number | null;
  numericFinite: boolean;
  protocol: ProtocolDeclaration;
  checks: ValidationCheckItem[];
  valid: boolean;
  structuralValid: boolean;
  errorMessage: string | null;
}

export type WorkflowStageId = 'import' | 'validate' | 'review' | 'analyze' | 'results' | 'export';

export type WorkflowStageState =
  | 'pending'
  | 'current'
  | 'completed'
  | 'blocked'
  | 'error'
  | 'processing';

export interface WorkflowStageDescriptor {
  id: WorkflowStageId;
  stepNumber: string;
  label: string;
  state: WorkflowStageState;
  interactive: boolean;
  description: string;
  blockedReason: string | null;
}
