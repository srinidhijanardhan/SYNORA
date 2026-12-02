import React from 'react';
import { ArrowRight, ShieldAlert, FileCheck2, Activity, Layers, FileDown } from 'lucide-react';
import { HealthResponse, ModelInfoResponse, PageId, ResearchMetricsResponse } from '../types';

interface LandingProps {
  onOpenWorkbench: () => void;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  modelInfo: ModelInfoResponse | null;
  metrics: ResearchMetricsResponse | null;
}

export const Landing: React.FC<LandingProps> = ({
  onOpenWorkbench,
  onNavigate,
  health,
  modelInfo,
  metrics,
}) => {
  const isOnline = health?.status === 'healthy';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
      {/* Introductory Hero Grid Panel */}
      <section className="instrument-panel" aria-labelledby="landing-title">
        <div className="panel-split">
          <div className="panel-split-pane" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', gap: '1.5rem' }}>
            <div>
              <h1 id="landing-title" style={{ fontSize: '2.25rem', letterSpacing: '-0.03em' }}>
                SYNORA
              </h1>
              <p style={{ marginTop: '0.75rem', fontSize: '1rem', color: 'var(--text-secondary)' }}>
                An ECG research and education workbench for inspecting 12-lead recordings and evaluating dual-branch Continuous Wavelet Transform (Scalogram and Phasogram) 2D-CNN models with fixed 50:50 fusion.
              </p>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
              <button
                type="button"
                id="open-workbench-btn"
                onClick={onOpenWorkbench}
                className="btn btn-primary"
                style={{ padding: '0.68rem 1.35rem', fontSize: '0.94rem' }}
              >
                <span>Open Workbench</span>
                <ArrowRight size={16} aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={() => onNavigate('about')}
                className="btn btn-secondary"
              >
                <span>Methodology & Benchmarks</span>
              </button>
            </div>

            <div
              style={{
                paddingTop: '1rem',
                borderTop: '1px solid var(--border-hairline)',
                display: 'flex',
                flexWrap: 'wrap',
                gap: '1.25rem',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.78rem',
                color: 'var(--text-secondary)',
              }}
            >
              <span>ENGINE: {isOnline ? `READY (${health?.device?.toUpperCase()})` : 'CONNECTING'}</span>
              <span>PARAMETERS: {modelInfo ? `${(modelInfo.num_parameters / 1_000_000).toFixed(2)}M / BRANCH` : '11.47M / BRANCH'}</span>
              <span>TEST SPLIT: {metrics ? `${metrics.test_records} PATIENT-DISJOINT` : '71 PATIENT-DISJOINT'}</span>
            </div>
          </div>

          {/* Right Pane — Calibrated Schematic & Input Contract */}
          <div
            className="panel-split-pane"
            style={{
              background: 'var(--bg-surface-subtle)',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
              gap: '1.25rem',
            }}
          >
            <div style={{ border: '1px solid var(--border-hairline)', background: '#ffffff', padding: '1rem' }}>
              <svg
                width="100%"
                height="136"
                viewBox="0 0 600 136"
                role="img"
                aria-label="Illustrative calibrated ECG waveform schematic (not patient data)"
              >
                <defs>
                  <pattern id="synora-minor-grid" width="12" height="12" patternUnits="userSpaceOnUse">
                    <path d="M 12 0 L 0 0 0 12" fill="none" stroke="#eef3f2" strokeWidth="0.8" />
                  </pattern>
                  <pattern id="synora-major-grid" width="60" height="60" patternUnits="userSpaceOnUse">
                    <rect width="60" height="60" fill="url(#synora-minor-grid)" />
                    <path d="M 60 0 L 0 0 0 60" fill="none" stroke="#d9e3e1" strokeWidth="1" />
                  </pattern>
                </defs>
                <rect width="600" height="136" fill="url(#synora-major-grid)" />
                {/* 1.0 mV Calibration Pulse */}
                <path d="M 14 78 H 24 V 38 H 44 V 78 H 58" fill="none" stroke="#132a32" strokeWidth="1.6" />
                {/* Illustrative Sinus Trace */}
                <path
                  d="M 58 78 H 112 L 122 72 L 130 78 H 150 L 157 86 L 165 26 L 173 96 L 181 78 H 222 L 236 66 L 250 78 H 316 L 326 72 L 334 78 H 354 L 361 86 L 369 26 L 377 96 L 385 78 H 426 L 440 66 L 454 78 H 520 L 530 72 L 538 78 H 558 L 565 86 L 573 26 L 581 96 L 589 78 H 600"
                  fill="none"
                  stroke="#054e4d"
                  strokeWidth="1.9"
                />
              </svg>
              <div
                style={{
                  marginTop: '0.5rem',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.76rem',
                  color: 'var(--text-muted)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                }}
              >
                <span>ILLUSTRATIVE SCHEMATIC · 0.2s / 0.5mV LOGICAL GRID</span>
                <span>NOT A PATIENT ECG · NOT PHYSICAL MM DPI</span>
              </div>
            </div>

            <div className="checklist-list">
              <div className="checklist-row">
                <span className="checklist-title">Required Input Signal</span>
                <span className="font-mono" style={{ fontSize: '0.82rem', color: 'var(--text-primary)' }}>
                  1000 rows × 12 leads @ 100 Hz (mV)
                </span>
              </div>
              <div className="checklist-row">
                <span className="checklist-title">Lead Ordering (PTB-XL)</span>
                <span className="font-mono" style={{ fontSize: '0.82rem', color: 'var(--text-primary)' }}>
                  I, II, III, aVR, aVL, aVF, V1–V6
                </span>
              </div>
              <div className="checklist-row">
                <span className="checklist-title">Multi-Label Output Classes</span>
                <span className="font-mono" style={{ fontSize: '0.82rem', color: 'var(--text-primary)' }}>
                  CD, HYP, MI, NORM, STTC
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Non-Clinical Research Notice */}
      <div className="academic-disclaimer" role="note">
        <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
        <div>
          <strong>RESEARCH & EDUCATION WORKBENCH ONLY:</strong> SYNORA runs frozen Phase 5 experimental PyTorch models trained on the PhysioNet PTB-XL dataset under patient-disjoint evaluation splits. It is intended exclusively for research inspection and educational study and must not be used for clinical diagnosis, patient monitoring, or medical decision-making.
        </div>
      </div>

      {/* Six-Stage Reproducible Workflow Architecture */}
      <section className="instrument-panel" aria-labelledby="workflow-overview-heading">
        <div className="panel-header">
          <div>
            <h2 id="workflow-overview-heading" className="panel-title">
              End-to-End Analysis Protocol
            </h2>
            <p className="panel-desc">
              Every session follows six gated verification stages inside one continuous workspace without hidden resampling or threshold tuning.
            </p>
          </div>
          <button type="button" onClick={onOpenWorkbench} className="btn btn-secondary btn-sm">
            <span>Enter Analysis Workspace</span>
            <ArrowRight size={13} aria-hidden="true" />
          </button>
        </div>

        <div className="table-wrap">
          <table className="synora-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Verification & Purpose</th>
                <th>Safeguard</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                  01 · Import
                </td>
                <td>Load a 12-lead CSV file, real PTB-XL reference record, or clearly labeled synthetic demo wave.</td>
                <td>Preserves exact uploaded file without auto-conversion.</td>
              </tr>
              <tr>
                <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                  02 · Validate
                </td>
                <td>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                    <FileCheck2 size={14} aria-hidden="true" />
                    Verify dimensions (1000 × 12), finite numbers, lead order, 100 Hz rate, and mV units.
                  </span>
                </td>
                <td>Never infers unknown units/Hz or silently resamples.</td>
              </tr>
              <tr>
                <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                  03 · Review Signal
                </td>
                <td>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                    <Activity size={14} aria-hidden="true" />
                    Inspect calibrated 12-lead ECG morphology, lead amplitude ranges, and time cursor.
                  </span>
                </td>
                <td>Unlocks strictly after full validation passes.</td>
              </tr>
              <tr>
                <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                  04 · Analyze
                </td>
                <td>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                    <Layers size={14} aria-hidden="true" />
                    Generate cmor2.0-1.0 Scalogram & Phasogram tensors and run 50:50 fusion CNNs.
                  </span>
                </td>
                <td>Frozen Phase 5 scaler, checkpoints, and cutoffs.</td>
              </tr>
              <tr>
                <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                  05 · Results
                </td>
                <td>Review per-class probabilities, validation thresholds, bilateral CWT maps, and agreement.</td>
                <td>Opens exclusively upon real backend completion.</td>
              </tr>
              <tr>
                <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                  06 · Export PDF
                </td>
                <td>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                    <FileDown size={14} aria-hidden="true" />
                    Stream verified multi-image ReportLab summary PDF with session audit UUID.
                  </span>
                </td>
                <td>Persisted in local SQLite audit trail.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
