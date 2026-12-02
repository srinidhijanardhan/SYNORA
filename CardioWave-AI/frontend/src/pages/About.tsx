import React, { useState } from 'react';
import { Award, Layers, ShieldAlert, TrendingUp } from 'lucide-react';
import { ModelInfoResponse, ResearchMetricsResponse } from '../types';

interface AboutProps {
  modelInfo: ModelInfoResponse | null;
  metrics: ResearchMetricsResponse | null;
  isLoading?: boolean;
}

export const About: React.FC<AboutProps> = ({ modelInfo, metrics, isLoading }) => {
  const [selectedModelTab, setSelectedModelTab] = useState<
    'all' | 'Scalogram' | 'Phasogram' | '50:50 Fusion'
  >('all');

  const filteredClasswise = metrics
    ? selectedModelTab === 'all'
      ? metrics.classwise_threshold_metrics
      : metrics.classwise_threshold_metrics.filter((m) => m.Model === selectedModelTab)
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
      {/* Title */}
      <div>
        <h1>About SYNORA</h1>
        <p style={{ marginTop: '0.35rem' }}>
          Reproducible research architecture, Phase 5 patient-disjoint benchmark results, and scientific boundaries for SYNORA ECG analysis.
        </p>
      </div>

      {/* Mandatory Research Disclaimer */}
      <div className="academic-disclaimer" role="note">
        <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
        <div>
          <strong>ACADEMIC RESEARCH & EDUCATION PROTOTYPE:</strong> SYNORA runs experimental biomedical deep learning models developed on the PTB-XL dataset under a strict patient-disjoint split. It is intended exclusively for research and education and is not clinically certified or cleared for diagnosis or medical care.
        </div>
      </div>

      {/* Pipeline Architecture Specification Table (Flat, No Nested Cards) */}
      <section className="instrument-panel" aria-labelledby="arch-heading">
        <div className="panel-header">
          <div>
            <h2 id="arch-heading" className="panel-title">
              Model Architecture & Wavelet Pipeline
            </h2>
            <p className="panel-desc">
              Dual-branch 2D convolutional neural networks with frozen Phase 5 weights and Complex Morlet CWTs
            </p>
          </div>
          <span className="badge badge-teal">Phase 5 Frozen</span>
        </div>

        <div className="table-wrap">
          <table className="synora-table">
            <thead>
              <tr>
                <th style={{ width: '28%' }}>Component</th>
                <th style={{ width: '28%' }}>Frozen Specification</th>
                <th style={{ width: '44%' }}>Scientific Rationale</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style={{ fontWeight: 600 }}>Neural Architecture</td>
                <td className="font-mono">
                  {modelInfo ? modelInfo.architecture : 'Dual CWT2DCNN'} (
                  {modelInfo ? `${(modelInfo.num_parameters / 1_000_000).toFixed(2)}M` : '11.47M'}/branch)
                </td>
                <td>Independent 12-channel 2D-CNN feature extractors for spectral energy and phase representations.</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }}>Wavelet Kernel</td>
                <td className="font-mono">
                  {modelInfo ? modelInfo.wavelet : 'cmor2.0-1.0'} · {modelInfo?.scales || 128} scales
                </td>
                <td>Continuous Wavelet Transform spanning 0.5–40.0 Hz physiological ECG frequency bands at 100 Hz.</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }}>Input Standardization</td>
                <td className="font-mono">Per-Lead StandardScaler (12 leads)</td>
                <td>Fitted strictly on training fold records in physical millivolts (mV) without global pooling.</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }}>Feature Tensor Geometry</td>
                <td className="font-mono">(12, 224, 224) float32</td>
                <td>Each of the 12 leads maps cleanly via bilinear resizing (order=1) into 224 × 224 channels.</td>
              </tr>
              <tr>
                <td style={{ fontWeight: 600 }}>Multimodal Ensemble</td>
                <td className="font-mono">
                  {modelInfo ? modelInfo.fusion_method : 'Equal 50:50 Probability Average'}
                </td>
                <td>P_fusion = 0.5 × σ(Logits_scalo) + 0.5 × σ(Logits_phaso) evaluated against validation-tuned cutoffs.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Phase 5 Patient-Disjoint Benchmark Evaluation */}
      <section className="instrument-panel" aria-labelledby="benchmark-heading">
        <div className="panel-header">
          <div>
            <h2 id="benchmark-heading" className="panel-title">
              Phase 5 Patient-Disjoint Test Benchmark
            </h2>
            <p className="panel-desc">
              Verified evaluation metrics measured across {metrics?.test_records || 71} held-out patient ECG records (zero patient identity overlap)
            </p>
          </div>
          <span className="badge badge-emerald">Verified Phase 5 Evidence</span>
        </div>

        {isLoading && !metrics ? (
          <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
            Loading verified Phase 5 benchmark metrics...
          </div>
        ) : metrics ? (
          <div>
            {/* Flat Hairline Split Comparison Row */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
                borderBottom: '1px solid var(--border-hairline)',
              }}
            >
              <div style={{ padding: '1.25rem 1.5rem', borderRight: '1px solid var(--border-hairline)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="font-mono" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--accent-teal)' }}>
                    HIGHEST SINGLE MODALITY
                  </span>
                  <Award size={15} color="var(--accent-teal)" aria-hidden="true" />
                </div>
                <div style={{ fontSize: '1.08rem', fontWeight: 700, marginTop: '0.35rem' }}>
                  Phasogram 2D-CNN
                </div>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.5rem', marginTop: '0.4rem' }}>
                  <span className="font-mono" style={{ fontSize: '1.65rem', fontWeight: 700 }}>
                    {metrics.models.phasogram.macro_roc_auc.toFixed(4)}
                  </span>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Macro ROC-AUC</span>
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                  Val-Tuned Macro F1: <strong>{metrics.models.phasogram.macro_f1_tuned.toFixed(4)}</strong>
                </div>
              </div>

              <div style={{ padding: '1.25rem 1.5rem', borderRight: '1px solid var(--border-hairline)', background: 'var(--bg-surface-tinted)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="font-mono" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--accent-teal)' }}>
                    MULTIMODAL ENSEMBLE
                  </span>
                  <TrendingUp size={15} color="var(--accent-teal)" aria-hidden="true" />
                </div>
                <div style={{ fontSize: '1.08rem', fontWeight: 700, marginTop: '0.35rem' }}>
                  50:50 Equal-Weight Fusion
                </div>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.5rem', marginTop: '0.4rem' }}>
                  <span className="font-mono" style={{ fontSize: '1.65rem', fontWeight: 700, color: 'var(--accent-teal)' }}>
                    {metrics.models.fusion_50_50.macro_roc_auc.toFixed(4)}
                  </span>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Macro ROC-AUC</span>
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                  Val-Tuned Macro F1: <strong>{metrics.models.fusion_50_50.macro_f1_tuned.toFixed(4)}</strong>
                </div>
              </div>

              <div style={{ padding: '1.25rem 1.5rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="font-mono" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)' }}>
                    SPECTRAL BRANCH
                  </span>
                  <Layers size={15} color="var(--text-muted)" aria-hidden="true" />
                </div>
                <div style={{ fontSize: '1.08rem', fontWeight: 700, marginTop: '0.35rem' }}>
                  Scalogram 2D-CNN
                </div>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.5rem', marginTop: '0.4rem' }}>
                  <span className="font-mono" style={{ fontSize: '1.65rem', fontWeight: 700 }}>
                    {metrics.models.scalogram.macro_roc_auc.toFixed(4)}
                  </span>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Macro ROC-AUC</span>
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                  Val-Tuned Macro F1: <strong>{metrics.models.scalogram.macro_f1_tuned.toFixed(4)}</strong>
                </div>
              </div>
            </div>

            {/* Filter Toolbar */}
            <div
              style={{
                padding: '0.85rem 1.5rem',
                borderBottom: '1px solid var(--border-hairline)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: '0.75rem',
                background: 'var(--bg-surface-subtle)',
              }}
            >
              <span style={{ fontSize: '0.85rem', fontWeight: 600 }}>
                Per-Class Test Metrics with Validation-Selected Cutoffs:
              </span>
              <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                {(['all', 'Scalogram', 'Phasogram', '50:50 Fusion'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setSelectedModelTab(m)}
                    className={`btn btn-sm ${selectedModelTab === m ? 'btn-primary' : 'btn-secondary'}`}
                    aria-pressed={selectedModelTab === m}
                  >
                    {m === 'all' ? 'All Models' : m}
                  </button>
                ))}
              </div>
            </div>

            {/* Classwise Table */}
            <div className="table-wrap">
              <table className="synora-table">
                <thead>
                  <tr>
                    <th>Model Branch</th>
                    <th>Superclass Label</th>
                    <th>Val Cutoff</th>
                    <th>F1-Score</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>Test Support</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredClasswise.map((row, idx) => (
                    <tr key={`${row.Model}-${row.Class}-${idx}`}>
                      <td style={{ fontWeight: 600 }}>{row.Model}</td>
                      <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                        {row.Class}
                      </td>
                      <td className="font-mono">{row.Threshold.toFixed(2)}</td>
                      <td className="font-mono" style={{ fontWeight: 600 }}>
                        {row.F1.toFixed(4)}
                      </td>
                      <td className="font-mono">{row.Precision.toFixed(4)}</td>
                      <td className="font-mono">{row.Recall.toFixed(4)}</td>
                      <td className="font-mono" style={{ color: 'var(--text-muted)' }}>
                        {row.Support}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
            Benchmark metrics are currently unavailable from the backend server.
          </div>
        )}
      </section>

      {/* Dataset & Split Provenance */}
      <section className="instrument-panel" aria-labelledby="dataset-heading">
        <div className="panel-header">
          <h2 id="dataset-heading" className="panel-title">
            Dataset Provenance & Strict Patient-Disjoint Splits
          </h2>
        </div>
        <div className="panel-split">
          <div className="panel-split-pane">
            <h3>PhysioNet PTB-XL v1.0.3 Protocol</h3>
            <p style={{ marginTop: '0.45rem' }}>
              Evaluated on standard 10-second 12-lead ECG recordings sampled at 100 Hz across leads I, II, III, aVR, aVL, aVF, V1–V6 in physical millivolts (mV).
            </p>
          </div>
          <div className="panel-split-pane">
            <h3>Patient-Disjoint Partitioning</h3>
            <p style={{ marginTop: '0.45rem' }}>
              Phase 5 splits ({modelInfo ? `${modelInfo.train_size} train / ${modelInfo.val_size} validation / ${modelInfo.test_size} test` : 'patient-disjoint subsets'}) enforce zero patient identity overlap between training, threshold selection, and held-out test records.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
