import React, { useState } from 'react';
import {
  Clock,
  Search,
  FileDown,
  Trash2,
  ExternalLink,
  RotateCcw,
  CheckCircle2,
  XCircle,
  Loader2,
  AlertCircle,
} from 'lucide-react';
import { HistoryItemResponse, PageId } from '../types';
import { api, ApiError } from '../services/api';

interface HistoryProps {
  history: HistoryItemResponse[];
  onRefreshHistory: () => void;
  onSelectRecord: (id: string) => void;
  onNavigate: (page: PageId) => void;
}

export const History: React.FC<HistoryProps> = ({
  history,
  onRefreshHistory,
  onSelectRecord,
  onNavigate,
}) => {
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [filterClass, setFilterClass] = useState<string>('all');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [exportingId, setExportingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const handleConfirmDelete = async (id: string) => {
    setDeletingId(id);
    setActionError(null);
    try {
      await api.deleteHistory(id);
      setConfirmDeleteId(null);
      onRefreshHistory();
    } catch (err: unknown) {
      const msg = err instanceof ApiError ? err.detail : String(err);
      setActionError(`Failed to delete history item: ${msg}`);
    } finally {
      setDeletingId(null);
    }
  };

  const handleExportRowPdf = async (id: string) => {
    setExportingId(id);
    setActionError(null);
    try {
      const { blob, filename } = await api.downloadPdfReport(id);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      URL.revokeObjectURL(url);
    } catch (err: unknown) {
      const msg = err instanceof ApiError ? err.detail : String(err);
      setActionError(`PDF export failed: ${msg}`);
    } finally {
      setExportingId(null);
    }
  };

  const filteredHistory = history.filter((item) => {
    const matchesSearch =
      item.filename.toLowerCase().includes(searchTerm.toLowerCase()) ||
      item.id.toLowerCase().includes(searchTerm.toLowerCase());

    if (!matchesSearch) return false;

    if (filterClass === 'all') return true;
    const normIdx = item.classes.indexOf('NORM');
    if (filterClass === 'positives') {
      return item.classes.some((c, i) => c !== 'NORM' && item.fusion_predictions[i] === 1);
    }
    if (filterClass === 'normal') {
      return (
        normIdx !== -1 &&
        item.fusion_predictions[normIdx] === 1 &&
        item.classes.every((c, i) => c === 'NORM' || item.fusion_predictions[i] === 0)
      );
    }
    const classIdx = item.classes.indexOf(filterClass);
    return classIdx !== -1 && item.fusion_predictions[classIdx] === 1;
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
      {/* Header & Search Panel */}
      <section className="instrument-panel" aria-labelledby="history-heading">
        <div className="panel-header">
          <div>
            <h1 id="history-heading" className="panel-title" style={{ fontSize: '1.35rem' }}>
              Inference Audit Trail &amp; Session History
            </h1>
            <p className="panel-desc">
              Persisted in local SQLite audit storage across browser refreshes and new sessions ({history.length} records).
            </p>
          </div>

          <button
            type="button"
            onClick={onRefreshHistory}
            className="btn btn-secondary btn-sm"
            aria-label="Refresh historical records"
          >
            <RotateCcw size={13} aria-hidden="true" />
            <span>Refresh</span>
          </button>
        </div>

        <div className="panel-body">
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <div
              style={{
                flex: 1,
                minWidth: '250px',
                position: 'relative',
                display: 'flex',
                alignItems: 'center',
              }}
            >
              <Search
                size={15}
                style={{ position: 'absolute', left: '0.85rem', color: 'var(--text-muted)' }}
                aria-hidden="true"
              />
              <input
                type="text"
                placeholder="Search by ECG filename or audit UUID..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                style={{
                  width: '100%',
                  padding: '0.55rem 0.85rem 0.55rem 2.4rem',
                  background: 'var(--bg-surface)',
                  border: '1px solid var(--border-hairline)',
                  borderRadius: 'var(--radius-md)',
                  color: 'var(--text-primary)',
                  fontSize: '0.86rem',
                  fontFamily: 'var(--font-sans)',
                }}
                aria-label="Search history records by filename or UUID"
              />
            </div>

            <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
              {[
                { id: 'all', label: 'All Records' },
                { id: 'positives', label: 'Above Cutoff' },
                { id: 'normal', label: 'NORM Only' },
                { id: 'CD', label: 'CD' },
                { id: 'HYP', label: 'HYP' },
                { id: 'MI', label: 'MI' },
                { id: 'STTC', label: 'STTC' },
              ].map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setFilterClass(f.id)}
                  className={`btn btn-sm ${filterClass === f.id ? 'btn-primary' : 'btn-secondary'}`}
                  aria-pressed={filterClass === f.id}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Audit Trail Table */}
      <section className="instrument-panel" aria-label="Historical Analysis Sessions">
        {actionError && (
          <div
            className="error-banner"
            style={{ borderRadius: 0, borderLeft: 'none', borderRight: 'none', borderTop: 'none' }}
            role="alert"
          >
            <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
            <span>{actionError}</span>
          </div>
        )}

        {history.length === 0 ? (
          <div
            style={{
              padding: '3.5rem 1.5rem',
              textAlign: 'center',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '0.75rem',
              color: 'var(--text-muted)',
            }}
          >
            <Clock size={34} color="var(--text-muted)" aria-hidden="true" />
            <div style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)' }}>
              No Historical Inference Records Found
            </div>
            <p style={{ maxWidth: '40ch', fontSize: '0.86rem' }}>
              Sessions run inside the Analysis workbench are automatically logged here for inspection and PDF export.
            </p>
            <button
              type="button"
              onClick={() => onNavigate('analysis')}
              className="btn btn-primary btn-sm"
              style={{ marginTop: '0.4rem' }}
            >
              <span>Open Analysis Workbench</span>
            </button>
          </div>
        ) : filteredHistory.length === 0 ? (
          <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
            No records matched search "{searchTerm}" under filter "{filterClass}".
          </div>
        ) : (
          <div className="table-wrap">
            <table className="synora-table">
              <thead>
                <tr>
                  <th style={{ width: '14%' }}>Audit ID</th>
                  <th style={{ width: '19%' }}>Timestamp</th>
                  <th style={{ width: '21%' }}>ECG Filename</th>
                  <th style={{ width: '20%' }}>Fusion Threshold Flags</th>
                  <th style={{ width: '10%' }}>Latency</th>
                  <th style={{ width: '16%', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredHistory.map((item) => {
                  const abnormalList = item.classes.filter(
                    (c, idx) => c !== 'NORM' && item.fusion_predictions[idx] === 1
                  );
                  const normIdx = item.classes.indexOf('NORM');
                  const isNorm =
                    normIdx !== -1 &&
                    item.fusion_predictions[normIdx] === 1 &&
                    abnormalList.length === 0;
                  const isConfirmingDelete = confirmDeleteId === item.id;

                  return (
                    <tr key={item.id}>
                      <td className="font-mono" style={{ fontSize: '0.8rem', color: 'var(--accent-teal)' }}>
                        {item.id.slice(0, 8)}
                      </td>
                      <td style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                        {item.timestamp ? new Date(item.timestamp).toLocaleString() : 'N/A'}
                      </td>
                      <td style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                        {item.filename}
                      </td>
                      <td>
                        {isNorm ? (
                          <span className="badge badge-emerald">
                            <CheckCircle2 size={12} aria-hidden="true" />
                            <span>NORM (≥ Cutoff)</span>
                          </span>
                        ) : abnormalList.length > 0 ? (
                          <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                            {abnormalList.map((cls) => (
                              <span key={cls} className="badge badge-crimson">
                                {cls}
                              </span>
                            ))}
                          </div>
                        ) : (
                          <span className="badge badge-neutral">
                            <XCircle size={12} aria-hidden="true" />
                            <span>Below Cutoffs</span>
                          </span>
                        )}
                      </td>
                      <td className="font-mono" style={{ fontSize: '0.82rem' }}>
                        {item.processing_time_ms.toFixed(0)} ms
                      </td>
                      <td>
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'flex-end',
                            gap: '0.35rem',
                          }}
                        >
                          <button
                            type="button"
                            onClick={() => onSelectRecord(item.id)}
                            className="btn btn-secondary btn-sm"
                            aria-label={`Inspect ${item.filename} in Analysis`}
                          >
                            <ExternalLink size={12} aria-hidden="true" />
                            <span>Inspect</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => handleExportRowPdf(item.id)}
                            disabled={exportingId === item.id}
                            className="btn btn-secondary btn-sm"
                            aria-label={`Export PDF report for ${item.filename}`}
                          >
                            {exportingId === item.id ? (
                              <Loader2 size={12} className="spin" aria-hidden="true" />
                            ) : (
                              <FileDown size={12} aria-hidden="true" />
                            )}
                            <span>PDF</span>
                          </button>

                          {!isConfirmingDelete ? (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(item.id)}
                              className="btn btn-danger btn-sm"
                              aria-label={`Delete record ${item.filename}`}
                            >
                              <Trash2 size={12} aria-hidden="true" />
                            </button>
                          ) : (
                            <>
                              <button
                                type="button"
                                onClick={() => handleConfirmDelete(item.id)}
                                disabled={deletingId === item.id}
                                className="btn btn-danger btn-sm"
                                style={{ background: 'var(--status-alert)', color: '#ffffff' }}
                              >
                                {deletingId === item.id ? '...' : 'Confirm'}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="btn btn-secondary btn-sm"
                              >
                                Cancel
                              </button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
