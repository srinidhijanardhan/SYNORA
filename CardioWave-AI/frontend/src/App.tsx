import React, { useState, useEffect, useCallback } from 'react';
import {
  HealthResponse,
  HistoryItemResponse,
  ModelInfoResponse,
  PageId,
  PredictionResponse,
  ResearchMetricsResponse,
} from './types';
import { api } from './services/api';
import { Header } from './components/Header';
import { Landing } from './pages/Landing';
import { ECGAnalysis } from './pages/ECGAnalysis';
import { History } from './pages/History';
import { About } from './pages/About';

function parseRouteFromHash(): { page: PageId; recordId: string | null } {
  const raw = window.location.hash.replace(/^#\/?/, '');
  const [pathPart, queryPart] = raw.split('?');
  const path = (pathPart || '').toLowerCase();
  const params = new URLSearchParams(queryPart || '');
  const recordId = params.get('record');

  if (path === 'analysis') return { page: 'analysis', recordId };
  if (path === 'history') return { page: 'history', recordId: null };
  if (path === 'about') return { page: 'about', recordId: null };
  return { page: 'landing', recordId: null };
}

export const App: React.FC = () => {
  const initialRoute = parseRouteFromHash();
  const [currentPage, setCurrentPage] = useState<PageId>(initialRoute.page);

  // Core application state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [metrics, setMetrics] = useState<ResearchMetricsResponse | null>(null);
  const [history, setHistory] = useState<HistoryItemResponse[]>([]);
  const [currentPrediction, setCurrentPrediction] = useState<PredictionResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [isInitializing, setIsInitializing] = useState<boolean>(true);

  const navigate = useCallback((page: PageId, recordId?: string | null) => {
    setCurrentPage(page);
    let targetHash = page === 'landing' ? '#/' : `#/${page}`;
    if (page === 'analysis' && recordId) {
      targetHash = `#/analysis?record=${encodeURIComponent(recordId)}`;
    }
    if (window.location.hash !== targetHash) {
      window.location.hash = targetHash;
    }
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, []);

  // Load a specific record by UUID from SQLite API
  const fetchRecordById = useCallback(async (id: string) => {
    try {
      const detail = await api.getHistoryDetail(id);
      setCurrentPrediction(detail);
      setBackendError(null);
      return detail;
    } catch (err) {
      console.error('Failed to load history record detail:', err);
      setBackendError('Unable to load requested analysis record from SQLite database.');
      return null;
    }
  }, []);

  // Synchronize React view with browser Back/Forward navigation
  useEffect(() => {
    const onHashChange = () => {
      const next = parseRouteFromHash();
      setCurrentPage(next.page);
      if (next.page === 'analysis' && next.recordId) {
        fetchRecordById(next.recordId);
      } else if (next.page === 'analysis' && !next.recordId) {
        setCurrentPrediction(null);
      }
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, [fetchRecordById]);

  const refreshHistory = useCallback(async () => {
    try {
      const items = await api.getHistory();
      setHistory(items);
    } catch (err) {
      console.warn('Failed to fetch history:', err);
    }
  }, []);

  const handleSelectHistoryRecord = useCallback(
    async (id: string) => {
      const detail = await fetchRecordById(id);
      if (detail) {
        navigate('analysis', detail.id);
      }
    },
    [fetchRecordById, navigate]
  );

  const initAppData = useCallback(async () => {
    setIsInitializing(true);
    try {
      const [healthData, modelData, metricsData, historyData] = await Promise.allSettled([
        api.checkHealth(),
        api.getModelInfo(),
        api.getResearchMetrics(),
        api.getHistory(),
      ]);

      const failures: string[] = [];
      if (healthData.status === 'fulfilled') setHealth(healthData.value);
      else failures.push('health');

      if (modelData.status === 'fulfilled') setModelInfo(modelData.value);
      else failures.push('model-info');

      if (metricsData.status === 'fulfilled') setMetrics(metricsData.value);
      else failures.push('research-metrics');

      if (historyData.status === 'fulfilled') {
        setHistory(historyData.value);
      } else {
        failures.push('history');
      }

      if (failures.length > 0) {
        setBackendError(`Backend connection notice: unable to reach ${failures.join(', ')}.`);
      } else {
        setBackendError(null);
      }

      // Restore active record from URL hash across browser reloads (F5)
      if (initialRoute.page === 'analysis' && initialRoute.recordId) {
        await fetchRecordById(initialRoute.recordId);
      }
    } catch (err) {
      console.warn('App initialization warning:', err);
      setBackendError('Failed to connect to SYNORA FastAPI backend on port 8000.');
    } finally {
      setIsInitializing(false);
    }
  }, [fetchRecordById, initialRoute.page, initialRoute.recordId]);

  useEffect(() => {
    let isMounted = true;
    initAppData();

    const interval = setInterval(async () => {
      try {
        const h = await api.checkHealth();
        if (isMounted) {
          setHealth(h);
          if (h.status === 'healthy') {
            setBackendError(null);
          }
        }
      } catch {
        if (isMounted) {
          setHealth((prev) => (prev ? { ...prev, status: 'offline' } : null));
        }
      }
    }, 20000);

    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, [initAppData]);

  const handlePredictionComplete = (pred: PredictionResponse) => {
    setCurrentPrediction(pred);
    refreshHistory();
    window.location.hash = `#/analysis?record=${encodeURIComponent(pred.id)}`;
  };

  const handleClearPrediction = () => {
    setCurrentPrediction(null);
    if (window.location.hash.startsWith('#/analysis?')) {
      window.location.hash = '#/analysis';
    }
  };

  return (
    <div className="synora-shell">
      <Header
        currentPage={currentPage}
        onNavigate={(page) => navigate(page)}
        health={health}
        currentPrediction={currentPrediction}
      />

      <main className="synora-main" id="main-content">
        {backendError && (
          <div
            className="error-banner"
            role="alert"
            style={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}
          >
            <span>{backendError}</span>
            <button type="button" onClick={initAppData} className="btn btn-secondary btn-sm">
              Retry Connection
            </button>
          </div>
        )}

        {currentPage === 'landing' && (
          <Landing
            onOpenWorkbench={() => navigate('analysis')}
            onNavigate={(page) => navigate(page)}
            health={health}
            modelInfo={modelInfo}
            metrics={metrics}
          />
        )}

        {currentPage === 'analysis' && (
          <ECGAnalysis
            onNavigate={(page) => navigate(page)}
            onPredictionComplete={handlePredictionComplete}
            currentPrediction={currentPrediction}
            onClearPrediction={handleClearPrediction}
          />
        )}

        {currentPage === 'history' && (
          <History
            history={history}
            onRefreshHistory={refreshHistory}
            onSelectRecord={handleSelectHistoryRecord}
            onNavigate={(page) => navigate(page)}
          />
        )}

        {currentPage === 'about' && (
          <About
            modelInfo={modelInfo}
            metrics={metrics}
            isLoading={isInitializing}
          />
        )}
      </main>

      <footer
        style={{
          borderTop: '1px solid var(--border-hairline)',
          background: 'var(--bg-surface)',
          padding: '1rem 2rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '0.75rem',
          fontSize: '0.78rem',
          color: 'var(--text-secondary)',
          fontFamily: 'var(--font-mono)',
        }}
      >
        <span>SYNORA · ECG Research &amp; Education Workbench (Non-Diagnostic)</span>
        <span>PTB-XL Patient-Disjoint Phase 5 · Fixed 50:50 Scalogram + Phasogram Fusion</span>
      </footer>
    </div>
  );
};
