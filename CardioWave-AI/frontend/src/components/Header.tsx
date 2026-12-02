import React from 'react';
import { Activity, Clock, Info, FileCheck2, ArrowRight } from 'lucide-react';
import { HealthResponse, PageId, PredictionResponse } from '../types';

interface HeaderProps {
  currentPage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  currentPrediction: PredictionResponse | null;
}

export const Header: React.FC<HeaderProps> = ({
  currentPage,
  onNavigate,
  health,
  currentPrediction,
}) => {
  const isOnline = health?.status === 'healthy';

  return (
    <header className="synora-header" role="banner">
      {/* Brand Identification — navigates to Landing page */}
      <button
        type="button"
        className="header-brand"
        onClick={() => onNavigate('landing')}
        aria-label="SYNORA overview page"
      >
        <div className="brand-symbol" aria-hidden="true">
          <Activity size={16} strokeWidth={2.4} />
        </div>
        <div>
          <div className="brand-text">SYNORA</div>
          <div className="brand-subtitle">ECG Research Workbench</div>
        </div>
      </button>

      {/* Primary Application Navigation (3 routes) */}
      <nav className="header-nav" aria-label="Main Navigation">
        <button
          type="button"
          onClick={() => onNavigate('analysis')}
          className={`nav-link ${currentPage === 'analysis' ? 'active' : ''}`}
          aria-current={currentPage === 'analysis' ? 'page' : undefined}
        >
          <Activity size={15} aria-hidden="true" />
          <span>Analysis</span>
        </button>

        <button
          type="button"
          onClick={() => onNavigate('history')}
          className={`nav-link ${currentPage === 'history' ? 'active' : ''}`}
          aria-current={currentPage === 'history' ? 'page' : undefined}
        >
          <Clock size={15} aria-hidden="true" />
          <span>History</span>
        </button>

        <button
          type="button"
          onClick={() => onNavigate('about')}
          className={`nav-link ${currentPage === 'about' ? 'active' : ''}`}
          aria-current={currentPage === 'about' ? 'page' : undefined}
        >
          <Info size={15} aria-hidden="true" />
          <span>About</span>
        </button>
      </nav>

      {/* Right Utility Status */}
      <div className="header-status-area">
        {currentPrediction && (
          <button
            type="button"
            onClick={() => onNavigate('analysis')}
            className="engine-status-pill engine-status-pill--interactive"
            title={`Active record: ${currentPrediction.filename}. Click to open Analysis results.`}
          >
            <FileCheck2 size={13} aria-hidden="true" />
            <span>{currentPrediction.filename}</span>
          </button>
        )}

        <div
          className="engine-status-pill"
          title={
            isOnline
              ? `FastAPI backend online (${health?.device?.toUpperCase() || 'CPU'})`
              : 'Backend server unreachable'
          }
          aria-label={`Inference backend status: ${isOnline ? 'Online' : 'Offline'}`}
        >
          <span className={`status-dot ${isOnline ? 'online' : 'offline'}`} aria-hidden="true" />
          <span>
            {isOnline ? `100 HZ · ${health?.device?.toUpperCase() || 'READY'}` : 'BACKEND OFFLINE'}
          </span>
        </div>

        {currentPage === 'landing' && (
          <button
            type="button"
            onClick={() => onNavigate('analysis')}
            className="btn btn-primary btn-sm"
            style={{ background: '#0d9488', color: '#071a19' }}
          >
            <span>Open Workbench</span>
            <ArrowRight size={13} aria-hidden="true" />
          </button>
        )}
      </div>
    </header>
  );
};
