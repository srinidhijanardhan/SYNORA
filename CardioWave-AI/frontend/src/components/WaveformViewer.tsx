import React, { useState, useRef, useEffect, useMemo } from 'react';
import { LEAD_NAMES } from '../types';
import { computeLeadStatistics } from '../utils/csvValidation';
import { ZoomIn, ZoomOut, RotateCcw } from 'lucide-react';

interface WaveformViewerProps {
  ecgData: number[][]; // (1000, 12)
  samplingRate?: number; // 100 Hz
  unitLabel?: string; // 'mV'
  title?: string;
}

type TimeWindowSec = 10 | 5 | 2.5;

export const WaveformViewer: React.FC<WaveformViewerProps> = ({
  ecgData,
  samplingRate = 100,
  unitLabel = 'mV',
  title = 'Calibrated 12-Lead ECG Signal (10.0s @ 100 Hz)',
}) => {
  const [selectedLead, setSelectedLead] = useState<number | 'all'>('all');
  const [zoomLevel, setZoomLevel] = useState<number>(1.0);
  const [windowSec, setWindowSec] = useState<TimeWindowSec>(10);
  const [startSample, setStartSample] = useState<number>(0);
  const [cursorSample, setCursorSample] = useState<number | null>(null);
  const [showStatsTable, setShowStatsTable] = useState<boolean>(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const numTimeSteps = ecgData.length;
  const totalDurationSec = numTimeSteps / samplingRate;
  const visibleSamples = Math.min(numTimeSteps, Math.round(windowSec * samplingRate));
  const maxStartSample = Math.max(0, numTimeSteps - visibleSamples);
  const clampedStart = Math.min(startSample, maxStartSample);
  const endSample = Math.min(numTimeSteps, clampedStart + visibleSamples);

  const leadStats = useMemo(() => computeLeadStatistics(ecgData), [ecgData]);

  // Reset pan/cursor cleanly whenever signal length or identity changes
  useEffect(() => {
    setStartSample(0);
    setCursorSample(null);
  }, [ecgData, numTimeSteps]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !ecgData || ecgData.length === 0) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;
    const gutterLeft = 64;
    const calLeadInSec = 0.4; // Dedicated 0.4s calibration gutter on exact time scale (0.2s pulse centered)
    const windowDuration = Math.max(0.1, (endSample - clampedStart) / samplingRate);
    const totalGridAreaWidth = Math.max(120, width - gutterLeft - 16);
    const pxPerSec = totalGridAreaWidth / (windowDuration + calLeadInSec);
    const signalOriginX = gutterLeft + calLeadInSec * pxPerSec;
    const signalPlotWidth = windowDuration * pxPerSec;

    // Paper canvas fill
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);

    // Coordinate origin X = gutterLeft so every 0.2s major division aligns seamlessly across pulse + waveform
    const minorStepX = pxPerSec * 0.04; // 0.04 s minor time grid
    const majorStepX = pxPerSec * 0.2;  // 0.20 s major time grid

    if (selectedLead === 'all') {
      const leadHeight = height / 12; // 576 / 12 = 48px
      const pxPerMv = 16 * zoomLevel;

      // Vertical time grid (0.04s minor, 0.2s major) across entire plot height
      if (minorStepX >= 3) {
        ctx.lineWidth = 0.5;
        ctx.strokeStyle = '#f0f5f3';
        for (let x = gutterLeft; x <= gutterLeft + totalGridAreaWidth; x += minorStepX) {
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
      }
      ctx.lineWidth = 0.85;
      ctx.strokeStyle = '#d4e0de';
      for (let x = gutterLeft; x <= gutterLeft + totalGridAreaWidth; x += majorStepX) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }

      const sliceLen = Math.max(2, endSample - clampedStart);

      for (let leadIdx = 0; leadIdx < 12; leadIdx++) {
        const leadName = LEAD_NAMES[leadIdx] || `L${leadIdx + 1}`;
        const centerY = leadIdx * leadHeight + leadHeight / 2;

        // Horizontal 0.5 mV reference guides anchored to exact baseline
        ctx.strokeStyle = '#e7efed';
        ctx.lineWidth = 0.6;
        const halfMvPx = 0.5 * pxPerMv;
        if (halfMvPx >= 4 && halfMvPx < leadHeight / 2) {
          for (const dy of [-halfMvPx, halfMvPx]) {
            ctx.beginPath();
            ctx.moveTo(gutterLeft, centerY + dy);
            ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY + dy);
            ctx.stroke();
          }
        }

        // Baseline (0.0 mV)
        ctx.strokeStyle = '#c5d4d1';
        ctx.lineWidth = 0.85;
        ctx.beginPath();
        ctx.moveTo(gutterLeft, centerY);
        ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY);
        ctx.stroke();

        // Lead label in dedicated gutter
        ctx.fillStyle = '#132a32';
        ctx.font = '700 11px "IBM Plex Mono", monospace';
        ctx.fillText(leadName, 10, centerY + 4);

        // Exact 1.0 mV vertical x 0.2 s horizontal calibration pulse at x = gutterLeft + 0.05s..0.25s
        const pulseX0 = gutterLeft + 0.05 * pxPerSec;
        const pulseX1 = pulseX0 + 0.2 * pxPerSec;
        ctx.strokeStyle = '#132a32';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(gutterLeft, centerY);
        ctx.lineTo(pulseX0, centerY);
        ctx.lineTo(pulseX0, centerY - pxPerMv);
        ctx.lineTo(pulseX1, centerY - pxPerMv);
        ctx.lineTo(pulseX1, centerY);
        ctx.lineTo(signalOriginX, centerY);
        ctx.stroke();

        // Waveform trace
        ctx.lineWidth = 1.35;
        ctx.strokeStyle = '#054e4d';
        ctx.beginPath();
        for (let i = 0; i < sliceLen; i++) {
          const sampleIdx = clampedStart + i;
          const x = signalOriginX + (i / (sliceLen - 1)) * signalPlotWidth;
          const val = ecgData[sampleIdx]?.[leadIdx] ?? 0;
          const y = centerY - val * pxPerMv;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    } else {
      // Single-Lead Zoomed View with exact 0.1 mV minor & 0.5 mV major amplitude grid centered on 0.0 mV
      const leadIdx = selectedLead;
      const leadName = LEAD_NAMES[leadIdx] || `Lead ${leadIdx + 1}`;
      const centerY = height / 2;
      const pxPerMv = 56 * zoomLevel;
      const minorStepY = 0.1 * pxPerMv; // exact 0.1 mV
      const majorStepY = 0.5 * pxPerMv; // exact 0.5 mV

      // Minor grid lines (0.04s x 0.1 mV)
      ctx.lineWidth = 0.55;
      ctx.strokeStyle = '#eef4f2';
      if (minorStepX >= 3) {
        for (let x = gutterLeft; x <= gutterLeft + totalGridAreaWidth; x += minorStepX) {
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
      }
      if (minorStepY >= 3) {
        for (let dy = 0; centerY + dy <= height; dy += minorStepY) {
          ctx.beginPath();
          ctx.moveTo(gutterLeft, centerY + dy);
          ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY + dy);
          ctx.stroke();
          if (dy > 0) {
            ctx.beginPath();
            ctx.moveTo(gutterLeft, centerY - dy);
            ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY - dy);
            ctx.stroke();
          }
        }
      }

      // Major grid lines (0.2s x 0.5 mV) anchored at centerY and gutterLeft
      ctx.lineWidth = 0.9;
      ctx.strokeStyle = '#cfe0dd';
      for (let x = gutterLeft; x <= gutterLeft + totalGridAreaWidth; x += majorStepX) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
      for (let dy = 0; centerY + dy <= height; dy += majorStepY) {
        ctx.beginPath();
        ctx.moveTo(gutterLeft, centerY + dy);
        ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY + dy);
        ctx.stroke();
        if (dy > 0) {
          ctx.beginPath();
          ctx.moveTo(gutterLeft, centerY - dy);
          ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY - dy);
          ctx.stroke();
        }
      }

      // 0.0 mV Baseline emphasis
      ctx.strokeStyle = '#90a6a3';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(gutterLeft, centerY);
      ctx.lineTo(gutterLeft + totalGridAreaWidth, centerY);
      ctx.stroke();

      // Axis labels inside gutter
      ctx.fillStyle = '#425961';
      ctx.font = '500 10.5px "IBM Plex Mono", monospace';
      if (centerY - pxPerMv > 14) ctx.fillText(`+1.0${unitLabel}`, 6, centerY - pxPerMv + 4);
      ctx.fillText(`0.0${unitLabel}`, 6, centerY + 4);
      if (centerY + pxPerMv < height - 6) ctx.fillText(`-1.0${unitLabel}`, 6, centerY + pxPerMv + 4);

      // Lead caption inside plot
      ctx.fillStyle = '#132a32';
      ctx.font = '700 12.5px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(
        `Lead ${leadName} (${(clampedStart / samplingRate).toFixed(1)}s–${(endSample / samplingRate).toFixed(1)}s @ ${samplingRate} Hz)`,
        signalOriginX + 8,
        22
      );

      // Exact 1.0 mV tall x 0.2 s wide calibration pulse aligned to grid squares
      const pulseX0 = gutterLeft;
      const pulseX1 = gutterLeft + 0.2 * pxPerSec;
      ctx.strokeStyle = '#132a32';
      ctx.lineWidth = 1.65;
      ctx.beginPath();
      ctx.moveTo(pulseX0, centerY);
      ctx.lineTo(pulseX0, centerY - pxPerMv);
      ctx.lineTo(pulseX1, centerY - pxPerMv);
      ctx.lineTo(pulseX1, centerY);
      ctx.lineTo(signalOriginX, centerY);
      ctx.stroke();

      // Waveform trace
      const sliceLen = Math.max(2, endSample - clampedStart);
      ctx.lineWidth = 2.0;
      ctx.strokeStyle = '#054e4d';
      ctx.beginPath();
      for (let i = 0; i < sliceLen; i++) {
        const sampleIdx = clampedStart + i;
        const x = signalOriginX + (i / (sliceLen - 1)) * signalPlotWidth;
        const val = ecgData[sampleIdx]?.[leadIdx] ?? 0;
        const y = centerY - val * pxPerMv;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Left gutter hairline separator
    ctx.strokeStyle = '#b9c9c6';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gutterLeft, 0);
    ctx.lineTo(gutterLeft, height);
    ctx.stroke();

    // Vertical interactive inspection cursor
    if (cursorSample !== null && cursorSample >= clampedStart && cursorSample < endSample) {
      const ratio = (cursorSample - clampedStart) / Math.max(1, endSample - clampedStart - 1);
      const cx = signalOriginX + ratio * signalPlotWidth;
      ctx.strokeStyle = '#b91c1c';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, height);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [ecgData, selectedLead, zoomLevel, clampedStart, endSample, samplingRate, unitLabel, cursorSample]);

  const handleCanvasPointerMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || numTimeSteps === 0) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const xCanvas = (e.clientX - rect.left) * scaleX;
    const gutterLeft = 64;
    const calLeadInSec = 0.4;
    const windowDuration = Math.max(0.1, (endSample - clampedStart) / samplingRate);
    const totalGridAreaWidth = Math.max(120, canvas.width - gutterLeft - 16);
    const pxPerSec = totalGridAreaWidth / (windowDuration + calLeadInSec);
    const signalOriginX = gutterLeft + calLeadInSec * pxPerSec;
    const signalPlotWidth = windowDuration * pxPerSec;

    if (xCanvas < signalOriginX || xCanvas > signalOriginX + signalPlotWidth) {
      setCursorSample(null);
      return;
    }
    const frac = (xCanvas - signalOriginX) / signalPlotWidth;
    const idx = Math.min(
      endSample - 1,
      Math.max(clampedStart, clampedStart + Math.round(frac * (endSample - clampedStart - 1)))
    );
    setCursorSample(idx);
  };

  const handleCanvasKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (numTimeSteps === 0) return;
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setCursorSample((c) => Math.min(endSample - 1, (c === null ? clampedStart : c + 1)));
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setCursorSample((c) => Math.max(clampedStart, (c === null ? clampedStart : c - 1)));
    } else if (e.key === 'Escape') {
      setCursorSample(null);
    }
  };

  const activeLeadIdx = selectedLead === 'all' ? 0 : selectedLead;
  const cursorTimeSec = cursorSample !== null ? cursorSample / samplingRate : null;
  const cursorValue =
    cursorSample !== null && ecgData[cursorSample] ? ecgData[cursorSample][activeLeadIdx] : null;

  return (
    <section className="instrument-panel" aria-labelledby="waveform-viewer-title">
      <div className="panel-header">
        <div>
          <h3 id="waveform-viewer-title" className="panel-title">
            {title}
          </h3>
          <p className="panel-desc">
            Logical signal grid ({totalDurationSec.toFixed(1)} s @ {samplingRate} Hz, {unitLabel} units) with proportional 1.0 {unitLabel} × 0.2 s calibration pulse
          </p>
        </div>

        {/* Lead Selector */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={() => setSelectedLead('all')}
            className={`btn btn-sm ${selectedLead === 'all' ? 'btn-primary' : 'btn-secondary'}`}
            aria-pressed={selectedLead === 'all'}
          >
            All 12 Leads
          </button>
          {LEAD_NAMES.map((name, idx) => (
            <button
              key={name}
              type="button"
              onClick={() => setSelectedLead(idx)}
              className={`btn btn-sm ${selectedLead === idx ? 'btn-primary' : 'btn-secondary'}`}
              style={{ minWidth: '34px', padding: '0.28rem 0.45rem' }}
              aria-pressed={selectedLead === idx}
            >
              {name}
            </button>
          ))}
        </div>
      </div>

      {/* Time Window, Pan & Gain Toolbar */}
      <div
        style={{
          padding: '0.65rem 1.25rem',
          borderBottom: '1px solid var(--border-hairline)',
          background: 'var(--bg-surface)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '0.75rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
          <span className="font-mono" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginRight: '0.2rem' }}>
            TIME WINDOW:
          </span>
          {([10, 5, 2.5] as TimeWindowSec[]).map((w) => (
            <button
              key={w}
              type="button"
              onClick={() => {
                setWindowSec(w);
                setStartSample((prev) =>
                  Math.min(prev, Math.max(0, numTimeSteps - Math.round(w * samplingRate)))
                );
              }}
              className={`btn btn-sm ${windowSec === w ? 'btn-primary' : 'btn-secondary'}`}
              aria-pressed={windowSec === w}
            >
              {w}s
            </button>
          ))}

          {maxStartSample > 0 && (
            <label
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.45rem',
                marginLeft: '0.35rem',
                fontSize: '0.78rem',
                fontFamily: 'var(--font-mono)',
              }}
            >
              <span>PAN:</span>
              <input
                type="range"
                min={0}
                max={maxStartSample}
                step={10}
                value={clampedStart}
                onChange={(e) => setStartSample(Number(e.target.value))}
                aria-label="Pan ECG horizontal time window"
              />
              <span>
                {(clampedStart / samplingRate).toFixed(1)}s–{(endSample / samplingRate).toFixed(1)}s
              </span>
            </label>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
          <span className="font-mono" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            GAIN: {zoomLevel.toFixed(2)}×
          </span>
          <button
            type="button"
            onClick={() => setZoomLevel((z) => Math.min(z + 0.25, 2.5))}
            className="btn btn-secondary btn-sm"
            aria-label="Increase vertical amplitude gain"
          >
            <ZoomIn size={13} aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => setZoomLevel((z) => Math.max(z - 0.25, 0.5))}
            className="btn btn-secondary btn-sm"
            aria-label="Decrease vertical amplitude gain"
          >
            <ZoomOut size={13} aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoomLevel(1.0);
              setWindowSec(10);
              setStartSample(0);
              setCursorSample(null);
            }}
            className="btn btn-secondary btn-sm"
            aria-label="Reset waveform zoom and pan"
          >
            <RotateCcw size={13} aria-hidden="true" />
            <span>Reset View</span>
          </button>
          <button
            type="button"
            onClick={() => setShowStatsTable((s) => !s)}
            className="btn btn-secondary btn-sm"
            aria-expanded={showStatsTable}
          >
            <span>{showStatsTable ? 'Hide Lead Ranges' : 'Lead Ranges (mV)'}</span>
          </button>
        </div>
      </div>

      {/* Canvas Viewport */}
      <div style={{ overflowX: 'auto', background: '#ffffff', borderBottom: '1px solid var(--border-hairline)' }}>
        <canvas
          ref={canvasRef}
          width={1140}
          height={selectedLead === 'all' ? 576 : 336}
          tabIndex={0}
          onMouseMove={handleCanvasPointerMove}
          onMouseLeave={() => setCursorSample(null)}
          onKeyDown={handleCanvasKeyDown}
          style={{ width: '100%', height: 'auto', display: 'block', cursor: 'crosshair' }}
          role="img"
          aria-label={`Calibrated ECG waveform viewer (${
            selectedLead === 'all' ? 'All 12 leads' : `Lead ${LEAD_NAMES[selectedLead]}`
          }). Use Left and Right arrow keys to step sample cursor.`}
        />
      </div>

      {/* Telemetry & Logical Grid Disclosure */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '0.6rem',
          padding: '0.7rem 1.25rem',
          fontSize: '0.78rem',
          color: 'var(--text-secondary)',
          background: 'var(--bg-surface-tinted)',
          fontFamily: 'var(--font-mono)',
        }}
      >
        <span>
          {cursorSample !== null && cursorTimeSec !== null && cursorValue !== null
            ? `CURSOR · Sample ${cursorSample + 1}/${numTimeSteps} · t = ${cursorTimeSec.toFixed(2)}s · Lead ${LEAD_NAMES[activeLeadIdx]
            } = ${cursorValue >= 0 ? '+' : ''}${cursorValue.toFixed(3)} ${unitLabel}`
            : 'Hover canvas or focus and press ←/→ to inspect sample time (s) & voltage (mV)'}
        </span>
        <span>
          Logical Grid: 0.2s / 0.04s · {selectedLead === 'all' ? '±0.5mV guides' : '0.5mV / 0.1mV'} (Not screen-DPI calibrated to physical mm)
        </span>
      </div>

      {/* Computed Real Per-Lead Voltage Range Table */}
      {showStatsTable && (
        <div className="table-wrap" style={{ borderTop: '1px solid var(--border-hairline)' }}>
          <table className="synora-table">
            <thead>
              <tr>
                <th>Lead</th>
                <th>Min ({unitLabel})</th>
                <th>Max ({unitLabel})</th>
                <th>Peak-to-Peak ({unitLabel})</th>
              </tr>
            </thead>
            <tbody>
              {leadStats.map((st) => (
                <tr key={st.lead}>
                  <td className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-teal)' }}>
                    {st.lead}
                  </td>
                  <td className="font-mono">{st.minMv.toFixed(3)}</td>
                  <td className="font-mono">{st.maxMv.toFixed(3)}</td>
                  <td className="font-mono" style={{ fontWeight: 600 }}>
                    {st.peakToPeakMv.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
