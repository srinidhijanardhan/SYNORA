/**
 * SYNORA — Typed Backend API Client
 * Connects directly to FastAPI endpoints with strict error propagation and real PDF streaming.
 */

import {
  HealthResponse,
  HistoryItemResponse,
  ModelInfoResponse,
  PredictionResponse,
  ResearchMetricsResponse,
} from '../types';
import type { ProtocolSubmissionPayload } from '../utils/csvValidation';

const API_BASE = '/api';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errorDetail = `HTTP ${res.status}: ${res.statusText}`;
    try {
      const data = await res.json();
      if (data && data.detail) {
        errorDetail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // Response body was not JSON
    }
    throw new ApiError(res.status, errorDetail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  /** GET /api/health */
  async checkHealth(): Promise<HealthResponse> {
    const res = await fetch(`${API_BASE}/health`);
    return handleResponse<HealthResponse>(res);
  },

  /** GET /api/model-info */
  async getModelInfo(): Promise<ModelInfoResponse> {
    const res = await fetch(`${API_BASE}/model-info`);
    return handleResponse<ModelInfoResponse>(res);
  },

  /** GET /api/research-metrics */
  async getResearchMetrics(): Promise<ResearchMetricsResponse> {
    const res = await fetch(`${API_BASE}/research-metrics`);
    return handleResponse<ResearchMetricsResponse>(res);
  },

  /** POST /api/predict (strict backend protocol enforcement) */
  async predictECG(file: File, protocol: ProtocolSubmissionPayload): Promise<PredictionResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('sampling_rate_hz', protocol.sampling_rate_hz);
    formData.append('sampling_rate_source', protocol.sampling_rate_source);
    formData.append('amplitude_unit', protocol.amplitude_unit);
    formData.append('amplitude_unit_source', protocol.amplitude_unit_source);
    formData.append('lead_order', protocol.lead_order);
    formData.append('lead_order_source', protocol.lead_order_source);

    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      body: formData,
    });
    return handleResponse<PredictionResponse>(res);
  },

  /** GET /api/history */
  async getHistory(): Promise<HistoryItemResponse[]> {
    const res = await fetch(`${API_BASE}/history`);
    return handleResponse<HistoryItemResponse[]>(res);
  },

  /** GET /api/history/{id} */
  async getHistoryDetail(id: string): Promise<PredictionResponse> {
    const res = await fetch(`${API_BASE}/history/${encodeURIComponent(id)}`);
    return handleResponse<PredictionResponse>(res);
  },

  /** DELETE /api/history/{id} */
  async deleteHistory(id: string): Promise<{ status: string; id: string }> {
    const res = await fetch(`${API_BASE}/history/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    return handleResponse<{ status: string; id: string }>(res);
  },

  /** Direct PDF URL helper */
  getReportDownloadUrl(id: string): string {
    return `${API_BASE}/report/${encodeURIComponent(id)}`;
  },

  /** Fetch and verify real PDF stream from GET /api/report/{id} */
  async downloadPdfReport(id: string): Promise<{ blob: Blob; filename: string }> {
    const url = this.getReportDownloadUrl(id);
    const res = await fetch(url);
    if (!res.ok) {
      let errorDetail = `Failed to export PDF (HTTP ${res.status})`;
      try {
        const data = await res.json();
        if (data?.detail) {
          errorDetail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
        }
      } catch {
        // Not JSON
      }
      throw new ApiError(res.status, errorDetail);
    }

    const contentType = res.headers.get('content-type') || '';
    if (!contentType.toLowerCase().includes('pdf')) {
      throw new ApiError(500, 'Backend returned unexpected non-PDF response payload.');
    }

    const blob = await res.blob();
    if (blob.size === 0) {
      throw new ApiError(500, 'Generated PDF report stream is empty.');
    }

    const disposition = res.headers.get('content-disposition') || '';
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match?.[1] || `SYNORA_ECG_Report_${id.slice(0, 8)}.pdf`;

    return { blob, filename };
  },
};
