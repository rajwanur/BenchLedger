import type { HealthResponse, ModelDetailData, ModelSummary } from './types';

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(await res.text());
  return res.json() as Promise<T>;
}

export interface ResearchJob {
  job_id: string;
  query: string;
  status: 'running' | 'done' | 'failed';
  stage?: string;
  started_at?: string;
  updated_at?: string;
  error?: string | null;
  result?: { model_id: number; hf_repo_id?: string; entries_added: number; sources_fetched?: number };
}

export const api = {
  health: () => getJson<HealthResponse>('/api/health'),
  listModels: () => getJson<ModelSummary[]>('/api/models'),
  getModelDetail: (id: number) => getJson<ModelDetailData>(`/api/models/${id}`),
  getModelReport: (id: number) =>
    getJson<{ model_id: number; hf_repo_id: string; markdown: string; generated_at: string }>(
      `/api/models/${id}/report`,
    ),
  deleteModel: async (id: number) => {
    const res = await fetch(`/api/models/${id}`, { method: 'DELETE' });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<{ deleted: boolean }>;
  },
  startResearch: async (query: string, refresh = false) => {
    const res = await fetch('/api/research', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, refresh }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<{ job_id: string; status: string; stage?: string; reused?: boolean }>;
  },
  listJobs: () => getJson<ResearchJob[]>('/api/jobs'),
  getJob: (jobId: string) => getJson<ResearchJob>(`/api/jobs/${jobId}`),
  ingestManual: async (modelId: number, payload: { text: string; channel?: string; author?: string; url?: string }) => {
    const res = await fetch(`/api/models/${modelId}/ingest`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<{ entries_added: number; entries: unknown[] }>;
  },
  compare: (ids: number[]) =>
    getJson<{ models: { id: number; display_name: string }[]; markdown: string }>(`/api/compare?ids=${ids.join(',')}`),
};
