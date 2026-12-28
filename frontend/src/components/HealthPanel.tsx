import { useEffect, useState } from 'react';
import { Activity, AlertCircle, CheckCircle2 } from 'lucide-react';
import { api } from '../api';
import type { HealthResponse } from '../types';

export function HealthPanel() {
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  if (!health) {
    return (
      <div className="p-6 text-sm" style={{ color: 'var(--color-ink-muted)' }}>
        Checking adapter health…
      </div>
    );
  }

  return (
    <div className="surface-card p-5 space-y-4 max-w-2xl">
      <h2 className="text-lg font-semibold flex items-center gap-2" style={{ color: 'var(--color-ink)' }}>
        <Activity className="w-5 h-5" style={{ color: 'var(--color-accent)' }} /> System &amp; Adapter Health
      </h2>
      <div className="space-y-2 text-xs">
        <div className="surface-subtle flex justify-between gap-3 px-3.5 py-2.5">
          <span style={{ color: 'var(--color-ink-muted)' }}>Hardware Profile</span>
          <span className="font-medium" style={{ color: 'var(--color-ink)' }}>
            {health.hardware_profile} ({health.gpu_target})
          </span>
        </div>
        <div className="surface-subtle flex justify-between gap-3 px-3.5 py-2.5">
          <span style={{ color: 'var(--color-ink-muted)' }}>Search ({health.search.provider})</span>
          <span
            className="flex items-center gap-1.5 font-medium"
            style={{ color: health.search.ok ? 'var(--color-ok)' : 'var(--color-warn)' }}
          >
            {health.search.ok ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            ) : (
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            )}
            {health.search.detail}
          </span>
        </div>
        <div className="surface-subtle flex justify-between gap-3 px-3.5 py-2.5">
          <span style={{ color: 'var(--color-ink-muted)' }}>Tier 2 Extractor Mode</span>
          <span className="font-mono font-medium" style={{ color: 'var(--color-accent)' }}>
            {health.extractor_mode}
          </span>
        </div>
        <div className="surface-subtle flex justify-between gap-3 px-3.5 py-2.5 tabular">
          <span style={{ color: 'var(--color-ink-muted)' }}>Knowledge Base</span>
          <span style={{ color: 'var(--color-ink)' }}>
            {health.model_count} models · {health.benchmark_count} benchmarks · {health.strix_hub_count} hubs ·{' '}
            {health.curated_thread_count} curated threads
          </span>
        </div>
      </div>
    </div>
  );
}
