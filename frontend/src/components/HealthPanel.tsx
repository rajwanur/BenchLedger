import { useEffect, useState } from 'react';
import { Activity, CheckCircle2, AlertCircle } from 'lucide-react';
import { api } from '../api';
import type { HealthResponse } from '../types';

export function HealthPanel() {
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  if (!health) return <div className="p-6 text-slate-400">Checking adapter health...</div>;

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 max-w-2xl">
      <h2 className="text-lg font-semibold text-white flex items-center gap-2">
        <Activity className="w-5 h-5 text-cyan-400" /> System & Adapter Health
      </h2>
      <div className="space-y-2 text-xs">
        <div className="flex justify-between p-2.5 bg-slate-950 rounded border border-slate-800">
          <span className="text-slate-400">Hardware Profile</span>
          <span className="text-white font-medium">{health.hardware_profile} ({health.gpu_target})</span>
        </div>
        <div className="flex justify-between p-2.5 bg-slate-950 rounded border border-slate-800">
          <span className="text-slate-400">Search ({health.search.provider})</span>
          <span className={`flex items-center gap-1 font-medium ${health.search.ok ? 'text-emerald-400' : 'text-amber-300'}`}>
            {health.search.ok ? <CheckCircle2 className="w-3.5 h-3.5" /> : <AlertCircle className="w-3.5 h-3.5" />}
            {health.search.detail}
          </span>
        </div>
        <div className="flex justify-between p-2.5 bg-slate-950 rounded border border-slate-800">
          <span className="text-slate-400">Tier 2 Extractor Mode</span>
          <span className="text-cyan-300 font-mono">{health.extractor_mode}</span>
        </div>
        <div className="flex justify-between p-2.5 bg-slate-950 rounded border border-slate-800">
          <span className="text-slate-400">Knowledge Base</span>
          <span className="text-white">{health.model_count} models · {health.benchmark_count} benchmarks · {health.strix_hub_count} hubs · {health.curated_thread_count} curated threads</span>
        </div>
      </div>
    </div>
  );
}
