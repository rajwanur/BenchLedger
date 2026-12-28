import { useEffect, useState } from 'react';
import { Activity, Cpu, GitCompare, MessageSquarePlus, Search, Trash2 } from 'lucide-react';
import { api } from './api';
import type { ModelSummary } from './types';
import { ModelDetail } from './components/ModelDetail';
import { CompareView } from './components/CompareView';
import { ManualInbox } from './components/ManualInbox';
import { HealthPanel } from './components/HealthPanel';

type View = 'detail' | 'compare' | 'inbox' | 'health';

export function App() {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [view, setView] = useState<View>('detail');
  const [query, setQuery] = useState('');
  const [jobMsg, setJobMsg] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);

  const loadModels = async (selectId?: number) => {
    const list = await api.listModels();
    setModels(list);
    if (selectId !== undefined) {
      setSelectedId(selectId);
    } else if (selectedId === null && list.length > 0) {
      setSelectedId(list[0].id);
    } else if (selectedId !== null && !list.some((m) => m.id === selectedId)) {
      setSelectedId(list[0]?.id ?? null);
    }
  };

  useEffect(() => {
    loadModels().catch(() => undefined);
  }, []);

  const triggerResearch = async (targetQuery: string, forceRefresh = false) => {
    if (!targetQuery.trim()) return;
    setJobMsg(`Researching ${targetQuery}...`);
    try {
      const { job_id } = await api.startResearch(targetQuery.trim(), forceRefresh);
      const timer = setInterval(async () => {
        const job = await api.getJob(job_id);
        if (job.status === 'done') {
          clearInterval(timer);
          setJobMsg(`Done! ${job.result?.entries_added ?? 0} verified entries.`);
          setQuery('');
          await loadModels(job.result?.model_id);
          setView('detail');
          setRefreshTick((t) => t + 1);
        } else if (job.status === 'failed') {
          clearInterval(timer);
          setJobMsg(`Failed: ${job.error}`);
        }
      }, 2000);
    } catch (err) {
      setJobMsg(`Error: ${String(err)}`);
    }
  };

  const handleResearch = async (e: React.FormEvent) => {
    e.preventDefault();
    await triggerResearch(query, false);
  };

  const handleDelete = async (e: React.MouseEvent, id: number) => {
    e.stopPropagation();
    await api.deleteModel(id);
    await loadModels();
  };

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      <aside className="w-72 shrink-0 border-r border-slate-800 bg-slate-900/60 flex flex-col">
        <div className="p-4 border-b border-slate-800">
          <div className="flex items-center gap-2 text-cyan-400 font-bold text-lg">
            <Cpu className="w-5 h-5" /> Modelinfo
          </div>
          <p className="text-[11px] text-slate-400 mt-0.5">Strix Halo 128GB Research Hub</p>
        </div>

        <nav className="p-2 space-y-1 border-b border-slate-800 text-xs">
          <button onClick={() => setView('compare')} className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg ${view === 'compare' ? 'bg-cyan-600 text-white' : 'text-slate-300 hover:bg-slate-800'}`}>
            <GitCompare className="w-4 h-4" /> Compare Models
          </button>
          <button onClick={() => setView('inbox')} className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg ${view === 'inbox' ? 'bg-cyan-600 text-white' : 'text-slate-300 hover:bg-slate-800'}`}>
            <MessageSquarePlus className="w-4 h-4" /> Discord / Snippet Inbox
          </button>
          <button onClick={() => setView('health')} className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg ${view === 'health' ? 'bg-cyan-600 text-white' : 'text-slate-300 hover:bg-slate-800'}`}>
            <Activity className="w-4 h-4" /> Adapter Health
          </button>
        </nav>

        <div className="p-3 text-[11px] uppercase tracking-wider text-slate-500">Tracked Models ({models.length})</div>
        <div className="flex-1 overflow-y-auto px-2 pb-4 space-y-1">
          {models.map((m) => (
            <div
              key={m.id}
              onClick={() => {
                setSelectedId(m.id);
                setView('detail');
              }}
              className={`group w-full text-left px-3 py-2.5 rounded-lg border text-xs transition cursor-pointer ${
                view === 'detail' && selectedId === m.id
                  ? 'bg-cyan-600/20 border-cyan-500/60 text-white'
                  : 'border-transparent text-slate-300 hover:bg-slate-800/70'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="font-medium truncate">{m.display_name}</div>
                <button
                  onClick={(e) => handleDelete(e, m.id)}
                  className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-rose-400 transition"
                  title="Remove model"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="text-[11px] text-slate-400 flex justify-between mt-0.5">
                <span>{m.architecture} · {m.benchmark_count} benches</span>
                <span className="text-cyan-400">{m.best_linux_tg || m.best_windows_tg ? `${(m.best_linux_tg ?? m.best_windows_tg)?.toFixed(0)} t/s` : m.recommended_os}</span>
              </div>
            </div>
          ))}
        </div>
      </aside>

      <main className="flex-1 min-w-0 flex flex-col">
        <header className="px-6 py-3 border-b border-slate-800 bg-slate-900/40 flex flex-wrap items-center justify-between gap-3">
          <form onSubmit={handleResearch} className="flex items-center gap-2 flex-1 max-w-xl">
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Research a model (e.g. inkling 2 mini or Qwen/Qwen2.5-32B-Instruct)..."
                className="w-full bg-slate-950 border border-slate-700 rounded-lg pl-9 pr-3 py-2 text-xs"
              />
            </div>
            <button type="submit" className="px-4 py-2 text-xs font-medium rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white">
              Research
            </button>
          </form>
          {jobMsg && <span className="text-xs text-cyan-300">{jobMsg}</span>}
        </header>

        <div className="p-6 flex-1 overflow-y-auto">
          {view === 'detail' && selectedId !== null && (
            <ModelDetail
              modelId={selectedId}
              refreshTick={refreshTick}
              onReResearch={(repoId) => triggerResearch(repoId, true)}
            />
          )}
          {view === 'detail' && selectedId === null && (
            <div className="p-10 text-center text-slate-400 border border-dashed border-slate-800 rounded-xl">
              Research a model using the search bar above or run <code>modelinfo research &lt;model&gt;</code> in your terminal.
            </div>
          )}
          {view === 'compare' && <CompareView models={models} />}
          {view === 'inbox' && (
            <ManualInbox
              models={models}
              onIngested={async (mid) => {
                await loadModels(mid);
                setRefreshTick((t) => t + 1);
                setView('detail');
              }}
            />
          )}
          {view === 'health' && <HealthPanel />}
        </div>
      </main>
    </div>
  );
}
export default App;
