import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  GitCompare,
  MessageSquarePlus,
  Moon,
  Search,
  Sun,
  Trash2,
} from 'lucide-react';
import { api } from './api';
import type { ModelSummary } from './types';
import { ModelDetail } from './components/ModelDetail';
import { CompareView } from './components/CompareView';
import { ManualInbox } from './components/ManualInbox';
import { HealthPanel } from './components/HealthPanel';

type View = 'detail' | 'compare' | 'inbox' | 'health';
type Theme = 'light' | 'dark';

function readInitialTheme(): Theme {
  try {
    return localStorage.getItem('benchledger-theme') === 'dark' ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

export function App() {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [view, setView] = useState<View>('detail');
  const [query, setQuery] = useState('');
  const [jobMsg, setJobMsg] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);
  const [theme, setTheme] = useState<Theme>(readInitialTheme);
  const pollTimerRef = useRef<number | null>(null);
  const ACTIVE_JOB_KEY = 'benchledger-active-job';

  const clearPollTimer = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const setActiveJobStorage = (jobId: string | null) => {
    try {
      if (jobId) {
        sessionStorage.setItem(ACTIVE_JOB_KEY, jobId);
      } else {
        sessionStorage.removeItem(ACTIVE_JOB_KEY);
      }
    } catch {
      // ignore storage restrictions
    }
  };

  const getActiveJobStorage = (): string | null => {
    try {
      return sessionStorage.getItem(ACTIVE_JOB_KEY);
    } catch {
      return null;
    }
  };

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('benchledger-theme', theme);
    } catch {
      // ignore storage restrictions
    }
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));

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

  const applyJobUpdate = async (job: {
    job_id: string;
    query?: string;
    status: string;
    stage?: string;
    error?: string | null;
    result?: { model_id: number; entries_added: number };
  }, fallbackQuery?: string) => {
    const label = job.query || fallbackQuery || 'model';
    if (job.status === 'running') {
      setJobMsg(job.stage ? `Researching ${label} — ${job.stage}` : `Researching ${label}…`);
      return false;
    }
    clearPollTimer();
    setActiveJobStorage(null);
    if (job.status === 'done') {
      setJobMsg(`Done — ${job.result?.entries_added ?? 0} verified entries.`);
      setQuery('');
      await loadModels(job.result?.model_id);
      setView('detail');
      setRefreshTick((t) => t + 1);
    } else if (job.status === 'failed') {
      setJobMsg(`Failed: ${job.error}`);
    }
    return true;
  };

  const pollJob = (jobId: string, fallbackQuery?: string) => {
    clearPollTimer();
    setActiveJobStorage(jobId);
    const tick = async () => {
      try {
        const job = await api.getJob(jobId);
        await applyJobUpdate(job, fallbackQuery);
      } catch {
        // Job may have been cleared if backend restarted; stop polling cleanly.
        clearPollTimer();
        setActiveJobStorage(null);
      }
    };
    void tick();
    pollTimerRef.current = window.setInterval(() => {
      void tick();
    }, 2000);
  };

  useEffect(() => {
    loadModels().catch(() => undefined);
    const resumeActiveJob = async () => {
      try {
        const recent = await api.listJobs();
        const running = recent.find((j) => j.status === 'running');
        if (running) {
          pollJob(running.job_id, running.query);
          return;
        }
        const savedId = getActiveJobStorage();
        if (savedId) {
          const savedJob = recent.find((j) => j.job_id === savedId);
          if (savedJob) {
            await applyJobUpdate(savedJob);
          } else {
            setActiveJobStorage(null);
          }
        }
      } catch {
        // ignore startup poll errors
      }
    };
    void resumeActiveJob();
    return () => clearPollTimer();
  }, []);

  const triggerResearch = async (targetQuery: string, forceRefresh = false) => {
    const trimmed = targetQuery.trim();
    if (!trimmed) return;
    setJobMsg(`Researching ${trimmed}…`);
    try {
      const started = await api.startResearch(trimmed, forceRefresh);
      if (started.reused) {
        setJobMsg(
          started.stage
            ? `Already researching ${trimmed} — ${started.stage}`
            : `Already researching ${trimmed}…`,
        );
      }
      pollJob(started.job_id, trimmed);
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

  const navItems: { id: View; label: string; icon: typeof GitCompare }[] = [
    { id: 'compare', label: 'Compare Models', icon: GitCompare },
    { id: 'inbox', label: 'Evidence Inbox', icon: MessageSquarePlus },
    { id: 'health', label: 'Adapter Health', icon: Activity },
  ];

  return (
    <div
      className="min-h-screen flex flex-col md:flex-row"
      style={{ background: 'var(--color-bg)', color: 'var(--color-ink)' }}
    >
      <aside
        className="w-full md:w-72 shrink-0 flex flex-col"
        style={{
          background: 'var(--color-surface)',
          borderRight: '1px solid var(--color-border)',
          borderBottom: '1px solid var(--color-border)',
        }}
      >
        <div
          className="px-4 py-4 flex items-center justify-between"
          style={{ borderBottom: '1px solid var(--color-border)' }}
        >
          <div>
            <div
              className="flex items-center gap-2 font-bold text-base"
              style={{ fontFamily: 'var(--font-display)', color: 'var(--color-ink)' }}
            >
              <span
                className="w-7 h-7 rounded-md inline-flex items-center justify-center shrink-0"
                style={{
                  background: 'var(--color-accent-soft)',
                  color: 'var(--color-accent)',
                  border: '1px solid var(--color-accent-border)',
                }}
              >
                <Cpu className="w-4 h-4" />
              </span>
              BenchLedger
            </div>
            <p className="text-[11px] mt-1" style={{ color: 'var(--color-ink-subtle)' }}>
              Strix Halo 128GB Research
            </p>
          </div>
        </div>

        <nav
          className="p-2 flex md:flex-col gap-1 overflow-x-auto text-xs"
          style={{ borderBottom: '1px solid var(--color-border)' }}
        >
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = view === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setView(id)}
                className="flex items-center gap-2 px-3 py-2 rounded-md whitespace-nowrap transition text-left"
                style={
                  active
                    ? {
                        background: 'var(--color-accent-soft)',
                        color: 'var(--color-accent)',
                        fontWeight: 600,
                      }
                    : { color: 'var(--color-ink-muted)' }
                }
              >
                <Icon className="w-4 h-4 shrink-0" /> {label}
              </button>
            );
          })}
        </nav>

        <div
          className="px-3.5 pt-3 pb-1.5 text-[11px] font-medium"
          style={{ color: 'var(--color-ink-subtle)' }}
        >
          Tracked Models ({models.length})
        </div>
        <div className="flex-1 overflow-y-auto px-2 pb-4 space-y-1 max-h-56 md:max-h-none">
          {models.map((m) => {
            const active = view === 'detail' && selectedId === m.id;
            const bestTg = m.best_linux_tg ?? m.best_windows_tg;
            return (
              <div
                key={m.id}
                onClick={() => {
                  setSelectedId(m.id);
                  setView('detail');
                }}
                className="group w-full text-left px-3 py-2.5 rounded-md text-xs transition cursor-pointer"
                style={
                  active
                    ? {
                        background: 'var(--color-accent-soft)',
                        border: '1px solid var(--color-accent-border)',
                        color: 'var(--color-ink)',
                      }
                    : {
                        background: 'transparent',
                        border: '1px solid transparent',
                        color: 'var(--color-ink-muted)',
                      }
                }
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="font-medium truncate" style={{ color: 'var(--color-ink)' }}>
                    {m.display_name}
                  </div>
                  <button
                    type="button"
                    onClick={(e) => handleDelete(e, m.id)}
                    className="opacity-0 group-hover:opacity-100 transition shrink-0"
                    style={{ color: 'var(--color-ink-subtle)' }}
                    title="Remove model"
                    aria-label={`Remove ${m.display_name}`}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div
                  className="text-[11px] flex justify-between gap-2 mt-1 tabular"
                  style={{ color: 'var(--color-ink-subtle)' }}
                >
                  <span className="truncate">
                    {m.architecture} · {m.benchmark_count} runs
                  </span>
                  <span
                    className="font-mono font-medium shrink-0"
                    style={{ color: bestTg ? 'var(--color-accent)' : 'var(--color-ink-subtle)' }}
                  >
                    {bestTg ? `${bestTg.toFixed(0)} t/s` : m.recommended_os}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </aside>

      <main className="flex-1 min-w-0 flex flex-col">
        <header
          className="px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3"
          style={{
            background: 'var(--color-surface)',
            borderBottom: '1px solid var(--color-border)',
          }}
        >
          <form onSubmit={handleResearch} className="flex items-center gap-2 flex-1 min-w-[240px] max-w-xl">
            <div className="relative flex-1 min-w-0">
              <Search
                className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                style={{ color: 'var(--color-ink-subtle)' }}
              />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Research a model (e.g. inkling 2 mini or Qwen/Qwen3.8-27B)"
                className="input-field w-full pl-9 pr-3 py-2"
              />
            </div>
            <button type="submit" className="btn-primary py-2">
              Research
            </button>
          </form>

          <div className="flex items-center gap-3 shrink-0">
            {jobMsg && (
              <span className="text-xs font-medium" style={{ color: 'var(--color-accent)' }}>
                {jobMsg}
              </span>
            )}
            <button
              type="button"
              onClick={toggleTheme}
              className="btn-secondary"
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
            >
              {theme === 'light' ? (
                <>
                  <Moon className="w-3.5 h-3.5" /> Dark
                </>
              ) : (
                <>
                  <Sun className="w-3.5 h-3.5" /> Light
                </>
              )}
            </button>
          </div>
        </header>

        <div className="p-4 sm:p-6 flex-1 min-w-0 overflow-y-auto">
          {view === 'detail' && selectedId !== null && (
            <ModelDetail
              modelId={selectedId}
              refreshTick={refreshTick}
              onReResearch={(repoId) => triggerResearch(repoId, true)}
            />
          )}
          {view === 'detail' && selectedId === null && (
            <div
              className="surface-card p-10 text-center text-sm"
              style={{ color: 'var(--color-ink-muted)', borderStyle: 'dashed' }}
            >
              Research a model using the search bar above or run{' '}
              <code>benchledger research &lt;model&gt;</code> in your terminal.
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
