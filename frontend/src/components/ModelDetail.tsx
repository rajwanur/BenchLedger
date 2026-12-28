import { useEffect, useState } from 'react';
import { AlertTriangle, FileText, HardDrive, Layers, Link2 } from 'lucide-react';
import { api } from '../api';
import type { ModelDetailData } from '../types';
import { MarkdownViewer } from './MarkdownViewer';

interface Props {
  modelId: number;
  refreshTick: number;
}

const storageLabel = (rec: string) => {
  if (rec === 'local_nvme_required') return { text: 'Local NVMe Req.', cls: 'bg-fuchsia-500/20 text-fuchsia-300 border-fuchsia-500/40' };
  if (rec === 'local_ssd_recommended') return { text: 'Local SSD Rec.', cls: 'bg-amber-500/20 text-amber-300 border-amber-500/40' };
  return { text: 'NAS OK', cls: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' };
};

export function ModelDetail({ modelId, refreshTick }: Props) {
  const [data, setData] = useState<ModelDetailData | null>(null);
  const [reportMd, setReportMd] = useState('');
  const [tab, setTab] = useState<'dashboard' | 'markdown' | 'sources'>('dashboard');
  const [osFilter, setOsFilter] = useState('all');
  const [modeFilter, setModeFilter] = useState('all');
  const [specFilter, setSpecFilter] = useState('all');
  const [error, setError] = useState('');

  useEffect(() => {
    setError('');
    Promise.all([api.getModelDetail(modelId), api.getModelReport(modelId)])
      .then(([d, r]) => {
        setData(d);
        setReportMd(r.markdown);
      })
      .catch((e) => setError(String(e)));
  }, [modelId, refreshTick]);

  if (error) return <div className="p-4 text-rose-400 bg-rose-950/40 border border-rose-800 rounded-lg">{error}</div>;
  if (!data) return <div className="p-8 text-slate-400">Loading model report...</div>;

  const filteredBenchmarks = data.benchmarks.filter((b) => {
    if (osFilter !== 'all' && b.os !== osFilter) return false;
    if (modeFilter !== 'all' && b.memory_mode !== modeFilter) return false;
    if (specFilter !== 'all' && b.spec_decoding_method !== specFilter) return false;
    return true;
  });

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <p className="text-xs font-mono text-cyan-400">{data.model.hf_repo_id}</p>
          <h2 className="text-2xl font-bold text-white">{data.model.display_name}</h2>
          <p className="text-xs text-slate-400 mt-1">
            Arch: <span className="text-slate-200">{data.model.architecture}</span> · Total/Active:{' '}
            <span className="text-slate-200">
              {data.model.total_params_b ?? '?'}B / {data.model.active_params_b ?? '?'}B
            </span>{' '}
            · Ctx: <span className="text-slate-200">{data.model.native_context_len?.toLocaleString() ?? '?'}</span>
          </p>
        </div>
        <div className="inline-flex rounded-lg bg-slate-900 border border-slate-800 p-1">
          {[
            { id: 'dashboard', label: 'Interactive View', icon: Layers },
            { id: 'markdown', label: 'Rendered Markdown', icon: FileText },
            { id: 'sources', label: 'Sources & Quotes', icon: Link2 },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id as typeof tab)}
              className={`flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md transition ${
                tab === id ? 'bg-cyan-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              <Icon className="w-3.5 h-3.5" /> {label}
            </button>
          ))}
        </div>
      </div>

      {tab === 'markdown' && (
        <MarkdownViewer markdown={reportMd} filename={`${data.model.display_name}-report.md`} />
      )}

      {tab === 'dashboard' && (
        <div className="space-y-5">
          {/* Verdict card */}
          <div className="grid md:grid-cols-3 gap-4">
            <div className="md:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-4">
              <div className="flex items-center gap-2 text-xs uppercase tracking-wide text-cyan-400 mb-1">
                Recommended OS: <span className="font-bold text-white">{data.verdict.recommended_os}</span>
                {data.verdict.dual_boot_recommended && (
                  <span className="px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/40 normal-case">
                    Dual-boot Linux recommended
                  </span>
                )}
              </div>
              <p className="text-sm text-slate-300">{data.verdict.dual_boot_reason}</p>
            </div>
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 text-xs space-y-2">
              <div className="flex justify-between">
                <span className="text-slate-400">Best Windows (TG)</span>
                <span className="font-semibold text-white">
                  {data.verdict.best_windows ? `${data.verdict.best_windows.decode_tok_s_single ?? '—'} tok/s (${data.verdict.best_windows.engine})` : '—'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Best Linux (TG)</span>
                <span className="font-semibold text-white">
                  {data.verdict.best_linux ? `${data.verdict.best_linux.decode_tok_s_single ?? '—'} tok/s (${data.verdict.best_linux.engine})` : '—'}
                </span>
              </div>
            </div>
          </div>

          {/* Why Numbers Differ */}
          {data.differences.length > 0 && (
            <div className="bg-amber-950/20 border border-amber-800/50 rounded-xl p-4 space-y-2">
              <h3 className="text-sm font-semibold text-amber-300 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4" /> Why Numbers Differ
              </h3>
              <div className="grid md:grid-cols-2 gap-3">
                {data.differences.map((d, i) => (
                  <div key={i} className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-xs">
                    <div className="font-semibold text-slate-100 mb-1">{d.title}</div>
                    <p className="text-slate-400">{d.summary}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Measured Benchmarks Table */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-800">
              <h3 className="text-sm font-semibold text-white">Measured Benchmarks ({filteredBenchmarks.length})</h3>
              <div className="flex flex-wrap gap-2 text-xs">
                <select value={osFilter} onChange={(e) => setOsFilter(e.target.value)} className="bg-slate-950 border border-slate-700 rounded px-2 py-1">
                  <option value="all">All OS</option>
                  <option value="windows">Windows</option>
                  <option value="linux">Linux</option>
                </select>
                <select value={modeFilter} onChange={(e) => setModeFilter(e.target.value)} className="bg-slate-950 border border-slate-700 rounded px-2 py-1">
                  <option value="all">All Modes</option>
                  <option value="full_unified_ram">Full RAM</option>
                  <option value="ssd_streaming">SSD Streaming</option>
                </select>
                <select value={specFilter} onChange={(e) => setSpecFilter(e.target.value)} className="bg-slate-950 border border-slate-700 rounded px-2 py-1">
                  <option value="all">All Spec</option>
                  <option value="none">Vanilla</option>
                  <option value="dflash2">DFlash 2</option>
                  <option value="dflash">DFlash</option>
                  <option value="eagle3">EAGLE-3</option>
                </select>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-950 text-slate-400">
                  <tr>
                    <th className="text-left px-3 py-2">Engine / Backend</th>
                    <th className="text-left px-3 py-2">OS</th>
                    <th className="text-left px-3 py-2">Quant</th>
                    <th className="text-left px-3 py-2">Spec</th>
                    <th className="text-left px-3 py-2">Mode</th>
                    <th className="text-right px-3 py-2">PP</th>
                    <th className="text-right px-3 py-2">TG 1-User</th>
                    <th className="text-left px-3 py-2">Flag</th>
                    <th className="text-right px-3 py-2">Conf</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {filteredBenchmarks.map((b, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/40">
                      <td className="px-3 py-2 font-medium text-slate-100">{b.engine} / <span className="text-slate-400">{b.backend}</span></td>
                      <td className="px-3 py-2">{b.os}</td>
                      <td className="px-3 py-2">{b.quantization ?? 'unknown'}</td>
                      <td className="px-3 py-2">{b.spec_decoding_method}</td>
                      <td className="px-3 py-2">{b.memory_mode} ({b.node_count}n)</td>
                      <td className="px-3 py-2 text-right font-mono">{b.prefill_tok_s?.toFixed(0) ?? '—'}</td>
                      <td className="px-3 py-2 text-right font-mono text-cyan-300 font-semibold">{b.decode_tok_s_single?.toFixed(1) ?? '—'}</td>
                      <td className="px-3 py-2"><code className="text-[11px] text-amber-300">{b.physics_flag}</code></td>
                      <td className="px-3 py-2 text-right font-mono">{b.confidence_score.toFixed(2)}</td>
                    </tr>
                  ))}
                  {filteredBenchmarks.length === 0 && (
                    <tr><td colSpan={9} className="px-4 py-6 text-center text-slate-500">No measured entries match the current filters.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Quants & Storage Fit */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center gap-2">
              <HardDrive className="w-4 h-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-white">Quantizations, Strix Halo Fit & Storage (Physics Estimate)</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-950 text-slate-400">
                  <tr>
                    <th className="text-left px-3 py-2">Quant</th>
                    <th className="text-left px-3 py-2">Repo</th>
                    <th className="text-right px-3 py-2">Disk GB</th>
                    <th className="text-left px-3 py-2">96GB UMA</th>
                    <th className="text-left px-3 py-2">112GB UMA</th>
                    <th className="text-left px-3 py-2">Storage</th>
                    <th className="text-right px-3 py-2">Est. Ceiling</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {data.quant_fits.map((q, idx) => {
                    const st = storageLabel(q.storage_recommendation);
                    return (
                      <tr key={idx} className="hover:bg-slate-800/40">
                        <td className="px-3 py-2 font-semibold text-white">{q.quantization}</td>
                        <td className="px-3 py-2 font-mono text-slate-400">{q.hf_repo_id}</td>
                        <td className="px-3 py-2 text-right font-mono">{q.disk_size_gb.toFixed(2)}</td>
                        <td className="px-3 py-2">{q.fit_by_preset.balanced_96gb ?? '—'}</td>
                        <td className="px-3 py-2">{q.fit_by_preset.max_model_112gb ?? '—'}</td>
                        <td className="px-3 py-2"><span className={`px-2 py-0.5 rounded border text-[11px] ${st.cls}`}>{st.text}</span></td>
                        <td className="px-3 py-2 text-right font-mono">{q.decode_ceiling_tok_s_low && q.decode_ceiling_tok_s_high ? `${q.decode_ceiling_tok_s_low}–${q.decode_ceiling_tok_s_high}` : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Manifest cards */}
          <div className="grid md:grid-cols-2 gap-4">
            {data.manifests.map((m, i) => {
              const st = storageLabel(m.storage_recommendation);
              return (
                <div key={i} className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="font-semibold text-white">{m.recommended_setup_label}</h4>
                    <span className={`px-2 py-0.5 rounded border text-[11px] ${st.cls}`}>{st.text}</span>
                  </div>
                  <p className="text-slate-400">{m.target_os} · {m.engine} ({m.backend}) · {m.quantization} · spec: {m.spec_decoding_method} · {m.total_disk_gb} GB</p>
                  <p className="text-slate-500">{m.uma_note}</p>
                  <pre className="bg-slate-950 border border-slate-800 rounded p-2 text-emerald-300 overflow-x-auto">{m.launch_command}</pre>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {tab === 'sources' && (
        <div className="space-y-3">
          {data.benchmarks.filter((b) => b.evidence_quote).map((b, i) => (
            <div key={i} className="bg-slate-900 border border-slate-800 rounded-xl p-4 text-xs space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-white">{b.engine} / {b.os} / {b.quantization ?? '?'} ({b.spec_decoding_method})</span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300">{b.source_trust_tier}</span>
              </div>
              {b.source_url && <a href={b.source_url} target="_blank" rel="noreferrer" className="text-cyan-400 hover:underline break-all">{b.source_url}</a>}
              <blockquote className="border-l-2 border-cyan-500 pl-3 text-slate-300 italic">{b.evidence_quote}</blockquote>
            </div>
          ))}
          {data.benchmarks.length === 0 && <div className="p-6 text-slate-500 bg-slate-900 rounded-xl border border-slate-800">No verified benchmark evidence yet.</div>}
        </div>
      )}
    </div>
  );
}
