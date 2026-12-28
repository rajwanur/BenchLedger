import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ExternalLink,
  FileText,
  Gauge,
  HardDrive,
  Layers,
  Link2,
  RefreshCw,
  Sparkles,
  Zap,
} from 'lucide-react';
import { api } from '../api';
import type { BenchmarkEntry, ModelDetailData } from '../types';
import { MarkdownViewer } from './MarkdownViewer';
import { SpeedChart } from './SpeedChart';

interface Props {
  modelId: number;
  refreshTick: number;
  onReResearch: (repoId: string) => void;
}

function fitBadge(status: string) {
  if (status === 'fits_comfortably') return <span className="text-emerald-400">Fits</span>;
  if (status === 'tight_reduce_ctx_or_kv') return <span className="text-amber-300">Tight</span>;
  if (status === 'requires_ssd_streaming') return <span className="text-fuchsia-300">SSD</span>;
  return <span className="text-rose-400">Exceeds</span>;
}

function HeroCard({
  label,
  entry,
  accent,
  icon: Icon,
  primaryMetric,
}: {
  label: string;
  entry: BenchmarkEntry | null;
  accent: string;
  icon: typeof Zap;
  primaryMetric: 'tg' | 'pp';
}) {
  const bigVal =
    !entry
      ? '—'
      : primaryMetric === 'pp'
        ? entry.prefill_tok_s !== null
          ? `${Math.round(entry.prefill_tok_s).toLocaleString()}`
          : '—'
        : entry.decode_tok_s_single !== null
          ? `${entry.decode_tok_s_single.toFixed(1)}`
          : '—';

  const subVal =
    !entry
      ? 'No verified data'
      : primaryMetric === 'pp'
        ? `TG ${entry.decode_tok_s_single?.toFixed(1) ?? '—'} tok/s`
        : `PP ${entry.prefill_tok_s ? Math.round(entry.prefill_tok_s).toLocaleString() : '—'} tok/s`;

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col justify-between gap-2">
      <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-slate-400">
        <span>{label}</span>
        <Icon className={`w-4 h-4 ${accent}`} />
      </div>
      <div>
        <div className="text-2xl font-bold font-mono text-white">
          {bigVal}
          {bigVal !== '—' && <span className="text-xs font-normal text-slate-400 ml-1">tok/s</span>}
        </div>
        <div className="text-[11px] text-slate-400 mt-0.5">{subVal}</div>
      </div>
      {entry && (
        <div className="flex flex-wrap items-center justify-between gap-1.5 pt-2 border-t border-slate-800/80 text-[11px]">
          <div className="flex flex-wrap items-center gap-1">
            <span className="px-1.5 py-0.5 rounded bg-slate-800 text-white font-medium">{entry.engine}</span>
            {entry.quantization && (
              <span className="px-1.5 py-0.5 rounded bg-slate-950 border border-slate-700 font-mono text-slate-200">
                {entry.quantization}
              </span>
            )}
            {entry.spec_decoding_method !== 'unknown' && entry.spec_decoding_method !== 'none' && (
              <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                {entry.spec_decoding_method}
              </span>
            )}
          </div>
          {entry.source_url && (
            <a
              href={entry.source_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-cyan-400 hover:underline"
            >
              link <ExternalLink className="w-3 h-3" />
            </a>
          )}
        </div>
      )}
    </div>
  );
}

function setupPills(b: BenchmarkEntry) {
  const pills: { text: string; cls: string }[] = [];
  if (b.os !== 'unknown') pills.push({ text: b.os, cls: 'bg-slate-800 text-slate-200' });
  if (b.backend !== 'unknown') pills.push({ text: b.backend, cls: 'bg-slate-800 text-slate-300' });
  if (b.spec_decoding_method !== 'unknown' && b.spec_decoding_method !== 'none') {
    pills.push({ text: b.spec_decoding_method, cls: 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30' });
  } else if (b.spec_decoding_method === 'none') {
    pills.push({ text: 'vanilla', cls: 'bg-slate-950 text-slate-400 border border-slate-700' });
  }
  if (b.memory_mode === 'ssd_streaming') {
    pills.push({ text: 'SSD stream', cls: 'bg-fuchsia-500/20 text-fuchsia-300' });
  }
  if (b.node_count > 1) {
    pills.push({ text: `${b.node_count} nodes`, cls: 'bg-amber-500/20 text-amber-300' });
  }
  return pills;
}

export function ModelDetail({ modelId, refreshTick, onReResearch }: Props) {
  const [data, setData] = useState<ModelDetailData | null>(null);
  const [reportMd, setReportMd] = useState('');
  const [tab, setTab] = useState<'overview' | 'markdown' | 'sources'>('overview');
  const [sortBy, setSortBy] = useState<'tg' | 'pp'>('tg');
  const [osFilter, setOsFilter] = useState('all');
  const [specFilter, setSpecFilter] = useState('all');
  const [showOtherHw, setShowOtherHw] = useState(false);
  const [expandedQuote, setExpandedQuote] = useState<number | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    setError('');
    setExpandedQuote(null);
    Promise.all([api.getModelDetail(modelId), api.getModelReport(modelId)])
      .then(([d, r]) => {
        setData(d);
        setReportMd(r.markdown);
      })
      .catch((e) => setError(String(e)));
  }, [modelId, refreshTick]);

  if (error) return <div className="p-4 text-rose-400 bg-rose-950/40 border border-rose-800 rounded-lg">{error}</div>;
  if (!data) return <div className="p-8 text-slate-400">Loading model report...</div>;

  const strixEntries = [
    ...data.verdict.single_node_ram_entries,
    ...data.verdict.ssd_streaming_entries,
    ...data.verdict.multi_node_entries,
  ];
  const baseList = showOtherHw ? [...strixEntries, ...data.verdict.reference_other_hw_entries] : strixEntries;
  const filteredBenchmarks = baseList
    .filter((b) => {
      if (osFilter !== 'all' && b.os !== osFilter) return false;
      if (specFilter !== 'all' && b.spec_decoding_method !== specFilter) return false;
      return true;
    })
    .sort((a, b) =>
      sortBy === 'tg'
        ? (b.decode_tok_s_single ?? -1) - (a.decode_tok_s_single ?? -1)
        : (b.prefill_tok_s ?? -1) - (a.prefill_tok_s ?? -1),
    );

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <a
              href={`https://huggingface.co/${data.model.hf_repo_id}`}
              target="_blank"
              rel="noreferrer"
              className="text-xs font-mono text-cyan-400 hover:underline inline-flex items-center gap-1"
            >
              {data.model.hf_repo_id} <ExternalLink className="w-3 h-3" />
            </a>
            <button
              onClick={() => onReResearch(data.model.hf_repo_id)}
              className="text-[11px] inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
              title="Re-run research pipeline"
            >
              <RefreshCw className="w-3 h-3" /> Refresh
            </button>
          </div>
          <h2 className="text-2xl font-bold text-white mt-0.5">{data.model.display_name}</h2>
          <p className="text-xs text-slate-400 mt-1">
            Arch: <span className="text-slate-200">{data.model.architecture}</span> · Params:{' '}
            <span className="text-slate-200">
              {data.model.total_params_b ?? '?'}B total / {data.model.active_params_b ?? '?'}B active
            </span>{' '}
            · Context: <span className="text-slate-200">{data.model.native_context_len?.toLocaleString() ?? '?'}</span>
            {data.model.modality && <> · <span className="text-slate-300">{data.model.modality}</span></>}
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-slate-900 border border-slate-800 p-1">
          {[
            { id: 'overview', label: 'Overview & Chart', icon: Layers },
            { id: 'markdown', label: 'Rendered Markdown', icon: FileText },
            { id: 'sources', label: 'All Evidence', icon: Link2 },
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

      {tab === 'overview' && (
        <div className="space-y-5">
          {/* 1. Hero Best Verified Setup Cards */}
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <HeroCard label="Fastest Decode (TG)" entry={data.verdict.best_overall} accent="text-cyan-400" icon={Zap} primaryMetric="tg" />
            <HeroCard label="Fastest Prefill (PP)" entry={data.verdict.best_prefill} accent="text-emerald-400" icon={Gauge} primaryMetric="pp" />
            <HeroCard label="Best Windows" entry={data.verdict.best_windows} accent="text-blue-400" icon={Sparkles} primaryMetric="tg" />
            <HeroCard label="Best Linux" entry={data.verdict.best_linux} accent="text-amber-400" icon={Sparkles} primaryMetric="tg" />
          </div>

          {/* 2. Interactive Speed Chart */}
          <SpeedChart entries={data.verdict.single_node_ram_entries} quantFits={data.quant_fits} />

          {/* 3. Concise Verified Benchmarks Table */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-800">
              <h3 className="text-sm font-semibold text-white">
                Verified Strix Halo Benchmarks ({filteredBenchmarks.length})
              </h3>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select value={sortBy} onChange={(e) => setSortBy(e.target.value as 'tg' | 'pp')} className="bg-slate-950 border border-slate-700 rounded px-2 py-1">
                  <option value="tg">Sort: TG</option>
                  <option value="pp">Sort: PP</option>
                </select>
                <select value={osFilter} onChange={(e) => setOsFilter(e.target.value)} className="bg-slate-950 border border-slate-700 rounded px-2 py-1">
                  <option value="all">All OS</option>
                  <option value="windows">Windows</option>
                  <option value="linux">Linux</option>
                </select>
                <select value={specFilter} onChange={(e) => setSpecFilter(e.target.value)} className="bg-slate-950 border border-slate-700 rounded px-2 py-1">
                  <option value="all">All Spec</option>
                  <option value="dflash2">DFlash 2</option>
                  <option value="dflash">DFlash</option>
                  <option value="none">Vanilla</option>
                </select>
                {data.verdict.reference_other_hw_entries.length > 0 && (
                  <button
                    onClick={() => setShowOtherHw((v) => !v)}
                    className={`px-2.5 py-1 rounded border transition ${
                      showOtherHw
                        ? 'bg-amber-500/20 border-amber-500/50 text-amber-300'
                        : 'bg-slate-950 border-slate-700 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Other GPUs ({data.verdict.reference_other_hw_entries.length})
                  </button>
                )}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-950 text-slate-400">
                  <tr>
                    <th className="text-left px-3 py-2">Engine</th>
                    <th className="text-left px-3 py-2">Quant</th>
                    <th className="text-right px-3 py-2">TG (tok/s)</th>
                    <th className="text-right px-3 py-2">PP (tok/s)</th>
                    <th className="text-left px-3 py-2">Setup</th>
                    <th className="text-right px-3 py-2">Verified</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {filteredBenchmarks.map((b, idx) => {
                    const pills = setupPills(b);
                    return (
                      <>
                        <tr
                          key={idx}
                          onClick={() => setExpandedQuote(expandedQuote === idx ? null : idx)}
                          className="hover:bg-slate-800/40 cursor-pointer"
                        >
                          <td className="px-3 py-2 font-semibold text-white">
                            {b.engine}
                            {b.hardware_match !== 'exact_strix_halo' && (
                              <span className="ml-1.5 px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-amber-300">
                                {b.hardware_match === 'other_gpu' ? 'other GPU' : b.hardware_match}
                              </span>
                            )}
                          </td>
                          <td className="px-3 py-2 font-mono text-slate-200">{b.quantization ?? '—'}</td>
                          <td className="px-3 py-2 text-right font-mono text-cyan-300 font-bold">
                            {b.decode_tok_s_single !== null
                              ? b.decode_tok_s_single.toFixed(1)
                              : b.decode_tok_s_total !== null
                                ? `${b.decode_tok_s_total.toFixed(1)} (N=${b.concurrency ?? '?'})`
                                : '—'}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-emerald-300">
                            {b.prefill_tok_s !== null ? Math.round(b.prefill_tok_s).toLocaleString() : '—'}
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex flex-wrap gap-1">
                              {pills.length > 0 ? (
                                pills.map((p, pi) => (
                                  <span key={pi} className={`px-1.5 py-0.5 rounded text-[10px] ${p.cls}`}>
                                    {p.text}
                                  </span>
                                ))
                              ) : (
                                <span className="text-slate-600">—</span>
                              )}
                            </div>
                          </td>
                          <td className="px-3 py-2 text-right">
                            {b.source_url ? (
                              <a
                                href={b.source_url}
                                target="_blank"
                                rel="noreferrer"
                                onClick={(ev) => ev.stopPropagation()}
                                className="inline-flex items-center gap-1 text-cyan-400 hover:underline"
                              >
                                Source <ExternalLink className="w-3 h-3" />
                              </a>
                            ) : (
                              '—'
                            )}
                          </td>
                        </tr>
                        {expandedQuote === idx && b.evidence_quote && (
                          <tr key={`${idx}-q`} className="bg-slate-950/70">
                            <td colSpan={6} className="px-4 py-2 text-[11px] text-slate-400 italic border-l-2 border-cyan-500">
                              {b.evidence_quote}
                            </td>
                          </tr>
                        )}
                      </>
                    );
                  })}
                  {filteredBenchmarks.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
                        No measured benchmarks match the current filters.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* 4. Quantization Ladder & Measured Speeds (NO Storage column) */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center gap-2">
              <HardDrive className="w-4 h-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-white">Quantizations & Measured Speeds</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-950 text-slate-400">
                  <tr>
                    <th className="text-left px-3 py-2">Quant</th>
                    <th className="text-right px-3 py-2">Disk GB</th>
                    <th className="text-left px-3 py-2">96GB / 112GB Fit</th>
                    <th className="text-right px-3 py-2">Est. Ceiling</th>
                    <th className="text-left px-3 py-2">Best Measured (TG / PP · Engine)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {data.quant_fits.map((q, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/40">
                      <td className="px-3 py-2 font-semibold font-mono text-white">{q.quantization}</td>
                      <td className="px-3 py-2 text-right font-mono text-slate-300">{q.disk_size_gb.toFixed(2)}</td>
                      <td className="px-3 py-2">
                        {fitBadge(q.fit_by_preset.balanced_96gb ?? '')} / {fitBadge(q.fit_by_preset.max_model_112gb ?? '')}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-slate-400">
                        {q.decode_ceiling_tok_s_low && q.decode_ceiling_tok_s_high
                          ? `${q.decode_ceiling_tok_s_low.toFixed(0)}–${q.decode_ceiling_tok_s_high.toFixed(0)}`
                          : '—'}
                      </td>
                      <td className="px-3 py-2">
                        {q.best_measured_tg || q.best_measured_pp ? (
                          <span className="inline-flex items-center gap-1.5">
                            <span className="font-mono font-semibold text-cyan-300">
                              {q.best_measured_tg ? q.best_measured_tg.toFixed(1) : '—'}
                            </span>
                            <span className="text-slate-500">/</span>
                            <span className="font-mono text-emerald-300">
                              {q.best_measured_pp ? Math.round(q.best_measured_pp).toLocaleString() : '—'}
                            </span>
                            <span className="text-slate-400">· {q.best_measured_engine}</span>
                            {q.best_measured_url && (
                              <a href={q.best_measured_url} target="_blank" rel="noreferrer" className="text-cyan-400 hover:underline">
                                <ExternalLink className="w-3 h-3" />
                              </a>
                            )}
                          </span>
                        ) : (
                          <span className="text-slate-600">—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                  {data.quant_fits.length === 0 && (
                    <tr><td colSpan={5} className="px-4 py-5 text-center text-slate-500">No full weight files detected yet.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
            {data.companion_artifacts.length > 0 && (
              <div className="px-4 py-2.5 border-t border-slate-800 bg-slate-950/60 flex flex-wrap items-center gap-2 text-[11px]">
                <span className="text-slate-400 font-medium">Companion files:</span>
                {data.companion_artifacts.slice(0, 8).map((c, i) => (
                  <a
                    key={i}
                    href={c.url}
                    target="_blank"
                    rel="noreferrer"
                    className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-300 hover:border-cyan-500/60"
                  >
                    <span className="text-cyan-400 mr-1">{c.artifact_type === 'spec_draft' ? 'draft' : 'mmproj'}</span>
                    {c.filename} ({c.disk_size_gb.toFixed(2)} GB)
                  </a>
                ))}
              </div>
            )}
          </div>

          {/* 5. Why Numbers Differ + Quick Launch Manifest */}
          {data.differences.length > 0 && (
            <div className="bg-amber-950/15 border border-amber-800/40 rounded-xl p-4 space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-amber-300 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4" /> Why Numbers Differ
              </h3>
              <div className="grid md:grid-cols-2 gap-2.5">
                {data.differences.map((d, i) => (
                  <div key={i} className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-xs">
                    <div className="font-semibold text-slate-100">{d.title}</div>
                    <p className="text-slate-400 mt-0.5">{d.summary}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="grid md:grid-cols-2 gap-4">
            {data.manifests.map((m, i) => (
              <div key={i} className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <h4 className="font-semibold text-white">{m.recommended_setup_label}</h4>
                  <span className="font-mono text-slate-400">{m.total_disk_gb} GB</span>
                </div>
                <p className="text-slate-400">
                  {m.target_os} · {m.engine} · {m.quantization}
                  {m.spec_decoding_method !== 'unknown' && m.spec_decoding_method !== 'none' ? ` · ${m.spec_decoding_method}` : ''}
                </p>
                <pre className="bg-slate-950 border border-slate-800 rounded p-2 text-emerald-300 overflow-x-auto">
                  {m.launch_command}
                </pre>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === 'sources' && (
        <div className="space-y-3">
          {strixEntries.concat(data.verdict.reference_other_hw_entries).map((b, i) => (
            <div key={i} className="bg-slate-900 border border-slate-800 rounded-xl p-4 text-xs space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-white">
                  {b.engine} · {b.quantization ?? '—'} · TG {b.decode_tok_s_single ?? '—'} / PP {b.prefill_tok_s ?? '—'}
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300">{b.source_trust_tier}</span>
              </div>
              {b.source_url && (
                <a href={b.source_url} target="_blank" rel="noreferrer" className="text-cyan-400 hover:underline break-all">
                  {b.source_url}
                </a>
              )}
              {b.evidence_quote && (
                <blockquote className="border-l-2 border-cyan-500 pl-3 text-slate-300 italic">{b.evidence_quote}</blockquote>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
