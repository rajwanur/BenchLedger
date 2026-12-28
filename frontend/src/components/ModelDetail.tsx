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
  if (status === 'fits_comfortably') return <span style={{ color: 'var(--color-ok)', fontWeight: 500 }}>Fits</span>;
  if (status === 'tight_reduce_ctx_or_kv') return <span style={{ color: 'var(--color-warn)', fontWeight: 500 }}>Tight</span>;
  if (status === 'requires_ssd_streaming') return <span style={{ color: 'var(--color-accent)', fontWeight: 500 }}>SSD</span>;
  return <span style={{ color: 'var(--color-err)', fontWeight: 500 }}>Exceeds</span>;
}

function HeroCard({
  label,
  entry,
  icon: Icon,
  primaryMetric,
  emptyHint,
}: {
  label: string;
  entry: BenchmarkEntry | null;
  icon: typeof Zap;
  primaryMetric: 'tg' | 'pp';
  emptyHint?: string;
}) {
  const bigVal = !entry
    ? '—'
    : primaryMetric === 'pp'
      ? entry.prefill_tok_s !== null
        ? Math.round(entry.prefill_tok_s).toLocaleString()
        : '—'
      : entry.decode_tok_s_single !== null
        ? entry.decode_tok_s_single.toFixed(1)
        : '—';

  const subVal = !entry
    ? emptyHint ?? 'No verified data'
    : primaryMetric === 'pp'
      ? `TG ${entry.decode_tok_s_single?.toFixed(1) ?? '—'} tok/s`
      : `PP ${entry.prefill_tok_s ? Math.round(entry.prefill_tok_s).toLocaleString() : '—'} tok/s`;

  const isSpec = entry && entry.spec_decoding_method !== 'unknown' && entry.spec_decoding_method !== 'none';

  return (
    <div className="surface-card p-4 flex flex-col justify-between gap-2.5 min-w-0">
      <div className="flex items-center justify-between text-[11px] font-medium" style={{ color: 'var(--color-ink-subtle)' }}>
        <span>{label}</span>
        <Icon className="w-4 h-4 shrink-0" style={{ color: 'var(--color-accent)' }} />
      </div>
      <div>
        <div
          className="text-2xl font-bold font-mono tabular"
          style={{ color: entry ? 'var(--color-ink)' : 'var(--color-ink-subtle)' }}
        >
          {bigVal}
          {bigVal !== '—' && (
            <span className="text-xs font-normal ml-1.5" style={{ color: 'var(--color-ink-muted)' }}>
              tok/s
            </span>
          )}
        </div>
        <div className="text-[11px] mt-0.5 tabular" style={{ color: 'var(--color-ink-muted)' }}>
          {subVal}
        </div>
      </div>
      {entry && (
        <div
          className="flex flex-wrap items-center justify-between gap-1.5 pt-2.5 text-[11px]"
          style={{ borderTop: '1px solid var(--color-border)' }}
        >
          <div className="flex flex-wrap items-center gap-1 min-w-0">
            <span className="pill" style={{ color: 'var(--color-ink)', fontWeight: 600 }}>
              {entry.engine}
            </span>
            {entry.quantization && (
              <span className="pill font-mono" style={{ color: 'var(--color-ink)' }}>
                {entry.quantization}
              </span>
            )}
            {isSpec && (
              <span
                className="pill"
                style={{
                  background: 'var(--color-ok-soft)',
                  color: 'var(--color-ok)',
                  borderColor: 'var(--color-ok-border)',
                }}
              >
                {entry.spec_decoding_method}
              </span>
            )}
          </div>
          {entry.source_url && (
            <a
              href={entry.source_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 font-medium whitespace-nowrap hover:underline"
              style={{ color: 'var(--color-accent)' }}
            >
              Source <ExternalLink className="w-3 h-3" />
            </a>
          )}
        </div>
      )}
    </div>
  );
}

function setupPills(b: BenchmarkEntry) {
  const pills: { text: string; style?: React.CSSProperties }[] = [];
  if (b.os !== 'unknown') pills.push({ text: b.os });
  if (b.backend !== 'unknown') pills.push({ text: b.backend });
  if (b.spec_decoding_method !== 'unknown' && b.spec_decoding_method !== 'none') {
    pills.push({
      text: b.spec_decoding_method,
      style: {
        background: 'var(--color-ok-soft)',
        color: 'var(--color-ok)',
        borderColor: 'var(--color-ok-border)',
      },
    });
  } else if (b.spec_decoding_method === 'none') {
    pills.push({ text: 'vanilla' });
  }
  if (b.memory_mode === 'ssd_streaming') {
    pills.push({
      text: 'SSD stream',
      style: {
        background: 'var(--color-accent-soft)',
        color: 'var(--color-accent)',
        borderColor: 'var(--color-accent-border)',
      },
    });
  }
  if (b.node_count > 1) {
    pills.push({
      text: `${b.node_count} nodes`,
      style: {
        background: 'var(--color-warn-soft)',
        color: 'var(--color-warn)',
        borderColor: 'var(--color-warn-border)',
      },
    });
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

  if (error) {
    return (
      <div
        className="p-4 rounded-lg text-xs"
        style={{
          background: 'var(--color-err-soft)',
          border: '1px solid var(--color-err-border)',
          color: 'var(--color-err)',
        }}
      >
        {error}
      </div>
    );
  }
  if (!data) {
    return (
      <div className="p-8 text-sm" style={{ color: 'var(--color-ink-muted)' }}>
        Loading model report…
      </div>
    );
  }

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
    <div className="space-y-5 max-w-6xl">
      {/* Header */}
      <div
        className="flex flex-wrap items-end justify-between gap-4 pb-4"
        style={{ borderBottom: '1px solid var(--color-border)' }}
      >
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <a
              href={`https://huggingface.co/${data.model.hf_repo_id}`}
              target="_blank"
              rel="noreferrer"
              className="text-xs font-mono hover:underline inline-flex items-center gap-1"
              style={{ color: 'var(--color-accent)' }}
            >
              {data.model.hf_repo_id} <ExternalLink className="w-3 h-3" />
            </a>
            <button
              type="button"
              onClick={() => onReResearch(data.model.hf_repo_id)}
              className="btn-secondary py-0.5 px-2 text-[11px]"
              title="Re-run research pipeline"
            >
              <RefreshCw className="w-3 h-3" /> Refresh
            </button>
          </div>
          <h2 className="text-2xl font-bold mt-1" style={{ color: 'var(--color-ink)' }}>
            {data.model.display_name}
          </h2>
          <p className="text-xs mt-1 tabular" style={{ color: 'var(--color-ink-muted)' }}>
            Arch: <strong style={{ color: 'var(--color-ink)' }}>{data.model.architecture}</strong> · Params:{' '}
            <strong style={{ color: 'var(--color-ink)' }}>
              {data.model.total_params_b ?? '?'}B total / {data.model.active_params_b ?? '?'}B active
            </strong>{' '}
            · Context:{' '}
            <strong style={{ color: 'var(--color-ink)' }}>
              {data.model.native_context_len?.toLocaleString() ?? '?'}
            </strong>
            {data.model.modality && <> · {data.model.modality}</>}
          </p>
        </div>

        <div
          className="inline-flex rounded-lg p-1 gap-0.5"
          style={{ background: 'var(--color-surface-subtle)', border: '1px solid var(--color-border)' }}
        >
          {[
            { id: 'overview', label: 'Overview & Chart', icon: Layers },
            { id: 'markdown', label: 'Rendered Markdown', icon: FileText },
            { id: 'sources', label: 'All Evidence', icon: Link2 },
          ].map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id as typeof tab)}
                className="flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md whitespace-nowrap transition"
                style={
                  active
                    ? {
                        background: 'var(--color-surface)',
                        color: 'var(--color-accent)',
                        fontWeight: 600,
                        boxShadow: 'var(--shadow-card)',
                      }
                    : { color: 'var(--color-ink-muted)' }
                }
              >
                <Icon className="w-3.5 h-3.5 shrink-0" /> {label}
              </button>
            );
          })}
        </div>
      </div>

      {tab === 'markdown' && (
        <MarkdownViewer markdown={reportMd} filename={`${data.model.display_name}-report.md`} />
      )}

      {tab === 'overview' && (
        <div className="space-y-5">
          {/* 1. Hero Best Verified Setup Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <HeroCard label="Fastest Decode (TG)" entry={data.verdict.best_overall} icon={Zap} primaryMetric="tg" />
            <HeroCard label="Fastest Prefill (PP)" entry={data.verdict.best_prefill} icon={Gauge} primaryMetric="pp" />
            <HeroCard
              label="Best Windows"
              entry={data.verdict.best_windows}
              icon={Sparkles}
              primaryMetric="tg"
              emptyHint="No verified Windows run yet"
            />
            <HeroCard label="Best Linux" entry={data.verdict.best_linux} icon={Sparkles} primaryMetric="tg" />
          </div>

          {/* 2. Interactive Speed Chart (Ranked Bars + PP vs TG Frontier) */}
          <SpeedChart entries={data.verdict.single_node_ram_entries} quantFits={data.quant_fits} />

          {/* 3. Concise Verified Benchmarks Table */}
          <div className="surface-card overflow-hidden">
            <div
              className="flex flex-wrap items-center justify-between gap-2 px-4 py-3"
              style={{ borderBottom: '1px solid var(--color-border)' }}
            >
              <h3 className="text-sm font-semibold" style={{ color: 'var(--color-ink)' }}>
                Verified Strix Halo Benchmarks ({filteredBenchmarks.length})
              </h3>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as 'tg' | 'pp')}
                  className="input-field px-2 py-1"
                >
                  <option value="tg">Sort: TG</option>
                  <option value="pp">Sort: PP</option>
                </select>
                <select
                  value={osFilter}
                  onChange={(e) => setOsFilter(e.target.value)}
                  className="input-field px-2 py-1"
                >
                  <option value="all">All OS</option>
                  <option value="windows">Windows</option>
                  <option value="linux">Linux</option>
                </select>
                <select
                  value={specFilter}
                  onChange={(e) => setSpecFilter(e.target.value)}
                  className="input-field px-2 py-1"
                >
                  <option value="all">All Spec</option>
                  <option value="dflash2">DFlash 2 / DSpark</option>
                  <option value="dflash">DFlash</option>
                  <option value="draft_model">Draft Head</option>
                  <option value="none">Vanilla</option>
                </select>
                {data.verdict.reference_other_hw_entries.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowOtherHw((v) => !v)}
                    className="btn-secondary py-1 px-2.5 text-xs"
                    style={
                      showOtherHw
                        ? {
                            background: 'var(--color-warn-soft)',
                            borderColor: 'var(--color-warn-border)',
                            color: 'var(--color-warn)',
                          }
                        : undefined
                    }
                  >
                    Other GPUs ({data.verdict.reference_other_hw_entries.length})
                  </button>
                )}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs tabular">
                <thead style={{ background: 'var(--color-surface-subtle)', color: 'var(--color-ink-muted)' }}>
                  <tr>
                    <th className="text-left px-3.5 py-2.5 font-semibold whitespace-nowrap">Engine</th>
                    <th className="text-left px-3.5 py-2.5 font-semibold whitespace-nowrap">Quant</th>
                    <th className="text-right px-3.5 py-2.5 font-semibold whitespace-nowrap">TG (tok/s)</th>
                    <th className="text-right px-3.5 py-2.5 font-semibold whitespace-nowrap">PP (tok/s)</th>
                    <th className="text-left px-3.5 py-2.5 font-semibold whitespace-nowrap">Setup</th>
                    <th className="text-right px-3.5 py-2.5 font-semibold whitespace-nowrap">Verified</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredBenchmarks.map((b, idx) => {
                    const pills = setupPills(b);
                    return (
                      <>
                        <tr
                          key={idx}
                          onClick={() => setExpandedQuote(expandedQuote === idx ? null : idx)}
                          className="cursor-pointer transition"
                          style={{ borderTop: '1px solid var(--color-border)' }}
                        >
                          <td className="px-3.5 py-2.5 font-semibold whitespace-nowrap" style={{ color: 'var(--color-ink)' }}>
                            {b.engine}
                            {b.hardware_match !== 'exact_strix_halo' && (
                              <span
                                className="pill ml-1.5"
                                style={{
                                  background: 'var(--color-warn-soft)',
                                  color: 'var(--color-warn)',
                                  borderColor: 'var(--color-warn-border)',
                                }}
                              >
                                {b.hardware_match === 'other_gpu' ? 'other GPU' : b.hardware_match}
                              </span>
                            )}
                          </td>
                          <td className="px-3.5 py-2.5 font-mono whitespace-nowrap" style={{ color: 'var(--color-ink)' }}>
                            {b.quantization ?? '—'}
                          </td>
                          <td className="px-3.5 py-2.5 text-right font-mono font-semibold whitespace-nowrap" style={{ color: 'var(--color-accent)' }}>
                            {b.decode_tok_s_single !== null
                              ? b.decode_tok_s_single.toFixed(1)
                              : b.decode_tok_s_total !== null
                                ? `${b.decode_tok_s_total.toFixed(1)} (N=${b.concurrency ?? '?'})`
                                : '—'}
                          </td>
                          <td className="px-3.5 py-2.5 text-right font-mono whitespace-nowrap" style={{ color: 'var(--color-ok)' }}>
                            {b.prefill_tok_s !== null ? Math.round(b.prefill_tok_s).toLocaleString() : '—'}
                          </td>
                          <td className="px-3.5 py-2.5">
                            <div className="flex flex-wrap gap-1">
                              {pills.length > 0 ? (
                                pills.map((p, pi) => (
                                  <span key={pi} className="pill" style={p.style}>
                                    {p.text}
                                  </span>
                                ))
                              ) : (
                                <span style={{ color: 'var(--color-ink-subtle)' }}>—</span>
                              )}
                            </div>
                          </td>
                          <td className="px-3.5 py-2.5 text-right whitespace-nowrap">
                            {b.source_url ? (
                              <a
                                href={b.source_url}
                                target="_blank"
                                rel="noreferrer"
                                onClick={(ev) => ev.stopPropagation()}
                                className="inline-flex items-center gap-1 font-medium hover:underline"
                                style={{ color: 'var(--color-accent)' }}
                              >
                                Source <ExternalLink className="w-3 h-3" />
                              </a>
                            ) : (
                              '—'
                            )}
                          </td>
                        </tr>
                        {expandedQuote === idx && b.evidence_quote && (
                          <tr key={`${idx}-q`} style={{ background: 'var(--color-surface-subtle)' }}>
                            <td
                              colSpan={6}
                              className="px-4 py-2.5 text-[11px] leading-relaxed"
                              style={{
                                color: 'var(--color-ink-muted)',
                                borderLeft: '2px solid var(--color-accent-border)',
                              }}
                            >
                              {b.evidence_quote}
                            </td>
                          </tr>
                        )}
                      </>
                    );
                  })}
                  {filteredBenchmarks.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-6 text-center" style={{ color: 'var(--color-ink-subtle)' }}>
                        No measured benchmarks match the current filters.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* 4. Quantization Ladder & Measured Speeds (no Storage column) */}
          <div className="surface-card overflow-hidden">
            <div
              className="px-4 py-3 flex items-center gap-2"
              style={{ borderBottom: '1px solid var(--color-border)' }}
            >
              <HardDrive className="w-4 h-4 shrink-0" style={{ color: 'var(--color-accent)' }} />
              <h3 className="text-sm font-semibold" style={{ color: 'var(--color-ink)' }}>
                Quantizations &amp; Measured Speeds
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs tabular">
                <thead style={{ background: 'var(--color-surface-subtle)', color: 'var(--color-ink-muted)' }}>
                  <tr>
                    <th className="text-left px-3.5 py-2.5 font-semibold whitespace-nowrap">Quant</th>
                    <th className="text-right px-3.5 py-2.5 font-semibold whitespace-nowrap">Disk GB</th>
                    <th className="text-left px-3.5 py-2.5 font-semibold whitespace-nowrap">96GB / 112GB Fit</th>
                    <th className="text-right px-3.5 py-2.5 font-semibold whitespace-nowrap">Est. Ceiling</th>
                    <th className="text-left px-3.5 py-2.5 font-semibold whitespace-nowrap">Best Measured (TG / PP · Engine)</th>
                  </tr>
                </thead>
                <tbody>
                  {data.quant_fits.map((q, idx) => (
                    <tr key={idx} style={{ borderTop: '1px solid var(--color-border)' }}>
                      <td className="px-3.5 py-2.5 font-semibold font-mono whitespace-nowrap" style={{ color: 'var(--color-ink)' }}>
                        {q.quantization}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono whitespace-nowrap" style={{ color: 'var(--color-ink-muted)' }}>
                        {q.disk_size_gb.toFixed(2)}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap">
                        {fitBadge(q.fit_by_preset.balanced_96gb ?? '')} / {fitBadge(q.fit_by_preset.max_model_112gb ?? '')}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono whitespace-nowrap" style={{ color: 'var(--color-ink-subtle)' }}>
                        {q.decode_ceiling_tok_s_low && q.decode_ceiling_tok_s_high
                          ? `${q.decode_ceiling_tok_s_low.toFixed(0)}–${q.decode_ceiling_tok_s_high.toFixed(0)}`
                          : '—'}
                      </td>
                      <td className="px-3.5 py-2.5 whitespace-nowrap">
                        {q.best_measured_tg || q.best_measured_pp ? (
                          <span className="inline-flex items-center gap-1.5">
                            <span className="font-mono font-semibold" style={{ color: 'var(--color-accent)' }}>
                              {q.best_measured_tg ? q.best_measured_tg.toFixed(1) : '—'}
                            </span>
                            <span style={{ color: 'var(--color-ink-subtle)' }}>/</span>
                            <span className="font-mono" style={{ color: 'var(--color-ok)' }}>
                              {q.best_measured_pp ? Math.round(q.best_measured_pp).toLocaleString() : '—'}
                            </span>
                            <span style={{ color: 'var(--color-ink-muted)' }}>· {q.best_measured_engine}</span>
                            {q.best_measured_url && (
                              <a href={q.best_measured_url} target="_blank" rel="noreferrer" style={{ color: 'var(--color-accent)' }}>
                                <ExternalLink className="w-3 h-3" />
                              </a>
                            )}
                          </span>
                        ) : (
                          <span style={{ color: 'var(--color-ink-subtle)' }}>—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                  {data.quant_fits.length === 0 && (
                    <tr>
                      <td colSpan={5} className="px-4 py-5 text-center" style={{ color: 'var(--color-ink-subtle)' }}>
                        No full weight files detected yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {data.companion_artifacts.length > 0 && (
              <div
                className="px-4 py-2.5 flex flex-wrap items-center gap-2 text-[11px]"
                style={{
                  borderTop: '1px solid var(--color-border)',
                  background: 'var(--color-surface-subtle)',
                }}
              >
                <span className="font-medium" style={{ color: 'var(--color-ink-muted)' }}>
                  Companion files:
                </span>
                {data.companion_artifacts.slice(0, 8).map((c, i) => (
                  <a
                    key={i}
                    href={c.url}
                    target="_blank"
                    rel="noreferrer"
                    className="pill hover:underline"
                    style={{ color: 'var(--color-ink)' }}
                  >
                    <span style={{ color: 'var(--color-accent)', fontWeight: 600 }}>
                      {c.artifact_type === 'spec_draft' ? 'draft' : 'mmproj'}
                    </span>
                    {c.filename} ({c.disk_size_gb.toFixed(2)} GB)
                  </a>
                ))}
              </div>
            )}
          </div>

          {/* 5. Why Numbers Differ */}
          {data.differences.length > 0 && (
            <div
              className="rounded-lg p-4 space-y-2.5"
              style={{
                background: 'var(--color-warn-soft)',
                border: '1px solid var(--color-warn-border)',
              }}
            >
              <h3
                className="text-xs font-semibold flex items-center gap-2"
                style={{ color: 'var(--color-warn)' }}
              >
                <AlertTriangle className="w-4 h-4 shrink-0" /> Why Numbers Differ
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {data.differences.map((d, i) => (
                  <div
                    key={i}
                    className="rounded-md p-3 text-xs"
                    style={{
                      background: 'var(--color-surface)',
                      border: '1px solid var(--color-warn-border)',
                    }}
                  >
                    <div className="font-semibold" style={{ color: 'var(--color-ink)' }}>
                      {d.title}
                    </div>
                    <p className="mt-1 leading-relaxed" style={{ color: 'var(--color-ink-muted)' }}>
                      {d.summary}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 6. Launch Manifests */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {data.manifests.map((m, i) => (
              <div key={i} className="surface-card p-4 space-y-2 text-xs min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <h4 className="font-semibold" style={{ color: 'var(--color-ink)' }}>
                    {m.recommended_setup_label}
                  </h4>
                  <span className="font-mono tabular shrink-0" style={{ color: 'var(--color-ink-muted)' }}>
                    {m.total_disk_gb} GB
                  </span>
                </div>
                <p style={{ color: 'var(--color-ink-muted)' }}>
                  {m.target_os} · {m.engine} · {m.quantization}
                  {m.spec_decoding_method !== 'unknown' && m.spec_decoding_method !== 'none'
                    ? ` · ${m.spec_decoding_method}`
                    : ''}
                </p>
                <pre
                  className="rounded-md p-2.5 overflow-x-auto text-[11px]"
                  style={{
                    background: 'var(--color-surface-subtle)',
                    border: '1px solid var(--color-border)',
                    color: 'var(--color-ink)',
                  }}
                >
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
            <div key={i} className="surface-card p-4 text-xs space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold tabular" style={{ color: 'var(--color-ink)' }}>
                  {b.engine} · {b.quantization ?? '—'} · TG {b.decode_tok_s_single ?? '—'} / PP{' '}
                  {b.prefill_tok_s ?? '—'}
                </span>
                <span
                  className="pill"
                  style={{
                    background: 'var(--color-accent-soft)',
                    color: 'var(--color-accent)',
                    borderColor: 'var(--color-accent-border)',
                  }}
                >
                  {b.source_trust_tier}
                </span>
              </div>
              {b.source_url && (
                <a
                  href={b.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="hover:underline break-all block"
                  style={{ color: 'var(--color-accent)' }}
                >
                  {b.source_url}
                </a>
              )}
              {b.evidence_quote && (
                <blockquote
                  className="pl-3 leading-relaxed"
                  style={{
                    borderLeft: '2px solid var(--color-accent-border)',
                    color: 'var(--color-ink-muted)',
                  }}
                >
                  {b.evidence_quote}
                </blockquote>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
