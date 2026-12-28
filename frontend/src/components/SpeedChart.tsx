import { useMemo, useState } from 'react';
import { BarChart3, ExternalLink, ScatterChart } from 'lucide-react';
import type { BenchmarkEntry, QuantFit } from '../types';

interface SpeedChartProps {
  entries: BenchmarkEntry[];
  quantFits: QuantFit[];
}

const ENGINE_COLORS: Record<string, string> = {
  crucible: '#22d3ee',
  loom: '#38bdf8',
  gufo: '#34d399',
  strata: '#fbbf24',
  strix_halo_engine_lab: '#a78bfa',
  'llama.cpp': '#60a5fa',
  'ik_llama.cpp': '#818cf8',
  vllm: '#fb7185',
  sglang: '#f472b6',
  lemonade: '#facc15',
  halogen: '#2dd4bf',
  radiance: '#fb923c',
  other: '#94a3b8',
};

function colorForEngine(engine: string): string {
  return ENGINE_COLORS[engine] ?? ENGINE_COLORS.other;
}

function estimateSizeForEntry(entry: BenchmarkEntry, quantFits: QuantFit[]): number | null {
  if (entry.disk_size_gb && entry.disk_size_gb > 1) return entry.disk_size_gb;
  if (!entry.quantization) return null;
  const q = entry.quantization.toUpperCase().replace(/\\_/g, '_');
  const qNorm = q.replace(/^UD-/, '');
  const exact = quantFits.find((f) => {
    const fq = f.quantization.toUpperCase();
    return fq === q || fq.replace(/^UD-/, '') === qNorm || fq.includes(qNorm) || qNorm.includes(fq.replace(/^UD-/, ''));
  });
  if (exact) return exact.disk_size_gb;
  // Rough fallback if quant matches a known bit-depth like EXL3 4.09 or Q4
  const bpwMatch = q.match(/(\d+(?:\.\d+)?)/);
  if (bpwMatch && quantFits.length > 0) {
    const ref = quantFits.find((f) => f.quantization.toUpperCase().includes('Q4')) ?? quantFits[0];
    if (ref && ref.disk_size_gb > 1) {
      const b = Number(bpwMatch[1]);
      if (b >= 1.5 && b <= 16) return Number(((ref.disk_size_gb / 4.8) * b).toFixed(1));
    }
  }
  return null;
}

export function SpeedChart({ entries, quantFits }: SpeedChartProps) {
  const [chartMode, setChartMode] = useState<'bars' | 'scatter'>('bars');
  const [barMetric, setBarMetric] = useState<'tg' | 'pp'>('tg');
  const [selected, setSelected] = useState<BenchmarkEntry | null>(null);

  const barItems = useMemo(() => {
    return entries
      .filter((e) => (barMetric === 'tg' ? e.decode_tok_s_single !== null : e.prefill_tok_s !== null))
      .sort((a, b) =>
        barMetric === 'tg'
          ? (b.decode_tok_s_single ?? 0) - (a.decode_tok_s_single ?? 0)
          : (b.prefill_tok_s ?? 0) - (a.prefill_tok_s ?? 0),
      )
      .slice(0, 10);
  }, [entries, barMetric]);

  const scatterPoints = useMemo(() => {
    return entries
      .filter((e) => e.decode_tok_s_single !== null)
      .map((e) => ({ entry: e, size: estimateSizeForEntry(e, quantFits) }))
      .filter((p): p is { entry: BenchmarkEntry; size: number } => p.size !== null && p.size > 0);
  }, [entries, quantFits]);

  const ceilingPoints = useMemo(() => {
    return quantFits
      .filter((f) => f.disk_size_gb > 1 && f.decode_ceiling_tok_s_high !== null)
      .map((f) => ({ x: f.disk_size_gb, y: f.decode_ceiling_tok_s_high as number, label: f.quantization }))
      .sort((a, b) => a.x - b.x);
  }, [quantFits]);

  const activeEngines = useMemo(() => {
    const set = new Set<string>();
    entries.forEach((e) => set.add(e.engine));
    return Array.from(set);
  }, [entries]);

  if (entries.length === 0) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-6 text-center text-xs text-slate-400">
        No Strix Halo speed benchmarks yet to chart. Run <code>Research</code> or ingest notes from Discord.
      </div>
    );
  }

  // SVG scatter bounds
  const W = 680;
  const H = 260;
  const PAD = { top: 20, right: 24, bottom: 42, left: 52 };
  const allX = [...scatterPoints.map((p) => p.size), ...ceilingPoints.map((c) => c.x)];
  const allY = [...scatterPoints.map((p) => p.entry.decode_tok_s_single ?? 0), ...ceilingPoints.map((c) => c.y)];
  const xMin = Math.max(0, Math.floor((Math.min(...allX, 4) - 2) / 2) * 2);
  const xMax = Math.ceil((Math.max(...allX, 24) + 2) / 2) * 2;
  const yMax = Math.ceil((Math.max(...allY, 40) * 1.15) / 10) * 10;
  const sx = (v: number) => PAD.left + ((v - xMin) / Math.max(1, xMax - xMin)) * (W - PAD.left - PAD.right);
  const sy = (v: number) => H - PAD.bottom - (v / Math.max(1, yMax)) * (H - PAD.top - PAD.bottom);
  const ceilingPath = ceilingPoints.map((c, i) => `${i === 0 ? 'M' : 'L'} ${sx(c.x)} ${sy(c.y)}`).join(' ');

  const maxBarVal = Math.max(
    1,
    ...barItems.map((e) => (barMetric === 'tg' ? e.decode_tok_s_single ?? 0 : e.prefill_tok_s ?? 0)),
  );

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-800">
        <div className="flex items-center gap-3">
          <h3 className="text-sm font-semibold text-white">Speed Comparison Chart</h3>
          <div className="inline-flex rounded-lg bg-slate-950 p-0.5 border border-slate-800 text-xs">
            <button
              onClick={() => setChartMode('bars')}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-md transition ${
                chartMode === 'bars' ? 'bg-cyan-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" /> Ranked Bars
            </button>
            <button
              onClick={() => setChartMode('scatter')}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-md transition ${
                chartMode === 'scatter' ? 'bg-cyan-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              <ScatterChart className="w-3.5 h-3.5" /> TG vs Size (GB)
            </button>
          </div>
        </div>

        {chartMode === 'bars' && (
          <div className="inline-flex rounded-lg bg-slate-950 p-0.5 border border-slate-800 text-xs">
            <button
              onClick={() => setBarMetric('tg')}
              className={`px-2.5 py-1 rounded-md ${barMetric === 'tg' ? 'bg-slate-800 text-cyan-300 font-semibold' : 'text-slate-400'}`}
            >
              Decode (TG)
            </button>
            <button
              onClick={() => setBarMetric('pp')}
              className={`px-2.5 py-1 rounded-md ${barMetric === 'pp' ? 'bg-slate-800 text-emerald-300 font-semibold' : 'text-slate-400'}`}
            >
              Prefill (PP)
            </button>
          </div>
        )}
      </div>

      <div className="p-4 space-y-3">
        {chartMode === 'bars' ? (
          <div className="space-y-2">
            {barItems.map((e, idx) => {
              const val = barMetric === 'tg' ? e.decode_tok_s_single ?? 0 : e.prefill_tok_s ?? 0;
              const pct = Math.max(4, (val / maxBarVal) * 100);
              const color = colorForEngine(e.engine);
              return (
                <div
                  key={idx}
                  onClick={() => setSelected(e)}
                  className="group cursor-pointer rounded-lg px-2 py-1.5 hover:bg-slate-800/60 transition"
                >
                  <div className="flex items-center justify-between gap-2 text-xs mb-1">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: color }} />
                      <span className="font-semibold text-white">{e.engine}</span>
                      {e.quantization && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-950 border border-slate-700 text-[10px] font-mono text-slate-200">
                          {e.quantization}
                        </span>
                      )}
                      {e.spec_decoding_method !== 'unknown' && e.spec_decoding_method !== 'none' && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[10px] text-emerald-300">
                          {e.spec_decoding_method}
                        </span>
                      )}
                      {e.os !== 'unknown' && <span className="text-[10px] text-slate-400">{e.os}</span>}
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="font-mono font-bold text-white">
                        {barMetric === 'tg' ? `${val.toFixed(1)}` : `${val.toLocaleString(undefined, { maximumFractionDigits: 0 })}`}
                        <span className="text-slate-500 font-normal"> tok/s</span>
                      </span>
                      {e.source_url && (
                        <a
                          href={e.source_url}
                          target="_blank"
                          rel="noreferrer"
                          onClick={(ev) => ev.stopPropagation()}
                          className="text-cyan-400 hover:text-cyan-300"
                          title="Open verified source"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </a>
                      )}
                    </div>
                  </div>
                  <div className="h-2.5 bg-slate-950 rounded-full overflow-hidden border border-slate-800/80">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{ width: `${pct}%`, backgroundColor: color }}
                    />
                  </div>
                </div>
              );
            })}
            {barItems.length === 0 && (
              <div className="py-4 text-center text-xs text-slate-500">
                No {barMetric.toUpperCase()} measurements available yet.
              </div>
            )}
          </div>
        ) : scatterPoints.length === 0 ? (
          <div className="py-8 text-center text-xs text-slate-400">
            Not enough entries with matched quantization sizes for scatter plot yet — use <b>Ranked Bars</b> above.
          </div>
        ) : (
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            {/* Gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const y = PAD.top + t * (H - PAD.top - PAD.bottom);
              const val = Math.round(yMax * (1 - t));
              return (
                <g key={t}>
                  <line x1={PAD.left} y1={y} x2={W - PAD.right} y2={y} stroke="#1e293b" strokeWidth="1" />
                  <text x={PAD.left - 8} y={y + 4} textAnchor="end" fill="#64748b" fontSize="10">
                    {val}
                  </text>
                </g>
              );
            })}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const val = Math.round(xMin + t * (xMax - xMin));
              const x = sx(val);
              return (
                <text key={t} x={x} y={H - 18} textAnchor="middle" fill="#64748b" fontSize="10">
                  {val} GB
                </text>
              );
            })}
            <text x={W / 2} y={H - 4} textAnchor="middle" fill="#94a3b8" fontSize="11">
              Model Size on Disk (GB) — dashed line = RAM Bandwidth Ceiling
            </text>
            <text
              x={14}
              y={H / 2}
              textAnchor="middle"
              fill="#94a3b8"
              fontSize="11"
              transform={`rotate(-90 14 ${H / 2})`}
            >
              Decode TG (tok/s)
            </text>

            {/* Physics ceiling curve */}
            {ceilingPoints.length >= 2 && (
              <path d={ceilingPath} fill="none" stroke="#475569" strokeWidth="1.5" strokeDasharray="5 4" />
            )}

            {/* Measured points */}
            {scatterPoints.map((p, i) => {
              const cx = sx(p.size);
              const cy = sy(p.entry.decode_tok_s_single ?? 0);
              const color = colorForEngine(p.entry.engine);
              const isSel = selected === p.entry;
              return (
                <g
                  key={i}
                  className="cursor-pointer"
                  onMouseEnter={() => setSelected(p.entry)}
                  onClick={() => setSelected(p.entry)}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSel ? 9 : 6.5}
                    fill={color}
                    fillOpacity={0.9}
                    stroke="#0f172a"
                    strokeWidth="2"
                  />
                  <text x={cx} y={cy - 10} textAnchor="middle" fill="#e2e8f0" fontSize="9">
                    {p.entry.engine}
                  </text>
                </g>
              );
            })}
          </svg>
        )}

        {/* Engine legend */}
        <div className="flex flex-wrap items-center gap-3 pt-1 border-t border-slate-800/80 text-[11px] text-slate-400">
          {activeEngines.map((eng) => (
            <span key={eng} className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: colorForEngine(eng) }} />
              {eng}
            </span>
          ))}
        </div>

        {/* Interactive selected detail card */}
        {selected && (
          <div className="bg-slate-950 border border-cyan-500/40 rounded-lg p-3 text-xs space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold text-white">
                {selected.engine} · {selected.quantization ?? 'quant n/a'} — TG{' '}
                <span className="text-cyan-300">{selected.decode_tok_s_single?.toFixed(1) ?? '—'}</span> · PP{' '}
                <span className="text-emerald-300">{selected.prefill_tok_s?.toFixed(0) ?? '—'}</span> tok/s
              </div>
              {selected.source_url && (
                <a
                  href={selected.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-cyan-600/20 border border-cyan-500/40 text-cyan-300 hover:bg-cyan-600/30"
                >
                  Verified Source <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
            {selected.evidence_quote && (
              <blockquote className="text-slate-400 border-l-2 border-slate-700 pl-2.5 italic">
                {selected.evidence_quote}
              </blockquote>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
