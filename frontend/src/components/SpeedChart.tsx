import { useMemo, useState } from 'react';
import { BarChart3, Crosshair, ExternalLink } from 'lucide-react';
import type { BenchmarkEntry, QuantFit } from '../types';

interface SpeedChartProps {
  entries: BenchmarkEntry[];
  quantFits?: QuantFit[];
}

type QuickFilter = 'all' | 'vanilla' | 'spec' | 'windows' | 'linux';

const ENGINE_TOKEN_MAP: Record<string, string> = {
  halogen: 'var(--chart-1)',
  gufo: 'var(--chart-2)',
  loom: 'var(--chart-3)',
  crucible: 'var(--chart-4)',
  strata: 'var(--chart-5)',
  strix_halo_engine_lab: 'var(--chart-6)',
  'llama.cpp': 'var(--chart-7)',
  'ik_llama.cpp': 'var(--chart-7)',
  vllm: 'var(--chart-8)',
  sglang: 'var(--chart-8)',
  lemonade: 'var(--chart-5)',
  radiance: 'var(--chart-4)',
  other: 'var(--color-ink-muted)',
};

function colorForEngine(engine: string): string {
  return ENGINE_TOKEN_MAP[engine] ?? ENGINE_TOKEN_MAP.other;
}

function isSpeculative(entry: BenchmarkEntry): boolean {
  return entry.spec_decoding_method !== 'unknown' && entry.spec_decoding_method !== 'none';
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

interface PlacedLabel {
  entry: BenchmarkEntry;
  px: number;
  py: number;
  lx: number;
  ly: number;
  text: string;
  w: number;
  h: number;
  anchor: 'start' | 'end';
}

function resolveLabels(
  candidates: { entry: BenchmarkEntry; x: number; y: number }[],
  bounds: { left: number; right: number; top: number; bottom: number },
): PlacedLabel[] {
  const placed: PlacedLabel[] = candidates
    .slice()
    .sort((a, b) => a.y - b.y)
    .map((c) => {
      const text = c.entry.quantization
        ? `${c.entry.engine} · ${c.entry.quantization}`
        : c.entry.engine;
      const shortText = text.length > 22 ? `${text.slice(0, 21)}…` : text;
      const w = Math.max(54, shortText.length * 5.6 + 8);
      const h = 15;
      const placeLeft = c.x > (bounds.left + bounds.right) * 0.62;
      const lx = placeLeft ? c.x - 11 : c.x + 11;
      const ly = c.y - 4;
      return {
        entry: c.entry,
        px: c.x,
        py: c.y,
        lx,
        ly,
        text: shortText,
        w,
        h,
        anchor: placeLeft ? 'end' : 'start',
      };
    });

  const rectX = (l: PlacedLabel) => (l.anchor === 'end' ? l.lx - l.w : l.lx);

  // Iterative vertical push-apart to eliminate overlapping labels
  for (let pass = 0; pass < 14; pass++) {
    let moved = false;
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i];
        const b = placed[j];
        const ax1 = rectX(a);
        const ax2 = ax1 + a.w;
        const bx1 = rectX(b);
        const bx2 = bx1 + b.w;
        const overlapX = ax1 < bx2 + 4 && ax2 + 4 > bx1;
        const overlapY = Math.abs(a.ly - b.ly) < a.h + 2;
        if (overlapX && overlapY) {
          const push = (a.h + 3 - Math.abs(a.ly - b.ly)) / 2;
          if (a.ly <= b.ly) {
            a.ly -= push;
            b.ly += push;
          } else {
            a.ly += push;
            b.ly -= push;
          }
          moved = true;
        }
      }
    }
    // Clamp inside chart box
    for (const l of placed) {
      l.ly = Math.max(bounds.top + 10, Math.min(bounds.bottom - 4, l.ly));
      if (l.anchor === 'start' && l.lx + l.w > bounds.right) {
        l.anchor = 'end';
        l.lx = Math.min(l.px - 10, bounds.right - 2);
      }
      if (l.anchor === 'end' && l.lx - l.w < bounds.left) {
        l.anchor = 'start';
        l.lx = Math.max(l.px + 10, bounds.left + 2);
      }
    }
    if (!moved) break;
  }

  return placed;
}

export function SpeedChart({ entries }: SpeedChartProps) {
  const [chartMode, setChartMode] = useState<'bars' | 'frontier'>('bars');
  const [barMetric, setBarMetric] = useState<'tg' | 'pp'>('tg');
  const [quickFilter, setQuickFilter] = useState<QuickFilter>('all');
  const [selected, setSelected] = useState<BenchmarkEntry | null>(null);

  const filtered = useMemo(() => {
    return entries.filter((e) => {
      if (quickFilter === 'vanilla') return !isSpeculative(e);
      if (quickFilter === 'spec') return isSpeculative(e);
      if (quickFilter === 'windows') return e.os === 'windows';
      if (quickFilter === 'linux') return e.os === 'linux';
      return true;
    });
  }, [entries, quickFilter]);

  const barItems = useMemo(() => {
    return filtered
      .filter((e) => (barMetric === 'tg' ? e.decode_tok_s_single !== null : e.prefill_tok_s !== null))
      .sort((a, b) =>
        barMetric === 'tg'
          ? (b.decode_tok_s_single ?? 0) - (a.decode_tok_s_single ?? 0)
          : (b.prefill_tok_s ?? 0) - (a.prefill_tok_s ?? 0),
      )
      .slice(0, 12);
  }, [filtered, barMetric]);

  const frontierPoints = useMemo(() => {
    return filtered.filter(
      (e) =>
        e.prefill_tok_s !== null &&
        e.prefill_tok_s > 0 &&
        e.decode_tok_s_single !== null &&
        e.decode_tok_s_single > 0,
    );
  }, [filtered]);

  const tgOnlyCount = useMemo(() => {
    return filtered.filter(
      (e) => e.decode_tok_s_single !== null && (e.prefill_tok_s === null || e.prefill_tok_s <= 0),
    ).length;
  }, [filtered]);

  const activeEngines = useMemo(() => {
    const set = new Set<string>();
    filtered.forEach((e) => set.add(e.engine));
    return Array.from(set);
  }, [filtered]);

  if (entries.length === 0) {
    return (
      <div className="surface-card p-6 text-center text-xs" style={{ color: 'var(--color-ink-muted)' }}>
        No single-node Strix Halo speed benchmarks yet to chart. Run <code>Research</code> or ingest notes in the Inbox.
      </div>
    );
  }

  // SVG Throughput Frontier geometry
  const W = 720;
  const H = 310;
  const PAD = { top: 26, right: 28, bottom: 48, left: 62 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;

  const ppValues = frontierPoints.map((e) => e.prefill_tok_s as number);
  const tgValues = frontierPoints.map((e) => e.decode_tok_s_single as number);
  const rawMaxX = Math.max(100, ...ppValues);
  const rawMinX = Math.min(...ppValues, rawMaxX * 0.15);
  const xMin = Math.max(0, Math.floor((rawMinX * 0.85) / 100) * 100);
  const xMax = Math.ceil((rawMaxX * 1.12) / 100) * 100;
  const yMax = Math.ceil((Math.max(20, ...tgValues) * 1.15) / 10) * 10;

  const sx = (v: number) => PAD.left + ((v - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const sy = (v: number) => H - PAD.bottom - (v / Math.max(1, yMax)) * plotH;

  const medPP = median(ppValues);
  const medTG = median(tgValues);

  // Select up to 10 key points to label: top point per engine + selected + next highest TG
  const plotted = frontierPoints.map((entry) => ({
    entry,
    x: sx(entry.prefill_tok_s as number),
    y: sy(entry.decode_tok_s_single as number),
  }));

  const labelSet = new Set<BenchmarkEntry>();
  if (selected && frontierPoints.includes(selected)) {
    labelSet.add(selected);
  }
  const byEngineBest = new Map<string, BenchmarkEntry>();
  for (const e of [...frontierPoints].sort((a, b) => (b.decode_tok_s_single ?? 0) - (a.decode_tok_s_single ?? 0))) {
    if (!byEngineBest.has(e.engine)) {
      byEngineBest.set(e.engine, e);
      if (labelSet.size < 10) labelSet.add(e);
    }
  }
  for (const e of [...frontierPoints].sort((a, b) => (b.prefill_tok_s ?? 0) - (a.prefill_tok_s ?? 0))) {
    if (labelSet.size >= 10) break;
    labelSet.add(e);
  }

  const placedLabels = resolveLabels(
    plotted.filter((p) => labelSet.has(p.entry)),
    { left: PAD.left, right: W - PAD.right, top: PAD.top, bottom: H - PAD.bottom },
  );

  const maxBarVal = Math.max(
    1,
    ...barItems.map((e) => (barMetric === 'tg' ? e.decode_tok_s_single ?? 0 : e.prefill_tok_s ?? 0)),
  );

  const filters: { id: QuickFilter; label: string }[] = [
    { id: 'all', label: 'All' },
    { id: 'vanilla', label: 'Vanilla' },
    { id: 'spec', label: 'Speculative' },
    { id: 'windows', label: 'Windows' },
    { id: 'linux', label: 'Linux' },
  ];

  return (
    <div className="surface-card overflow-hidden">
      <div
        className="flex flex-wrap items-center justify-between gap-3 px-4 py-3"
        style={{ borderBottom: '1px solid var(--color-border)' }}
      >
        <div className="flex flex-wrap items-center gap-3">
          <h3 className="text-sm font-semibold" style={{ color: 'var(--color-ink)' }}>
            Speed Comparison
          </h3>
          <div
            className="inline-flex rounded-md p-0.5 text-xs"
            style={{ background: 'var(--color-surface-subtle)', border: '1px solid var(--color-border)' }}
          >
            <button
              type="button"
              onClick={() => setChartMode('bars')}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded whitespace-nowrap transition"
              style={
                chartMode === 'bars'
                  ? { background: 'var(--color-accent)', color: 'var(--color-accent-ink)', fontWeight: 500 }
                  : { color: 'var(--color-ink-muted)' }
              }
            >
              <BarChart3 className="w-3.5 h-3.5" /> Ranked Bars
            </button>
            <button
              type="button"
              onClick={() => setChartMode('frontier')}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded whitespace-nowrap transition"
              style={
                chartMode === 'frontier'
                  ? { background: 'var(--color-accent)', color: 'var(--color-accent-ink)', fontWeight: 500 }
                  : { color: 'var(--color-ink-muted)' }
              }
            >
              <Crosshair className="w-3.5 h-3.5" /> PP vs TG Frontier
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className="inline-flex flex-wrap items-center gap-1">
            {filters.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setQuickFilter(f.id)}
                className="px-2 py-1 rounded text-[11px] whitespace-nowrap transition"
                style={
                  quickFilter === f.id
                    ? {
                        background: 'var(--color-accent-soft)',
                        color: 'var(--color-accent)',
                        border: '1px solid var(--color-accent-border)',
                        fontWeight: 500,
                      }
                    : {
                        background: 'transparent',
                        color: 'var(--color-ink-muted)',
                        border: '1px solid transparent',
                      }
                }
              >
                {f.label}
              </button>
            ))}
          </div>

          {chartMode === 'bars' && (
            <div
              className="inline-flex rounded-md p-0.5 text-[11px]"
              style={{ background: 'var(--color-surface-subtle)', border: '1px solid var(--color-border)' }}
            >
              <button
                type="button"
                onClick={() => setBarMetric('tg')}
                className="px-2 py-0.5 rounded whitespace-nowrap"
                style={
                  barMetric === 'tg'
                    ? { background: 'var(--color-surface)', color: 'var(--color-ink)', fontWeight: 600 }
                    : { color: 'var(--color-ink-muted)' }
                }
              >
                Decode TG
              </button>
              <button
                type="button"
                onClick={() => setBarMetric('pp')}
                className="px-2 py-0.5 rounded whitespace-nowrap"
                style={
                  barMetric === 'pp'
                    ? { background: 'var(--color-surface)', color: 'var(--color-ink)', fontWeight: 600 }
                    : { color: 'var(--color-ink-muted)' }
                }
              >
                Prefill PP
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="p-4 space-y-3">
        {chartMode === 'bars' ? (
          <div className="space-y-1.5">
            {barItems.map((e, idx) => {
              const val = barMetric === 'tg' ? e.decode_tok_s_single ?? 0 : e.prefill_tok_s ?? 0;
              const pct = Math.max(4, (val / maxBarVal) * 100);
              const color = colorForEngine(e.engine);
              const isSel = selected === e;
              return (
                <div
                  key={idx}
                  onClick={() => setSelected(e)}
                  className="cursor-pointer rounded-md px-2.5 py-2 transition"
                  style={{
                    background: isSel ? 'var(--color-accent-soft)' : 'transparent',
                    border: isSel ? '1px solid var(--color-accent-border)' : '1px solid transparent',
                  }}
                >
                  <div className="flex items-center justify-between gap-2 text-xs mb-1.5">
                    <div className="flex items-center gap-2 min-w-0 flex-wrap">
                      <span
                        className="w-2.5 h-2.5 shrink-0"
                        style={{
                          backgroundColor: color,
                          borderRadius: isSpeculative(e) ? '1px' : '9999px',
                          transform: isSpeculative(e) ? 'rotate(45deg)' : undefined,
                        }}
                      />
                      <span className="font-semibold" style={{ color: 'var(--color-ink)' }}>
                        {e.engine}
                      </span>
                      {e.quantization && (
                        <span className="pill font-mono" style={{ color: 'var(--color-ink)' }}>
                          {e.quantization}
                        </span>
                      )}
                      {isSpeculative(e) && (
                        <span
                          className="pill"
                          style={{
                            background: 'var(--color-ok-soft)',
                            color: 'var(--color-ok)',
                            borderColor: 'var(--color-ok-border)',
                          }}
                        >
                          {e.spec_decoding_method}
                        </span>
                      )}
                      {e.os !== 'unknown' && (
                        <span className="text-[11px]" style={{ color: 'var(--color-ink-muted)' }}>
                          {e.os}
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-2.5 shrink-0">
                      <span className="font-mono font-semibold tabular" style={{ color: 'var(--color-ink)' }}>
                        {barMetric === 'tg'
                          ? val.toFixed(1)
                          : val.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                        <span className="font-normal text-[11px] ml-1" style={{ color: 'var(--color-ink-muted)' }}>
                          tok/s
                        </span>
                      </span>
                      {e.source_url && (
                        <a
                          href={e.source_url}
                          target="_blank"
                          rel="noreferrer"
                          onClick={(ev) => ev.stopPropagation()}
                          style={{ color: 'var(--color-accent)' }}
                          title="Open verified source"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </a>
                      )}
                    </div>
                  </div>
                  <div
                    className="h-2 rounded-sm overflow-hidden"
                    style={{ background: 'var(--color-surface-subtle)' }}
                  >
                    <div
                      className="h-full rounded-sm transition-all duration-300"
                      style={{ width: `${pct}%`, backgroundColor: color }}
                    />
                  </div>
                </div>
              );
            })}
            {barItems.length === 0 && (
              <div className="py-6 text-center text-xs" style={{ color: 'var(--color-ink-muted)' }}>
                No {barMetric.toUpperCase()} measurements match this filter.
              </div>
            )}
          </div>
        ) : frontierPoints.length === 0 ? (
          <div className="py-10 text-center text-xs" style={{ color: 'var(--color-ink-muted)' }}>
            No entries in the current filter have both Prefill (PP) and Decode (TG) measurements — switch to{' '}
            <strong>Ranked Bars</strong> to inspect single-metric entries.
          </div>
        ) : (
          <div className="space-y-2">
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img" aria-label="Prefill PP versus Decode TG throughput frontier chart">
              {/* Horizontal gridlines */}
              {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                const y = PAD.top + t * plotH;
                const val = Math.round(yMax * (1 - t));
                return (
                  <g key={`y-${t}`}>
                    <line
                      x1={PAD.left}
                      y1={y}
                      x2={W - PAD.right}
                      y2={y}
                      stroke="var(--chart-grid)"
                      strokeWidth="1"
                    />
                    <text
                      x={PAD.left - 10}
                      y={y + 3.5}
                      textAnchor="end"
                      fill="var(--chart-axis)"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {/* Vertical gridlines */}
              {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                const val = Math.round(xMin + t * (xMax - xMin));
                const x = sx(val);
                return (
                  <g key={`x-${t}`}>
                    <line
                      x1={x}
                      y1={PAD.top}
                      x2={x}
                      y2={H - PAD.bottom}
                      stroke="var(--chart-grid)"
                      strokeWidth="1"
                      strokeDasharray={t === 0 ? undefined : '2 4'}
                    />
                    <text
                      x={x}
                      y={H - PAD.bottom + 16}
                      textAnchor="middle"
                      fill="var(--chart-axis)"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                    >
                      {val.toLocaleString()}
                    </text>
                  </g>
                );
              })}

              {/* Median quadrant reference lines */}
              {frontierPoints.length >= 3 && (
                <g>
                  <line
                    x1={sx(medPP)}
                    y1={PAD.top}
                    x2={sx(medPP)}
                    y2={H - PAD.bottom}
                    stroke="var(--color-border-strong)"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                  />
                  <line
                    x1={PAD.left}
                    y1={sy(medTG)}
                    x2={W - PAD.right}
                    y2={sy(medTG)}
                    stroke="var(--color-border-strong)"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                  />
                  <text
                    x={W - PAD.right - 4}
                    y={PAD.top + 12}
                    textAnchor="end"
                    fill="var(--color-ink-subtle)"
                    fontSize="10"
                    fontFamily="var(--font-body)"
                  >
                    Faster PP &amp; TG ↗
                  </text>
                </g>
              )}

              {/* Axis labels */}
              <text
                x={PAD.left + plotW / 2}
                y={H - 10}
                textAnchor="middle"
                fill="var(--color-ink-muted)"
                fontSize="11"
                fontFamily="var(--font-body)"
              >
                Prefill Speed — PP (tok/s)
              </text>
              <text
                x={16}
                y={PAD.top + plotH / 2}
                textAnchor="middle"
                fill="var(--color-ink-muted)"
                fontSize="11"
                fontFamily="var(--font-body)"
                transform={`rotate(-90 16 ${PAD.top + plotH / 2})`}
              >
                Decode Speed — TG (tok/s)
              </text>

              {/* Leader lines for displaced labels */}
              {placedLabels.map((l, i) => {
                const dist = Math.hypot(l.lx - l.px, l.ly - l.py);
                if (dist <= 14) return null;
                return (
                  <line
                    key={`lead-${i}`}
                    x1={l.px}
                    y1={l.py}
                    x2={l.lx}
                    y2={l.ly - 3}
                    stroke="var(--color-border-strong)"
                    strokeWidth="1"
                  />
                );
              })}

              {/* Plotted points (Circle = Vanilla, Diamond = Speculative) */}
              {plotted.map(({ entry, x, y }, i) => {
                const color = colorForEngine(entry.engine);
                const isSel = selected === entry;
                const spec = isSpeculative(entry);
                const r = isSel ? 8.5 : 6;
                return (
                  <g
                    key={`pt-${i}`}
                    className="cursor-pointer"
                    onMouseEnter={() => setSelected(entry)}
                    onClick={() => setSelected(entry)}
                  >
                    {spec ? (
                      <rect
                        x={x - r * 0.85}
                        y={y - r * 0.85}
                        width={r * 1.7}
                        height={r * 1.7}
                        rx="1.5"
                        transform={`rotate(45 ${x} ${y})`}
                        fill={color}
                        fillOpacity={isSel ? 1 : 0.9}
                        stroke="var(--color-surface)"
                        strokeWidth="2"
                      />
                    ) : (
                      <circle
                        cx={x}
                        cy={y}
                        r={r}
                        fill={color}
                        fillOpacity={isSel ? 1 : 0.9}
                        stroke="var(--color-surface)"
                        strokeWidth="2"
                      />
                    )}
                  </g>
                );
              })}

              {/* Non-overlapping labels */}
              {placedLabels.map((l, i) => (
                <text
                  key={`lbl-${i}`}
                  x={l.lx}
                  y={l.ly}
                  textAnchor={l.anchor}
                  fill="var(--color-ink)"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  className="pointer-events-none select-none"
                >
                  {l.text}
                </text>
              ))}
            </svg>

            {tgOnlyCount > 0 && (
              <p className="text-[11px]" style={{ color: 'var(--color-ink-subtle)' }}>
                {frontierPoints.length} entries with both PP &amp; TG plotted · {tgOnlyCount} TG-only{' '}
                {tgOnlyCount === 1 ? 'entry' : 'entries'} visible in <strong>Ranked Bars</strong>.
              </p>
            )}
          </div>
        )}

        {/* Engine & shape legend */}
        <div
          className="flex flex-wrap items-center justify-between gap-3 pt-2.5 text-[11px]"
          style={{ borderTop: '1px solid var(--color-border)', color: 'var(--color-ink-muted)' }}
        >
          <div className="flex flex-wrap items-center gap-3">
            {activeEngines.map((eng) => (
              <span key={eng} className="inline-flex items-center gap-1.5">
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: colorForEngine(eng) }}
                />
                {eng}
              </span>
            ))}
          </div>
          <div className="flex items-center gap-3 shrink-0" style={{ color: 'var(--color-ink-subtle)' }}>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: 'var(--color-ink-muted)' }} />
              Vanilla
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="w-2 h-2 rounded-[1px]"
                style={{ backgroundColor: 'var(--color-ink-muted)', transform: 'rotate(45deg)' }}
              />
              Speculative
            </span>
          </div>
        </div>

        {/* Selected benchmark inspector */}
        {selected && (
          <div
            className="rounded-md p-3 text-xs space-y-2"
            style={{
              background: 'var(--color-surface-subtle)',
              border: '1px solid var(--color-accent-border)',
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold" style={{ color: 'var(--color-ink)' }}>
                  {selected.engine}
                </span>
                {selected.quantization && (
                  <span className="pill font-mono" style={{ color: 'var(--color-ink)' }}>
                    {selected.quantization}
                  </span>
                )}
                {selected.os !== 'unknown' && (
                  <span className="pill" style={{ color: 'var(--color-ink-muted)' }}>
                    {selected.os}
                  </span>
                )}
                {selected.backend !== 'unknown' && (
                  <span className="pill" style={{ color: 'var(--color-ink-muted)' }}>
                    {selected.backend}
                  </span>
                )}
                {isSpeculative(selected) && (
                  <span
                    className="pill"
                    style={{
                      background: 'var(--color-ok-soft)',
                      color: 'var(--color-ok)',
                      borderColor: 'var(--color-ok-border)',
                    }}
                  >
                    {selected.spec_decoding_method}
                  </span>
                )}
                <span className="font-mono tabular" style={{ color: 'var(--color-ink)' }}>
                  TG <strong>{selected.decode_tok_s_single?.toFixed(1) ?? '—'}</strong> · PP{' '}
                  <strong>
                    {selected.prefill_tok_s !== null
                      ? Math.round(selected.prefill_tok_s).toLocaleString()
                      : '—'}
                  </strong>{' '}
                  tok/s
                </span>
              </div>
              {selected.source_url && (
                <a
                  href={selected.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="btn-secondary inline-flex items-center gap-1.5 whitespace-nowrap"
                >
                  Verified Source <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
            {selected.evidence_quote && (
              <blockquote
                className="pl-3 text-[11px] leading-relaxed"
                style={{
                  borderLeft: '2px solid var(--color-accent-border)',
                  color: 'var(--color-ink-muted)',
                }}
              >
                {selected.evidence_quote}
              </blockquote>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
