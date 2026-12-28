import { useState } from 'react';
import { GitCompare } from 'lucide-react';
import { api } from '../api';
import type { ModelSummary } from '../types';
import { MarkdownViewer } from './MarkdownViewer';

export function CompareView({ models }: { models: ModelSummary[] }) {
  const [selected, setSelected] = useState<number[]>(models.slice(0, 2).map((m) => m.id));
  const [md, setMd] = useState('');

  const toggle = (id: number) => {
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const runCompare = async () => {
    if (selected.length === 0) return;
    const res = await api.compare(selected);
    setMd(res.markdown);
  };

  return (
    <div className="space-y-4 max-w-5xl">
      <div className="surface-card p-5 space-y-3.5">
        <h2 className="text-lg font-semibold flex items-center gap-2" style={{ color: 'var(--color-ink)' }}>
          <GitCompare className="w-5 h-5" style={{ color: 'var(--color-accent)' }} /> Side-by-Side Comparison
        </h2>
        <div className="flex flex-wrap gap-2">
          {models.map((m) => {
            const active = selected.includes(m.id);
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => toggle(m.id)}
                className="px-3 py-1.5 text-xs rounded-md whitespace-nowrap transition"
                style={
                  active
                    ? {
                        background: 'var(--color-accent-soft)',
                        border: '1px solid var(--color-accent-border)',
                        color: 'var(--color-accent)',
                        fontWeight: 600,
                      }
                    : {
                        background: 'var(--color-surface-subtle)',
                        border: '1px solid var(--color-border)',
                        color: 'var(--color-ink-muted)',
                      }
                }
              >
                {m.display_name}
              </button>
            );
          })}
        </div>
        <button type="button" onClick={runCompare} disabled={selected.length === 0} className="btn-primary">
          Compare Selected ({selected.length})
        </button>
      </div>
      {md && <MarkdownViewer markdown={md} filename="benchledger-comparison.md" />}
    </div>
  );
}
