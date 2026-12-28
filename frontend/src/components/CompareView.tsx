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
    <div className="space-y-4">
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
        <h2 className="text-lg font-semibold text-white flex items-center gap-2">
          <GitCompare className="w-5 h-5 text-cyan-400" /> Side-by-Side Comparison
        </h2>
        <div className="flex flex-wrap gap-2">
          {models.map((m) => (
            <button
              key={m.id}
              onClick={() => toggle(m.id)}
              className={`px-3 py-1.5 text-xs rounded-lg border transition ${
                selected.includes(m.id)
                  ? 'bg-cyan-600/30 border-cyan-500 text-cyan-200'
                  : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-white'
              }`}
            >
              {m.display_name}
            </button>
          ))}
        </div>
        <button
          onClick={runCompare}
          disabled={selected.length === 0}
          className="px-4 py-1.5 text-xs font-medium rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-white"
        >
          Compare Selected ({selected.length})
        </button>
      </div>
      {md && <MarkdownViewer markdown={md} filename="modelinfo-comparison.md" />}
    </div>
  );
}
