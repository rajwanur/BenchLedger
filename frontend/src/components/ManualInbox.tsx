import { useState } from 'react';
import { MessageSquarePlus } from 'lucide-react';
import { api } from '../api';
import type { ModelSummary } from '../types';

export function ManualInbox({
  models,
  onIngested,
}: {
  models: ModelSummary[];
  onIngested: (modelId: number) => void;
}) {
  const [modelId, setModelId] = useState<number>(models[0]?.id ?? 0);
  const [channel, setChannel] = useState('strix-halo');
  const [author, setAuthor] = useState('');
  const [url, setUrl] = useState('');
  const [text, setText] = useState('');
  const [status, setStatus] = useState('');

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!modelId || !text.trim()) return;
    setStatus('Extracting & verifying…');
    try {
      const res = await api.ingestManual(modelId, { text, channel, author, url });
      setStatus(`Saved — extracted ${res.entries_added} verified benchmark entry(s).`);
      setText('');
      onIngested(modelId);
    } catch (err) {
      setStatus(`Error: ${String(err)}`);
    }
  };

  return (
    <form onSubmit={submit} className="surface-card p-5 space-y-4 max-w-3xl">
      <h2 className="text-lg font-semibold flex items-center gap-2" style={{ color: 'var(--color-ink)' }}>
        <MessageSquarePlus className="w-5 h-5" style={{ color: 'var(--color-accent)' }} /> Manual Discord / Snippet Inbox
      </h2>
      <p className="text-xs leading-relaxed" style={{ color: 'var(--color-ink-muted)' }}>
        Paste Discord messages, benchmark notes, or markdown tables. BenchLedger extracts speeds, OS, backend, quant,
        DFlash/spec decoding, and SSD streaming mode while enforcing verbatim quote checks.
      </p>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
        <label className="space-y-1">
          <span className="font-medium" style={{ color: 'var(--color-ink-muted)' }}>
            Target Model
          </span>
          <select
            value={modelId}
            onChange={(e) => setModelId(Number(e.target.value))}
            className="input-field w-full px-2.5 py-2"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.hf_repo_id}
              </option>
            ))}
          </select>
        </label>
        <label className="space-y-1">
          <span className="font-medium" style={{ color: 'var(--color-ink-muted)' }}>
            Channel / Source Label
          </span>
          <input value={channel} onChange={(e) => setChannel(e.target.value)} className="input-field w-full px-2.5 py-2" />
        </label>
        <label className="space-y-1">
          <span className="font-medium" style={{ color: 'var(--color-ink-muted)' }}>
            Author (optional)
          </span>
          <input value={author} onChange={(e) => setAuthor(e.target.value)} className="input-field w-full px-2.5 py-2" />
        </label>
        <label className="space-y-1">
          <span className="font-medium" style={{ color: 'var(--color-ink-muted)' }}>
            Reference URL (optional)
          </span>
          <input value={url} onChange={(e) => setUrl(e.target.value)} className="input-field w-full px-2.5 py-2" />
        </label>
      </div>
      <textarea
        rows={6}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="e.g. Just tested Gufo on Linux ROCm Q4_K_M + DFlash 2: pp512 1250 tok/s, tg128 70 tok/s on Strix Halo 128GB"
        className="input-field w-full p-3 font-mono"
      />
      <div className="flex flex-wrap items-center gap-3">
        <button type="submit" disabled={!modelId} className="btn-primary py-2">
          Extract &amp; Save Evidence
        </button>
        {status && (
          <span className="text-xs font-medium" style={{ color: 'var(--color-accent)' }}>
            {status}
          </span>
        )}
      </div>
    </form>
  );
}
