import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Check, Code2, Copy, Download, Eye } from 'lucide-react';

interface MarkdownViewerProps {
  markdown: string;
  filename?: string;
}

export function MarkdownViewer({ markdown, filename = 'benchledger-report.md' }: MarkdownViewerProps) {
  const [mode, setMode] = useState<'rendered' | 'raw'>('rendered');
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="surface-card overflow-hidden">
      <div
        className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5"
        style={{
          background: 'var(--color-surface-subtle)',
          borderBottom: '1px solid var(--color-border)',
        }}
      >
        <div
          className="inline-flex rounded-md p-0.5 gap-0.5"
          style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
        >
          <button
            type="button"
            onClick={() => setMode('rendered')}
            className="flex items-center gap-1.5 px-3 py-1 text-xs rounded whitespace-nowrap transition"
            style={
              mode === 'rendered'
                ? { background: 'var(--color-accent)', color: 'var(--color-accent-ink)', fontWeight: 500 }
                : { color: 'var(--color-ink-muted)' }
            }
          >
            <Eye className="w-3.5 h-3.5" /> Rendered
          </button>
          <button
            type="button"
            onClick={() => setMode('raw')}
            className="flex items-center gap-1.5 px-3 py-1 text-xs rounded whitespace-nowrap transition"
            style={
              mode === 'raw'
                ? { background: 'var(--color-accent)', color: 'var(--color-accent-ink)', fontWeight: 500 }
                : { color: 'var(--color-ink-muted)' }
            }
          >
            <Code2 className="w-3.5 h-3.5" /> Raw Markdown
          </button>
        </div>
        <div className="flex items-center gap-2">
          <button type="button" onClick={handleCopy} className="btn-secondary">
            {copied ? (
              <Check className="w-3.5 h-3.5" style={{ color: 'var(--color-ok)' }} />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
            {copied ? 'Copied' : 'Copy'}
          </button>
          <button type="button" onClick={handleDownload} className="btn-secondary">
            <Download className="w-3.5 h-3.5" /> Download .md
          </button>
        </div>
      </div>

      {mode === 'rendered' ? (
        <div className="p-6 md-body overflow-x-auto">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{markdown}</ReactMarkdown>
        </div>
      ) : (
        <pre
          className="p-4 text-xs font-mono overflow-x-auto whitespace-pre-wrap"
          style={{ color: 'var(--color-ink-muted)', background: 'var(--color-surface)' }}
        >
          {markdown}
        </pre>
      )}
    </div>
  );
}
