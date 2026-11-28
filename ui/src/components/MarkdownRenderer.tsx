import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import katex from 'katex';

interface MarkdownRendererProps {
  content: string;
  streaming?: boolean;
  muted?: boolean;
}

const NAMED_ENTITIES: Record<string, string> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: '\u00A0',
  times: '×',
  divide: '÷',
  plusmn: '±',
  minus: '−',
  middot: '·',
  bull: '•',
  rarr: '→',
  larr: '←',
  harr: '↔',
  uarr: '↑',
  darr: '↓',
  le: '≤',
  ge: '≥',
  ne: '≠',
  approx: '≈',
  infin: '∞',
  deg: '°',
  mdash: '—',
  ndash: '–',
  hellip: '…',
};

function decodeEntities(raw: string): string {
  if (!raw.includes('&')) return raw;
  return raw.replace(/&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);/g, (full, code: string) => {
    if (code.startsWith('#x') || code.startsWith('#X')) {
      const cp = Number.parseInt(code.slice(2), 16);
      if (cp >= 32 && cp <= 0x10ffff && cp !== 127) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return full;
        }
      }
      return full;
    }
    if (code.startsWith('#')) {
      const cp = Number.parseInt(code.slice(1), 10);
      if (cp >= 32 && cp <= 0x10ffff && cp !== 127) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return full;
        }
      }
      return full;
    }
    return NAMED_ENTITIES[code] ?? full;
  });
}

function renderKatexHtml(expr: string, displayMode: boolean): string | null {
  const cleaned = expr.trim();
  if (!cleaned) return null;
  try {
    return katex.renderToString(cleaned, {
      displayMode,
      throwOnError: false,
      strict: false,
      trust: false,
      output: 'html',
    });
  } catch {
    return null;
  }
}

function isLikelyCurrency(inner: string): boolean {
  return /^\s*\d[\d,.]*(?:\s*(?:k|m|b|t|usd|eur|gbp|try|azn|rub|%)?)?\s*$/i.test(inner);
}

const InlineMath: React.FC<{ expr: string }> = ({ expr }) => {
  const html = useMemo(() => renderKatexHtml(expr, false), [expr]);
  if (!html) {
    return <code className="font-mono-num text-[12px]">{expr}</code>;
  }
  return <span className="inline-block align-baseline mx-[1px]" dangerouslySetInnerHTML={{ __html: html }} />;
};

const DisplayMath: React.FC<{ expr: string }> = ({ expr }) => {
  const html = useMemo(() => renderKatexHtml(expr, true), [expr]);
  if (!html) {
    return (
      <pre className="td-math-display font-mono-num text-xs text-left" style={{ color: 'var(--td-ink-2)' }}>
        {expr}
      </pre>
    );
  }
  return <div className="td-math-display" dangerouslySetInnerHTML={{ __html: html }} />;
};

const ESCAPABLE_CHARS = new Set(['\\', '*', '_', '$', '#', '|', '`', '[', ']', '(', ')', '~', '>']);

function findClosingInline(text: string, start: number, marker: string): number {
  const len = marker.length;
  for (let i = start; i <= text.length - len; i++) {
    if (text[i] === '\\' && i + 1 < text.length) {
      i += 1;
      continue;
    }
    if (text[i] === '`') {
      const tickEnd = text.indexOf('`', i + 1);
      if (tickEnd !== -1) {
        i = tickEnd;
        continue;
      }
    }
    if (text.startsWith(marker, i)) {
      if (i === start) continue;
      const prev = text[i - 1];
      if (prev === ' ' || prev === '\t' || prev === '\n') continue;
      if (marker === '_' || marker === '__') {
        const after = i + len < text.length ? text[i + len] : '';
        if (/[a-zA-Z0-9]/.test(after)) continue;
      }
      return i;
    }
  }
  return -1;
}

function findInlineMathClose(text: string, start: number): number {
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (ch === '\n') return -1;
    if (ch === '\\' && i + 1 < text.length) {
      i += 1;
      continue;
    }
    if (ch === '$') {
      if (i === start) return -1;
      const prev = text[i - 1];
      if (prev === ' ' || prev === '\t') continue;
      const next = i + 1 < text.length ? text[i + 1] : '';
      if (/[0-9]/.test(next)) continue;
      return i;
    }
  }
  return -1;
}

function renderInline(text: string, keyPrefix = 'in', depth = 0): React.ReactNode[] {
  if (!text) return [];
  if (depth > 8) return [<React.Fragment key={`${keyPrefix}-lim`}>{decodeEntities(text)}</React.Fragment>];

  const out: React.ReactNode[] = [];
  let plain = '';
  let tokIdx = 0;

  const flushPlain = () => {
    if (plain) {
      out.push(<React.Fragment key={`${keyPrefix}-t-${tokIdx++}`}>{decodeEntities(plain)}</React.Fragment>);
      plain = '';
    }
  };

  let i = 0;
  while (i < text.length) {
    // 1. HTML line break <br> / <br/>
    if (text[i] === '<') {
      const brMatch = text.slice(i).match(/^<br\s*\/?>/i);
      if (brMatch) {
        flushPlain();
        out.push(<br key={`${keyPrefix}-br-${tokIdx++}`} />);
        i += brMatch[0].length;
        continue;
      }
    }

    // 2. Inline LaTeX \( ... \)
    if (text[i] === '\\' && text[i + 1] === '(') {
      const end = text.indexOf('\\)', i + 2);
      if (end !== -1) {
        flushPlain();
        out.push(<InlineMath key={`${keyPrefix}-m-${tokIdx++}`} expr={text.slice(i + 2, end)} />);
        i = end + 2;
        continue;
      }
    }

    // 3. Backslash escape
    if (text[i] === '\\' && i + 1 < text.length && ESCAPABLE_CHARS.has(text[i + 1])) {
      plain += text[i + 1];
      i += 2;
      continue;
    }

    // 4. Inline code ``...`` or `...`
    if (text[i] === '`') {
      const isDouble = text.startsWith('``', i);
      const delim = isDouble ? '``' : '`';
      const end = text.indexOf(delim, i + delim.length);
      if (end !== -1) {
        flushPlain();
        const codeBody = text.slice(i + delim.length, end).trim();
        out.push(
          <code
            key={`${keyPrefix}-c-${tokIdx++}`}
            className="inline px-1.5 py-[1px] rounded-[5px] text-[12.5px] leading-[1.45] font-mono-num break-words"
            style={{
              background: 'var(--td-surface-3)',
              color: 'var(--td-ink)',
              border: '1px solid var(--td-border)',
            }}
          >
            {codeBody}
          </code>,
        );
        i = end + delim.length;
        continue;
      }
    }

    // 5. Inline math $...$
    if (text[i] === '$' && text[i + 1] !== '$') {
      const prev = i > 0 ? text[i - 1] : '';
      const next = i + 1 < text.length ? text[i + 1] : '';
      if (!/[a-zA-Z0-9]/.test(prev) && next && next !== ' ' && next !== '\t' && next !== '\n') {
        const end = findInlineMathClose(text, i + 1);
        if (end !== -1) {
          const inner = text.slice(i + 1, end);
          if (inner.length <= 260 && !isLikelyCurrency(inner)) {
            flushPlain();
            out.push(<InlineMath key={`${keyPrefix}-d-${tokIdx++}`} expr={inner} />);
            i = end + 1;
            continue;
          }
        }
      }
    }

    // 6. Bold + Italic ***...*** or ___...___
    if (text.startsWith('***', i) || text.startsWith('___', i)) {
      const marker = text.slice(i, i + 3);
      const nextCh = text[i + 3] ?? '';
      if (nextCh && !/\s/.test(nextCh)) {
        const end = findClosingInline(text, i + 3, marker);
        if (end !== -1) {
          flushPlain();
          const k = `${keyPrefix}-bi-${tokIdx++}`;
          out.push(
            <strong key={k} className="font-semibold" style={{ color: 'var(--td-ink)' }}>
              <em className="italic">{renderInline(text.slice(i + 3, end), k, depth + 1)}</em>
            </strong>,
          );
          i = end + 3;
          continue;
        }
      }
    }

    // 7. Bold **...** or __...__
    if (text.startsWith('**', i) || (text.startsWith('__', i) && (i === 0 || !/[a-zA-Z0-9]/.test(text[i - 1])))) {
      const marker = text.slice(i, i + 2);
      const nextCh = text[i + 2] ?? '';
      if (nextCh && !/\s/.test(nextCh)) {
        const end = findClosingInline(text, i + 2, marker);
        if (end !== -1) {
          flushPlain();
          const k = `${keyPrefix}-b-${tokIdx++}`;
          out.push(
            <strong key={k} className="font-semibold" style={{ color: 'var(--td-ink)' }}>
              {renderInline(text.slice(i + 2, end), k, depth + 1)}
            </strong>,
          );
          i = end + 2;
          continue;
        }
      }
    }

    // 8. Strikethrough ~~...~~
    if (text.startsWith('~~', i)) {
      const nextCh = text[i + 2] ?? '';
      if (nextCh && !/\s/.test(nextCh)) {
        const end = findClosingInline(text, i + 2, '~~');
        if (end !== -1) {
          flushPlain();
          const k = `${keyPrefix}-s-${tokIdx++}`;
          out.push(
            <del key={k} className="opacity-70">
              {renderInline(text.slice(i + 2, end), k, depth + 1)}
            </del>,
          );
          i = end + 2;
          continue;
        }
      }
    }

    // 9. Italic *...* or _..._
    if (text[i] === '*' || (text[i] === '_' && (i === 0 || !/[a-zA-Z0-9]/.test(text[i - 1])))) {
      const marker = text[i];
      const nextCh = text[i + 1] ?? '';
      if (nextCh && !/\s/.test(nextCh) && nextCh !== marker) {
        const end = findClosingInline(text, i + 1, marker);
        if (end !== -1) {
          flushPlain();
          const k = `${keyPrefix}-i-${tokIdx++}`;
          out.push(
            <em key={k} className="italic">
              {renderInline(text.slice(i + 1, end), k, depth + 1)}
            </em>,
          );
          i = end + 1;
          continue;
        }
      }
    }

    // 10. Markdown link [label](https://...)
    if (text[i] === '[') {
      const linkMatch = text.slice(i).match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/);
      if (linkMatch) {
        flushPlain();
        const k = `${keyPrefix}-a-${tokIdx++}`;
        out.push(
          <a
            key={k}
            href={linkMatch[2]}
            target="_blank"
            rel="noopener noreferrer"
            className="underline underline-offset-2 hover:opacity-80"
            style={{ color: 'var(--td-blue)' }}
          >
            {renderInline(linkMatch[1], k, depth + 1)}
          </a>,
        );
        i += linkMatch[0].length;
        continue;
      }
    }

    plain += text[i];
    i += 1;
  }

  flushPlain();
  return out;
}

const CODE_KEYWORDS = new Set([
  'const', 'let', 'var', 'function', 'return', 'if', 'else', 'elif', 'for', 'while', 'do',
  'switch', 'case', 'break', 'continue', 'default', 'import', 'from', 'export', 'as',
  'class', 'interface', 'type', 'extends', 'implements', 'struct', 'enum', 'impl', 'trait',
  'fn', 'pub', 'mut', 'use', 'mod', 'crate', 'self', 'super', 'async', 'await', 'yield',
  'try', 'catch', 'except', 'finally', 'raise', 'throw', 'new', 'delete', 'typeof',
  'def', 'lambda', 'pass', 'with', 'in', 'not', 'and', 'or', 'is', 'match', 'where',
  'true', 'false', 'True', 'False', 'None', 'null', 'undefined', 'nullptr',
  'int', 'float', 'double', 'char', 'void', 'bool', 'auto', 'static', 'inline',
  'template', 'typename', 'namespace', 'using', 'sizeof', 'SELECT', 'FROM', 'WHERE',
  'INSERT', 'UPDATE', 'DELETE', 'JOIN', 'GROUP', 'ORDER', 'BY', 'LIMIT',
]);

function highlightCode(code: string, lang: string): React.ReactNode[] {
  const normalizedLang = (lang || '').toLowerCase();
  const hashComment = !['c', 'cpp', 'c++', 'rs', 'rust', 'js', 'ts', 'tsx', 'jsx', 'java', 'go', 'css', 'json', 'sql'].includes(normalizedLang);
  const slashComment = !['py', 'python', 'sh', 'bash', 'zsh', 'yaml', 'yml', 'toml'].includes(normalizedLang);

  const tokenRe = /\/\*[\s\S]*?\*\/|\/\/[^\n]*|#[^\n]*|--[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b(?=\s*\()|\b[A-Z][A-Za-z0-9_]{2,}\b|\b[A-Za-z_][A-Za-z0-9_]*\b/g;

  const nodes: React.ReactNode[] = [];
  let last = 0;
  let k = 0;
  let m: RegExpExecArray | null;

  while ((m = tokenRe.exec(code)) !== null) {
    if (m.index > last) {
      nodes.push(code.slice(last, m.index));
    }
    const tok = m[0];
    let color: string | null = null;

    if (
      (tok.startsWith('/*') || (slashComment && tok.startsWith('//'))) ||
      (hashComment && tok.startsWith('#')) ||
      (normalizedLang === 'sql' && tok.startsWith('--'))
    ) {
      color = 'var(--td-syn-com)';
    } else if (tok.startsWith('"') || tok.startsWith("'") || tok.startsWith('`')) {
      color = 'var(--td-syn-str)';
    } else if (/^(?:0x|\d)/.test(tok)) {
      color = 'var(--td-syn-num)';
    } else if (CODE_KEYWORDS.has(tok)) {
      color = 'var(--td-syn-kw)';
    } else if (/^[A-Z]/.test(tok) && !/^[A-Z0-9_]+$/.test(tok)) {
      color = 'var(--td-syn-type)';
    } else {
      const afterIdx = m.index + tok.length;
      if (code.slice(afterIdx).match(/^\s*\(/)) {
        color = 'var(--td-syn-fn)';
      }
    }

    if (color) {
      nodes.push(
        <span key={k++} style={{ color }}>
          {tok}
        </span>,
      );
    } else {
      nodes.push(tok);
    }
    last = tokenRe.lastIndex;
  }

  if (last < code.length) {
    nodes.push(code.slice(last));
  }
  return nodes;
}

const CodeBlock = React.memo(function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const lineCount = useMemo(() => (code ? code.split('\n').length : 0), [code]);
  const highlighted = useMemo(() => highlightCode(code, lang), [code, lang]);

  const handleCopy = () => {
    void navigator.clipboard?.writeText(code).catch(() => {});
    setCopied(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      setCopied(false);
    }, 1600);
  };

  return (
    <div
      className="my-3.5 rounded-2xl overflow-hidden"
      style={{
        background: 'var(--td-code-bg)',
        border: '1px solid var(--td-border)',
      }}
    >
      <div
        className="px-4 py-2 flex items-center justify-between text-[11px]"
        style={{
          borderBottom: '1px solid var(--td-border)',
          background: 'var(--td-surface-2)',
          color: 'var(--td-ink-3)',
        }}
      >
        <div className="flex items-center gap-2">
          <span className="font-mono-num uppercase tracking-wider text-[10px] font-medium">
            {lang || 'code'}
          </span>
          {lineCount > 1 && (
            <span className="font-mono-num text-[10px] opacity-65">{lineCount} lines</span>
          )}
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md transition-colors cursor-pointer hover:opacity-90"
          style={{ color: copied ? 'var(--td-green)' : 'var(--td-ink-2)' }}
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre
        className="p-4 overflow-x-auto text-[12.5px] leading-[1.6] font-mono-num"
        style={{ color: 'var(--td-ink)' }}
      >
        <code>{highlighted}</code>
      </pre>
    </div>
  );
});

function splitTableRow(row: string): string[] {
  const trimmed = row.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells: string[] = [];
  let cur = '';
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === '\\' && trimmed[i + 1] === '|') {
      cur += '|';
      i += 1;
      continue;
    }
    if (trimmed[i] === '|') {
      cells.push(cur.trim());
      cur = '';
      continue;
    }
    cur += trimmed[i];
  }
  cells.push(cur.trim());
  return cells;
}

function parseAlignments(sepLine: string): Array<'left' | 'center' | 'right'> {
  return splitTableRow(sepLine).map((cell) => {
    const c = cell.trim();
    const left = c.startsWith(':');
    const right = c.endsWith(':');
    if (left && right) return 'center';
    if (right) return 'right';
    return 'left';
  });
}

interface ListEntry {
  indent: number;
  ordered: boolean;
  body: string;
}

function renderListNode(
  entries: ListEntry[],
  startIdx: number,
  baseIndent: number,
  ordered: boolean,
  keyPrefix: string,
): [React.ReactNode, number] {
  const items: React.ReactNode[] = [];
  let idx = startIdx;

  while (idx < entries.length) {
    const entry = entries[idx];
    if (entry.indent < baseIndent) break;
    if (entry.indent === baseIndent && entry.ordered !== ordered) break;

    if (entry.indent > baseIndent) {
      const [nestedNode, nextIdx] = renderListNode(
        entries,
        idx,
        entry.indent,
        entry.ordered,
        `${keyPrefix}-sub-${idx}`,
      );
      if (items.length > 0) {
        const last = items.pop();
        items.push(
          <li key={`${keyPrefix}-li-${idx - 1}`} className="leading-[1.65]">
            {last}
            {nestedNode}
          </li>,
        );
      } else {
        items.push(
          <li key={`${keyPrefix}-li-${idx}`} className="leading-[1.65] list-none">
            {nestedNode}
          </li>,
        );
      }
      idx = nextIdx;
      continue;
    }

    const taskMatch = entry.body.match(/^\[([ xX])\]\s+([\s\S]*)$/);
    const contentNode = taskMatch ? (
      <span className="inline-flex items-baseline gap-2">
        <span
          className="inline-flex items-center justify-center w-3.5 h-3.5 rounded-[4px] text-[9px] font-bold shrink-0 translate-y-[1px]"
          style={{
            background: taskMatch[1].toLowerCase() === 'x' ? 'var(--td-accent)' : 'var(--td-surface-2)',
            color: taskMatch[1].toLowerCase() === 'x' ? 'var(--td-cta-ink)' : 'transparent',
            border: '1px solid var(--td-border-strong)',
          }}
        >
          ✓
        </span>
        <span>{renderInline(taskMatch[2], `${keyPrefix}-li-${idx}`)}</span>
      </span>
    ) : (
      renderInline(entry.body, `${keyPrefix}-li-${idx}`)
    );

    const itemIdx = idx;
    idx += 1;

    // Peek if the next entries are nested children of this item
    if (idx < entries.length && entries[idx].indent > baseIndent) {
      const childIndent = entries[idx].indent;
      const childOrdered = entries[idx].ordered;
      const [nestedNode, nextIdx] = renderListNode(
        entries,
        idx,
        childIndent,
        childOrdered,
        `${keyPrefix}-sub-${itemIdx}`,
      );
      items.push(
        <li key={`${keyPrefix}-li-${itemIdx}`} className="leading-[1.65]">
          {contentNode}
          {nestedNode}
        </li>,
      );
      idx = nextIdx;
    } else {
      items.push(
        <li key={`${keyPrefix}-li-${itemIdx}`} className="leading-[1.65]">
          {contentNode}
        </li>,
      );
    }
  }

  const Tag = ordered ? 'ol' : 'ul';
  const cls = ordered ? 'my-2 pl-5 list-decimal space-y-1' : 'my-2 pl-5 list-disc space-y-1';
  return [
    <Tag key={`${keyPrefix}-list-${startIdx}`} className={cls}>
      {items}
    </Tag>,
    idx,
  ];
}

function renderProseBlock(block: string, blockKey: string): React.ReactNode[] {
  const lines = block.split('\n');
  const elements: React.ReactNode[] = [];
  let idx = 0;

  while (idx < lines.length) {
    const line = lines[idx];
    const trimmed = line.trim();

    if (!trimmed) {
      idx += 1;
      continue;
    }

    // Headings h1..h6
    const hMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (hMatch) {
      const level = hMatch[1].length;
      const cls =
        level === 1
          ? 'text-[19px] font-semibold font-display mt-5 mb-2.5 pb-1.5 border-b'
          : level === 2
            ? 'text-[16.5px] font-semibold font-display mt-4 mb-2'
            : level === 3
              ? 'text-[15px] font-semibold mt-3.5 mb-1.5'
              : level === 4
                ? 'text-[14px] font-semibold mt-3 mb-1'
                : 'text-[13px] font-semibold uppercase tracking-wide mt-2.5 mb-1 opacity-85';
      elements.push(
        <div
          key={`${blockKey}-h-${idx}`}
          className={cls}
          style={{
            color: 'var(--td-ink)',
            ...(level === 1 ? { borderColor: 'var(--td-border)' } : {}),
          }}
        >
          {renderInline(hMatch[2], `${blockKey}-h-${idx}`)}
        </div>,
      );
      idx += 1;
      continue;
    }

    // Horizontal rule
    if (/^[-*_]{3,}$/.test(trimmed)) {
      elements.push(
        <hr key={`${blockKey}-hr-${idx}`} className="my-4" style={{ borderColor: 'var(--td-border)' }} />,
      );
      idx += 1;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('>')) {
      const startIdx = idx;
      const quoteLines: string[] = [];
      while (idx < lines.length && (lines[idx].trim().startsWith('>') || (lines[idx].trim() !== '' && quoteLines.length > 0 && !/^(#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|[-*_]{3,}$)/.test(lines[idx].trim())))) {
        if (lines[idx].trim().startsWith('>')) {
          quoteLines.push(lines[idx].trim().replace(/^>\s?/, ''));
        } else {
          break;
        }
        idx += 1;
      }
      elements.push(
        <blockquote
          key={`${blockKey}-q-${startIdx}`}
          className="my-3 pl-3.5 py-1 text-[13.5px] leading-relaxed rounded-r-xl"
          style={{
            borderLeft: '2.5px solid var(--td-accent)',
            background: 'var(--td-surface-2)',
            color: 'var(--td-ink-2)',
            paddingRight: '0.75rem',
          }}
        >
          {renderProseBlock(quoteLines.join('\n'), `${blockKey}-q-${startIdx}`)}
        </blockquote>,
      );
      continue;
    }

    // Markdown table
    if (
      trimmed.includes('|') &&
      idx + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[idx + 1])
    ) {
      const startIdx = idx;
      const headers = splitTableRow(line);
      const alignments = parseAlignments(lines[idx + 1]);
      idx += 2;
      const rows: string[][] = [];
      while (idx < lines.length && lines[idx].includes('|') && lines[idx].trim() !== '') {
        rows.push(splitTableRow(lines[idx]));
        idx += 1;
      }
      elements.push(
        <div
          key={`${blockKey}-tbl-${startIdx}`}
          className="my-3.5 overflow-x-auto rounded-xl"
          style={{ border: '1px solid var(--td-border)', background: 'var(--td-surface)' }}
        >
          <table className="w-full text-[12.5px] border-collapse">
            <thead>
              <tr style={{ background: 'var(--td-surface-2)', borderBottom: '1px solid var(--td-border)' }}>
                {headers.map((h, hi) => (
                  <th
                    key={hi}
                    className="px-3.5 py-2 font-semibold whitespace-nowrap"
                    style={{ color: 'var(--td-ink)', textAlign: alignments[hi] ?? 'left' }}
                  >
                    {renderInline(h, `${blockKey}-th-${startIdx}-${hi}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, ri) => (
                <tr
                  key={ri}
                  className="transition-colors"
                  style={{
                    borderBottom: ri < rows.length - 1 ? '1px solid var(--td-border)' : 'none',
                    background: ri % 2 === 1 ? 'var(--td-highlight)' : 'transparent',
                  }}
                >
                  {headers.map((_, ci) => (
                    <td
                      key={ci}
                      className="px-3.5 py-2 align-top"
                      style={{ color: 'var(--td-ink-2)', textAlign: alignments[ci] ?? 'left' }}
                    >
                      {renderInline(row[ci] ?? '', `${blockKey}-td-${startIdx}-${ri}-${ci}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Lists (unordered & ordered with indentation nesting)
    const listLineMatch = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
    if (listLineMatch) {
      const startIdx = idx;
      const entries: ListEntry[] = [];
      while (idx < lines.length) {
        const lm = lines[idx].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
        if (lm) {
          entries.push({
            indent: lm[1].replace(/\t/g, '  ').length,
            ordered: /^\d+[.)]$/.test(lm[2]),
            body: lm[3],
          });
          idx += 1;
          continue;
        }
        // Allow wrapped continuation line indented >= 2 spaces within a list item
        if (
          entries.length > 0 &&
          /^\s{2,}\S/.test(lines[idx]) &&
          !/^(#{1,6}\s+|>\s?|[-*_]{3,}$)/.test(lines[idx].trim())
        ) {
          entries[entries.length - 1].body += `\n${lines[idx].trim()}`;
          idx += 1;
          continue;
        }
        break;
      }
      const [listNode] = renderListNode(
        entries,
        0,
        entries[0].indent,
        entries[0].ordered,
        `${blockKey}-lst-${startIdx}`,
      );
      elements.push(listNode);
      continue;
    }

    // Regular paragraph
    const startIdx = idx;
    const paraLines: string[] = [line];
    idx += 1;
    while (
      idx < lines.length &&
      lines[idx].trim() !== '' &&
      !/^(\s*)(#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?|[-*_]{3,}$)/.test(lines[idx]) &&
      !(
        lines[idx].includes('|') &&
        idx + 1 < lines.length &&
        /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[idx + 1])
      )
    ) {
      paraLines.push(lines[idx]);
      idx += 1;
    }
    elements.push(
      <p key={`${blockKey}-p-${startIdx}`} className="my-2 leading-[1.72] whitespace-pre-wrap break-words">
        {renderInline(paraLines.join('\n'), `${blockKey}-p-${startIdx}`)}
      </p>,
    );
  }

  return elements;
}

type Segment =
  | { kind: 'text'; body: string }
  | { kind: 'code'; lang: string; body: string }
  | { kind: 'math'; body: string };

function segmentBlocks(content: string): Segment[] {
  const lines = content.split('\n');
  const out: Segment[] = [];
  let proseBuf: string[] = [];

  const flushProse = () => {
    if (proseBuf.length > 0) {
      const body = proseBuf.join('\n');
      if (body.trim()) {
        out.push({ kind: 'text', body });
      }
      proseBuf = [];
    }
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // 1. Fenced code block ```lang or ~~~lang
    const fenceMatch = line.match(/^\s{0,3}(```+|~~~+)\s*([a-zA-Z0-9_+#.-]*)\s*$/);
    if (fenceMatch) {
      flushProse();
      const fence = fenceMatch[1];
      const fenceChar = fence[0];
      const fenceLen = fence.length;
      const lang = fenceMatch[2] || 'code';
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length) {
        const closeMatch = lines[i].match(/^\s{0,3}(`{3,}|~{3,})\s*$/);
        if (closeMatch && closeMatch[1][0] === fenceChar && closeMatch[1].length >= fenceLen) {
          i += 1;
          break;
        }
        codeLines.push(lines[i]);
        i += 1;
      }
      out.push({ kind: 'code', lang, body: codeLines.join('\n') });
      continue;
    }

    // 2. Single-line display math: $$ ... $$ or \[ ... \]
    if (trimmed.startsWith('$$') && trimmed.endsWith('$$') && trimmed.length > 4) {
      flushProse();
      out.push({ kind: 'math', body: trimmed.slice(2, -2) });
      i += 1;
      continue;
    }
    if (trimmed.startsWith('\\[') && trimmed.endsWith('\\]') && trimmed.length > 4) {
      flushProse();
      out.push({ kind: 'math', body: trimmed.slice(2, -2) });
      i += 1;
      continue;
    }

    // 3. Multi-line display math: $$ or \[
    if (trimmed === '$$' || trimmed === '\\[') {
      const closeTok = trimmed === '$$' ? '$$' : '\\]';
      const mathLines: string[] = [];
      let foundClose = false;
      let j = i + 1;
      while (j < lines.length) {
        if (lines[j].trim() === closeTok) {
          foundClose = true;
          j += 1;
          break;
        }
        mathLines.push(lines[j]);
        j += 1;
      }
      if (foundClose) {
        flushProse();
        out.push({ kind: 'math', body: mathLines.join('\n') });
        i = j;
        continue;
      }
    }

    proseBuf.push(line);
    i += 1;
  }

  flushProse();
  return out;
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = React.memo(
  ({ content, streaming = false, muted = false }) => {
    const segments = useMemo(() => segmentBlocks(content), [content]);

    if (segments.length === 0 && streaming) {
      return (
        <div className="py-1 flex items-center gap-1.5 text-sm" style={{ color: 'var(--td-ink-3)' }}>
          <span className="inline-block w-1.5 h-4 rounded-full td-stream-cursor" style={{ background: 'var(--td-accent)' }} />
        </div>
      );
    }

    return (
      <div className={muted ? 'td-markdown td-markdown-muted' : 'td-markdown'}>
        {segments.map((seg, i) => {
          if (seg.kind === 'code') {
            return <CodeBlock key={`code-${i}`} lang={seg.lang} code={seg.body} />;
          }
          if (seg.kind === 'math') {
            return <DisplayMath key={`math-${i}`} expr={seg.body} />;
          }
          return <React.Fragment key={`prose-${i}`}>{renderProseBlock(seg.body, `p${i}`)}</React.Fragment>;
        })}
        {streaming && (
          <span
            className="inline-block w-1.5 h-4 ml-1 align-middle rounded-full td-stream-cursor"
            style={{ background: 'var(--td-accent)' }}
          />
        )}
      </div>
    );
  },
);
MarkdownRenderer.displayName = 'MarkdownRenderer';
