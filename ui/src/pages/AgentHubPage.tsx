import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy, GitBranch, Layers, Play, RefreshCw, Send, Server, Users } from 'lucide-react';
import { studioApi } from '../api/client';
import { useStudioState } from '../context/TelemetryContext';
import type {
  ActiveRequestTelemetry,
  AgentConfigsResponse,
  AgentProbeResult,
  OpenAiModelEntry,
  TelemetrySnapshot,
} from '../types/api';

interface AgentHubPageProps {
  telemetry: TelemetrySnapshot | null;
}

function CopySnippetCard({ title, badge, code }: { title: string; badge: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  return (
    <div className="td-card overflow-hidden flex flex-col">
      <div
        className="px-4 py-3 flex items-center justify-between"
        style={{ borderBottom: '1px solid var(--td-border)', background: 'var(--td-surface-2)' }}
      >
        <div className="flex items-center gap-2">
          <span className="text-[12.5px] font-semibold" style={{ color: 'var(--td-ink)' }}>{title}</span>
          <span
            className="px-2 py-0.5 rounded-full font-mono-num text-[10px]"
            style={{ background: 'var(--td-surface)', border: '1px solid var(--td-border)', color: 'var(--td-ink-3)' }}
          >
            {badge}
          </span>
        </div>
        <button
          type="button"
          onClick={() => {
            void navigator.clipboard?.writeText(code).catch(() => {});
            setCopied(true);
            if (timerRef.current !== null) window.clearTimeout(timerRef.current);
            timerRef.current = window.setTimeout(() => {
              timerRef.current = null;
              setCopied(false);
            }, 1500);
          }}
          className="text-xs inline-flex items-center gap-1 cursor-pointer transition-opacity hover:opacity-80"
          style={{ color: copied ? 'var(--td-green)' : 'var(--td-ink-2)' }}
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre
        className="p-4 text-[11.5px] leading-relaxed font-mono-num overflow-x-auto flex-1"
        style={{ background: 'var(--td-code-bg)', color: 'var(--td-ink-2)' }}
      >
        {code}
      </pre>
    </div>
  );
}

export const AgentHubPage: React.FC<AgentHubPageProps> = ({ telemetry }) => {
  const { studio } = useStudioState();
  const [configs, setConfigs] = useState<AgentConfigsResponse | null>(null);
  const [claudeOs, setClaudeOs] = useState<'linux' | 'windows'>('linux');

  const [liveModels, setLiveModels] = useState<OpenAiModelEntry[]>([]);
  const [modelsLatencyMs, setModelsLatencyMs] = useState<number | null>(null);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);

  const [probePrompt, setProbePrompt] = useState('Reply with OK and 1 short sentence.');
  const [probeRunning, setProbeRunning] = useState(false);
  const [probeResults, setProbeResults] = useState<AgentProbeResult[]>([]);

  const fetchLiveModels = useCallback(async (signal?: AbortSignal) => {
    setModelsLoading(true);
    setModelsError(null);
    const t0 = performance.now();
    try {
      const res = await studioApi.getOpenAiModels({ signal, timeoutMs: 5000 });
      setLiveModels(Array.isArray(res.data) ? res.data : []);
      setModelsLatencyMs(Number((performance.now() - t0).toFixed(1)));
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') return;
      setModelsError(err instanceof Error ? err.message : 'Unable to reach /v1/models');
      setLiveModels([]);
      setModelsLatencyMs(null);
    } finally {
      setModelsLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void studioApi.getAgentConfigs({ signal: controller.signal }).then(setConfigs).catch(() => {});
    void fetchLiveModels(controller.signal);
    return () => controller.abort();
  }, [fetchLiveModels]);

  const swarm = telemetry?.swarm;
  const prefix = telemetry?.prefix_cache;
  const tps = telemetry?.tps;
  const maxPrefixSlots = prefix?.max_slots ?? 16;
  const usedPrefixSlots = prefix?.slots_used ?? 0;

  const runCfg = studio?.running_settings as Record<string, unknown> | undefined;
  const maxParallelSlots = Math.max(
    1,
    Number(
      swarm?.max_slots ??
        swarm?.n_parallel ??
        runCfg?.n_parallel ??
        studio?.settings?.n_parallel ??
        1,
    ),
  );

  const activeReqEntries = useMemo<ActiveRequestTelemetry[]>(() => {
    const raw = tps?.active_requests;
    if (Array.isArray(raw)) return raw;
    if (raw && typeof raw === 'object') {
      return Object.entries(raw).map(([reqId, rec]) => ({ req_id: reqId, ...rec }));
    }
    if (Array.isArray(swarm?.active_req_ids) && swarm.active_req_ids.length > 0) {
      return swarm.active_req_ids.map((reqId, idx) => ({ req_id: reqId, slot: idx }));
    }
    if (tps?.active_request_id) {
      return [{ req_id: tps.active_request_id, slot: 0, decode_tps: tps.live_decode_tps }];
    }
    return [];
  }, [swarm?.active_req_ids, tps?.active_request_id, tps?.active_requests, tps?.live_decode_tps]);

  const activeHttpCount = Math.max(
    swarm?.active_http_requests ?? 0,
    typeof tps?.active_requests === 'number' ? tps.active_requests : activeReqEntries.length,
  );
  const activeParallelSlots = Math.min(
    maxParallelSlots,
    Math.max(0, swarm?.active_slots ?? (tps?.is_generating ? Math.max(1, activeReqEntries.length) : 0)),
  );
  const queuedByPriority = swarm?.queued_by_priority ?? {};
  const p0Queued = Number(queuedByPriority.P0 ?? queuedByPriority['0'] ?? 0);
  const p1Queued = Number(queuedByPriority.P1 ?? queuedByPriority['1'] ?? 0);
  const p2Queued = Number(queuedByPriority.P2 ?? queuedByPriority['2'] ?? 0);

  const probeModelId = liveModels[0]?.id || studio?.active_model.id || 'tendou-local';
  const burstCount = Math.min(4, Math.max(2, maxParallelSlots));

  const runLiveProbes = async (count: number) => {
    if (probeRunning) return;
    setProbeRunning(true);
    try {
      const tasks = Array.from({ length: count }, (_, i) =>
        studioApi.probeAgentCompletion(
          {
            model: probeModelId,
            prompt: probePrompt.trim() || 'Reply with OK and 1 short sentence.',
            max_tokens: 24,
            session_id: count > 1 ? `agent-hub-burst-${i + 1}` : 'agent-hub-single',
          },
          { timeoutMs: 60000 },
        ),
      );
      const settled = await Promise.all(tasks);
      setProbeResults((prev) => [...settled, ...prev].slice(0, 8));
    } finally {
      setProbeRunning(false);
    }
  };

  return (
    <div className="p-7 space-y-6 max-w-[1440px] mx-auto">
      <div>
        <h1 className="text-[24px] font-semibold font-display tracking-tight" style={{ color: 'var(--td-ink)' }}>
          Agents &amp; PrefixCache Swarm
        </h1>
        <p className="text-[13px] mt-0.5" style={{ color: 'var(--td-ink-3)' }}>
          Live multi-slot continuous batching telemetry, real <code className="font-mono-num">/v1/models</code> endpoint checks, and coding agent snippets.
        </p>
      </div>

      {/* Live Swarm Queue, Parallel Slots & PrefixCache */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 td-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold font-display flex items-center gap-2" style={{ color: 'var(--td-ink)' }}>
              <Users className="w-4 h-4" style={{ color: 'var(--td-accent)' }} /> Priority Engine Gate
            </h2>
            <span className="font-mono-num text-xs" style={{ color: 'var(--td-ink-3)' }}>
              Slots {activeParallelSlots}/{maxParallelSlots} · Queue {swarm?.queue_depth ?? 0}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2.5 text-xs font-mono-num">
            <div className="td-card-subtle p-3">
              <div className="text-[10px]" style={{ color: 'var(--td-ink-3)' }}>Active Req</div>
              <div className="text-[18px] font-semibold mt-0.5" style={{ color: 'var(--td-ink)' }}>
                {activeHttpCount}
              </div>
            </div>
            <div className="td-card-subtle p-3">
              <div className="text-[10px]" style={{ color: 'var(--td-ink-3)' }}>Parallel Slots</div>
              <div className="text-[18px] font-semibold mt-0.5" style={{ color: 'var(--td-blue)' }}>
                {activeParallelSlots}/{maxParallelSlots}
              </div>
            </div>
            <div className="td-card-subtle p-3">
              <div className="text-[10px]" style={{ color: 'var(--td-ink-3)' }}>Session</div>
              <div className="text-[11px] font-medium mt-1.5 truncate" style={{ color: 'var(--td-accent)' }}>
                {swarm?.active_session_id ?? 'Idle'}
              </div>
            </div>
          </div>

          {/* Live n_parallel slot occupancy */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]" style={{ color: 'var(--td-ink-3)' }}>
              <span>Live Engine Slots ({maxParallelSlots} configured)</span>
              {activeReqEntries.length > 0 && (
                <span className="font-mono-num" style={{ color: 'var(--td-accent)' }}>
                  {activeReqEntries.length} running
                </span>
              )}
            </div>
            <div className="grid grid-cols-4 gap-2">
              {Array.from({ length: maxParallelSlots }).map((_, idx) => {
                const slotEntry =
                  activeReqEntries.find((r) => r.slot === idx) ??
                  (idx < activeReqEntries.length ? activeReqEntries[idx] : undefined);
                const busy = Boolean(slotEntry) || idx < activeParallelSlots;
                const slotTpsMap = tps?.per_slot_decode_tps ?? tps?.slot_decode_tps;
                const slotTps =
                  slotEntry?.decode_tps ??
                  (slotTpsMap
                    ? (slotEntry?.req_id ? slotTpsMap[slotEntry.req_id] : undefined) ??
                      slotTpsMap[String(idx)]
                    : undefined);
                return (
                  <div
                    key={idx}
                    className="px-2 py-1.5 rounded-xl font-mono-num text-[10px] flex flex-col justify-center"
                    style={{
                      background: busy ? 'var(--td-accent-soft)' : 'var(--td-surface-2)',
                      border: `1px solid ${busy ? 'var(--td-accent)' : 'var(--td-border)'}`,
                      color: busy ? 'var(--td-accent)' : 'var(--td-ink-3)',
                    }}
                    title={slotEntry?.req_id ? `req_id: ${slotEntry.req_id}` : `Slot ${idx}`}
                  >
                    <div className="flex items-center justify-between">
                      <span>S{idx}</span>
                      <span className="text-[8.5px] uppercase">{busy ? 'RUN' : 'IDLE'}</span>
                    </div>
                    <div className="text-[9px] truncate mt-0.5" style={{ color: busy ? 'var(--td-ink)' : 'var(--td-ink-3)' }}>
                      {slotTps && slotTps > 0
                        ? `${slotTps.toFixed(1)} t/s`
                        : slotEntry?.req_id
                          ? slotEntry.req_id.slice(0, 8)
                          : '—'}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Live Priority Lanes from gate.debug_state() */}
          <div className="grid grid-cols-3 gap-2 text-[11px] font-mono-num">
            {[
              { lane: 'P0 Fast-Lane', count: p0Queued },
              { lane: 'P1 Warm Affinity', count: p1Queued },
              { lane: 'P2 Aged Guard', count: p2Queued },
            ].map((item) => (
              <div key={item.lane} className="td-card-subtle px-2.5 py-2 flex items-center justify-between gap-1">
                <span className="truncate text-[10.5px]" style={{ color: 'var(--td-ink-2)' }}>{item.lane}</span>
                <span
                  className="font-semibold"
                  style={{ color: item.count > 0 ? 'var(--td-accent)' : 'var(--td-ink-3)' }}
                >
                  {item.count}
                </span>
              </div>
            ))}
          </div>

          {(swarm?.waiters?.length ?? 0) > 0 && (
            <div className="text-[11px] font-mono-num" style={{ color: 'var(--td-ink-3)' }}>
              Waiters: {swarm!.waiters.slice(0, 3).map((w, idx) => String(w.session_id || w.req_id || `#${idx + 1}`)).join(', ')}
              {swarm!.waiters.length > 3 ? ` (+${swarm!.waiters.length - 3})` : ''}
            </div>
          )}
        </div>

        <div className="lg:col-span-7 td-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold font-display flex items-center gap-2" style={{ color: 'var(--td-ink)' }}>
              <GitBranch className="w-4 h-4" style={{ color: 'var(--td-accent)' }} /> {maxPrefixSlots}-Slot PrefixCache KV Tree
            </h2>
            <span className="font-mono-num text-xs" style={{ color: 'var(--td-ink-2)' }}>
              Hit {(prefix?.hit_rate_pct ?? 0).toFixed(1)}% · {usedPrefixSlots}/{maxPrefixSlots}
            </span>
          </div>

          <div className="grid grid-cols-8 gap-2">
            {Array.from({ length: maxPrefixSlots }).map((_, idx) => {
              const isRoot = idx === 0 && usedPrefixSlots > 0;
              const isUsed = idx < usedPrefixSlots;
              return (
                <div
                  key={idx}
                  className="h-11 rounded-xl flex flex-col items-center justify-center font-mono-num text-[10px]"
                  style={{
                    background: isRoot
                      ? 'var(--td-accent-soft)'
                      : isUsed
                        ? 'var(--td-blue-soft)'
                        : 'var(--td-surface-2)',
                    border: `1px solid ${isRoot ? 'var(--td-accent)' : 'var(--td-border)'}`,
                    color: isRoot ? 'var(--td-accent)' : isUsed ? 'var(--td-blue)' : 'var(--td-ink-3)',
                  }}
                >
                  <span>S{idx}</span>
                  <span className="text-[8px] uppercase">{isRoot ? 'ROOT' : isUsed ? 'HOT' : 'FREE'}</span>
                </div>
              );
            })}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono-num">
            {[
              { k: 'Root Anchor', v: prefix?.fork_counts.root_anchor ?? 0 },
              { k: 'Turn Fork', v: prefix?.fork_counts.turn_boundary ?? 0 },
              { k: 'Exact Hit', v: prefix?.fork_counts.exact ?? 0 },
              { k: 'Cold Prefill', v: prefix?.fork_counts.cold ?? 0 },
            ].map((item) => (
              <div key={item.k} className="td-card-subtle px-3 py-2 flex justify-between items-center">
                <span className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>{item.k}</span>
                <span className="font-semibold" style={{ color: 'var(--td-ink)' }}>{item.v}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Live /v1/models & Real Agent Request Triggers */}
      <div className="td-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4" style={{ color: 'var(--td-accent)' }} />
            <h2 className="text-[14px] font-semibold font-display" style={{ color: 'var(--td-ink)' }}>
              Live <code className="font-mono-num text-[13px]">/v1/models</code> &amp; Request Triggers
            </h2>
            {modelsLatencyMs !== null && (
              <span
                className="px-2 py-0.5 rounded-full text-[10px] font-mono-num"
                style={{ background: 'var(--td-green-soft, var(--td-surface-2))', color: 'var(--td-green)', border: '1px solid var(--td-border)' }}
              >
                200 OK · {modelsLatencyMs} ms
              </span>
            )}
          </div>
          <button
            type="button"
            disabled={modelsLoading}
            onClick={() => void fetchLiveModels()}
            className="td-btn-secondary px-3 py-1.5 rounded-full text-xs inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${modelsLoading ? 'animate-spin' : ''}`} />
            Refresh /v1/models
          </button>
        </div>

        {modelsError ? (
          <div
            className="px-3.5 py-2.5 rounded-xl text-xs font-mono-num"
            style={{ background: 'var(--td-red-soft)', color: 'var(--td-red)', border: '1px solid var(--td-border)' }}
          >
            /v1/models unavailable: {modelsError}
          </div>
        ) : (
          <div className="flex flex-wrap gap-2">
            {liveModels.length === 0 ? (
              <span className="text-xs font-mono-num" style={{ color: 'var(--td-ink-3)' }}>
                No models advertised by /v1/models (engine status: {studio?.status ?? 'unknown'})
              </span>
            ) : (
              liveModels.map((m) => (
                <div
                  key={m.id}
                  className="td-card-subtle px-3 py-1.5 text-xs font-mono-num inline-flex items-center gap-2"
                >
                  <span className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--td-green)' }} />
                  <span style={{ color: 'var(--td-ink)' }}>{m.id}</span>
                  {m.owned_by && <span style={{ color: 'var(--td-ink-3)' }}>({m.owned_by})</span>}
                </div>
              ))
            )}
          </div>
        )}

        <div className="flex flex-col md:flex-row gap-2.5 pt-1">
          <input
            type="text"
            value={probePrompt}
            onChange={(e) => setProbePrompt(e.target.value)}
            placeholder="Live probe prompt sent to /v1/chat/completions…"
            className="flex-1 rounded-xl px-3.5 py-2 text-xs font-mono-num focus:outline-none"
            style={{
              background: 'var(--td-surface-2)',
              border: '1px solid var(--td-border)',
              color: 'var(--td-ink)',
            }}
          />
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={probeRunning}
              onClick={() => void runLiveProbes(1)}
              className="td-btn-primary px-3.5 py-2 rounded-xl text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Send className="w-3.5 h-3.5" />
              {probeRunning ? 'Running…' : 'Send Live Request'}
            </button>
            <button
              type="button"
              disabled={probeRunning}
              onClick={() => void runLiveProbes(burstCount)}
              className="td-btn-secondary px-3.5 py-2 rounded-xl text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              title={`Dispatch ${burstCount} concurrent requests to test Priority Gate & Parallel Slots`}
            >
              <Play className="w-3.5 h-3.5" />
              Parallel Burst (×{burstCount})
            </button>
          </div>
        </div>

        {probeResults.length > 0 && (
          <div className="space-y-1.5 pt-1">
            {probeResults.map((res, idx) => (
              <div
                key={`${res.session_id}-${idx}`}
                className="td-card-subtle px-3.5 py-2 text-[11px] font-mono-num flex flex-wrap items-center justify-between gap-2"
              >
                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <span
                    className="px-1.5 py-0.5 rounded text-[9.5px] uppercase shrink-0"
                    style={{
                      background: res.ok ? 'var(--td-blue-soft)' : 'var(--td-red-soft)',
                      color: res.ok ? 'var(--td-green)' : 'var(--td-red)',
                    }}
                  >
                    {res.ok ? 'OK' : 'ERR'}
                  </span>
                  <span className="shrink-0" style={{ color: 'var(--td-accent)' }}>{res.session_id}</span>
                  <span className="truncate" style={{ color: 'var(--td-ink-2)' }}>
                    {res.ok ? res.content || '(empty response)' : res.error}
                  </span>
                </div>
                <div className="shrink-0" style={{ color: 'var(--td-ink-3)' }}>
                  {res.latency_ms.toFixed(0)} ms
                  {res.decode_tps ? ` · ${res.decode_tps.toFixed(1)} tok/s` : ''}
                  {res.completion_tokens > 0 ? ` · ${res.completion_tokens} tok` : ''}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Coding Agent Config Snippets */}
      {configs && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold font-display flex items-center gap-2" style={{ color: 'var(--td-ink)' }}>
              <Layers className="w-4 h-4" style={{ color: 'var(--td-accent)' }} /> Client Integration ({configs.base_url})
            </h2>
            <div
              className="inline-flex rounded-full p-0.5"
              style={{ background: 'var(--td-surface-2)', border: '1px solid var(--td-border)' }}
            >
              {(['linux', 'windows'] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setClaudeOs(k)}
                  className="px-3 py-1 rounded-full text-[11px] font-medium capitalize cursor-pointer transition-colors"
                  style={{
                    background: claudeOs === k ? 'var(--td-surface)' : 'transparent',
                    color: claudeOs === k ? 'var(--td-ink)' : 'var(--td-ink-3)',
                  }}
                >
                  {k}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <CopySnippetCard
              title="Claude Code (Anthropic /v1/messages)"
              badge={claudeOs.toUpperCase()}
              code={claudeOs === 'linux' ? configs.claude_code.linux : configs.claude_code.windows}
            />
            <CopySnippetCard
              title="OpenCode (opencode.json)"
              badge="OPENAI /v1"
              code={configs.opencode.content}
            />
            <CopySnippetCard
              title="Cline / Roo Code (VS Code Provider)"
              badge="JSON"
              code={JSON.stringify(configs.cline, null, 2)}
            />
            <CopySnippetCard
              title="Python OpenAI SDK & cURL"
              badge="SDK"
              code={`${configs.python}\n# cURL:\n${configs.curl}`}
            />
          </div>
        </div>
      )}
    </div>
  );
};
