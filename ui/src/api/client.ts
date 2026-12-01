import type {
  AgentConfigsResponse,
  AgentProbeResult,
  BenchmarkHistoryVersion,
  ChatConversation,
  ChatMessageRecord,
  ChatParams,
  ChatSummary,
  ConfigPreset,
  ConfigResponse,
  ExpertAtlasResponse,
  LocalModelEntry,
  OpenAiModelsResponse,
  QuickBenchmarkResult,
  SettingsSchemaResponse,
  StudioState,
} from '../types/api';

declare global {
  interface Window {
    __TENDOU_API_BASE__?: string;
    __TENDOU_UI_TOKEN__?: string;
  }
}

function resolveApiBase(): string {
  if (typeof window === 'undefined') return '';
  if (typeof window.__TENDOU_API_BASE__ === 'string' && window.__TENDOU_API_BASE__.trim()) {
    return window.__TENDOU_API_BASE__.trim().replace(/\/+$/, '');
  }
  const proto = window.location.protocol;
  const host = window.location.hostname;
  if (proto === 'tauri:' || proto === 'file:' || host === 'tauri.localhost') {
    return 'http://127.0.0.1:8000';
  }
  return '';
}

export function getApiBase(): string {
  return resolveApiBase();
}

export function getUiToken(): string | null {
  if (typeof window === 'undefined') return null;
  const tok = window.__TENDOU_UI_TOKEN__;
  return typeof tok === 'string' && tok.trim() ? tok.trim() : null;
}

export const API_BASE = resolveApiBase();

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

function formatErrorDetail(detail: unknown, fallback: string): string {
  if (typeof detail === 'string' && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (typeof item === 'string') return item;
        if (item && typeof item === 'object') {
          const rec = item as { loc?: unknown[]; msg?: unknown; message?: unknown };
          const loc = Array.isArray(rec.loc)
            ? rec.loc.filter((p) => p !== 'body').map(String).join('.')
            : '';
          const msg = typeof rec.msg === 'string' ? rec.msg : typeof rec.message === 'string' ? rec.message : '';
          if (loc && msg) return `${loc}: ${msg}`;
          if (msg) return msg;
        }
        return '';
      })
      .filter(Boolean);
    if (parts.length > 0) return parts.join('; ');
  }
  if (detail && typeof detail === 'object') {
    const msg = (detail as { message?: unknown }).message;
    if (typeof msg === 'string' && msg.trim()) return msg;
    try {
      return JSON.stringify(detail);
    } catch {
      return fallback;
    }
  }
  return fallback;
}

async function requestJson<T>(path: string, init?: RequestInit & RequestOptions): Promise<T> {
  const { timeoutMs, headers: initHeaders, signal: callerSignal, ...restInit } = init ?? {};
  const headers = new Headers(initHeaders);
  // Only set Content-Type when sending a body so GET/DELETE avoid CORS OPTIONS preflight in Tauri WebView
  if (restInit.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const token = getUiToken();
  if (token && !headers.has('X-Tendou-Token')) {
    headers.set('X-Tendou-Token', token);
  }

  let controller: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let onCallerAbort: (() => void) | null = null;
  let effectiveSignal: AbortSignal | undefined = callerSignal;

  if (timeoutMs !== undefined && timeoutMs > 0) {
    controller = new AbortController();
    effectiveSignal = controller.signal;
    if (callerSignal) {
      if (callerSignal.aborted) {
        controller.abort(callerSignal.reason);
      } else {
        onCallerAbort = () => controller?.abort(callerSignal.reason);
        callerSignal.addEventListener('abort', onCallerAbort, { once: true });
      }
    }
    timer = setTimeout(() => {
      controller?.abort(new Error(`Request timed out after ${timeoutMs}ms`));
    }, timeoutMs);
  }

  try {
    const res = await fetch(`${getApiBase()}${path}`, {
      ...restInit,
      headers,
      signal: effectiveSignal,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        detail = formatErrorDetail(body?.detail ?? body?.message, detail);
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }
    return (await res.json()) as T;
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (callerSignal && onCallerAbort) {
      callerSignal.removeEventListener('abort', onCallerAbort);
    }
  }
}

export function clampParallelSlots(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.min(8, Math.max(1, Math.round(value)));
}

export const studioApi = {
  getState: (opts?: RequestOptions) => requestJson<StudioState>('/api/ui/state', opts),
  getExpertAtlas: (opts?: RequestOptions) => requestJson<ExpertAtlasResponse>('/api/ui/expert-atlas', opts),
  getModels: (ctxSize = 65536, opts?: RequestOptions) =>
    requestJson<{ models: LocalModelEntry[]; count: number; active_model_path: string | null; extra_dirs: string[] }>(
      `/api/ui/models?ctx_size=${ctxSize}`,
      opts,
    ),
  scanModels: (directory: string, opts?: RequestOptions) =>
    requestJson<{ scanned: string; models: LocalModelEntry[]; count: number; extra_dirs: string[] }>(
      '/api/ui/models/scan',
      { method: 'POST', body: JSON.stringify({ directory }), ...opts },
    ),
  getConfig: (opts?: RequestOptions) => requestJson<ConfigResponse>('/api/ui/config', opts),
  saveConfig: (settings: Record<string, unknown>, opts?: RequestOptions) =>
    requestJson<ConfigResponse>('/api/ui/config', { method: 'PUT', body: JSON.stringify(settings), ...opts }),
  getConfigSchema: (opts?: RequestOptions) => requestJson<SettingsSchemaResponse>('/api/ui/config/schema', opts),
  getPresets: (modelPath?: string, opts?: RequestOptions) =>
    requestJson<{ presets: ConfigPreset[] }>(
      modelPath ? `/api/ui/config/presets?model_path=${encodeURIComponent(modelPath)}` : '/api/ui/config/presets',
      opts,
    ),
  startEngine: (body?: { settings?: Record<string, unknown>; model_path?: string; save_profile?: boolean }, opts?: RequestOptions) =>
    requestJson<{ status: string; model?: string; message?: string }>('/api/ui/engine/start', {
      method: 'POST',
      body: JSON.stringify(body ?? {}),
      ...opts,
    }),
  stopEngine: (opts?: RequestOptions) =>
    requestJson<{ status: string }>('/api/ui/engine/stop', { method: 'POST', ...opts }),
  restartEngine: (body?: { settings?: Record<string, unknown>; model_path?: string; save_profile?: boolean }, opts?: RequestOptions) =>
    requestJson<{ status: string; model?: string; applied_diff?: Array<{ key: string; old: unknown; new: unknown }> }>(
      '/api/ui/engine/restart',
      { method: 'POST', body: JSON.stringify(body ?? {}), ...opts },
    ),
  getAgentConfigs: (opts?: RequestOptions) => requestJson<AgentConfigsResponse>('/api/ui/agents/configs', opts),
  getOpenAiModels: (opts?: RequestOptions) => requestJson<OpenAiModelsResponse>('/v1/models', opts),
  probeAgentCompletion: async (
    body: { model: string; prompt?: string; max_tokens?: number; session_id?: string },
    opts?: RequestOptions,
  ): Promise<AgentProbeResult> => {
    const sessionId = body.session_id || `agent-probe-${Date.now()}`;
    const t0 = performance.now();
    try {
      const data = await requestJson<{
        model?: string;
        choices?: Array<{ message?: { content?: string } }>;
        usage?: { prompt_tokens?: number; completion_tokens?: number };
        timings?: { decode_tps?: number };
      }>('/v1/chat/completions', {
        method: 'POST',
        headers: { 'X-Tendou-Session-Id': sessionId },
        body: JSON.stringify({
          model: body.model,
          user: sessionId,
          messages: [{ role: 'user', content: body.prompt || 'Reply with OK and 1 short sentence.' }],
          max_tokens: body.max_tokens ?? 24,
          temperature: 0.2,
          stream: false,
        }),
        ...opts,
      });
      const latencyMs = Math.max(1, performance.now() - t0);
      const compToks = Number(data.usage?.completion_tokens ?? 0);
      const promptToks = Number(data.usage?.prompt_tokens ?? 0);
      const tps =
        typeof data.timings?.decode_tps === 'number' && data.timings.decode_tps > 0
          ? data.timings.decode_tps
          : compToks > 0
            ? Number((compToks / (latencyMs / 1000)).toFixed(2))
            : null;
      return {
        ok: true,
        model: data.model || body.model,
        session_id: sessionId,
        latency_ms: Number(latencyMs.toFixed(1)),
        prompt_tokens: promptToks,
        completion_tokens: compToks,
        decode_tps: tps,
        content: (data.choices?.[0]?.message?.content ?? '').trim(),
      };
    } catch (err) {
      return {
        ok: false,
        model: body.model,
        session_id: sessionId,
        latency_ms: Number(Math.max(1, performance.now() - t0).toFixed(1)),
        prompt_tokens: 0,
        completion_tokens: 0,
        decode_tps: null,
        content: '',
        error: err instanceof Error ? err.message : 'Agent probe failed',
      };
    }
  },
  setParallelSlots: (nParallel: number, restart = false, opts?: RequestOptions) => {
    const clamped = clampParallelSlots(nParallel);
    return restart
      ? requestJson<{ status: string; model?: string; applied_diff?: Array<{ key: string; old: unknown; new: unknown }> }>(
          '/api/ui/engine/restart',
          { method: 'POST', body: JSON.stringify({ settings: { n_parallel: clamped }, save_profile: true }), ...opts },
        )
      : requestJson<ConfigResponse>('/api/ui/config', {
          method: 'PUT',
          body: JSON.stringify({ n_parallel: clamped }),
          ...opts,
        });
  },
  runBenchmark: (body: { prompt?: string; max_tokens?: number; temperature?: number }, opts?: RequestOptions) =>
    requestJson<QuickBenchmarkResult>('/api/ui/benchmark/run', {
      method: 'POST',
      body: JSON.stringify(body),
      ...opts,
    }),
  getBenchmarkHistory: (opts?: RequestOptions) =>
    requestJson<{ versions: BenchmarkHistoryVersion[]; count: number; last_live_run: QuickBenchmarkResult | null }>(
      '/api/ui/benchmark/history',
      opts,
    ),
  // Persistent ChatGPT-style Chat History
  listChats: (query?: string, opts?: RequestOptions) =>
    requestJson<{ chats: ChatSummary[]; count: number }>(
      query && query.trim() ? `/api/ui/chats?q=${encodeURIComponent(query.trim())}` : '/api/ui/chats',
      opts,
    ),
  createChat: (body?: { title?: string; model_id?: string; system_prompt?: string; params?: Partial<ChatParams> }, opts?: RequestOptions) =>
    requestJson<ChatConversation>('/api/ui/chats', {
      method: 'POST',
      body: JSON.stringify(body ?? {}),
      ...opts,
    }),
  getChat: (chatId: string, opts?: RequestOptions) =>
    requestJson<ChatConversation>(`/api/ui/chats/${encodeURIComponent(chatId)}`, opts),
  updateChat: (
    chatId: string,
    body: {
      title?: string;
      model_id?: string;
      system_prompt?: string;
      pinned?: boolean;
      params?: ChatParams;
      messages?: ChatMessageRecord[];
    },
    opts?: RequestOptions,
  ) =>
    requestJson<ChatConversation>(`/api/ui/chats/${encodeURIComponent(chatId)}`, {
      method: 'PUT',
      body: JSON.stringify(body),
      ...opts,
    }),
  upsertChatMessage: (chatId: string, msg: ChatMessageRecord, opts?: RequestOptions) =>
    requestJson<ChatConversation>(`/api/ui/chats/${encodeURIComponent(chatId)}/messages`, {
      method: 'POST',
      body: JSON.stringify(msg),
      ...opts,
    }),
  deleteChat: (chatId: string, opts?: RequestOptions) =>
    requestJson<{ deleted: boolean; id: string }>(`/api/ui/chats/${encodeURIComponent(chatId)}`, {
      method: 'DELETE',
      ...opts,
    }),
  exportChat: (chatId: string, opts?: RequestOptions) =>
    requestJson<{ id: string; title: string; markdown: string }>(`/api/ui/chats/${encodeURIComponent(chatId)}/export`, opts),
};
