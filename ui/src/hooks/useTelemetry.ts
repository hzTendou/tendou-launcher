import { useCallback, useEffect, useRef, useState } from 'react';
import { getApiBase, studioApi } from '../api/client';
import type { StudioState, TelemetrySnapshot } from '../types/api';

export interface TelemetryHookState {
  studio: StudioState | null;
  telemetry: TelemetrySnapshot | null;
  connected: boolean;
  error: string | null;
  refreshState: () => Promise<void>;
}

const INITIAL_RETRY_MS = 1500;
const MAX_RETRY_MS = 15000;

export function useTelemetry(): TelemetryHookState {
  const [studio, setStudio] = useState<StudioState | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [connected, setConnected] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const retryTimerRef = useRef<number | null>(null);
  const retryDelayRef = useRef<number>(INITIAL_RETRY_MS);
  const connectedRef = useRef<boolean>(false);
  const inFlightRef = useRef<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef<boolean>(true);
  const closingRef = useRef<boolean>(false);
  const failStreakRef = useRef<number>(0);

  const refreshState = useCallback(async () => {
    if (inFlightRef.current || closingRef.current) return;
    inFlightRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const st = await studioApi.getState({ signal: controller.signal, timeoutMs: 8000 });
      if (!mountedRef.current || closingRef.current) return;
      failStreakRef.current = 0;
      setStudio(st);
      // When SSE is disconnected, always refresh telemetry from /api/ui/state instead of freezing on stale data
      setTelemetry((prev) => (!connectedRef.current || prev === null ? st.telemetry : prev));
      setError(null);
    } catch (err) {
      if (!mountedRef.current || closingRef.current) return;
      if ((err as Error)?.name === 'AbortError') return;
      failStreakRef.current += 1;
      // Avoid transient error banner flashes during fast engine stop/restart or window closing
      if (failStreakRef.current >= 2) {
        setError(err instanceof Error ? err.message : 'Unable to reach Tendou Studio backend');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      inFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshState();
    const stateInterval = window.setInterval(() => {
      void refreshState();
    }, 4000);
    return () => {
      mountedRef.current = false;
      window.clearInterval(stateInterval);
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [refreshState]);

  useEffect(() => {
    let closed = false;
    let es: EventSource | null = null;

    const connect = () => {
      if (closed || closingRef.current) return;
      es = new EventSource(`${getApiBase()}/api/ui/telemetry/stream`);
      es.onopen = () => {
        if (closingRef.current) return;
        retryDelayRef.current = INITIAL_RETRY_MS;
        failStreakRef.current = 0;
        connectedRef.current = true;
        setConnected(true);
        setError(null);
      };
      es.onmessage = (ev) => {
        if (closingRef.current) return;
        try {
          const parsed = JSON.parse(ev.data) as TelemetrySnapshot;
          retryDelayRef.current = INITIAL_RETRY_MS;
          connectedRef.current = true;
          setTelemetry(parsed);
          setConnected(true);
        } catch {
          // ignore malformed event
        }
      };
      es.onerror = () => {
        connectedRef.current = false;
        setConnected(false);
        if (es) {
          es.close();
          es = null;
        }
        if (!closed && !closingRef.current) {
          const delay = retryDelayRef.current;
          retryDelayRef.current = Math.min(MAX_RETRY_MS, delay * 2);
          retryTimerRef.current = window.setTimeout(connect, delay);
        }
      };
    };

    connect();
    const onAppClosing = () => {
      closingRef.current = true;
      closed = true;
      connectedRef.current = false;
      abortRef.current?.abort();
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      if (es) {
        es.close();
        es = null;
      }
      setError(null);
    };
    const onApiBaseChange = () => {
      if (closed || closingRef.current) return;
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      if (es) {
        es.close();
        es = null;
      }
      retryDelayRef.current = INITIAL_RETRY_MS;
      connect();
      void refreshState();
    };
    window.addEventListener('tendou-app-closing', onAppClosing);
    window.addEventListener('beforeunload', onAppClosing);
    window.addEventListener('tendou-api-base', onApiBaseChange);
    return () => {
      closed = true;
      connectedRef.current = false;
      window.removeEventListener('tendou-app-closing', onAppClosing);
      window.removeEventListener('beforeunload', onAppClosing);
      window.removeEventListener('tendou-api-base', onApiBaseChange);
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      if (es) es.close();
    };
  }, [refreshState]);

  return { studio, telemetry, connected, error, refreshState };
}
