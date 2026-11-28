import React, { createContext, useContext, useMemo } from 'react';
import { useTelemetry } from '../hooks/useTelemetry';
import type { StudioState, TelemetrySnapshot } from '../types/api';

export interface StudioStateContextValue {
  studio: StudioState | null;
  connected: boolean;
  error: string | null;
  refreshState: () => Promise<void>;
}

const StudioStateContext = createContext<StudioStateContextValue | null>(null);
const LiveTelemetryContext = createContext<TelemetrySnapshot | null>(null);

export const TelemetryProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { studio, telemetry, connected, error, refreshState } = useTelemetry();

  const studioValue = useMemo<StudioStateContextValue>(
    () => ({ studio, connected, error, refreshState }),
    [studio, connected, error, refreshState],
  );

  return (
    <StudioStateContext.Provider value={studioValue}>
      <LiveTelemetryContext.Provider value={telemetry}>{children}</LiveTelemetryContext.Provider>
    </StudioStateContext.Provider>
  );
};

export function useStudioState(): StudioStateContextValue {
  const ctx = useContext(StudioStateContext);
  if (!ctx) {
    throw new Error('useStudioState must be used inside TelemetryProvider');
  }
  return ctx;
}

export function useLiveTelemetry(): TelemetrySnapshot | null {
  return useContext(LiveTelemetryContext);
}
