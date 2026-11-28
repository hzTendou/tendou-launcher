import React, { useCallback, useEffect, useState } from 'react';
import { studioApi } from './api/client';
import { Sidebar } from './components/Sidebar';
import { TopTelemetryBar } from './components/TopTelemetryBar';
import { ChatProvider, useChats } from './context/ChatContext';
import { TelemetryProvider, useLiveTelemetry, useStudioState } from './context/TelemetryContext';
import { AgentHubPage } from './pages/AgentHubPage';
import { BenchmarksLogsPage } from './pages/BenchmarksLogsPage';
import { DashboardPage } from './pages/DashboardPage';
import { ModelsPage } from './pages/ModelsPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { SettingsPage } from './pages/SettingsPage';
import type { NavTab } from './types/api';

const THEME_STORAGE_KEY = 'tendou_studio_theme';

const ConnectedTopTelemetryBar: React.FC<{
  busyAction: string | null;
  onStart: () => void;
  onRestart: () => void;
  onStop: () => void;
}> = React.memo(({ busyAction, onStart, onRestart, onStop }) => {
  const { studio, connected } = useStudioState();
  const telemetry = useLiveTelemetry();
  return (
    <TopTelemetryBar
      studio={studio}
      telemetry={telemetry}
      connected={connected}
      busyAction={busyAction}
      onStart={onStart}
      onRestart={onRestart}
      onStop={onStop}
    />
  );
});
ConnectedTopTelemetryBar.displayName = 'ConnectedTopTelemetryBar';

const ConnectedDashboardPage: React.FC = React.memo(() => {
  const { studio } = useStudioState();
  const telemetry = useLiveTelemetry();
  return <DashboardPage studio={studio} telemetry={telemetry} />;
});
ConnectedDashboardPage.displayName = 'ConnectedDashboardPage';

const ConnectedAgentHubPage: React.FC = React.memo(() => {
  const telemetry = useLiveTelemetry();
  return <AgentHubPage telemetry={telemetry} />;
});
ConnectedAgentHubPage.displayName = 'ConnectedAgentHubPage';

const StudioShell: React.FC<{
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
}> = ({ theme, onToggleTheme }) => {
  const { studio, error, refreshState } = useStudioState();
  const [activeTab, setActiveTab] = useState<NavTab>('playground');
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const { streamingChatIds } = useChats();

  const runLifecycle = useCallback(
    async (action: 'start' | 'restart' | 'stop') => {
      setBusyAction(action);
      setActionError(null);
      try {
        if (action === 'start') await studioApi.startEngine();
        else if (action === 'restart') await studioApi.restartEngine();
        else await studioApi.stopEngine({ timeoutMs: 15000 });
        await refreshState();
      } catch (err) {
        setActionError(err instanceof Error ? err.message : `Engine ${action} failed`);
      } finally {
        setBusyAction(null);
      }
    },
    [refreshState],
  );

  const handleStart = useCallback(() => {
    void runLifecycle('start');
  }, [runLifecycle]);

  const handleRestart = useCallback(() => {
    void runLifecycle('restart');
  }, [runLifecycle]);

  const handleStop = useCallback(() => {
    void runLifecycle('stop');
  }, [runLifecycle]);

  const handleRefresh = useCallback(() => {
    void refreshState();
  }, [refreshState]);

  return (
    <div
      className="h-screen w-screen overflow-hidden flex"
      style={{ background: 'var(--td-canvas)', color: 'var(--td-ink)' }}
    >
      <Sidebar
        activeTab={activeTab}
        onSelect={setActiveTab}
        studio={studio}
        theme={theme}
        onToggleTheme={onToggleTheme}
        streamingChatsCount={streamingChatIds.length}
      />

      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <ConnectedTopTelemetryBar
          busyAction={busyAction}
          onStart={handleStart}
          onRestart={handleRestart}
          onStop={handleStop}
        />

        {(error || actionError) && (
          <div
            className="px-5 py-2 text-xs flex items-center justify-between"
            style={{
              background: 'var(--td-red-soft)',
              borderBottom: '1px solid var(--td-border)',
              color: 'var(--td-red)',
            }}
          >
            <span>{actionError || error}</span>
            {actionError && (
              <button
                type="button"
                onClick={() => setActionError(null)}
                className="underline font-medium cursor-pointer"
              >
                Dismiss
              </button>
            )}
          </div>
        )}

        <main className="flex-1 min-h-0 overflow-y-auto">
          {activeTab === 'playground' && <PlaygroundPage studio={studio} />}
          {activeTab === 'dashboard' && <ConnectedDashboardPage />}
          {activeTab === 'models' && (
            <ModelsPage
              ctxSize={Number(studio?.settings?.ctx_size ?? 65536)}
              onModelLoaded={handleRefresh}
            />
          )}
          {activeTab === 'settings' && <SettingsPage onApplied={handleRefresh} />}
          {activeTab === 'agents' && <ConnectedAgentHubPage />}
          {activeTab === 'benchmarks' && <BenchmarksLogsPage />}
        </main>
      </div>
    </div>
  );
};

const StudioRoot: React.FC<{
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
}> = ({ theme, onToggleTheme }) => {
  const { studio } = useStudioState();
  return (
    <ChatProvider studio={studio}>
      <StudioShell theme={theme} onToggleTheme={onToggleTheme} />
    </ChatProvider>
  );
};

export const App: React.FC = () => {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      return saved === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.classList.toggle('dark', theme === 'dark');
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  const handleToggleTheme = useCallback(() => {
    setTheme((t) => (t === 'dark' ? 'light' : 'dark'));
  }, []);

  return (
    <TelemetryProvider>
      <StudioRoot theme={theme} onToggleTheme={handleToggleTheme} />
    </TelemetryProvider>
  );
};

export default App;
