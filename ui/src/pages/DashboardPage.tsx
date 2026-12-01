import React, { useCallback, useEffect, useState } from 'react';
import { Activity, Cpu, Database, HardDrive, Layers, RefreshCw, Thermometer, Zap } from 'lucide-react';
import { studioApi } from '../api/client';
import type { ExpertAtlasResponse, StudioState, TelemetrySnapshot } from '../types/api';

interface DashboardPageProps {
  studio: StudioState | null;
  telemetry: TelemetrySnapshot | null;
}

function PrecisionArcGauge({ value, peak, isGenerating }: { value: number; peak: number; isGenerating: boolean }) {
  const maxScale = Math.max(100, Math.ceil(Math.max(peak, value, 100) / 20) * 20);
  const ratio = Math.min(1, Math.max(0, value / maxScale));
  const r = 74;
  const cx = 100;
  const cy = 94;
  const arcLen = Math.PI * r;
  const dashOffset = arcLen * (1 - ratio);

  return (
    <div className="relative flex flex-col items-center justify-center py-1">
      <svg viewBox="0 0 200 118" className="w-56 h-32">
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke="var(--td-surface-3)"
          strokeWidth="8"
          strokeLinecap="round"
        />
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke={isGenerating ? 'var(--td-accent)' : 'var(--td-ink)'}
          strokeOpacity={isGenerating ? 1 : 0.72}
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={arcLen}
          strokeDashoffset={dashOffset}
          className="transition-all duration-300"
        />
        <text
          x={cx}
          y={cy - 18}
          textAnchor="middle"
          fill="var(--td-ink)"
          className="font-mono-num text-[30px] font-semibold"
        >
          {value.toFixed(1)}
        </text>
        <text
          x={cx}
          y={cy + 2}
          textAnchor="middle"
          fill="var(--td-ink-3)"
          className="text-[10px] font-medium tracking-[0.16em] uppercase"
        >
          {isGenerating ? 'Live tok/s' : 'Decode tok/s'}
        </text>
        <text x={cx - r} y={cy + 17} textAnchor="middle" fill="var(--td-ink-3)" className="font-mono-num text-[9px]">
          0
        </text>
        <text x={cx + r} y={cy + 17} textAnchor="middle" fill="var(--td-ink-3)" className="font-mono-num text-[9px]">
          {maxScale}
        </text>
      </svg>
    </div>
  );
}

function DualTelemetryChart({
  history,
  vramTotalMb,
}: {
  history: Array<{ ts: number; tps: number; vram_mb: number }>;
  vramTotalMb: number;
}) {
  const width = 560;
  const height = 160;
  const pad = { l: 36, r: 38, t: 12, b: 20 };
  const plotW = width - pad.l - pad.r;
  const plotH = height - pad.t - pad.b;

  const pts = history.slice(-120);
  const maxTps = Math.max(40, ...pts.map((p) => p.tps));
  const maxVram = Math.max(vramTotalMb || 8151, ...pts.map((p) => p.vram_mb), 1024);

  const tpsCoords = pts.map((p, i) => {
    const x = pad.l + (i / Math.max(1, pts.length - 1)) * plotW;
    const y = pad.t + plotH - (p.tps / maxTps) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const vramCoords = pts.map((p, i) => {
    const x = pad.l + (i / Math.max(1, pts.length - 1)) * plotW;
    const y = pad.t + plotH - (p.vram_mb / maxVram) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const areaPoints =
    pts.length >= 2
      ? `${pad.l},${pad.t + plotH} ${tpsCoords.join(' ')} ${pad.l + plotW},${pad.t + plotH}`
      : '';

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-44">
      <defs>
        <linearGradient id="tdTpsArea" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--td-accent)" stopOpacity="0.22" />
          <stop offset="100%" stopColor="var(--td-accent)" stopOpacity="0.0" />
        </linearGradient>
      </defs>
      {[0, 0.25, 0.5, 0.75, 1].map((g) => {
        const y = pad.t + plotH * (1 - g);
        return (
          <g key={g}>
            <line x1={pad.l} y1={y} x2={pad.l + plotW} y2={y} stroke="var(--td-border)" strokeDasharray="2 4" />
            <text x={pad.l - 6} y={y + 3} textAnchor="end" fill="var(--td-ink-3)" className="font-mono-num text-[9px]">
              {(maxTps * g).toFixed(0)}
            </text>
            <text x={pad.l + plotW + 6} y={y + 3} textAnchor="start" fill="var(--td-ink-3)" className="font-mono-num text-[9px]">
              {((maxVram * g) / 1024).toFixed(1)}G
            </text>
          </g>
        );
      })}
      {areaPoints && <polygon points={areaPoints} fill="url(#tdTpsArea)" />}
      {pts.length >= 2 && (
        <>
          <polyline
            fill="none"
            stroke="var(--td-blue)"
            strokeOpacity="0.7"
            strokeWidth="1.35"
            strokeDasharray="4 3"
            points={vramCoords.join(' ')}
          />
          <polyline
            fill="none"
            stroke="var(--td-accent)"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={tpsCoords.join(' ')}
          />
        </>
      )}
      {pts.length < 2 && (
        <text x={width / 2} y={height / 2} textAnchor="middle" fill="var(--td-ink-3)" className="text-[11px]">
          Streaming 4 Hz telemetry… Send a prompt in Chats to observe live decode throughput
        </text>
      )}
    </svg>
  );
}

export const DashboardPage: React.FC<DashboardPageProps> = ({ studio, telemetry }) => {
  const tps = telemetry?.tps;
  const gpu = telemetry?.gpu;
  const sys = telemetry?.system;
  const moe = telemetry?.moe_cache;
  const prefix = telemetry?.prefix_cache;
  const swarm = telemetry?.swarm;
  const hw = studio?.hardware;
  const plan = (studio?.autotune_plan ?? null) as Record<string, unknown> | null;
  const rationale = (plan?.rationale ?? {}) as Record<string, unknown>;

  const liveOrLastTps = tps?.is_generating
    ? (tps.aggregate_decode_tps ?? tps.live_decode_tps)
    : tps?.last_turn_decode_tps ?? 0;
  const hotRamGb = (sys?.hot_ram_mb ?? 0) / 1024;
  const lockedGb = (sys?.engine_locked_mb ?? 0) / 1024;
  const engineRssGb = (sys?.engine_rss_mb ?? 0) / 1024;
  const cachedGb = sys?.ram_cached_gb ?? 0;
  const runCfg = studio?.running_settings as Record<string, unknown> | undefined;
  const dynamicKFallback = runCfg?.boost
    ? `Boost L${String(runCfg.boost_level ?? 2)}`
    : `K=${String(runCfg?.expert_k ?? 5)}`;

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
  const tpsActiveCount =
    typeof tps?.active_requests_count === 'number'
      ? tps.active_requests_count
      : typeof tps?.active_requests === 'number'
        ? tps.active_requests
        : Array.isArray(tps?.active_requests)
          ? tps.active_requests.length
          : tps?.active_requests && typeof tps.active_requests === 'object'
            ? Object.keys(tps.active_requests).length
            : 0;
  const activeRequests = Math.max(
    swarm?.active_http_requests ?? 0,
    swarm?.active_slots ?? 0,
    tpsActiveCount,
  );
  const activeSlots = Math.min(
    maxParallelSlots,
    Math.max(0, swarm?.active_slots ?? (tps?.is_generating ? Math.max(1, tpsActiveCount) : 0)),
  );
  const queueDepth = swarm?.queue_depth ?? 0;

  const tier0Hits = moe?.tier0_vram_hits ?? 0;
  const tier1Hits = moe?.tier1_ram_hits ?? 0;
  const tier2Hits = moe?.tier2_nvme_misses ?? 0;
  const totalMoeHits = tier0Hits + tier1Hits + tier2Hits;
  const simdLabel = hw?.has_avx512_vnni ? 'AVX-512 VNNI' : hw?.has_avx2 ? 'AVX2' : 'CPU';
  const ioLabel = studio?.os === 'windows' || hw?.is_windows ? 'Direct I/O' : 'io_uring / pread';

  const [expertAtlas, setExpertAtlas] = useState<ExpertAtlasResponse | null>(null);
  const [atlasRefreshing, setAtlasRefreshing] = useState(false);

  const refreshExpertAtlas = useCallback(async (signal?: AbortSignal) => {
    setAtlasRefreshing(true);
    try {
      const res = await studioApi.getExpertAtlas({ signal, timeoutMs: 3000 });
      setExpertAtlas(res);
    } catch {
      // keep previous snapshot when offline or aborted
    } finally {
      setAtlasRefreshing(false);
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    void refreshExpertAtlas(ctrl.signal);
    const intervalMs = studio?.status === 'ready' ? 5000 : 15000;
    const timer = window.setInterval(() => {
      void refreshExpertAtlas(ctrl.signal);
    }, intervalMs);
    return () => {
      ctrl.abort();
      window.clearInterval(timer);
    };
  }, [refreshExpertAtlas, studio?.status]);

  const atlasTelemetry = telemetry?.atlas;
  const pilotHitRate = Number(
    telemetry?.pilot_hit_rate ??
      atlasTelemetry?.pilot_hit_rate ??
      expertAtlas?.pilot_stats?.hit_rate ??
      0,
  );
  const pilotDedupWaits = Number(
    telemetry?.pilot_dedup_waits ??
      atlasTelemetry?.pilot_dedup_waits ??
      expertAtlas?.pilot_stats?.dedup_waits ??
      0,
  );
  const coexecOverlapPct = Number(
    telemetry?.coexec_overlap_pct ??
      atlasTelemetry?.coexec_overlap_pct ??
      expertAtlas?.coexec_stats?.overlap_pct ??
      0,
  );
  const coexecGpuMisses = Number(
    telemetry?.coexec_gpu_misses ??
      atlasTelemetry?.coexec_gpu_misses ??
      expertAtlas?.coexec_stats?.gpu_misses ??
      0,
  );
  const warmHydrated = Number(
    telemetry?.atlas_warm_hydrated ??
      atlasTelemetry?.atlas_warm_hydrated ??
      expertAtlas?.telemetry?.atlas_warm_hydrated ??
      0,
  );
  const kvQuantMode = String(
    telemetry?.kv_quant_mode ??
      atlasTelemetry?.kv_quant_mode ??
      expertAtlas?.telemetry?.kv_quant_mode ??
      runCfg?.atlas_kv_quant ??
      'auto',
  );
  const cudaGraphActive = Boolean(
    telemetry?.cuda_graph_active ??
      atlasTelemetry?.cuda_graph_active ??
      expertAtlas?.telemetry?.cuda_graph_active ??
      false,
  );
  const specCount = expertAtlas?.summary?.specialist_count ?? 0;
  const genCount = expertAtlas?.summary?.generalist_count ?? 0;
  const totalRoleCount = specCount + genCount;
  const specialistPct = totalRoleCount > 0 ? (100 * specCount) / totalRoleCount : 0;
  const topLayers = expertAtlas?.summary?.top_layers ?? [];
  const topLayerPeakActs = topLayers.length > 0 ? Math.max(1, topLayers[0].total_activations) : 1;

  return (
    <div className="p-7 space-y-6 max-w-[1440px] mx-auto">
      {/* Page Title */}
      <div className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-[24px] font-semibold font-display tracking-tight" style={{ color: 'var(--td-ink)' }}>
            System Overview
          </h1>
          <p className="text-[13px] mt-0.5" style={{ color: 'var(--td-ink-3)' }}>
            Live 4 Hz inference telemetry, 3-tier memory residency, and hardware utilization.
          </p>
        </div>
        <span
          className="px-3 py-1 rounded-full text-[11px] font-mono-num"
          style={{
            background: 'var(--td-surface)',
            border: '1px solid var(--td-border)',
            color: 'var(--td-ink-2)',
          }}
        >
          {studio?.active_model.id ?? 'No model'} · v{studio?.version ?? '0.17.1-stable'}
        </span>
      </div>

      {/* Hero Row: Velocity Arc + Timeline */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-4 td-card p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-1">
            <div>
              <div className="text-[13px] font-semibold" style={{ color: 'var(--td-ink)' }}>
                Inference Velocity
              </div>
              <div className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>
                1.0 s sliding window · Engine-verified
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <span
                className="px-2 py-0.5 rounded-full text-[10px] font-mono-num"
                style={{
                  background: activeSlots > 0 ? 'var(--td-blue-soft)' : 'var(--td-surface-2)',
                  color: activeSlots > 0 ? 'var(--td-blue)' : 'var(--td-ink-3)',
                  border: '1px solid var(--td-border)',
                }}
              >
                {activeSlots}/{maxParallelSlots} slots
              </span>
              <span
                className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10.5px] font-medium"
                style={{
                  background: tps?.is_generating ? 'var(--td-accent-soft)' : 'var(--td-surface-2)',
                  color: tps?.is_generating ? 'var(--td-accent)' : 'var(--td-ink-3)',
                  border: '1px solid var(--td-border)',
                }}
              >
                {tps?.is_generating && (
                  <span className="w-1.5 h-1.5 rounded-full td-live-dot" style={{ background: 'var(--td-accent)' }} />
                )}
                {tps?.is_generating ? 'Generating' : 'Idle'}
              </span>
            </div>
          </div>

          <PrecisionArcGauge
            value={liveOrLastTps}
            peak={tps?.peak_decode_tps ?? 0}
            isGenerating={Boolean(tps?.is_generating)}
          />
          {(tps?.last_spec_draft_tokens ?? 0) > 0 && (tps?.last_spec_effective_tps ?? 0) > 0 && (
            <div className="mt-1 flex items-center justify-center">
              <span
                className="px-2.5 py-0.5 rounded-full text-[10.5px] font-mono-num"
                style={{
                  background: 'var(--td-green-soft)',
                  color: 'var(--td-green)',
                  border: '1px solid var(--td-border)',
                }}
              >
                Spec eff {tps!.last_spec_effective_tps!.toFixed(1)} tok/s
                {(tps?.last_spec_acceptance_rate ?? 0) > 0
                  ? ` · ${(tps!.last_spec_acceptance_rate! * 100).toFixed(0)}% acc`
                  : ''}
              </span>
            </div>
          )}

          <div className="grid grid-cols-3 gap-3 mt-3 pt-4" style={{ borderTop: '1px solid var(--td-border)' }}>
            <div>
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>EMA</div>
              <div className="font-mono-num text-[14px] font-semibold mt-0.5" style={{ color: 'var(--td-ink)' }}>
                {(tps?.ema_decode_tps ?? 0).toFixed(1)}
              </div>
            </div>
            <div>
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>Peak</div>
              <div className="font-mono-num text-[14px] font-semibold mt-0.5" style={{ color: 'var(--td-accent)' }}>
                {(tps?.peak_decode_tps ?? 0).toFixed(1)}
              </div>
            </div>
            <div>
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>Session Tok</div>
              <div className="font-mono-num text-[14px] font-semibold mt-0.5" style={{ color: 'var(--td-ink)' }}>
                {(tps?.tokens_session_total ?? 0).toLocaleString()}
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-8 td-card p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-3">
            <div>
              <div className="text-[13px] font-semibold" style={{ color: 'var(--td-ink)' }}>
                Throughput &amp; Memory Timeline
              </div>
              <div className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>
                30-second synchronized decode velocity vs GPU VRAM occupancy
              </div>
            </div>
            <div className="flex items-center gap-4 text-[11px] font-mono-num">
              <span className="flex items-center gap-1.5" style={{ color: 'var(--td-accent)' }}>
                <span className="w-2.5 h-[2px] inline-block rounded" style={{ background: 'var(--td-accent)' }} /> TPS
              </span>
              <span className="flex items-center gap-1.5" style={{ color: 'var(--td-blue)' }}>
                <span className="w-2.5 h-[2px] inline-block rounded" style={{ background: 'var(--td-blue)' }} /> VRAM
              </span>
            </div>
          </div>
          <DualTelemetryChart
            history={tps?.tps_history ?? []}
            vramTotalMb={gpu?.total_mb || studio?.hardware.vram_total_mb || 8151}
          />
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="td-card p-5">
          <div className="flex items-center justify-between text-[12px] mb-2" style={{ color: 'var(--td-ink-3)' }}>
            <span>Time to First Token</span>
            <Zap className="w-3.5 h-3.5" style={{ color: 'var(--td-accent)' }} />
          </div>
          <div className="font-mono-num text-[24px] font-semibold tracking-tight" style={{ color: 'var(--td-ink)' }}>
            {(tps?.last_ttft_ms ?? 0) >= 1000
              ? `${((tps?.last_ttft_ms ?? 0) / 1000).toFixed(2)} s`
              : `${(tps?.last_ttft_ms ?? 0).toFixed(0)} ms`}
          </div>
          <div className="text-[11px] font-mono-num mt-1.5" style={{ color: 'var(--td-ink-3)' }}>
            Prefill {(tps?.last_prefill_tps ?? 0).toFixed(0)} tok/s · {tps?.last_prefix_fork_kind ?? 'cold'}
          </div>
        </div>

        <div className="td-card p-5">
          <div className="flex items-center justify-between text-[12px] mb-2" style={{ color: 'var(--td-ink-3)' }}>
            <span>GPU VRAM</span>
            <Thermometer className="w-3.5 h-3.5" style={{ color: 'var(--td-blue)' }} />
          </div>
          <div className="font-mono-num text-[24px] font-semibold tracking-tight" style={{ color: 'var(--td-ink)' }}>
            {((gpu?.used_mb ?? 0) / 1024).toFixed(2)}
            <span className="text-[13px] font-normal ml-1" style={{ color: 'var(--td-ink-3)' }}>
              / {((gpu?.total_mb || studio?.hardware.vram_total_mb || 0) / 1024).toFixed(1)} GiB
            </span>
          </div>
          <div className="text-[11px] font-mono-num mt-1.5" style={{ color: 'var(--td-ink-3)' }}>
            Peak {((gpu?.peak_mb ?? 0) / 1024).toFixed(2)}G · {(gpu?.util_pct ?? 0).toFixed(0)}% · {(gpu?.temp_c ?? 0).toFixed(0)}°C
          </div>
        </div>

        <div className="td-card p-5">
          <div className="flex items-center justify-between text-[12px] mb-2" style={{ color: 'var(--td-ink-3)' }}>
            <span>System RAM &amp; Engine</span>
            <Cpu className="w-3.5 h-3.5" style={{ color: 'var(--td-accent)' }} />
          </div>
          <div className="font-mono-num text-[24px] font-semibold tracking-tight" style={{ color: 'var(--td-ink)' }}>
            {(sys?.ram_used_gb ?? 0).toFixed(2)}
            <span className="text-[13px] font-normal ml-1" style={{ color: 'var(--td-ink-3)' }}>
              / {(sys?.ram_total_gb || studio?.hardware.ram_total_gb || 0).toFixed(1)} GiB
            </span>
          </div>
          <div className="text-[11px] font-mono-num mt-1.5 truncate" style={{ color: 'var(--td-ink-3)' }}>
            {engineRssGb > 0.05 ? `Eng ${engineRssGb.toFixed(1)}G` : `Cache ${cachedGb.toFixed(1)}G`}
            {hotRamGb > 0.05 ? ` · Arena ${hotRamGb.toFixed(1)}G` : ''}
            {' · '}CPU {(sys?.cpu_util_pct ?? 0).toFixed(0)}%
            {(sys?.engine_cpu_pct ?? 0) > 0.1 ? ` (Eng ${(sys!.engine_cpu_pct ?? 0).toFixed(0)}%)` : ''}
            {(sys?.engine_threads ?? 0) > 0 ? ` · ${sys!.engine_threads}T` : ''}
          </div>
        </div>

        <div className="td-card p-5">
          <div className="flex items-center justify-between text-[12px] mb-2" style={{ color: 'var(--td-ink-3)' }}>
            <span>PrefixCache &amp; Parallel Slots</span>
            <Layers className="w-3.5 h-3.5" style={{ color: 'var(--td-green)' }} />
          </div>
          <div className="font-mono-num text-[24px] font-semibold tracking-tight" style={{ color: 'var(--td-ink)' }}>
            {(prefix?.hit_rate_pct ?? 0).toFixed(1)}%
            <span className="text-[12px] font-normal ml-2" style={{ color: 'var(--td-ink-3)' }}>
              {activeSlots}/{maxParallelSlots} active
            </span>
          </div>
          <div className="text-[11px] font-mono-num mt-1.5 truncate" style={{ color: 'var(--td-ink-3)' }}>
            KV {prefix?.slots_used ?? 0}/{prefix?.max_slots ?? 16} · Req {activeRequests} · Q {queueDepth} · {tps?.requests_total ?? 0} turns
          </div>
        </div>
      </div>

      {/* Bottom Row: 3-Tier Memory Residency + Active AutoTune Plan */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 td-card p-6">
          <div className="flex items-center justify-between mb-5">
            <div className="flex items-center gap-2">
              <Database className="w-4 h-4" style={{ color: 'var(--td-accent)' }} />
              <h2 className="text-[14px] font-semibold font-display" style={{ color: 'var(--td-ink)' }}>
                3-Tier Hybrid MoE Residency
              </h2>
            </div>
            <span className="font-mono-num text-[11.5px]" style={{ color: 'var(--td-ink-3)' }}>
              Dynamic-K:{' '}
              <strong style={{ color: 'var(--td-ink)' }}>
                {(moe?.avg_dynamic_k ?? 0) > 0 ? moe!.avg_dynamic_k.toFixed(2) : dynamicKFallback}
              </strong>
            </span>
          </div>

          <div className="space-y-4">
            {[
              {
                label: `Tier 0 · GPU VRAM Cache (${gpu?.name || hw?.gpu_name || 'CUDA'})`,
                pct: moe?.tier0_vram_pct ?? 0,
                hits: tier0Hits,
                barColor: 'var(--td-blue)',
              },
              {
                label: `Tier 1 · Hot RAM Cache (${sys?.hot_ram_mode || simdLabel})`,
                pct: moe?.tier1_ram_pct ?? 0,
                hits: tier1Hits,
                barColor: 'var(--td-accent)',
              },
              {
                label: `Tier 2 · NVMe / Disk Fallback (${ioLabel})`,
                pct: moe?.tier2_nvme_pct ?? 0,
                hits: tier2Hits,
                barColor: 'var(--td-ink-3)',
              },
            ].map((tier) => (
              <div key={tier.label}>
                <div className="flex items-center justify-between text-[12px] mb-1.5">
                  <span className="truncate pr-2" style={{ color: 'var(--td-ink-2)' }}>{tier.label}</span>
                  <span className="font-mono-num shrink-0" style={{ color: 'var(--td-ink)' }}>
                    {tier.pct.toFixed(1)}%{' '}
                    <span style={{ color: 'var(--td-ink-3)' }}>({tier.hits.toLocaleString()})</span>
                  </span>
                </div>
                <div className="h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--td-surface-3)' }}>
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{ width: `${Math.min(100, Math.max(0, tier.pct))}%`, background: tier.barColor }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div
            className="mt-5 pt-4 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-num"
            style={{ borderTop: '1px solid var(--td-border)', color: 'var(--td-ink-3)' }}
          >
            <span>
              {simdLabel}
              {hw ? ` · ${hw.cpu_cores_physical}C/${hw.cpu_cores_logical}T` : ''}
              {' · '}
              {totalMoeHits > 0 ? `${totalMoeHits.toLocaleString()} live MoE lookups` : 'No MoE lookups recorded yet'}
            </span>
            <span style={{ color: activeRequests > 0 ? 'var(--td-accent)' : 'var(--td-ink-2)' }}>
              {activeRequests} active req · {activeSlots}/{maxParallelSlots} parallel
            </span>
          </div>
        </div>

        <div className="lg:col-span-6 td-card p-6">
          <div className="flex items-center justify-between mb-5">
            <div className="flex items-center gap-2">
              <HardDrive className="w-4 h-4" style={{ color: 'var(--td-accent)' }} />
              <h2 className="text-[14px] font-semibold font-display" style={{ color: 'var(--td-ink)' }}>
                Active AutoTune Plan
              </h2>
            </div>
            <div className="flex items-center gap-1.5">
              <span
                className="px-2.5 py-0.5 rounded-full text-[10.5px] font-mono-num"
                style={{
                  background: 'var(--td-surface-2)',
                  border: '1px solid var(--td-border)',
                  color: 'var(--td-ink-2)',
                }}
              >
                PARALLEL {maxParallelSlots}×
              </span>
              <span
                className="px-2.5 py-0.5 rounded-full text-[10.5px] font-mono-num"
                style={{
                  background: 'var(--td-surface-2)',
                  border: '1px solid var(--td-border)',
                  color: 'var(--td-ink-2)',
                }}
              >
                MTP {String((studio?.running_settings?.mtp as string) ?? 'off').toUpperCase()}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="td-card-subtle p-3.5">
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>Model</div>
              <div className="font-mono-num font-medium mt-1 truncate" style={{ color: 'var(--td-ink)' }}>
                {studio?.active_model.id ?? '—'}
              </div>
            </div>
            <div className="td-card-subtle p-3.5">
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>GPU Placement</div>
              <div className="font-mono-num font-medium mt-1" style={{ color: 'var(--td-ink)' }}>
                {plan ? `${String(plan.gpu_layers)} Layers (${String(rationale.gpu_layer_policy ?? 'auto')})` : 'AutoTune Active'}
              </div>
            </div>
            <div className="td-card-subtle p-3.5">
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>KV Quantization</div>
              <div className="font-mono-num font-medium mt-1" style={{ color: 'var(--td-ink)' }}>
                {plan ? `${String(plan.cache_type_k)} / ${String(plan.cache_type_v)}` : 'Adaptive q8_0 / FP8'}
              </div>
            </div>
            <div className="td-card-subtle p-3.5">
              <div className="text-[10.5px]" style={{ color: 'var(--td-ink-3)' }}>Hot RAM Policy</div>
              <div className="font-mono-num font-medium mt-1 truncate" style={{ color: 'var(--td-accent)' }}>
                {sys?.hot_ram_mode ?? String(plan?.ram_lock_policy ?? 'auto')}
                {lockedGb > 0.05 ? ` · ${lockedGb.toFixed(1)} GiB pinned` : ''}
              </div>
            </div>
          </div>

          <div
            className="mt-3 p-3 rounded-xl font-mono-num text-[11px] truncate"
            style={{
              background: 'var(--td-surface-2)',
              border: '1px solid var(--td-border)',
              color: 'var(--td-ink-3)',
            }}
          >
            Engine: <span style={{ color: 'var(--td-ink-2)' }}>{studio?.exe_path ?? 'Auto-detected engine binary'}</span>
          </div>
        </div>
      </div>

      {/* v0.18.0 Expert Atlas, PILOT-Next & Co-Exec Analytics */}
      <div className="td-card p-6">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4" style={{ color: 'var(--td-accent)' }} />
            <div>
              <h2 className="text-[14px] font-semibold font-display" style={{ color: 'var(--td-ink)' }}>
                Expert Atlas &amp; v0.18.0 Execution Telemetry
              </h2>
              <p className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>
                Specialist vs generalist routing profile, layer heat concentration, PILOT-Next lookahead, and Co-Exec split-miss overlap.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className="px-2.5 py-0.5 rounded-full text-[10.5px] font-mono-num"
              style={{
                background: 'var(--td-surface-2)',
                border: '1px solid var(--td-border)',
                color: 'var(--td-ink-2)',
              }}
            >
              KV {kvQuantMode.toUpperCase()}
            </span>
            <span
              className="px-2.5 py-0.5 rounded-full text-[10.5px] font-mono-num"
              style={{
                background: cudaGraphActive ? 'var(--td-green-soft)' : 'var(--td-surface-2)',
                border: '1px solid var(--td-border)',
                color: cudaGraphActive ? 'var(--td-green)' : 'var(--td-ink-3)',
              }}
            >
              CUDA Graph {cudaGraphActive ? 'ACTIVE' : 'OFF'}
            </span>
            <span
              className="px-2.5 py-0.5 rounded-full text-[10.5px] font-mono-num"
              style={{
                background: expertAtlas?.engine_online ? 'var(--td-accent-soft)' : 'var(--td-surface-2)',
                border: '1px solid var(--td-border)',
                color: expertAtlas?.engine_online ? 'var(--td-accent)' : 'var(--td-ink-3)',
              }}
            >
              {expertAtlas?.source ? `Source: ${expertAtlas.source}` : 'Offline'}
            </span>
            <button
              type="button"
              onClick={() => void refreshExpertAtlas()}
              disabled={atlasRefreshing}
              className="p-1.5 rounded-full cursor-pointer transition-opacity hover:opacity-80 disabled:opacity-40"
              style={{
                background: 'var(--td-surface-2)',
                border: '1px solid var(--td-border)',
                color: 'var(--td-ink-2)',
              }}
              title="Refresh Expert Atlas analytics"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${atlasRefreshing ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {/* Specialist vs Generalist */}
          <div className="td-card-subtle p-4">
            <div className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>Specialist vs Generalist</div>
            <div className="font-mono-num text-[20px] font-semibold mt-1" style={{ color: 'var(--td-ink)' }}>
              {specCount} <span className="text-[12px] font-normal" style={{ color: 'var(--td-ink-3)' }}>spec</span>
              {' / '}
              {genCount} <span className="text-[12px] font-normal" style={{ color: 'var(--td-ink-3)' }}>gen</span>
            </div>
            <div className="h-1.5 rounded-full overflow-hidden mt-2.5" style={{ background: 'var(--td-surface-3)' }}>
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${Math.min(100, Math.max(0, specialistPct))}%`, background: 'var(--td-accent)' }}
              />
            </div>
            <div className="text-[10.5px] font-mono-num mt-2" style={{ color: 'var(--td-ink-3)' }}>
              {(expertAtlas?.total_tokens ?? 0).toLocaleString()} atlas tokens · {warmHydrated} warm hydrated
            </div>
          </div>

          {/* Top Layer Heat */}
          <div className="td-card-subtle p-4">
            <div className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>Top Layer Heat</div>
            <div className="font-mono-num text-[20px] font-semibold mt-1" style={{ color: 'var(--td-ink)' }}>
              {expertAtlas?.summary?.top_layer !== null && expertAtlas?.summary?.top_layer !== undefined
                ? `L${expertAtlas.summary.top_layer}`
                : '—'}
              <span className="text-[12px] font-normal ml-2" style={{ color: 'var(--td-accent)' }}>
                {((expertAtlas?.summary?.top_layer_concentration ?? 0) * 100).toFixed(1)}% HHI
              </span>
            </div>
            <div className="mt-2 space-y-1">
              {topLayers.length === 0 ? (
                <div className="text-[10.5px] font-mono-num" style={{ color: 'var(--td-ink-3)' }}>
                  No layer routing telemetry recorded yet
                </div>
              ) : (
                topLayers.slice(0, 3).map((ly) => (
                  <div key={ly.layer} className="flex items-center gap-2 text-[10.5px] font-mono-num">
                    <span className="w-7 shrink-0" style={{ color: 'var(--td-ink-2)' }}>L{ly.layer}</span>
                    <div className="flex-1 h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--td-surface-3)' }}>
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.min(100, Math.max(4, (100 * ly.total_activations) / topLayerPeakActs))}%`,
                          background: 'var(--td-blue)',
                        }}
                      />
                    </div>
                    <span className="shrink-0" style={{ color: 'var(--td-ink-3)' }}>
                      {ly.total_activations.toLocaleString()}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* PILOT-Next Hit Rate */}
          <div className="td-card-subtle p-4">
            <div className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>PILOT-Next Hit Rate</div>
            <div className="font-mono-num text-[20px] font-semibold mt-1" style={{ color: 'var(--td-green)' }}>
              {(pilotHitRate <= 1.0 && pilotHitRate > 0 ? pilotHitRate * 100 : pilotHitRate).toFixed(1)}%
            </div>
            <div className="text-[11px] font-mono-num mt-2" style={{ color: 'var(--td-ink-3)' }}>
              Dedup waits: <span style={{ color: 'var(--td-ink-2)' }}>{pilotDedupWaits.toLocaleString()}</span>
            </div>
            <div className="text-[10.5px] font-mono-num mt-1" style={{ color: 'var(--td-ink-3)' }}>
              Lookahead {runCfg?.atlas_pilot_lookahead === false ? 'disabled' : 'active (L+1/L+2)'}
            </div>
          </div>

          {/* Co-Exec Overlap */}
          <div className="td-card-subtle p-4">
            <div className="text-[11px]" style={{ color: 'var(--td-ink-3)' }}>Co-Exec Overlap</div>
            <div className="font-mono-num text-[20px] font-semibold mt-1" style={{ color: 'var(--td-blue)' }}>
              {coexecOverlapPct.toFixed(1)}%
            </div>
            <div className="text-[11px] font-mono-num mt-2" style={{ color: 'var(--td-ink-3)' }}>
              GPU misses staged: <span style={{ color: 'var(--td-ink-2)' }}>{coexecGpuMisses.toLocaleString()}</span>
            </div>
            <div className="text-[10.5px] font-mono-num mt-1" style={{ color: 'var(--td-ink-3)' }}>
              Split-miss {runCfg?.atlas_coexec_overlap === false ? 'disabled' : 'overlapping CPU/GPU'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
