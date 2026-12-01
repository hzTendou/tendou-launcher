"""
Tendou Studio — Real-Time Live TPS Telemetry Hub & System Metrics Collector.

Provides thread-safe, zero-latency token throughput tracking (500 ms sliding window
live_decode_tps, EMA smoothing, session peak, 30 s @ 4 Hz sparkline ring buffer),
1 Hz cached GPU/RAM/CPU telemetry, MoE 3-tier cache statistics, PrefixCache & Swarm
queue snapshots, and a 500-line streaming log ring buffer.
"""

from __future__ import annotations

import asyncio
import atexit
from collections import deque
import ctypes
import logging
import os
import re
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _ActiveReqState:
    """Per-request telemetry state isolating TTFT and decode TPS across concurrent n_parallel slots."""

    __slots__ = (
        "request_id",
        "start_perf",
        "first_token_perf",
        "last_token_perf",
        "tokens",
        "ttft_ms",
        "prefill_recorded",
        "token_window",
        "live_tps",
    )

    def __init__(self, request_id: str, start_perf: float):
        self.request_id = request_id
        self.start_perf = start_perf
        self.first_token_perf = 0.0
        self.last_token_perf = start_perf
        self.tokens = 0
        self.ttft_ms = 0.0
        self.prefill_recorded = False
        self.token_window: Deque[Tuple[float, int]] = deque()
        self.live_tps = 0.0


class TelemetryHub:
    """Thread-safe real-time telemetry hub powering Tendou Studio's Live TPS counter."""

    def __init__(self, history_len: int = 120, log_capacity: int = 500):
        self._lock = threading.RLock()

        # Live TPS & Generation Counters (supports concurrent n_parallel req_id tracking)
        self._active_reqs: Dict[str, _ActiveReqState] = {}
        self._is_generating: bool = False
        self._active_request_id: Optional[str] = None
        self._req_start_perf: float = 0.0
        self._first_token_perf: float = 0.0
        self._last_token_perf: float = 0.0
        self._token_window: Deque[Tuple[float, int]] = deque()
        self._tokens_this_turn: int = 0
        self._tokens_session_total: int = 0
        self._requests_total: int = 0

        self._live_decode_tps: float = 0.0
        self._ema_decode_tps: float = 0.0
        self._last_ema_update_perf: float = 0.0
        self._peak_decode_tps: float = 0.0
        self._last_prefill_tps: float = 0.0
        self._last_ttft_ms: float = 0.0
        self._last_turn_decode_tps: float = 0.0
        self._last_turn_tokens: int = 0
        self._last_prefix_fork_kind: str = "cold"
        self._last_spec_effective_tps: float = 0.0
        self._last_spec_acceptance_rate: float = 0.0
        self._last_spec_draft_tokens: int = 0
        self._last_spec_accepted_tokens: int = 0
        self._prefill_recorded_this_turn: bool = False

        # Prime psutil CPU baseline so the first poll returns real CPU utilization
        try:
            import psutil  # type: ignore
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

        # 30s @ 4 Hz Sparkline Ring Buffer (120 points)
        self._tps_history: Deque[Dict[str, Any]] = deque(maxlen=history_len)
        self._last_history_push: float = 0.0

        # System Metrics (1 Hz cached — never blocks inference hot path)
        self._sys_cache_ts: float = 0.0
        self._gpu_used_mb: float = 0.0
        self._gpu_total_mb: float = 0.0
        self._gpu_peak_mb: float = 0.0
        self._gpu_util_pct: float = 0.0
        self._gpu_temp_c: float = 0.0
        self._gpu_name: str = "Detecting..."
        self._ram_used_gb: float = 0.0
        self._ram_avail_gb: float = 0.0
        self._ram_total_gb: float = 0.0
        self._ram_cached_gb: float = 0.0
        self._cpu_util_pct: float = 0.0
        self._engine_pid: Optional[int] = None
        self._engine_rss_mb: float = 0.0
        self._engine_locked_mb: float = 0.0
        self._engine_threads: int = 0
        self._engine_cpu_pct: float = 0.0
        self._hot_ram_mb: float = 0.0
        self._hot_ram_mode: str = "mmap"
        self._prev_proc_cpu_ticks: int = 0
        self._prev_proc_cpu_ts: float = 0.0
        self._psutil_proc: Any = None
        self._psutil_proc_pid: Optional[int] = None
        self._prev_sys_cpu: Optional[Tuple[int, int]] = None
        self._sys_refreshing: bool = False
        self._sys_poll_lock = threading.Lock()

        # Persistent NVML handle (zero subprocess overhead per 1 Hz poll)
        self._nvml_lock = threading.Lock()
        self._nvml_lib: Any = None
        self._nvml_handle: Any = None
        self._nvml_gpu_name: str = ""
        self._nvml_init_attempted: bool = False
        self._nvml_initialized: bool = False
        atexit.register(self.close)

        # MoE Cache & Dynamic-K Engine Telemetry (parsed from engine logs/IPC)
        self._moe_tier0_vram_hits: int = 0
        self._moe_tier1_ram_hits: int = 0
        self._moe_tier2_nvme_misses: int = 0
        self._avg_dynamic_k: float = 0.0
        self._prefix_cache_slots_used: int = 0
        self._prefix_cache_max_slots: int = 16

        # v0.18.0 Expert Atlas, PILOT-Next, Co-Exec & CUDA Graph Telemetry
        self._atlas_warm_hydrated: int = 0
        self._pilot_hit_rate: float = 0.0
        self._pilot_dedup_waits: int = 0
        self._coexec_overlap_pct: float = 0.0
        self._coexec_gpu_misses: int = 0
        self._kv_quant_mode: str = "auto"
        self._cuda_graph_active: bool = False

        # Log Ring Buffer (last 500 lines)
        self._logs: Deque[Dict[str, Any]] = deque(maxlen=log_capacity)
        self._log_seq: int = 0
        self._log_subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

        # Regex patterns for engine telemetry parsing
        self._re_prefill = re.compile(r"Prefill:\s+(\d+)\s+tokens\s+/\s+([0-9.]+)\s+s\s+=\s+([0-9.]+)\s+TPS", re.I)
        self._re_moe_hits = re.compile(r"vram_hit[s]?[=:]\s*(\d+).*ram_hit[s]?[=:]\s*(\d+).*miss(?:es)?[=:]\s*(\d+)", re.I)
        self._re_dyn_k = re.compile(r"(?:avg_k|dynamic_k|keep_k)[=:]\s*([0-9.]+)", re.I)
        self._re_hot_ram = re.compile(r"\[ATLAS-HOTRAM\].*?pinned=([0-9.]+)\s*MiB.*?mode=([a-zA-Z0-9_-]+)", re.I)
        self._re_p18_ram = re.compile(
            r"LockedRAM=\d+\s+slots\s+\(([0-9.]+)\s*MiB,\s*locked=([a-zA-Z0-9_-]+)(?:,\s*policy=([a-zA-Z0-9_-]+))?",
            re.I,
        )
        self._re_aexp_arena = re.compile(r"\[ATLAS-AEXP\].*?(\d+(?:\.\d+)?)\s*GiB", re.I)

    def _ensure_nvml(self) -> bool:
        with self._nvml_lock:
            if self._nvml_initialized and self._nvml_lib is not None and self._nvml_handle is not None:
                return True
            if self._nvml_init_attempted:
                return False
            self._nvml_init_attempted = True
            try:
                lib_name = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
                lib = ctypes.CDLL(lib_name)
                if lib.nvmlInit_v2() != 0:
                    return False
                handle = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
                    try:
                        lib.nvmlShutdown()
                    except Exception:
                        pass
                    return False
                name_buf = ctypes.create_string_buffer(96)
                gpu_name = ""
                if lib.nvmlDeviceGetName(handle, name_buf, 96) == 0:
                    gpu_name = name_buf.value.decode("utf-8", errors="ignore").strip()
                self._nvml_lib = lib
                self._nvml_handle = handle
                self._nvml_gpu_name = gpu_name
                self._nvml_initialized = True
                return True
            except Exception:
                return False

    def _poll_gpu_nvml(self) -> Optional[Tuple[str, float, float, float, float]]:
        if not self._ensure_nvml():
            return None
        with self._nvml_lock:
            lib = self._nvml_lib
            handle = self._nvml_handle
            if lib is None or handle is None:
                return None
            try:
                mem = _NvmlMemory()
                if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
                    return None
                gpu_used = mem.used / (1024.0 * 1024.0)
                gpu_total = mem.total / (1024.0 * 1024.0)
                util = _NvmlUtilization()
                gpu_util = float(util.gpu) if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0 else 0.0
                temp = ctypes.c_uint(0)
                gpu_temp = float(temp.value) if lib.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(temp)) == 0 else 0.0
                return (self._nvml_gpu_name, gpu_used, gpu_total, gpu_util, gpu_temp)
            except Exception:
                return None

    def close(self) -> None:
        """Releases persistent NVML handle cleanly on shutdown."""
        with self._nvml_lock:
            if self._nvml_initialized and self._nvml_lib is not None:
                try:
                    self._nvml_lib.nvmlShutdown()
                except Exception:
                    pass
            self._nvml_initialized = False
            self._nvml_handle = None
            self._nvml_lib = None

    # -----------------------------------------------------------------------
    # Zero-Overhead Inference Hot-Path Hooks
    # -----------------------------------------------------------------------

    def on_request_start(self, request_id: str, prompt_tokens: int = 0) -> None:
        now = time.perf_counter()
        with self._lock:
            was_idle = len(self._active_reqs) == 0
            self._active_reqs[request_id] = _ActiveReqState(request_id, now)
            self._is_generating = True
            self._active_request_id = request_id
            if was_idle:
                self._req_start_perf = now
                self._first_token_perf = 0.0
                self._last_token_perf = now
                self._prefill_recorded_this_turn = False
                self._token_window.clear()
                self._tokens_this_turn = 0
                self._live_decode_tps = 0.0
                self._last_ema_update_perf = 0.0
            self._requests_total += 1

    def on_prefill_done(
        self,
        ttft_ms: Optional[float] = None,
        prefill_tps: Optional[float] = None,
        prompt_tokens: int = 0,
        prefix_fork_kind: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> None:
        now = time.perf_counter()
        with self._lock:
            rid = request_id or self._active_request_id
            req = self._active_reqs.get(rid) if rid else None
            start_ts = req.start_perf if req is not None else self._req_start_perf
            if ttft_ms is not None and ttft_ms > 0:
                val_ttft = round(float(ttft_ms), 2)
                self._last_ttft_ms = val_ttft
                self._prefill_recorded_this_turn = True
                if req is not None:
                    req.ttft_ms = val_ttft
                    req.prefill_recorded = True
            elif start_ts > 0:
                val_ttft = round((now - start_ts) * 1000.0, 2)
                self._last_ttft_ms = val_ttft
                self._prefill_recorded_this_turn = True
                if req is not None:
                    req.ttft_ms = val_ttft
                    req.prefill_recorded = True
            if prefill_tps is not None and prefill_tps > 0:
                self._last_prefill_tps = round(float(prefill_tps), 2)
            elif prompt_tokens > 0 and self._last_ttft_ms > 0.1:
                self._last_prefill_tps = round(prompt_tokens / (self._last_ttft_ms / 1000.0), 2)
            if prefix_fork_kind:
                self._last_prefix_fork_kind = prefix_fork_kind

    def on_token(self, n_tokens: int = 1, request_id: Optional[str] = None) -> None:
        """Called on every emitted token chunk; updates per-slot and aggregate 1.0s sliding-window live TPS."""
        n = max(1, int(n_tokens))
        now = time.perf_counter()
        with self._lock:
            rid = request_id or self._active_request_id or "__default__"
            req = self._active_reqs.get(rid)
            if req is None:
                req = _ActiveReqState(rid, now)
                self._active_reqs[rid] = req
                if not self._is_generating:
                    self._is_generating = True
                    self._active_request_id = rid
                    self._req_start_perf = now
                    self._first_token_perf = 0.0
                    self._prefill_recorded_this_turn = False
                    self._token_window.clear()
                    self._tokens_this_turn = 0

            if req.first_token_perf == 0.0:
                req.first_token_perf = now
                if not req.prefill_recorded and req.start_perf > 0 and now >= req.start_perf:
                    req.ttft_ms = round((now - req.start_perf) * 1000.0, 2)
                    self._last_ttft_ms = req.ttft_ms
            if self._first_token_perf == 0.0:
                self._first_token_perf = now

            req.tokens += n
            req.last_token_perf = now
            req.token_window.append((now, n))
            cutoff = now - 1.0
            while len(req.token_window) > 1 and req.token_window[0][0] < cutoff:
                req.token_window.popleft()

            # Compute per-slot sliding window TPS (guard against sub-350ms speculative bursts)
            slot_tps: Optional[float] = None
            allow_live_peak = False
            if len(req.token_window) >= 2:
                span = now - req.token_window[0][0]
                win_tokens = sum(cnt for _, cnt in req.token_window) - req.token_window[0][1]
                if span >= 0.35 and win_tokens >= 6:
                    slot_tps = max(0.0, win_tokens / span)
                    allow_live_peak = (win_tokens >= 8)
                elif span >= 0.10 and win_tokens >= 8:
                    slot_tps = max(0.0, win_tokens / span)
                    allow_live_peak = True
                elif req.tokens >= 4 and req.first_token_perf > 0:
                    turn_span = now - req.first_token_perf
                    if turn_span >= 0.10:
                        slot_tps = max(0.0, (req.tokens - 1) / turn_span)
            elif req.tokens >= 4 and req.first_token_perf > 0:
                turn_span = now - req.first_token_perf
                if turn_span >= 0.10:
                    slot_tps = max(0.0, (req.tokens - 1) / turn_span)
            if slot_tps is not None:
                req.live_tps = round(slot_tps, 2)

            # Aggregate counters across all active slots
            self._tokens_this_turn = sum(r.tokens for r in self._active_reqs.values())
            self._tokens_session_total += n
            self._last_token_perf = now
            self._token_window.append((now, n))
            while len(self._token_window) > 1 and self._token_window[0][0] < cutoff:
                self._token_window.popleft()

            inst_tps: Optional[float] = None
            if len(self._active_reqs) == 1:
                inst_tps = slot_tps
            else:
                sum_slot_tps = sum(
                    r.live_tps
                    for r in self._active_reqs.values()
                    if r.live_tps > 0 and (now - r.last_token_perf) <= 1.5
                )
                if sum_slot_tps > 0:
                    inst_tps = sum_slot_tps
                elif len(self._token_window) >= 2:
                    agg_span = now - self._token_window[0][0]
                    agg_tokens = sum(cnt for _, cnt in self._token_window) - self._token_window[0][1]
                    if agg_span >= 0.35 and agg_tokens >= 6:
                        inst_tps = max(0.0, agg_tokens / agg_span)
                        allow_live_peak = (agg_tokens >= 8)

            if inst_tps is not None:
                self._live_decode_tps = round(inst_tps, 2)
                if self._ema_decode_tps <= 0.01:
                    self._ema_decode_tps = self._live_decode_tps
                    self._last_ema_update_perf = now
                elif (now - self._last_ema_update_perf) >= 0.25:
                    self._ema_decode_tps = round(0.25 * self._live_decode_tps + 0.75 * self._ema_decode_tps, 2)
                    self._last_ema_update_perf = now
                if allow_live_peak and self._live_decode_tps > self._peak_decode_tps:
                    self._peak_decode_tps = self._live_decode_tps

    def get_request_live_tps(self, request_id: Optional[str] = None) -> float:
        """Returns the canonical live decode TPS for a specific request or aggregate engine."""
        now = time.perf_counter()
        with self._lock:
            if request_id and request_id in self._active_reqs:
                req = self._active_reqs[request_id]
                if req.live_tps > 0 and (now - req.last_token_perf) <= 1.5:
                    return round(req.live_tps, 2)
            if self._is_generating and self._live_decode_tps > 0 and (now - self._last_token_perf) <= 1.5:
                return round(self._live_decode_tps, 2)
            return 0.0

    def _apply_v18_metrics_locked(
        self,
        *,
        atlas_warm_hydrated: Optional[int] = None,
        pilot_hit_rate: Optional[float] = None,
        pilot_dedup_waits: Optional[int] = None,
        coexec_overlap_pct: Optional[float] = None,
        coexec_gpu_misses: Optional[int] = None,
        kv_quant_mode: Optional[str] = None,
        cuda_graph_active: Optional[bool] = None,
    ) -> None:
        if atlas_warm_hydrated is not None:
            self._atlas_warm_hydrated = max(0, int(atlas_warm_hydrated))
        if pilot_hit_rate is not None:
            self._pilot_hit_rate = round(max(0.0, float(pilot_hit_rate)), 4)
        if pilot_dedup_waits is not None:
            self._pilot_dedup_waits = max(0, int(pilot_dedup_waits))
        if coexec_overlap_pct is not None:
            self._coexec_overlap_pct = round(max(0.0, min(100.0, float(coexec_overlap_pct))), 2)
        if coexec_gpu_misses is not None:
            self._coexec_gpu_misses = max(0, int(coexec_gpu_misses))
        if kv_quant_mode is not None and str(kv_quant_mode).strip():
            self._kv_quant_mode = str(kv_quant_mode).strip()
        if cuda_graph_active is not None:
            self._cuda_graph_active = bool(cuda_graph_active)

    def update_v18_metrics(
        self,
        *,
        atlas_warm_hydrated: Optional[int] = None,
        pilot_hit_rate: Optional[float] = None,
        pilot_dedup_waits: Optional[int] = None,
        coexec_overlap_pct: Optional[float] = None,
        coexec_gpu_misses: Optional[int] = None,
        kv_quant_mode: Optional[str] = None,
        cuda_graph_active: Optional[bool] = None,
    ) -> None:
        """Thread-safe update of v0.18.0 Expert Atlas, PILOT-Next, Co-Exec, and CUDA Graph metrics."""
        with self._lock:
            self._apply_v18_metrics_locked(
                atlas_warm_hydrated=atlas_warm_hydrated,
                pilot_hit_rate=pilot_hit_rate,
                pilot_dedup_waits=pilot_dedup_waits,
                coexec_overlap_pct=coexec_overlap_pct,
                coexec_gpu_misses=coexec_gpu_misses,
                kv_quant_mode=kv_quant_mode,
                cuda_graph_active=cuda_graph_active,
            )

    def on_request_done(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_ms: Optional[float] = None,
        decode_tps: Optional[float] = None,
        prefill_tps: Optional[float] = None,
        prefix_fork_kind: Optional[str] = None,
        prefix_tree_slots: Optional[int] = None,
        tier0_vram_hits: Optional[int] = None,
        tier1_ram_hits: Optional[int] = None,
        tier2_nvme_misses: Optional[int] = None,
        avg_dynamic_k: Optional[float] = None,
        aexp_arena_mb: Optional[float] = None,
        spec_effective_tps: Optional[float] = None,
        spec_acceptance_rate: Optional[float] = None,
        spec_draft_tokens: Optional[int] = None,
        spec_accepted_tokens: Optional[int] = None,
        atlas_warm_hydrated: Optional[int] = None,
        pilot_hit_rate: Optional[float] = None,
        pilot_dedup_waits: Optional[int] = None,
        coexec_overlap_pct: Optional[float] = None,
        coexec_gpu_misses: Optional[int] = None,
        kv_quant_mode: Optional[str] = None,
        cuda_graph_active: Optional[bool] = None,
        failed: bool = False,
        request_id: Optional[str] = None,
    ) -> None:
        now = time.perf_counter()
        with self._lock:
            rid = request_id or self._active_request_id
            req = self._active_reqs.pop(rid, None) if rid else None
            if req is None and request_id is None and self._active_reqs:
                first_key = next(iter(self._active_reqs))
                req = self._active_reqs.pop(first_key, None)

            req_tokens = req.tokens if req is not None else self._tokens_this_turn
            req_first_tok = req.first_token_perf if req is not None else self._first_token_perf

            if completion_tokens and completion_tokens > 0:
                delta = int(completion_tokens) - req_tokens
                self._tokens_session_total = max(0, self._tokens_session_total + delta)
            if failed and req_tokens == 0 and not completion_tokens:
                self._requests_total = max(0, self._requests_total - 1)

            if ttft_ms is not None and ttft_ms > 0:
                self._last_ttft_ms = round(float(ttft_ms), 2)
            elif req is not None and req.ttft_ms > 0:
                self._last_ttft_ms = req.ttft_ms
            if prefill_tps is not None and prefill_tps > 0:
                self._last_prefill_tps = round(float(prefill_tps), 2)
            elif prompt_tokens > 0 and self._last_ttft_ms > 0.1:
                self._last_prefill_tps = round(prompt_tokens / (self._last_ttft_ms / 1000.0), 2)

            if decode_tps is not None and decode_tps > 0:
                final_tps = round(float(decode_tps), 2)
            elif req_first_tok > 0 and now > req_first_tok:
                eff_toks = max(1, (completion_tokens or req_tokens) - 1)
                final_tps = round(eff_toks / max(0.005, now - req_first_tok), 2)
            else:
                final_tps = req.live_tps if req is not None else self._live_decode_tps

            eff_completed = int(completion_tokens or req_tokens)
            self._last_turn_decode_tps = final_tps
            self._last_turn_tokens = eff_completed
            peak_eligible = (
                (decode_tps is not None and decode_tps > 0)
                or (req_first_tok > 0 and (now - req_first_tok) >= 0.08)
            )
            if final_tps > 0 and peak_eligible and (eff_completed >= 4 or self._peak_decode_tps == 0.0):
                if final_tps > self._peak_decode_tps:
                    self._peak_decode_tps = final_tps
            if final_tps > 0:
                self._ema_decode_tps = round(0.4 * final_tps + 0.6 * (self._ema_decode_tps or final_tps), 2)
                self._last_history_push = now
                self._tps_history.append({
                    "ts": round(time.time(), 2),
                    "tps": final_tps,
                    "vram_mb": self._gpu_used_mb,
                    "generating": bool(self._active_reqs),
                })
            if prefix_fork_kind:
                self._last_prefix_fork_kind = prefix_fork_kind
            if prefix_tree_slots is not None:
                self._prefix_cache_slots_used = max(0, int(prefix_tree_slots))
            if tier0_vram_hits is not None:
                self._moe_tier0_vram_hits = max(0, int(tier0_vram_hits))
            if tier1_ram_hits is not None:
                self._moe_tier1_ram_hits = max(0, int(tier1_ram_hits))
            if tier2_nvme_misses is not None:
                self._moe_tier2_nvme_misses = max(0, int(tier2_nvme_misses))
            if avg_dynamic_k is not None and avg_dynamic_k > 0:
                self._avg_dynamic_k = round(float(avg_dynamic_k), 2)
            if aexp_arena_mb is not None and aexp_arena_mb > 0:
                self._hot_ram_mb = round(float(aexp_arena_mb), 1)
                if self._hot_ram_mode == "mmap":
                    self._hot_ram_mode = "aexp-slru"
            if spec_effective_tps is not None:
                if spec_draft_tokens == 0:
                    self._last_spec_effective_tps = 0.0
                else:
                    self._last_spec_effective_tps = round(float(spec_effective_tps), 2) if spec_effective_tps > 0 else 0.0
            if spec_acceptance_rate is not None:
                self._last_spec_acceptance_rate = round(float(spec_acceptance_rate), 4) if spec_acceptance_rate > 0 else 0.0
            if spec_draft_tokens is not None:
                self._last_spec_draft_tokens = max(0, int(spec_draft_tokens))
            if spec_accepted_tokens is not None:
                self._last_spec_accepted_tokens = max(0, int(spec_accepted_tokens))
            self._apply_v18_metrics_locked(
                atlas_warm_hydrated=atlas_warm_hydrated,
                pilot_hit_rate=pilot_hit_rate,
                pilot_dedup_waits=pilot_dedup_waits,
                coexec_overlap_pct=coexec_overlap_pct,
                coexec_gpu_misses=coexec_gpu_misses,
                kv_quant_mode=kv_quant_mode,
                cuda_graph_active=cuda_graph_active,
            )

            if not self._active_reqs:
                self._is_generating = False
                self._active_request_id = None
                self._live_decode_tps = 0.0
                self._token_window.clear()
                self._tokens_this_turn = 0
            else:
                remaining_id = next(reversed(self._active_reqs))
                self._active_request_id = remaining_id
                self._is_generating = True
                self._tokens_this_turn = sum(r.tokens for r in self._active_reqs.values())
                self._live_decode_tps = round(
                    sum(r.live_tps for r in self._active_reqs.values() if (now - r.last_token_perf) <= 1.5),
                    2,
                )

    # -----------------------------------------------------------------------
    # Log Ring Buffer & Engine Metric Extraction
    # -----------------------------------------------------------------------

    def push_log(self, line: str, source: str = "engine", level: str = "INFO") -> None:
        text = (line or "").rstrip("\r\n")
        if not text:
            return

        # Opportunistically parse native engine metrics from stderr lines
        if source == "engine":
            m_pf = self._re_prefill.search(text)
            if m_pf:
                try:
                    with self._lock:
                        self._last_prefill_tps = round(float(m_pf.group(3)), 2)
                except ValueError:
                    pass
            m_hits = self._re_moe_hits.search(text)
            if m_hits:
                try:
                    with self._lock:
                        self._moe_tier0_vram_hits = int(m_hits.group(1))
                        self._moe_tier1_ram_hits = int(m_hits.group(2))
                        self._moe_tier2_nvme_misses = int(m_hits.group(3))
                except ValueError:
                    pass
            m_dk = self._re_dyn_k.search(text)
            if m_dk:
                try:
                    with self._lock:
                        self._avg_dynamic_k = round(float(m_dk.group(1)), 2)
                except ValueError:
                    pass
            m_hr = self._re_hot_ram.search(text)
            if m_hr:
                try:
                    with self._lock:
                        self._hot_ram_mb = round(float(m_hr.group(1)), 1)
                        self._hot_ram_mode = str(m_hr.group(2))
                except ValueError:
                    pass
            else:
                m_p18 = self._re_p18_ram.search(text)
                if m_p18:
                    try:
                        val_mb = float(m_p18.group(1))
                        if val_mb > 0:
                            locked_flag = str(m_p18.group(2) or "").strip().lower()
                            policy_str = (m_p18.group(3) or "").strip()
                            if not policy_str:
                                policy_str = "mlock" if locked_flag in ("yes", "1", "true") else "mmap"
                            with self._lock:
                                self._hot_ram_mb = round(val_mb, 1)
                                self._hot_ram_mode = policy_str
                    except ValueError:
                        pass
                else:
                    m_aexp = self._re_aexp_arena.search(text)
                    if m_aexp:
                        try:
                            val_mb = float(m_aexp.group(1)) * 1024.0
                            if val_mb > 0:
                                with self._lock:
                                    self._hot_ram_mb = round(val_mb, 1)
                                    self._hot_ram_mode = "aexp-slru"
                        except ValueError:
                            pass

        with self._lock:
            self._log_seq += 1
            entry = {
                "seq": self._log_seq,
                "ts": round(time.time(), 3),
                "source": source,
                "level": level,
                "line": text,
            }
            self._logs.append(entry)
            subs = list(self._log_subscribers)

        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._enqueue_nonblock, q, entry)
            except RuntimeError:
                pass

    @staticmethod
    def _enqueue_nonblock(q: asyncio.Queue, item: Dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def get_recent_logs(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._logs)
        return items[-max(1, min(limit, 500)):]

    def subscribe_logs(self) -> Tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._log_subscribers.append((loop, q))
        return loop, q

    def unsubscribe_logs(self, sub: Tuple[asyncio.AbstractEventLoop, asyncio.Queue]) -> None:
        with self._lock:
            if sub in self._log_subscribers:
                self._log_subscribers.remove(sub)

    # -----------------------------------------------------------------------
    # 1 Hz Cached System Telemetry (GPU / RAM / CPU)
    # -----------------------------------------------------------------------

    def _poll_system_metrics_sync(self) -> None:
        with self._sys_poll_lock:
            self._poll_system_metrics_locked()

    def _poll_system_metrics_locked(self) -> None:
        gpu_used, gpu_total, gpu_util, gpu_temp, gpu_name = 0.0, 0.0, 0.0, 0.0, ""
        ram_total, ram_avail, ram_used, ram_cached, cpu_pct = 0.0, 0.0, 0.0, 0.0, 0.0
        eng_rss_mb, eng_lck_mb, eng_threads, eng_cpu_pct = 0.0, 0.0, 0, 0.0
        with self._lock:
            epid = self._engine_pid
            prev_ticks = self._prev_proc_cpu_ticks
            prev_ts = self._prev_proc_cpu_ts
            prev_sys_cpu = self._prev_sys_cpu
            cached_ps_proc = self._psutil_proc if self._psutil_proc_pid == epid else None
        new_ticks = prev_ticks
        new_sys_cpu = prev_sys_cpu
        now_m = time.monotonic()

        try:
            # 1. GPU via persistent NVML handle (fallback to nvidia-smi only if NVML unavailable)
            nvml_sample = self._poll_gpu_nvml()
            if nvml_sample is not None:
                gpu_name, gpu_used, gpu_total, gpu_util, gpu_temp = nvml_sample
            else:
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        stderr=subprocess.DEVNULL,
                        text=True,
                        timeout=1.2,
                    ).strip()
                    if out:
                        parts = [p.strip() for p in out.splitlines()[0].split(",")]
                        if len(parts) >= 5:
                            gpu_name = parts[0]
                            gpu_used = float(parts[1])
                            gpu_total = float(parts[2])
                            gpu_util = float(parts[3]) if parts[3] not in ("", "N/A", "[N/A]") else 0.0
                            gpu_temp = float(parts[4]) if parts[4] not in ("", "N/A", "[N/A]") else 0.0
                except Exception:
                    pass

            # 2. RAM, Page Cache & CPU via psutil or OS-native fallback (/proc/meminfo+/proc/stat or GlobalMemoryStatusEx)
            try:
                import psutil
                vm = psutil.virtual_memory()
                ram_total = vm.total / (1024.0 ** 3)
                ram_avail = vm.available / (1024.0 ** 3)
                ram_used = (vm.total - vm.available) / (1024.0 ** 3)
                cached_bytes = getattr(vm, "cached", 0) + getattr(vm, "buffers", 0)
                ram_cached = cached_bytes / (1024.0 ** 3)
                cpu_pct = float(psutil.cpu_percent(interval=None))
            except Exception:
                if os.name == "nt":
                    try:
                        class _MEMSTAT(ctypes.Structure):
                            _fields_ = [
                                ("dwLength", ctypes.c_ulong),
                                ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong),
                                ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong),
                                ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong),
                                ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                            ]
                        st = _MEMSTAT()
                        st.dwLength = ctypes.sizeof(_MEMSTAT)
                        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                            ram_total = st.ullTotalPhys / (1024.0 ** 3)
                            ram_avail = st.ullAvailPhys / (1024.0 ** 3)
                            ram_used = ram_total - ram_avail
                    except Exception:
                        pass
                else:
                    try:
                        meminfo: Dict[str, int] = {}
                        with open("/proc/meminfo", "r", encoding="utf-8") as f:
                            for line in f:
                                parts = line.split()
                                if len(parts) >= 2:
                                    meminfo[parts[0].rstrip(":")] = int(parts[1])
                        ram_total = meminfo.get("MemTotal", 0) / (1024.0 ** 2)
                        ram_avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0)) / (1024.0 ** 2)
                        ram_used = max(0.0, ram_total - ram_avail)
                        ram_cached = (meminfo.get("Cached", 0) + meminfo.get("Buffers", 0)) / (1024.0 ** 2)
                    except Exception:
                        pass
                    try:
                        with open("/proc/stat", "r", encoding="utf-8") as f:
                            first = f.readline().split()
                        if first and first[0] == "cpu" and len(first) >= 5:
                            vals = [int(v) for v in first[1:8]]
                            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                            total = sum(vals)
                            new_sys_cpu = (idle, total)
                            if prev_sys_cpu is not None and total > prev_sys_cpu[1]:
                                d_total = total - prev_sys_cpu[1]
                                d_idle = idle - prev_sys_cpu[0]
                                cpu_pct = max(0.0, min(100.0, 100.0 * (1.0 - d_idle / float(d_total))))
                    except Exception:
                        pass

            # 3. Real engine subprocess RSS, VmLck (Hot RAM), thread count & CPU%
            if epid and epid > 0:
                if os.name != "nt":
                    try:
                        with open(f"/proc/{epid}/status", "r", encoding="utf-8") as f:
                            for line in f:
                                if line.startswith("VmRSS:"):
                                    eng_rss_mb = int(line.split()[1]) / 1024.0
                                elif line.startswith("VmLck:"):
                                    eng_lck_mb = int(line.split()[1]) / 1024.0
                                elif line.startswith("Threads:"):
                                    eng_threads = int(line.split()[1])
                        with open(f"/proc/{epid}/stat", "r", encoding="utf-8") as f:
                            parts = f.read().rsplit(")", 1)[1].split()
                            new_ticks = int(parts[11]) + int(parts[12])
                        clk = os.sysconf("SC_CLK_TCK")
                        ncpu = max(1, os.cpu_count() or 1)
                        if prev_ts > 0 and now_m > prev_ts and new_ticks >= prev_ticks:
                            dt = now_m - prev_ts
                            eng_cpu_pct = min(100.0, 100.0 * ((new_ticks - prev_ticks) / float(clk)) / (dt * ncpu))
                    except Exception:
                        new_ticks = 0
                else:
                    try:
                        import psutil
                        if cached_ps_proc is None:
                            cached_ps_proc = psutil.Process(epid)
                            cached_ps_proc.cpu_percent(interval=None)  # prime baseline
                        mi = cached_ps_proc.memory_info()
                        eng_rss_mb = mi.rss / (1024.0 * 1024.0)
                        eng_threads = cached_ps_proc.num_threads()
                        ncpu = max(1, os.cpu_count() or 1)
                        eng_cpu_pct = min(100.0, float(cached_ps_proc.cpu_percent(interval=None)) / ncpu)
                    except Exception:
                        cached_ps_proc = None
        finally:
            with self._lock:
                if gpu_name:
                    self._gpu_name = gpu_name
                if gpu_total > 0:
                    self._gpu_used_mb = round(gpu_used, 1)
                    self._gpu_total_mb = round(gpu_total, 1)
                    self._gpu_peak_mb = round(max(self._gpu_peak_mb, gpu_used), 1)
                    self._gpu_util_pct = round(gpu_util, 1)
                    self._gpu_temp_c = round(gpu_temp, 1)
                if ram_total > 0:
                    self._ram_total_gb = round(ram_total, 2)
                    self._ram_avail_gb = round(ram_avail, 2)
                    self._ram_used_gb = round(ram_used, 2)
                    self._ram_cached_gb = round(ram_cached, 2)
                self._cpu_util_pct = round(cpu_pct, 1)
                self._engine_rss_mb = round(eng_rss_mb, 1)
                self._engine_locked_mb = round(eng_lck_mb, 1)
                if self._hot_ram_mode == "mmap" and eng_lck_mb >= 256.0:
                    self._hot_ram_mode = "zero-copy-mlock"
                self._engine_threads = int(eng_threads)
                self._engine_cpu_pct = round(eng_cpu_pct, 1)
                self._prev_proc_cpu_ticks = new_ticks
                self._prev_proc_cpu_ts = now_m
                self._prev_sys_cpu = new_sys_cpu
                self._psutil_proc = cached_ps_proc
                self._psutil_proc_pid = epid if cached_ps_proc is not None else None
                self._sys_cache_ts = now_m
                self._sys_refreshing = False

    def reset_gpu_peak(self) -> None:
        with self._lock:
            self._gpu_peak_mb = 0.0
            self._hot_ram_mb = 0.0
            self._hot_ram_mode = "mmap"
            self._prev_proc_cpu_ticks = 0
            self._prev_proc_cpu_ts = 0.0
            self._psutil_proc = None
            self._psutil_proc_pid = None
            self._sys_cache_ts = 0.0

    def reset_engine_session(self) -> None:
        """Reset per-engine telemetry counters cleanly across stop / start / hot-swap."""
        with self._lock:
            self._active_reqs.clear()
            self._is_generating = False
            self._active_request_id = None
            self._token_window.clear()
            self._tokens_this_turn = 0
            self._live_decode_tps = 0.0
            self._ema_decode_tps = 0.0
            self._last_ema_update_perf = 0.0
            self._peak_decode_tps = 0.0
            self._last_prefill_tps = 0.0
            self._last_ttft_ms = 0.0
            self._last_turn_decode_tps = 0.0
            self._last_turn_tokens = 0
            self._last_prefix_fork_kind = "cold"
            self._last_spec_effective_tps = 0.0
            self._last_spec_acceptance_rate = 0.0
            self._last_spec_draft_tokens = 0
            self._last_spec_accepted_tokens = 0
            self._prefill_recorded_this_turn = False
            self._tps_history.clear()
            self._last_history_push = 0.0
            self._moe_tier0_vram_hits = 0
            self._moe_tier1_ram_hits = 0
            self._moe_tier2_nvme_misses = 0
            self._avg_dynamic_k = 0.0
            self._prefix_cache_slots_used = 0
            self._atlas_warm_hydrated = 0
            self._pilot_hit_rate = 0.0
            self._pilot_dedup_waits = 0
            self._coexec_overlap_pct = 0.0
            self._coexec_gpu_misses = 0
            self._kv_quant_mode = "auto"
            self._cuda_graph_active = False
            self._gpu_peak_mb = 0.0
            self._hot_ram_mb = 0.0
            self._hot_ram_mode = "mmap"
            self._engine_rss_mb = 0.0
            self._engine_locked_mb = 0.0
            self._engine_threads = 0
            self._engine_cpu_pct = 0.0
            self._prev_proc_cpu_ticks = 0
            self._prev_proc_cpu_ts = 0.0
            self._psutil_proc = None
            self._psutil_proc_pid = None
            self._sys_cache_ts = 0.0

    def maybe_refresh_system_metrics(self, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._sys_cache_ts) < 1.0:
                return
            if not force and self._sys_refreshing:
                return
            self._sys_refreshing = True
        if force:
            self._poll_system_metrics_sync()
        else:
            t = threading.Thread(target=self._poll_system_metrics_sync, daemon=True)
            t.start()

    def set_engine_pid(self, pid: Optional[int]) -> None:
        with self._lock:
            if pid != self._engine_pid:
                self._engine_pid = pid
                self._prev_proc_cpu_ticks = 0
                self._prev_proc_cpu_ts = 0.0
                self._psutil_proc = None
                self._psutil_proc_pid = None
                if pid is None:
                    self._engine_rss_mb = 0.0
                    self._engine_locked_mb = 0.0
                    self._engine_threads = 0
                    self._engine_cpu_pct = 0.0
                    self._hot_ram_mb = 0.0
                    self._hot_ram_mode = "mmap"

    # -----------------------------------------------------------------------
    # Unified 4 Hz Snapshot for SSE & REST
    # -----------------------------------------------------------------------

    def snapshot(
        self,
        backend: Any = None,
        engine_status: str = "ready",
        active_http_requests: int = 0,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        # Track active subprocess PID for real engine RSS / Hot-RAM / CPU polling
        pid_changed = False
        if backend is not None:
            proc_obj = getattr(backend, "proc", None)
            cur_pid = getattr(proc_obj, "pid", None) if proc_obj is not None else None
            with self._lock:
                if cur_pid != self._engine_pid:
                    self._engine_pid = cur_pid
                    self._prev_proc_cpu_ticks = 0
                    self._prev_proc_cpu_ts = 0.0
                    self._psutil_proc = None
                    self._psutil_proc_pid = None
                    pid_changed = True
                    if cur_pid is None:
                        self._engine_rss_mb = 0.0
                        self._engine_locked_mb = 0.0
                        self._engine_threads = 0
                        self._engine_cpu_pct = 0.0
                        self._hot_ram_mb = 0.0
                        self._hot_ram_mode = "mmap"

        self.maybe_refresh_system_metrics(force=(self._sys_cache_ts == 0.0 or pid_changed))
        now = time.perf_counter()

        # Pull Swarm & PrefixCache live state from backend
        gate_state: Dict[str, Any] = {
            "queue_depth": 0,
            "active_session_id": None,
            "last_session_id": None,
            "waiters": [],
        }
        prefix_forks = {"root_anchor": 0, "turn_boundary": 0, "exact": 0, "cold": 0}
        if backend is not None:
            gate = getattr(backend, "engine_gate", None)
            if gate is not None and hasattr(gate, "debug_state"):
                try:
                    gate_state = gate.debug_state()
                except Exception:
                    pass
            pf = getattr(backend, "prefix_fork_counts", None)
            if isinstance(pf, dict):
                prefix_forks = dict(pf)

        with self._lock:
            # Decay stale live TPS if no token arrived in > 1.5s while flagged generating
            live_tps = self._live_decode_tps
            if self._is_generating and self._last_token_perf > 0 and (now - self._last_token_perf) > 1.5:
                live_tps = 0.0

            if record_history and (now - self._last_history_push) >= 0.22:
                self._last_history_push = now
                self._tps_history.append({
                    "ts": round(time.time(), 2),
                    "tps": live_tps if self._is_generating else 0.0,
                    "vram_mb": self._gpu_used_mb,
                    "generating": self._is_generating,
                })

            total_moe = self._moe_tier0_vram_hits + self._moe_tier1_ram_hits + self._moe_tier2_nvme_misses
            if total_moe > 0:
                t0_pct = round(100.0 * self._moe_tier0_vram_hits / total_moe, 1)
                t1_pct = round(100.0 * self._moe_tier1_ram_hits / total_moe, 1)
                t2_pct = round(100.0 * self._moe_tier2_nvme_misses / total_moe, 1)
            else:
                t0_pct = t1_pct = t2_pct = 0.0

            prefix_total = sum(prefix_forks.values())
            prefix_hits = prefix_forks.get("exact", 0) + prefix_forks.get("turn_boundary", 0) + prefix_forks.get("root_anchor", 0)
            prefix_hit_pct = round(100.0 * prefix_hits / prefix_total, 1) if prefix_total > 0 else 0.0
            slots_used = min(self._prefix_cache_max_slots, max(0, self._prefix_cache_slots_used))

            effective_hot_ram_mb = round(max(self._hot_ram_mb, self._engine_locked_mb), 1)
            per_slot_tps = {
                rid: (r.live_tps if (now - r.last_token_perf) <= 1.5 else 0.0)
                for rid, r in self._active_reqs.items()
            }
            per_req_ttft = {
                rid: r.ttft_ms
                for rid, r in self._active_reqs.items()
                if r.ttft_ms > 0
            }
            active_req_count = len(self._active_reqs)
            max_slots = int(gate_state.get("max_slots", getattr(backend, "n_parallel", 1) if backend is not None else 1))
            active_slots = int(gate_state.get("active_slots", active_req_count))

            return {
                "ts": round(time.time(), 3),
                "engine_status": engine_status,
                "tps": {
                    "live_decode_tps": live_tps,
                    "aggregate_decode_tps": live_tps,
                    "ema_decode_tps": self._ema_decode_tps,
                    "peak_decode_tps": self._peak_decode_tps,
                    "last_prefill_tps": self._last_prefill_tps,
                    "last_ttft_ms": self._last_ttft_ms,
                    "last_turn_decode_tps": self._last_turn_decode_tps,
                    "last_turn_tokens": self._last_turn_tokens,
                    "last_spec_effective_tps": self._last_spec_effective_tps,
                    "last_spec_acceptance_rate": self._last_spec_acceptance_rate,
                    "last_spec_draft_tokens": self._last_spec_draft_tokens,
                    "last_spec_accepted_tokens": self._last_spec_accepted_tokens,
                    "is_generating": self._is_generating,
                    "active_requests": active_req_count,
                    "per_slot_decode_tps": per_slot_tps,
                    "slot_decode_tps": per_slot_tps,
                    "active_request_ttft_ms": per_req_ttft,
                    "tokens_this_turn": self._tokens_this_turn,
                    "tokens_session_total": self._tokens_session_total,
                    "requests_total": self._requests_total,
                    "active_request_id": self._active_request_id,
                    "last_prefix_fork_kind": self._last_prefix_fork_kind,
                    "tps_history": list(self._tps_history),
                },
                "gpu": {
                    "name": self._gpu_name,
                    "used_mb": self._gpu_used_mb,
                    "total_mb": self._gpu_total_mb,
                    "peak_mb": self._gpu_peak_mb,
                    "util_pct": self._gpu_util_pct,
                    "temp_c": self._gpu_temp_c,
                },
                "system": {
                    "ram_used_gb": self._ram_used_gb,
                    "ram_available_gb": self._ram_avail_gb,
                    "ram_total_gb": self._ram_total_gb,
                    "ram_cached_gb": self._ram_cached_gb,
                    "cpu_util_pct": self._cpu_util_pct,
                    "engine_rss_mb": self._engine_rss_mb,
                    "engine_locked_mb": self._engine_locked_mb,
                    "engine_threads": self._engine_threads,
                    "engine_cpu_pct": self._engine_cpu_pct,
                    "hot_ram_mb": effective_hot_ram_mb,
                    "hot_ram_mode": self._hot_ram_mode,
                },
                "moe_cache": {
                    "tier0_vram_hits": self._moe_tier0_vram_hits,
                    "tier1_ram_hits": self._moe_tier1_ram_hits,
                    "tier2_nvme_misses": self._moe_tier2_nvme_misses,
                    "tier0_vram_pct": t0_pct,
                    "tier1_ram_pct": t1_pct,
                    "tier2_nvme_pct": t2_pct,
                    "avg_dynamic_k": self._avg_dynamic_k,
                },
                "prefix_cache": {
                    "max_slots": self._prefix_cache_max_slots,
                    "slots_used": slots_used,
                    "hit_rate_pct": prefix_hit_pct,
                    "fork_counts": prefix_forks,
                },
                "swarm": {
                    "active_http_requests": active_http_requests,
                    "active_requests": active_req_count,
                    "active_slots": active_slots,
                    "max_slots": max_slots,
                    "n_parallel": max_slots,
                    "queue_depth": gate_state.get("queue_depth", 0),
                    "queued_by_priority": gate_state.get("queued_by_priority", {"0": 0, "1": 0, "2": 0}),
                    "active_req_ids": gate_state.get("active_req_ids", list(self._active_reqs.keys())),
                    "active_session_id": gate_state.get("active_session_id"),
                    "last_session_id": gate_state.get("last_session_id"),
                    "waiters": gate_state.get("waiters", []),
                },
                "atlas_warm_hydrated": self._atlas_warm_hydrated,
                "pilot_hit_rate": self._pilot_hit_rate,
                "pilot_dedup_waits": self._pilot_dedup_waits,
                "coexec_overlap_pct": self._coexec_overlap_pct,
                "coexec_gpu_misses": self._coexec_gpu_misses,
                "kv_quant_mode": self._kv_quant_mode,
                "cuda_graph_active": self._cuda_graph_active,
                "atlas": {
                    "atlas_warm_hydrated": self._atlas_warm_hydrated,
                    "pilot_hit_rate": self._pilot_hit_rate,
                    "pilot_dedup_waits": self._pilot_dedup_waits,
                    "coexec_overlap_pct": self._coexec_overlap_pct,
                    "coexec_gpu_misses": self._coexec_gpu_misses,
                    "kv_quant_mode": self._kv_quant_mode,
                    "cuda_graph_active": self._cuda_graph_active,
                },
            }


class TelemetryLogHandler(logging.Handler):
    """Forwards FastAPI/atlas.server logs into TelemetryHub's ring buffer."""

    def __init__(self, hub: TelemetryHub):
        super().__init__()
        self.hub = hub

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.hub.push_log(msg, source="server", level=record.levelname)
        except Exception:
            pass
