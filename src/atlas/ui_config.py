"""
Tendou Studio — Configuration Schema, CLI Flag Serializer & Profile Store.

Covers every CLI flag exposed by src/atlas/server.py (create_parser) with
typed Pydantic v2 validation, dynamic UI metadata, hardware safety guardrails,
Linux/Windows CLI preview serialization, and atomic JSON profile persistence.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import struct
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("atlas.ui_config")
_MTP_MODE_ALIAS_WARNED = False

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE_PATH = REPO_ROOT / "config" / "studio_profile.json"


def warn_mtp_mode_alias_once(mtp_mode: str, mtp: str) -> None:
    """Logs a single deduplicated warning when legacy mtp_mode alias overrides mtp."""
    global _MTP_MODE_ALIAS_WARNED
    if not _MTP_MODE_ALIAS_WARNED:
        _MTP_MODE_ALIAS_WARNED = True
        logger.warning(
            "Deprecated 'mtp_mode=%s' alias is overriding 'mtp=%s'; prefer setting 'mtp' directly.",
            mtp_mode,
            mtp,
        )


def _allowed_exe_directories(repo_root: Path = REPO_ROOT) -> List[Path]:
    """Returns resolved allowlisted directories for tendou-engine binaries."""
    candidates: List[Path] = []
    releases_dir = repo_root / "releases"
    if releases_dir.is_dir():
        for p in releases_dir.glob("*/bin"):
            if p.is_dir():
                candidates.append(p)
        for p in releases_dir.glob("*/bin/*"):
            if p.is_dir():
                candidates.append(p)
    llama_dir = repo_root / "llama.cpp"
    if llama_dir.is_dir():
        for p in llama_dir.glob("build*/bin*"):
            if p.is_dir():
                candidates.append(p)
        for p in llama_dir.glob("build*/bin*/*"):
            if p.is_dir():
                candidates.append(p)
    extra_env = os.environ.get("TENDOU_ALLOWED_EXE_DIRS", "")
    if extra_env:
        for raw_dir in extra_env.split(os.pathsep):
            raw_dir = raw_dir.strip()
            if raw_dir:
                p = Path(raw_dir).expanduser()
                if p.is_dir():
                    candidates.append(p)
    resolved_dirs: List[Path] = []
    seen: set[str] = set()
    for d in candidates:
        try:
            rd = d.resolve(strict=True)
        except OSError:
            continue
        key = str(rd)
        if key not in seen:
            seen.add(key)
            resolved_dirs.append(rd)
    return resolved_dirs


def validate_exe_path(exe_path: Optional[str], repo_root: Path = REPO_ROOT) -> Optional[str]:
    """
    Validates that exe_path points to an existing executable binary inside an allowlisted directory
    (releases/*/bin/, llama.cpp/build*/bin*/, or TENDOU_ALLOWED_EXE_DIRS).
    Returns normalized resolved path string or None if empty; raises ValueError otherwise.
    """
    if exe_path is None:
        return None
    raw = str(exe_path).strip()
    if not raw:
        return None
    try:
        candidate = Path(raw).expanduser()
        if not candidate.exists() or not candidate.is_file():
            raise ValueError(f"exe_path does not exist or is not a regular file: {raw}")
        resolved = candidate.resolve(strict=True)
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"Invalid exe_path '{raw}': {exc}") from exc

    if os.name == "nt":
        if resolved.suffix.lower() not in (".exe", ".com"):
            raise ValueError(f"exe_path must be an executable binary (.exe): {raw}")
    else:
        if not os.access(resolved, os.X_OK):
            raise ValueError(f"exe_path is not executable: {raw}")

    allowed_dirs = _allowed_exe_directories(repo_root=repo_root)
    for allowed in allowed_dirs:
        try:
            if resolved.is_relative_to(allowed):
                return str(resolved)
        except ValueError:
            continue
    raise ValueError(
        f"exe_path '{raw}' is outside allowlisted engine binary directories "
        "(releases/*/bin/, llama.cpp/build*/bin*/, or TENDOU_ALLOWED_EXE_DIRS)"
    )


class EngineSettingsModel(BaseModel):
    """Complete typed representation of all 67 Tendou Launcher CLI flags."""

    # 1. Core & Server
    host: str = Field(default="127.0.0.1", description="Bind host address")
    port: int = Field(default=8000, ge=1, le=65535, description="HTTP server port")
    force: bool = Field(default=False, description="Force terminate process occupying target port")
    exe_path: Optional[str] = Field(default=None, description="Path to tendou-engine binary (auto-resolved if empty)")
    model: Optional[str] = Field(default=None, description="Preset alias ('35b', '36b', '38b', or '122b')")
    model_path: Optional[str] = Field(default=None, description="Absolute path to GGUF model file")
    threads: int = Field(default=8, ge=1, le=64, description="CPU worker threads (8 optimal on Zen 4/5)")
    ctx_size: int = Field(default=65536, ge=2048, le=262144, description="Context window size in tokens")
    n_parallel: int = Field(default=1, ge=1, le=8, description="Concurrent continuous-batching inference slots (--atlas-parallel, 1..8)")
    mock: bool = Field(default=False, description="Run with mock backend (no model weights)")
    min_p: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum probability sampling threshold")

    # 2. GPU, VRAM & KV Cache
    gpu: bool = Field(default=True, description="Enable GPU-first CUDA acceleration (False = --cpu-only)")
    gpu_layers: Optional[int] = Field(default=None, ge=0, le=128, description="Full MoE layers in GPU VRAM (None = AutoTune 6-8 for 35B, 2 for 38B/120B)")
    ngl: int = Field(default=99, ge=0, le=256, description="Attention/shared expert layers offloaded to GPU")
    vram_cache: int = Field(default=3200, ge=0, le=49152, description="Dynamic VRAM expert cache budget (MiB)")
    vram_layer_cap: Optional[str] = Field(default="auto", description="VRAM MoE layer residency cap ('auto', 'all', or integer)")
    ram_lock_policy: Optional[Literal["auto", "on", "off"]] = Field(default="auto", description="Host RAM mlock/VirtualLock policy")
    prompt_cache_mb: int = Field(default=768, ge=0, le=16384, description="Multi-turn PrefixCache RAM budget (MB)")
    fp8_kv: Optional[bool] = Field(default=None, description="Force FP8 E4M3 KV cache (None = Adaptive: q8_0 <=8K, f8_e4m3 >=16K)")
    atlas_kv_quant: Literal["auto", "f16", "fp8", "turbo4", "turbo3"] = Field(
        default="auto",
        description="v0.18.0 KV cache quantization mode (auto, f16, fp8, turbo4=Q4_0+Hadamard, turbo3=Q4_0+Hadamard)",
    )
    cache_type_k: Optional[str] = Field(default=None, description="KV Cache K quant ('auto'/None, q8_0, f8_e4m3, q4_0, f16)")
    cache_type_v: Optional[str] = Field(default=None, description="KV Cache V quant ('auto'/None, q8_0, f8_e4m3, q4_0, f16)")
    cuda_sched: Literal["yield", "blocking", "spin", "auto"] = Field(default="yield", description="CUDA primary context scheduling mode")

    # 3. MoE Cache & Dynamic-K
    boost: bool = Field(default=True, description="Enable Dynamic-K boost pruning for higher decode TPS")
    boost_level: Optional[int] = Field(default=None, ge=1, le=3, description="Boost level: None (AutoTune), 1 (Quality-safe), 2 (Turbo), 3 (Ultra K=1)")
    expert_k: int = Field(default=5, ge=1, le=12, description="Active MoE experts per token (--atlas-k)")
    moe_cache_mib: int = Field(default=2048, ge=0, le=65536, description="Tier-1 Split-MoE RAM/GPU cache budget (MiB)")
    moe_cache_cpu_share: Optional[str] = Field(default="auto", description="Adaptive MoE miss CPU share ('auto' or 0.0..1.0)")
    no_sync_cache: bool = Field(default=True, description="Zero-sync mapped router mailbox (--zero-sync-cache)")
    cascading_migration: bool = Field(default=True, description="Dynamic cascading 3-tier MoE working set migration")
    ffn_chunk_size: Optional[int] = Field(default=512, ge=0, le=4096, description="FFN/MoE prefill chunk size in tokens (0 = disabled)")

    # 4. Prefetch & Async I/O
    odmoe_lead: int = Field(default=2, ge=0, le=12, description="OD-MoE advance prefetch lead in layers")
    odmoe_quick_evict: bool = Field(default=True, description="OD-MoE rapid post-layer eviction")
    spice_conf_high: float = Field(default=0.65, ge=0.0, le=1.0, description="SPICE high confidence threshold for VRAM prefetch")
    spice_conf_mid: float = Field(default=0.30, ge=0.0, le=1.0, description="SPICE mid confidence threshold for RAM staging")
    prefetch_candidates: int = Field(default=10, ge=0, le=64, description="Maximum predicted experts per layer")
    tutti_async_io: bool = Field(default=False, description="Asynchronous expert page warming")
    tutti_queue_depth: int = Field(default=64, ge=1, le=512, description="Maximum queued expert chunks")
    readback_interval: int = Field(default=8, ge=1, le=256, description="Router readback interval in decode tokens")
    aggressive_prefetch: bool = Field(default=False, description="Experimental lead=4, 16-candidate async page-warming profile")
    p2_gpu_binding: bool = Field(default=False, description="Enable P2 dynamic GPU expert buffer binding")
    p2_vram_budget_mib: int = Field(default=0, ge=0, le=32768, description="P2 VRAM cache budget (MiB, 0 = default)")
    p3_async_transfer: bool = Field(default=False, description="Enable P3 async H2D transfer pipeline")
    p3_staging_slots: int = Field(default=4, ge=1, le=32, description="P3 pinned staging buffer slots")
    p3_queue_depth: int = Field(default=8, ge=1, le=64, description="P3 H2D queue depth")

    # 5. Speculative (MTP) & TLEP (Opt-In — MTP strictly OFF by default)
    mtp: Literal["off", "ram", "vram", "atlas", "auto", "hybrid", "pld"] = Field(
        default="off", description="Speculative decoding mode (default: off; opt-in only)"
    )
    mtp_mode: Optional[Literal["off", "ram", "vram", "atlas", "auto", "hybrid", "pld"]] = Field(
        default=None, description="Optional MTP mode override alias"
    )
    mtp_loc: Optional[Literal["ram", "vram", "hybrid", "auto"]] = Field(
        default=None, description="MTP draft tensor placement location"
    )
    mtp_draft_n: int = Field(default=2, ge=0, le=8, description="MTP speculative draft token horizon")
    mtp_path: Optional[str] = Field(default=None, description="Path to separate MTP draft GGUF model")
    tlep: bool = Field(default=False, description="Enable TLEP (Tendou Lookahead Execution Pipeline)")
    tlep_depth: int = Field(default=4, ge=1, le=16, description="TLEP maximum lookahead horizon depth")
    tlep_guard: float = Field(default=1.5, ge=0.0, le=20.0, description="TLEP minimum slack guard margin (ms)")
    tlep_bw: int = Field(default=128, ge=16, le=2048, description="TLEP predictive prefetch bandwidth budget (MB)")

    # 6. v0.17.0 Turbo & DirectExpertArena (.aexp)
    aexp_path: Optional[str] = Field(default=None, description="Path to packed .aexp expert container")
    mtp_aexp_path: Optional[str] = Field(default=None, description="Path to packed blk.48 MTP .aexp draft container")
    atlas_car: bool = Field(default=False, description="Enable Cache-Aware Router Selection (CAR-R1Anc-Top10)")
    atlas_car_ratio: float = Field(default=2.0, ge=1.0, le=6.0, description="CAR swap candidate weight ratio threshold")
    atlas_coldcap: bool = Field(default=False, description="Enable ColdCap(1,5) swap when Rank-0 is cold outside JSON/code")
    atlas_relax_alpha: float = Field(default=0.0, ge=0.0, le=0.5, description="Relaxed speculative verification tolerance outside JSON/code")
    atlas_entropy_k1: bool = Field(default=False, description="Overdrive low-entropy K=1 collapse on interior MoE layers (SyntaxGuard protected)")

    # 7. v0.18.0 Expert Atlas, PILOT-Next, Co-Exec MoE v2, CUDA Graph & Adaptive Draft
    atlas_usage_path: str = Field(default="", description="Path to persistent .atlas_usage Expert Atlas cache (empty = auto-derive)")
    atlas_export_json: str = Field(default="", description="Optional path to export Expert Atlas analytics JSON")
    atlas_pilot_lookahead: bool = Field(default=True, description="Enable PILOT-Next CUDA router lookahead prefetch")
    atlas_coexec_overlap: bool = Field(default=True, description="Enable live CPU/GPU split-miss co-execution overlap")
    atlas_cuda_graph: bool = Field(default=False, description="Enable CUDA Graph capture for MoE decode (experimental)")
    atlas_adaptive_draft: bool = Field(default=True, description="Enable SyntaxGuard-aware adaptive MTP draft depth")

    @field_validator("vram_layer_cap", mode="before")
    @classmethod
    def _validate_vram_layer_cap(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().lower()
        if s == "":
            return None
        if s in ("auto", "all"):
            return s
        try:
            iv = int(s)
        except ValueError as exc:
            raise ValueError(f"vram_layer_cap must be 'auto', 'all', or a non-negative integer (got {v!r})") from exc
        if iv < 0 or iv > 128:
            raise ValueError(f"vram_layer_cap integer must be in [0, 128] (got {iv})")
        return str(iv)

    @field_validator("moe_cache_cpu_share", mode="before")
    @classmethod
    def _validate_moe_cache_cpu_share(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().lower()
        if s == "":
            return None
        if s == "auto":
            return "auto"
        try:
            fv = float(s)
        except ValueError as exc:
            raise ValueError(f"moe_cache_cpu_share must be 'auto' or a float in [0.0, 1.0] (got {v!r})") from exc
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            raise ValueError(f"moe_cache_cpu_share must be finite and in [0.0, 1.0] (got {fv})")
        return f"{fv:g}"

    @field_validator("atlas_usage_path", "atlas_export_json", mode="before")
    @classmethod
    def _validate_optional_str_path(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("atlas_kv_quant", mode="before")
    @classmethod
    def _validate_atlas_kv_quant(cls, v: Any) -> str:
        if v is None:
            return "auto"
        s = str(v).strip().lower()
        return s or "auto"

    def normalized_kv(self) -> tuple[Optional[str], Optional[str]]:
        k = None if (self.cache_type_k in (None, "", "auto")) else self.cache_type_k
        v = None if (self.cache_type_v in (None, "", "auto")) else self.cache_type_v
        return k, v


SETTINGS_GROUPS: List[Dict[str, str]] = [
    {"id": "core", "label": "Core & Server", "description": "Model path, threading, context window, and HTTP binding"},
    {"id": "gpu_kv", "label": "GPU, VRAM & KV Cache", "description": "GPU layer placement, adaptive FP8/Q8 KV cache, and CUDA scheduling"},
    {"id": "moe_cache", "label": "MoE Cache & Dynamic-K", "description": "3-tier MoE residency, Boost Dynamic-K pruning, and FFN chunking"},
    {"id": "prefetch_io", "label": "Prefetch & Async I/O", "description": "OD-MoE lead, SPICE confidence thresholds, P2/P3 async pipelines"},
    {"id": "speculative_tlep", "label": "Speculative (MTP) & TLEP", "description": "Opt-in MTP drafting (default OFF) and TLEP lookahead controls"},
    {"id": "v17_turbo", "label": "v0.18 Turbo & Atlas", "description": "DirectExpertArena (.aexp), Expert Atlas, PILOT-Next, Co-Exec, CUDA Graph & CAR"},
    {"id": "cli_profiles", "label": "CLI Preview & Profiles", "description": "Live Linux/Windows command serializer and profile management"},
]


def get_settings_schema(ram_total_gb: float = 16.0, vram_total_mb: float = 8151.0) -> Dict[str, Any]:
    """Returns dynamic UI metadata covering every EngineSettingsModel field."""
    low_ram_warn = (
        f"System RAM is {ram_total_gb:.1f} GiB (<= 16 GiB). Enabling Neural MTP adds ~2.36 GB draft weights "
        "and can cause page-cache thrashing or OOM. Keep 'off' unless benchmarking opt-in MTP."
        if ram_total_gb <= 16.5
        else None
    )

    fields: List[Dict[str, Any]] = [
        # Core & Server
        {"key": "model_path", "label": "Model GGUF Path", "cli_flag": "--model-path", "group": "core", "type": "string", "nullable": True, "description": "Absolute path to primary .gguf model file"},
        {"key": "model", "label": "Model Alias Preset", "cli_flag": "--model", "group": "core", "type": "select", "choices": ["", "35b", "36b", "38b", "122b"], "nullable": True, "description": "Short alias ('35b', '36b', '38b', or '122b')"},
        {"key": "threads", "label": "CPU Threads", "cli_flag": "--threads", "group": "core", "type": "slider", "min": 1, "max": 32, "step": 1, "description": "Worker threads (8 recommended on 8C/16T Zen 4/5)"},
        {"key": "ctx_size", "label": "Context Window", "cli_flag": "--ctx-size", "group": "core", "type": "number", "min": 2048, "max": 262144, "step": 2048, "quick_values": [4096, 8192, 16384, 32768, 65536, 131072, 262144], "description": "Total KV context tokens (<=8K uses q8_0, >=16K uses f8_e4m3 automatically)"},
        {"key": "n_parallel", "label": "Parallel Slots", "cli_flag": "--atlas-parallel", "group": "core", "type": "slider", "min": 1, "max": 8, "step": 1, "description": "Concurrent continuous-batching inference slots (1..8)"},
        {"key": "host", "label": "Bind Host", "cli_flag": "--host", "group": "core", "type": "string", "description": "Server bind address (127.0.0.1 or 0.0.0.0)"},
        {"key": "port", "label": "Server Port", "cli_flag": "--port", "group": "core", "type": "number", "min": 1, "max": 65535, "step": 1, "description": "HTTP port for Studio Web UI and OpenAI/Anthropic API"},
        {"key": "min_p", "label": "Min-P Threshold", "cli_flag": "--min-p", "group": "core", "type": "slider", "min": 0.0, "max": 1.0, "step": 0.01, "description": "Minimum probability sampling cutoff"},
        {"key": "exe_path", "label": "Engine Binary Path", "cli_flag": "--exe-path", "group": "core", "type": "string", "nullable": True, "description": "Override path to tendou-engine / tendou-engine.exe"},
        {"key": "force", "label": "Force Takeover Port", "cli_flag": "--force", "group": "core", "type": "boolean", "description": "Terminate existing process listening on target port"},
        {"key": "mock", "label": "Mock Backend Mode", "cli_flag": "--mock", "group": "core", "type": "boolean", "description": "Run without native engine binary or model weights"},

        # GPU, VRAM & KV Cache
        {"key": "gpu", "label": "GPU Acceleration", "cli_flag": "--gpu / --cpu-only", "group": "gpu_kv", "type": "boolean", "description": "Enable CUDA GPU-first acceleration (disable for --cpu-only)"},
        {"key": "gpu_layers", "label": "GPU MoE Layers", "cli_flag": "--gpu-layers", "group": "gpu_kv", "type": "number", "min": 0, "max": 48, "step": 1, "nullable": True, "placeholder": "AutoTune (35B: 6-8, 38B: 2)", "description": "Leave empty for v0.18.0 AutoTune, or set explicit integer override"},
        {"key": "ngl", "label": "Dense GPU Layers (-ngl)", "cli_flag": "--ngl", "group": "gpu_kv", "type": "number", "min": 0, "max": 256, "step": 1, "description": "Attention & shared expert layers offloaded to GPU (99 = all)"},
        {"key": "vram_cache", "label": "Dynamic VRAM Cache (MiB)", "cli_flag": "--vram-cache", "group": "gpu_kv", "type": "slider", "min": 0, "max": max(4096, int(vram_total_mb)), "step": 128, "description": "Tier-0 dynamic VRAM expert cache budget"},
        {"key": "vram_layer_cap", "label": "VRAM Layer Residency Cap", "cli_flag": "--vram-layer-cap", "group": "gpu_kv", "type": "string", "nullable": True, "quick_values": ["auto", "0", "2", "6", "8", "all"], "description": "'auto', 'all', or integer cap on Tier-0 MoE cached layers"},
        {"key": "ram_lock_policy", "label": "RAM Pinning Policy", "cli_flag": "--ram-lock-policy", "group": "gpu_kv", "type": "select", "choices": ["auto", "on", "off"], "nullable": True, "description": "v0.18.0 Zero-Copy Hot-RAM THP pinning ('auto' pins RAM-fitting MoE layers & reclaims GPU shadow pages)"},
        {"key": "prompt_cache_mb", "label": "PrefixCache Budget (MB)", "cli_flag": "--prompt-cache-mb", "group": "gpu_kv", "type": "slider", "min": 0, "max": 4096, "step": 64, "description": "16-slot hierarchical KV tree prefix cache budget"},
        {"key": "fp8_kv", "label": "FP8 E4M3 KV Override", "cli_flag": "--fp8-kv", "group": "gpu_kv", "type": "tribool", "nullable": True, "description": "Auto (None): q8_0 <=8K, f8_e4m3 >=16K; True/False forces override"},
        {"key": "atlas_kv_quant", "label": "KV Quant Mode (v0.18)", "cli_flag": "--atlas-kv-quant", "group": "gpu_kv", "type": "select", "choices": ["auto", "f16", "fp8", "turbo4", "turbo3"], "description": "auto/fp8 is fastest on short-to-medium prompts; turbo4/turbo3 (Q4_0 + Hadamard FA) maximizes long-context (16K-131K) VRAM savings"},
        {"key": "cache_type_k", "label": "KV Cache K Quant", "cli_flag": "--cache-type-k", "group": "gpu_kv", "type": "select", "choices": ["auto", "q8_0", "f8_e4m3", "q4_0", "f16"], "nullable": True, "description": "Key cache quantization type"},
        {"key": "cache_type_v", "label": "KV Cache V Quant", "cli_flag": "--cache-type-v", "group": "gpu_kv", "type": "select", "choices": ["auto", "q8_0", "f8_e4m3", "q4_0", "f16"], "nullable": True, "description": "Value cache quantization type"},
        {"key": "cuda_sched", "label": "CUDA Context Scheduler", "cli_flag": "--cuda-sched", "group": "gpu_kv", "type": "select", "choices": ["yield", "blocking", "spin", "auto"], "description": "CUDA primary context synchronization mode"},

        # MoE Cache & Dynamic-K
        {"key": "boost", "label": "Dynamic-K Boost Mode", "cli_flag": "--boost / --no-boost", "group": "moe_cache", "type": "boolean", "description": "Enable synchronized Dynamic-K expert pruning for peak decode TPS"},
        {"key": "boost_level", "label": "Boost Level", "cli_flag": "--boost-level", "group": "moe_cache", "type": "select", "choices": [1, 2, 3], "nullable": True, "description": "None = AutoTune, 1 = Quality-Safe (4/3/2), 2 = Turbo (4/3/2 + outer K=1), 3 = Ultra Max TPS"},
        {"key": "expert_k", "label": "Active Experts (--atlas-k)", "cli_flag": "--atlas-k", "group": "moe_cache", "type": "slider", "min": 1, "max": 10, "step": 1, "description": "Active MoE experts evaluated per token"},
        {"key": "moe_cache_mib", "label": "MoE Host Cache (MiB)", "cli_flag": "--moe-cache-mib", "group": "moe_cache", "type": "slider", "min": 0, "max": 16384, "step": 256, "description": "Tier-1 Split-MoE RAM cache budget"},
        {"key": "moe_cache_cpu_share", "label": "MoE Miss CPU Share", "cli_flag": "--moe-cache-cpu-share", "group": "moe_cache", "type": "string", "nullable": True, "quick_values": ["auto", "0.0", "0.25", "0.50", "0.75", "1.0"], "description": "'auto' (closed-loop cost model) or fixed 0.0..1.0"},
        {"key": "no_sync_cache", "label": "Zero-Sync Router Mailbox", "cli_flag": "--zero-sync-cache", "group": "moe_cache", "type": "boolean", "description": "Lockless mapped router mailbox avoiding CUDA stream stalls"},
        {"key": "cascading_migration", "label": "Cascading 3-Tier Migration", "cli_flag": "--cascading-migration", "group": "moe_cache", "type": "boolean", "description": "Dynamic working-set migration across VRAM, RAM, and NVMe"},
        {"key": "ffn_chunk_size", "label": "FFN Prefill Chunk Size", "cli_flag": "--ffn-chunk-size", "group": "moe_cache", "type": "select", "choices": [0, 256, 512, 1024], "nullable": True, "description": "Token chunk size for MoE prefill memory efficiency (0 = off)"},

        # Prefetch & Async I/O
        {"key": "odmoe_lead", "label": "OD-MoE Prefetch Lead", "cli_flag": "--odmoe-lead", "group": "prefetch_io", "type": "slider", "min": 0, "max": 8, "step": 1, "description": "Advance expert prefetch lead in layers"},
        {"key": "odmoe_quick_evict", "label": "OD-MoE Quick Evict", "cli_flag": "--odmoe-quick-evict", "group": "prefetch_io", "type": "boolean", "description": "Rapid post-layer cache eviction"},
        {"key": "spice_conf_high", "label": "SPICE High Confidence", "cli_flag": "--spice-conf-high", "group": "prefetch_io", "type": "slider", "min": 0.0, "max": 1.0, "step": 0.05, "description": "Threshold for VRAM prefetch promotion"},
        {"key": "spice_conf_mid", "label": "SPICE Mid Confidence", "cli_flag": "--spice-conf-mid", "group": "prefetch_io", "type": "slider", "min": 0.0, "max": 1.0, "step": 0.05, "description": "Threshold for RAM staging"},
        {"key": "prefetch_candidates", "label": "Prefetch Candidates", "cli_flag": "--prefetch-candidates", "group": "prefetch_io", "type": "slider", "min": 0, "max": 32, "step": 1, "description": "Max predicted experts per layer"},
        {"key": "tutti_async_io", "label": "Tutti Async Page Warm", "cli_flag": "--tutti-async-io", "group": "prefetch_io", "type": "boolean", "description": "Asynchronous expert page warming"},
        {"key": "tutti_queue_depth", "label": "Tutti Queue Depth", "cli_flag": "--tutti-queue-depth", "group": "prefetch_io", "type": "slider", "min": 8, "max": 256, "step": 8, "description": "Max queued expert prefetch chunks"},
        {"key": "readback_interval", "label": "Router Readback Interval", "cli_flag": "--readback-interval", "group": "prefetch_io", "type": "slider", "min": 1, "max": 128, "step": 1, "description": "Decode tokens between router statistics readbacks"},
        {"key": "aggressive_prefetch", "label": "Aggressive Prefetch Profile", "cli_flag": "--aggressive-prefetch", "group": "prefetch_io", "type": "boolean", "description": "Experimental lead=4, 16-candidate async warming"},
        {"key": "p2_gpu_binding", "label": "P2 Dynamic GPU Binding", "cli_flag": "--p2-gpu-binding", "group": "prefetch_io", "type": "boolean", "description": "Enable P2 dynamic GPU expert buffer binding"},
        {"key": "p2_vram_budget_mib", "label": "P2 VRAM Budget (MiB)", "cli_flag": "--p2-vram-budget-mib", "group": "prefetch_io", "type": "number", "min": 0, "max": 16384, "step": 128, "description": "P2 VRAM cache budget (0 = default)"},
        {"key": "p3_async_transfer", "label": "P3 Async H2D Pipeline", "cli_flag": "--p3-async-transfer", "group": "prefetch_io", "type": "boolean", "description": "Enable P3 pinned staging async H2D transfers"},
        {"key": "p3_staging_slots", "label": "P3 Staging Slots", "cli_flag": "--p3-staging-slots", "group": "prefetch_io", "type": "slider", "min": 1, "max": 16, "step": 1, "description": "Pinned host staging slots"},
        {"key": "p3_queue_depth", "label": "P3 H2D Queue Depth", "cli_flag": "--p3-queue-depth", "group": "prefetch_io", "type": "slider", "min": 1, "max": 32, "step": 1, "description": "Max in-flight H2D transfers"},

        # Speculative (MTP) & TLEP
        {"key": "mtp", "label": "MTP Speculative Mode", "cli_flag": "--mtp", "group": "speculative_tlep", "type": "select", "choices": ["off", "pld", "ram", "vram", "hybrid", "atlas", "auto"], "safety_warning": low_ram_warn, "description": "Default OFF. Opt-in PLD (zero VRAM) or Neural MTP drafting"},
        {"key": "mtp_mode", "label": "MTP Mode Alias", "cli_flag": "--mtp-mode", "group": "speculative_tlep", "type": "select", "choices": ["", "off", "pld", "ram", "vram", "hybrid", "atlas", "auto"], "nullable": True, "safety_warning": low_ram_warn, "description": "Deprecated alias overriding --mtp (prefer --mtp)"},
        {"key": "mtp_loc", "label": "MTP Placement Location", "cli_flag": "--mtp-loc", "group": "speculative_tlep", "type": "select", "choices": ["", "ram", "vram", "hybrid", "auto"], "nullable": True, "description": "Tensor placement for Neural MTP head"},
        {"key": "mtp_draft_n", "label": "MTP Draft Horizon", "cli_flag": "--mtp-draft-n", "group": "speculative_tlep", "type": "slider", "min": 0, "max": 6, "step": 1, "description": "Draft tokens per verification step"},
        {"key": "mtp_path", "label": "MTP Draft GGUF Path", "cli_flag": "--mtp-path", "group": "speculative_tlep", "type": "string", "nullable": True, "description": "Optional separate draft model GGUF path"},
        {"key": "tlep", "label": "TLEP Lookahead Pipeline", "cli_flag": "--tlep", "group": "speculative_tlep", "type": "boolean", "description": "Enable Tendou Lookahead Execution Pipeline"},
        {"key": "tlep_depth", "label": "TLEP Max Depth", "cli_flag": "--tlep-depth", "group": "speculative_tlep", "type": "slider", "min": 1, "max": 12, "step": 1, "description": "Maximum lookahead horizon"},
        {"key": "tlep_guard", "label": "TLEP Slack Guard (ms)", "cli_flag": "--tlep-guard", "group": "speculative_tlep", "type": "slider", "min": 0.0, "max": 10.0, "step": 0.25, "description": "Minimum slack guard margin"},
        {"key": "tlep_bw", "label": "TLEP Bandwidth Budget (MB)", "cli_flag": "--tlep-bw", "group": "speculative_tlep", "type": "slider", "min": 32, "max": 1024, "step": 32, "description": "Predictive prefetch bandwidth budget"},
        {"key": "atlas_adaptive_draft", "label": "Adaptive Draft Depth", "cli_flag": "--atlas-adaptive-draft", "group": "speculative_tlep", "type": "boolean", "description": "Dynamically adjust MTP draft horizon via acceptance EMA and SyntaxGuard"},

        # v0.17 / v0.18 Turbo, .aexp & Expert Atlas
        {"key": "aexp_path", "label": ".aexp Expert Container Path", "cli_flag": "--aexp-path", "group": "v17_turbo", "type": "string", "nullable": True, "description": "4 KiB-aligned DirectExpertArena (.aexp) container path for zero-overhead NVMe/SLRU expert loading"},
        {"key": "mtp_aexp_path", "label": "MTP blk.48 .aexp Container", "cli_flag": "--mtp-aexp-path", "group": "v17_turbo", "type": "string", "nullable": True, "description": "Packed Q2_0 .aexp container for blk.48 MTP draft head (~0.66 GiB)"},
        {"key": "atlas_car", "label": "Cache-Aware Router (CAR-R1Anc)", "cli_flag": "--atlas-car", "group": "v17_turbo", "type": "boolean", "description": "Prefer RAM-resident candidates within weight ratio when Ranks>=1 are cold (Rank-0 & edge layers locked)"},
        {"key": "atlas_car_ratio", "label": "CAR Weight Ratio Limit", "cli_flag": "--atlas-car-ratio", "group": "v17_turbo", "type": "slider", "min": 1.0, "max": 6.0, "step": 0.1, "description": "Maximum router weight ratio allowed when swapping a cold non-Rank-0 expert for a RAM-resident one"},
        {"key": "atlas_coldcap", "label": "ColdCap(1,5) Boost", "cli_flag": "--atlas-coldcap", "group": "v17_turbo", "type": "boolean", "description": "Temporarily widen CAR swap window to R=5.0/floor=0.03 when Rank-0 is cold outside JSON/code syntax"},
        {"key": "atlas_relax_alpha", "label": "Relaxed Verify Alpha", "cli_flag": "--atlas-relax-alpha", "group": "v17_turbo", "type": "slider", "min": 0.0, "max": 0.5, "step": 0.05, "description": "Allow near-argmax speculative draft acceptance in prose (strictly disabled inside JSON/code brackets)"},
        {"key": "atlas_entropy_k1", "label": "Overdrive Entropy-K1 Collapse", "cli_flag": "--atlas-entropy-k1", "group": "v17_turbo", "type": "boolean", "description": "Collapse peaked interior MoE routing to K=1 outside JSON/code (extreme speed boost with slight prose trade-off)"},
        {"key": "atlas_usage_path", "label": "Expert Atlas Usage Path", "cli_flag": "--atlas-usage-path", "group": "v17_turbo", "type": "string", "placeholder": "Auto (data/atlas_usage/<model>.atlas_usage)", "description": "Persistent binary .atlas_usage file for warm SLRU hydration and co-occurrence prediction"},
        {"key": "atlas_export_json", "label": "Expert Atlas JSON Export Path", "cli_flag": "--atlas-export-json", "group": "v17_turbo", "type": "string", "placeholder": "Optional path to experts_atlas.json", "description": "Export layer specialization and co-occurrence analytics JSON on flush/shutdown"},
        {"key": "atlas_pilot_lookahead", "label": "PILOT-Next Lookahead", "cli_flag": "--atlas-pilot-lookahead", "group": "v17_turbo", "type": "boolean", "description": "Async CUDA router lookahead mailbox prefetching L+1/L+2 experts"},
        {"key": "atlas_coexec_overlap", "label": "Co-Exec CPU/GPU Overlap", "cli_flag": "--atlas-coexec-overlap", "group": "v17_turbo", "type": "boolean", "description": "Overlap GPU split-miss execution with adaptive CPU MoE execution"},
        {"key": "atlas_cuda_graph", "label": "CUDA Graph MoE (Experimental)", "cli_flag": "--atlas-cuda-graph", "group": "v17_turbo", "type": "boolean", "description": "Enable CUDA Graph capture for MoE decode kernels"},
    ]

    return {
        "groups": SETTINGS_GROUPS,
        "fields": fields,
        "total_flags": len(fields),
        "ram_total_gb": round(ram_total_gb, 2),
        "vram_total_mb": round(vram_total_mb, 1),
    }


def detect_model_family(model_path: Optional[str], model_alias: Optional[str] = None) -> str:
    """Identifies the model family ('qwen3.8', 'qwen4-35b', 'qwen3.6-35b', 'nemotron-120b', 'qwen3.5-122b', or 'generic')."""
    alias = (model_alias or "").strip().lower()
    if alias in ("38b", "38", "197b", "qwen3.8", "qwen3.8-flash-next"):
        return "qwen3.8"
    if alias in ("qwen4", "qwen4-35b", "qwen4-35b-a3b"):
        return "qwen4-35b"
    if alias in ("35b", "36b", "35", "36", "qwen3.6", "qwen3.6-35b"):
        return "qwen3.6-35b"
    if alias in ("nemotron", "nemotron-120b", "120b"):
        return "nemotron-120b"
    if alias in ("122b", "122", "qwen3.5", "qwen3.5-122b", "qwen3.5-122b-a10b"):
        return "qwen3.5-122b"
    raw = (model_path or "").lower()
    if any(k in raw for k in ("qwen3.8", "qwen38", "flash-next", "38b", "197b", "iq3_xxs")):
        return "qwen3.8"
    if any(k in raw for k in ("qwen4", "qwen4-35b")):
        return "qwen4-35b"
    if any(k in raw for k in ("qwen3.6", "qwen36", "35b", "36b")):
        return "qwen3.6-35b"
    if any(k in raw for k in ("nemotron", "120b")):
        return "nemotron-120b"
    if any(k in raw for k in ("122b", "qwen3.5")):
        return "qwen3.5-122b"
    return "generic"


def _existing_repo_rel(rel: str) -> Optional[str]:
    return rel if (REPO_ROOT / rel).is_file() else None


_SHARD_STEM_RE = re.compile(r"^(.*)-\d{5}-of-\d{5}$", re.IGNORECASE)


def _find_sibling_aexp(model_path: Optional[str], suffixes: Sequence[str]) -> Optional[str]:
    """Looks next to `model_path` for `<stem><suffix>` (stripping split-shard suffixes)."""
    if not model_path:
        return None
    try:
        p = Path(model_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        parent = p.parent
        if not parent.is_dir():
            return None
        raw_stem = p.stem
    except (NotImplementedError, OSError):
        return None
    m = _SHARD_STEM_RE.match(raw_stem)
    stems = [m.group(1), raw_stem] if m else [raw_stem]
    for stem in stems:
        for suf in suffixes:
            cand = parent / f"{stem}{suf}"
            if cand.is_file():
                try:
                    return cand.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                except ValueError:
                    return str(cand)
    return None


_GGUF_MTP_CACHE: Dict[Tuple[str, int, int], bool] = {}


def gguf_has_embedded_mtp(model_path: Optional[str]) -> bool:
    """Fast header-only GGUF check returning True if the file embeds NextN/MTP layers."""
    if not model_path:
        return False
    p = Path(model_path)
    if not p.is_file():
        return False
    try:
        st = p.stat()
    except OSError:
        return False
    cache_key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _GGUF_MTP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    found = False
    try:
        with open(p, "rb") as f:
            if f.read(4) != b"GGUF":
                _GGUF_MTP_CACHE[cache_key] = False
                return False
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def rstr() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

            def skip_val(t: int) -> None:
                if t in fmts:
                    f.seek(struct.calcsize(fmts[t]), 1)
                elif t == 8:
                    rstr()
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in fmts:
                        f.seek(cnt * struct.calcsize(fmts[et]), 1)
                    elif et == 8:
                        for _ in range(cnt):
                            rstr()
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    raise ValueError(f"Unsupported GGUF type {t}")

            for _ in range(n_kv):
                key = rstr()
                vtype = struct.unpack("<I", f.read(4))[0]
                if key.endswith(".nextn_predict_layers") and vtype in (4, 5, 10, 11):
                    val = int(struct.unpack(fmts[vtype], f.read(struct.calcsize(fmts[vtype])))[0])
                    if val > 0:
                        found = True
                        break
                else:
                    skip_val(vtype)
    except Exception:
        found = False

    _GGUF_MTP_CACHE[cache_key] = found
    return found


def resolve_v17_assets_for_model(
    model_path: Optional[str],
    profile_kind: str = "balanced_hyper",
    model_alias: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolves model-compatible .aexp (preferring v2 over v1 opt2a) and speculative drafting settings."""
    family = detect_model_family(model_path, model_alias)
    if family == "generic" and not model_path and not model_alias:
        family = "qwen3.8"

    use_spec = profile_kind in ("max_velocity", "overdrive_max")
    is_lossless_profile = profile_kind in ("lossless_turbo", "long_context")
    prefer_v2_profile = profile_kind in ("balanced_hyper", "max_velocity", "overdrive_max")

    if family == "qwen3.8":
        if is_lossless_profile:
            aexp_rel: Optional[str] = "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-lossless.aexp"
        else:
            v2_cand = (
                _existing_repo_rel("models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-v2.aexp")
                or _find_sibling_aexp(model_path, ("-v2.aexp",))
            )
            aexp_rel = (
                v2_cand
                if (prefer_v2_profile and v2_cand)
                else "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-opt2a.aexp"
            )
        return {
            "family": family,
            "aexp_path": aexp_rel,
            "mtp": "hybrid" if use_spec else "off",
            "mtp_loc": "hybrid" if use_spec else None,
            "mtp_path": "models/mtp/Qwen3.8-Flash-Next-MTP-Q4_0.gguf" if use_spec else None,
            "mtp_aexp_path": "models/mtp/Qwen3.8-Flash-Next-MTP-q2.aexp" if use_spec else None,
            "mtp_draft_n": 3 if use_spec else 2,
        }

    if family == "qwen3.6-35b":
        v2_rel = (
            _existing_repo_rel("models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-v2.aexp")
            or _find_sibling_aexp(model_path, ("-v2.aexp",))
        )
        opt2a_rel = (
            _existing_repo_rel("models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-opt2a.aexp")
            or _find_sibling_aexp(model_path, ("-opt2a.aexp",))
        )
        lossless_rel = (
            _existing_repo_rel("models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-lossless.aexp")
            or _find_sibling_aexp(model_path, ("-lossless.aexp",))
        )
        if is_lossless_profile:
            aexp_sel = lossless_rel
        elif prefer_v2_profile:
            aexp_sel = v2_rel or opt2a_rel
        else:
            aexp_sel = opt2a_rel
        has_emb_mtp = gguf_has_embedded_mtp(model_path)
        return {
            "family": family,
            "aexp_path": aexp_sel,
            "mtp": ("vram" if has_emb_mtp else "pld") if use_spec else "off",
            "mtp_loc": "vram" if (use_spec and has_emb_mtp) else None,
            "mtp_path": None,
            "mtp_aexp_path": None,
            "mtp_draft_n": (2 if has_emb_mtp else 3) if use_spec else 0,
        }

    if family == "qwen4-35b":
        v2_rel = (
            _existing_repo_rel("models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-v2.aexp")
            or _existing_repo_rel("models/qwen4-35b-a3b/Qwen4-35B-A3B-v2.aexp")
            or _find_sibling_aexp(model_path, ("-v2.aexp",))
        )
        opt2a_rel = (
            _existing_repo_rel("models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-opt2a.aexp")
            or _find_sibling_aexp(model_path, ("-opt2a.aexp",))
        )
        lossless_rel = _find_sibling_aexp(model_path, ("-lossless.aexp",))
        aexp_sel = lossless_rel if is_lossless_profile else ((v2_rel or opt2a_rel) if prefer_v2_profile else opt2a_rel)
        mtp_ext = _existing_repo_rel("models/qwen4-35b-a3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
        mtp_aexp = _existing_repo_rel("models/qwen4-35b-a3b/MTP/Qwen4-35B-A3B-MTP-q2.aexp")
        has_emb_mtp = gguf_has_embedded_mtp(model_path)
        if not use_spec:
            mtp_mode = "off"
        elif has_emb_mtp:
            mtp_mode = "vram"
        elif mtp_ext:
            mtp_mode = "hybrid"
        else:
            mtp_mode = "pld"
        return {
            "family": family,
            "aexp_path": aexp_sel,
            "mtp": mtp_mode,
            "mtp_loc": mtp_mode if mtp_mode in ("vram", "hybrid") else None,
            "mtp_path": mtp_ext if (use_spec and not has_emb_mtp and mtp_ext) else None,
            "mtp_aexp_path": mtp_aexp if (use_spec and not has_emb_mtp and mtp_aexp) else None,
            "mtp_draft_n": (2 if has_emb_mtp else 3) if use_spec else 0,
        }

    if family == "nemotron-120b":
        v2_rel = (
            _existing_repo_rel("models/nemotron-3.5-super-vl-120b-gguf/NVFP4/Nemotron-3.5-120B-v2.aexp")
            or _existing_repo_rel("models/nemotron-3.5-super-vl-120b-gguf/Nemotron-3.5-120B-v2.aexp")
            or _find_sibling_aexp(model_path, ("-v2.aexp",))
        )
        opt2a_rel = _find_sibling_aexp(model_path, ("-opt2a.aexp",))
        lossless_rel = _find_sibling_aexp(model_path, ("-lossless.aexp",))
        aexp_sel = lossless_rel if is_lossless_profile else ((v2_rel or opt2a_rel) if prefer_v2_profile else opt2a_rel)
        has_emb_mtp = gguf_has_embedded_mtp(model_path)
        return {
            "family": family,
            "aexp_path": aexp_sel,
            "mtp": ("vram" if has_emb_mtp else "pld") if use_spec else "off",
            "mtp_loc": "vram" if (use_spec and has_emb_mtp) else None,
            "mtp_path": None,
            "mtp_aexp_path": None,
            "mtp_draft_n": (2 if has_emb_mtp else 3) if use_spec else 0,
        }

    if family == "qwen3.5-122b":
        return {
            "family": family,
            "aexp_path": None,
            "mtp": "off",
            "mtp_loc": None,
            "mtp_path": None,
            "mtp_aexp_path": None,
            "mtp_draft_n": 0,
        }

    if is_lossless_profile:
        generic_aexp = _find_sibling_aexp(model_path, ("-lossless.aexp",))
    elif prefer_v2_profile:
        generic_aexp = _find_sibling_aexp(model_path, ("-v2.aexp", "-opt2a.aexp"))
    else:
        generic_aexp = _find_sibling_aexp(model_path, ("-opt2a.aexp",))

    has_emb_mtp = gguf_has_embedded_mtp(model_path)
    return {
        "family": family,
        "aexp_path": generic_aexp,
        "mtp": ("hybrid" if has_emb_mtp else "pld") if use_spec else "off",
        "mtp_loc": "hybrid" if (use_spec and has_emb_mtp) else None,
        "mtp_path": None,
        "mtp_aexp_path": None,
        "mtp_draft_n": 3 if use_spec else 2,
    }


def _is_38b_asset(path_val: Optional[str]) -> bool:
    p = (path_val or "").lower()
    return any(k in p for k in ("qwen3.8", "qwen38", "flash-next", "38b"))


def _is_36b_asset(path_val: Optional[str]) -> bool:
    p = (path_val or "").lower()
    return any(k in p for k in ("qwen3.6", "qwen36", "35b", "36b"))


_CROSS_OS_PATH_FIELDS = (
    "exe_path",
    "model_path",
    "mtp_path",
    "aexp_path",
    "mtp_aexp_path",
    "physical_map",
    "atlas_usage_path",
    "atlas_export_json",
)
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def normalize_cross_os_paths(
    data: Dict[str, Any],
    repo_root: Path = REPO_ROOT,
    platform_is_nt: Optional[bool] = None,
) -> Dict[str, Any]:
    """Remaps persisted Windows <-> Linux paths across a shared NTFS repo drive."""
    out = dict(data)
    is_nt = (os.name == "nt") if platform_is_nt is None else bool(platform_is_nt)
    repo_marker = "tendou-launcher/"

    for key in _CROSS_OS_PATH_FIELDS:
        raw = out.get(key)
        if not isinstance(raw, str):
            continue
        val = raw.strip()
        if not val:
            continue

        if not is_nt:
            has_win_prefix = bool(_WIN_DRIVE_RE.match(val)) or "\\" in val
            if not has_win_prefix:
                continue
            slash = val.replace("\\", "/")
            lower_slash = slash.lower()
            idx = lower_slash.find(repo_marker)
            if idx != -1:
                rel = slash[idx + len(repo_marker):].lstrip("/")
                cand = repo_root / rel
                if key == "exe_path":
                    if cand.is_file():
                        out[key] = str(cand)
                    elif rel.lower().endswith(".exe") and (repo_root / rel[:-4]).is_file():
                        out[key] = str(repo_root / rel[:-4])
                    else:
                        out[key] = None
                else:
                    out[key] = str(cand)
                continue
            hf_idx = lower_slash.find("huggingface/")
            if hf_idx != -1:
                hf_rel = slash[hf_idx + len("huggingface/"):].lstrip("/")
                for hf_base in (repo_root.parent.parent / "huggingface", Path.home() / ".cache" / "huggingface"):
                    hf_cand = hf_base / hf_rel
                    if hf_cand.exists():
                        out[key] = str(hf_cand)
                        break
                continue
            if key == "exe_path":
                out[key] = None
        else:
            if not val.startswith("/"):
                continue
            lower_val = val.lower()
            idx = lower_val.find(repo_marker)
            if idx != -1:
                rel = val[idx + len(repo_marker):].lstrip("/")
                cand = repo_root / rel
                if key == "exe_path":
                    if cand.is_file() and cand.suffix.lower() in (".exe", ".com"):
                        out[key] = str(cand)
                    elif (repo_root / (rel + ".exe")).is_file():
                        out[key] = str(repo_root / (rel + ".exe"))
                    else:
                        out[key] = None
                else:
                    out[key] = str(cand)
                continue
            hf_idx = lower_val.find("huggingface/")
            if hf_idx != -1:
                hf_rel = val[hf_idx + len("huggingface/"):].lstrip("/")
                for hf_base in (repo_root.parent.parent / "huggingface", Path.home() / ".cache" / "huggingface"):
                    hf_cand = hf_base / hf_rel
                    if hf_cand.exists():
                        out[key] = str(hf_cand)
                        break
                continue
            if key == "exe_path":
                out[key] = None

    sched = out.get("cuda_sched")
    if sched is None or str(sched).strip() == "":
        out["cuda_sched"] = "spin" if is_nt else "yield"
    return out


def sanitize_settings_for_model(
    settings: Dict[str, Any],
    model_path: Optional[str] = None,
    model_alias: Optional[str] = None,
    previous_model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Removes or remaps cross-model .aexp, MTP, and family-specific flags so hot-swapping never crashes or leaks."""
    out = normalize_cross_os_paths(settings, repo_root=REPO_ROOT)
    if out.get("n_parallel") is not None:
        try:
            out["n_parallel"] = max(1, min(8, int(out["n_parallel"])))
        except (TypeError, ValueError):
            out["n_parallel"] = 1
    eff_path = model_path if model_path is not None else out.get("model_path")
    eff_alias = model_alias if model_alias is not None else out.get("model")
    family = detect_model_family(eff_path, eff_alias)
    if family == "generic" and not eff_path and not eff_alias:
        return out

    prev_family = detect_model_family(previous_model_path) if previous_model_path else None
    aexp_val = out.get("aexp_path")
    mtp_val = out.get("mtp_path")
    mtp_aexp_val = out.get("mtp_aexp_path")
    phys_map_val = out.get("physical_map")

    if family == "qwen4-35b":
        v2_rel = (
            _existing_repo_rel("models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-v2.aexp")
            or _existing_repo_rel("models/qwen4-35b-a3b/Qwen4-35B-A3B-v2.aexp")
            or _find_sibling_aexp(model_path, ("-v2.aexp",))
        )
        opt2a_rel = (
            _existing_repo_rel("models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-opt2a.aexp")
            or _find_sibling_aexp(model_path, ("-opt2a.aexp",))
        )
        lossless_rel = _find_sibling_aexp(model_path, ("-lossless.aexp",))
        aexp_sel = lossless_rel if is_lossless_profile else ((v2_rel or opt2a_rel) if prefer_v2_profile else opt2a_rel)
        mtp_ext = _existing_repo_rel("models/qwen4-35b-a3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
        mtp_aexp = _existing_repo_rel("models/qwen4-35b-a3b/MTP/Qwen4-35B-A3B-MTP-q2.aexp")
        has_emb_mtp = gguf_has_embedded_mtp(model_path)
        if not use_spec:
            mtp_mode = "off"
        elif has_emb_mtp:
            mtp_mode = "vram"
        elif mtp_ext:
            mtp_mode = "hybrid"
        else:
            mtp_mode = "pld"
        return {
            "family": family,
            "aexp_path": aexp_sel,
            "mtp": mtp_mode,
            "mtp_loc": mtp_mode if mtp_mode in ("vram", "hybrid") else None,
            "mtp_path": mtp_ext if (use_spec and not has_emb_mtp and mtp_ext) else None,
            "mtp_aexp_path": mtp_aexp if (use_spec and not has_emb_mtp and mtp_aexp) else None,
            "mtp_draft_n": (2 if has_emb_mtp else 3) if use_spec else 0,
        }

    if family == "nemotron-120b":
        v2_rel = (
            _existing_repo_rel("models/nemotron-3.5-super-vl-120b-gguf/NVFP4/Nemotron-3.5-120B-v2.aexp")
            or _existing_repo_rel("models/nemotron-3.5-super-vl-120b-gguf/Nemotron-3.5-120B-v2.aexp")
            or _find_sibling_aexp(model_path, ("-v2.aexp",))
        )
        opt2a_rel = _find_sibling_aexp(model_path, ("-opt2a.aexp",))
        lossless_rel = _find_sibling_aexp(model_path, ("-lossless.aexp",))
        aexp_sel = lossless_rel if is_lossless_profile else ((v2_rel or opt2a_rel) if prefer_v2_profile else opt2a_rel)
        has_emb_mtp = gguf_has_embedded_mtp(model_path)
        return {
            "family": family,
            "aexp_path": aexp_sel,
            "mtp": ("vram" if has_emb_mtp else "pld") if use_spec else "off",
            "mtp_loc": "vram" if (use_spec and has_emb_mtp) else None,
            "mtp_path": None,
            "mtp_aexp_path": None,
            "mtp_draft_n": (2 if has_emb_mtp else 3) if use_spec else 0,
        }

    if family == "qwen3.5-122b":
        leaked_to_122b = (
            _is_38b_asset(aexp_val)
            or _is_36b_asset(aexp_val)
            or _is_38b_asset(phys_map_val)
            or _is_36b_asset(phys_map_val)
            or _is_38b_asset(mtp_val)
            or _is_36b_asset(mtp_val)
            or _is_38b_asset(mtp_aexp_val)
            or _is_36b_asset(mtp_aexp_val)
        )
        if _is_38b_asset(aexp_val) or _is_36b_asset(aexp_val):
            out["aexp_path"] = None
        if _is_38b_asset(phys_map_val) or _is_36b_asset(phys_map_val):
            out["physical_map"] = None
        if _is_38b_asset(mtp_val) or _is_36b_asset(mtp_val):
            out["mtp_path"] = None
        if _is_38b_asset(mtp_aexp_val) or _is_36b_asset(mtp_aexp_val):
            out["mtp_aexp_path"] = None
        out["mtp"] = "off"
        out["mtp_loc"] = None
        out["mtp_draft_n"] = 0
        if out.get("mtp_mode") is not None:
            out["mtp_mode"] = "off"
        out["atlas_adaptive_draft"] = False
        out["atlas_entropy_k1"] = False
        if (prev_family is not None and prev_family != family) or leaked_to_122b:
            out["atlas_coexec_overlap"] = False
            out["atlas_cuda_graph"] = False
    elif family != "qwen3.8":
        has_emb_mtp = gguf_has_embedded_mtp(eff_path)
        if _is_38b_asset(aexp_val):
            kind = "lossless_turbo" if "lossless" in str(aexp_val).lower() else "balanced_hyper"
            out["aexp_path"] = resolve_v17_assets_for_model(eff_path, kind, eff_alias)["aexp_path"]
        if _is_38b_asset(phys_map_val):
            out["physical_map"] = None
        leaked_38b_mtp = _is_38b_asset(mtp_val) or _is_38b_asset(mtp_aexp_val)
        if _is_38b_asset(mtp_val):
            out["mtp_path"] = None
        if _is_38b_asset(mtp_aexp_val):
            out["mtp_aexp_path"] = None
        neural_modes = ("ram", "vram", "hybrid", "atlas", "auto")
        if has_emb_mtp:
            if leaked_38b_mtp and out.get("mtp") in neural_modes:
                out["mtp"] = "vram"
                out["mtp_loc"] = "vram"
                out["mtp_aexp_path"] = None
                out["mtp_mode"] = None
            elif out.get("mtp") == "vram":
                out["mtp_loc"] = "vram"
                out["mtp_path"] = None
                out["mtp_aexp_path"] = None
                out["mtp_mode"] = None
        elif not out.get("mtp_path"):
            if out.get("mtp") in neural_modes:
                out["mtp"] = "pld"
                out["mtp_loc"] = None
            if out.get("mtp_mode") in neural_modes:
                out["mtp_mode"] = "pld"
                out["mtp_loc"] = None
    else:
        leaked_from_36b = (
            _is_36b_asset(aexp_val)
            or _is_36b_asset(phys_map_val)
            or _is_36b_asset(mtp_val)
            or _is_36b_asset(mtp_aexp_val)
        )
        if _is_36b_asset(aexp_val):
            kind = "lossless_turbo" if "lossless" in str(aexp_val).lower() else "balanced_hyper"
            cand = resolve_v17_assets_for_model(eff_path, kind, eff_alias)["aexp_path"]
            out["aexp_path"] = cand if (cand and (REPO_ROOT / cand).is_file()) else None
        if _is_36b_asset(phys_map_val):
            out["physical_map"] = None
        if _is_36b_asset(mtp_val):
            out["mtp_path"] = None
        if _is_36b_asset(mtp_aexp_val):
            out["mtp_aexp_path"] = None
        # Qwen3.8 safety guards: disable 35B-only Entropy-K1 and clamp CAR/relax_alpha
        out["atlas_entropy_k1"] = False
        if out.get("atlas_car_ratio") is not None:
            try:
                out["atlas_car_ratio"] = min(2.0, float(out["atlas_car_ratio"]))
            except (TypeError, ValueError):
                out["atlas_car_ratio"] = 2.0
        if out.get("atlas_relax_alpha") is not None:
            try:
                out["atlas_relax_alpha"] = min(0.15, float(out["atlas_relax_alpha"]))
            except (TypeError, ValueError):
                out["atlas_relax_alpha"] = 0.15
        if (prev_family is not None and prev_family != "qwen3.8") or leaked_from_36b:
            out["atlas_coexec_overlap"] = False
            out["atlas_cuda_graph"] = False
        # Studio 38B VRAM protection: 64K default (FP8/auto), up to 131K when Turbo4 Q4_0+Hadamard KV is active
        kv_quant = str(out.get("atlas_kv_quant") or "auto").strip().lower()
        max_38b_ctx = 131072 if kv_quant == "turbo4" else 65536
        raw_ctx = out.get("ctx_size")
        if out.get("gpu", True) and raw_ctx is not None:
            try:
                if int(raw_ctx) > max_38b_ctx:
                    logger.warning(
                        "Qwen3.8 GPU VRAM protection: clamping ctx_size %s -> %s (kv_quant=%s).",
                        raw_ctx,
                        max_38b_ctx,
                        kv_quant,
                    )
                    out["ctx_size"] = max_38b_ctx
            except (TypeError, ValueError):
                pass

    return out


def get_presets(model_path: Optional[str] = None, model_alias: Optional[str] = None) -> List[Dict[str, Any]]:
    """Returns built-in Enterprise & v0.18.0-stable Turbo Studio profiles tailored to the active model."""
    family = detect_model_family(model_path, model_alias)
    if family == "generic" and not model_path and not model_alias:
        family = "qwen3.8"

    a_lossless = resolve_v17_assets_for_model(model_path, "lossless_turbo", model_alias)
    a_balanced = resolve_v17_assets_for_model(model_path, "balanced_hyper", model_alias)
    a_velocity = resolve_v17_assets_for_model(model_path, "max_velocity", model_alias)
    a_overdrive = resolve_v17_assets_for_model(model_path, "overdrive_max", model_alias)

    is_win = (os.name == "nt")
    is_35b = (family == "qwen3.6-35b")
    is_38b = (family == "qwen3.8")
    is_122b = (family == "qwen3.5-122b")
    is_36b_emb_mtp = is_35b and gguf_has_embedded_mtp(model_path)
    _default_cuda_sched = "spin" if is_win else "yield"

    edge_note = (
        "Rank-0 ve L0/L1/L38/L39 katmanları kilitli"
        if is_35b
        else "Rank-0 ve L0/L1/L46/L47 katmanları kilitli"
    )
    lossless_hw = (
        "Zero-Copy Hot-RAM mmap + PILOT-Next + Co-Exec + FP8 KV"
        if (is_35b and not a_lossless["aexp_path"])
        else (
            "122B Hot-RAM + PILOT-Next + FP8 KV + AVX-512/AVX2"
            if is_122b
            else ".aexp DirectArena SLRU + PILOT-Next + FP8 KV + AVX-512/AVX2"
        )
    )
    balanced_hw = (
        "36B Dual-Pool opt2a .aexp + CAR-R1Anc R=2.0 + PILOT-Next + Co-Exec + FP8 KV"
        if (is_35b and a_balanced["aexp_path"])
        else (
            "36B Zero-Copy Hot-RAM + CAR-R1Anc R=2.0 + PILOT-Next + Co-Exec + FP8 KV"
            if is_35b
            else (
                "122B CAR-R1Anc R=2.0 + PILOT-Next + FP8 KV"
                if is_122b
                else "opt2a Q2_0 .aexp + CAR-R1Anc R=2.0 + PILOT-Next + FP8 KV"
            )
        )
    )
    vel_badge = (
        ("Full-VRAM blk.40 MTP" if is_36b_emb_mtp else "0-VRAM PLD++")
        if is_35b
        else ("Güvenli 122B Turbo" if is_122b else "Hybrid MTP+PLD++")
    )
    vel_hw = (
        f"36B opt2a .aexp + Tam VRAM blk.40 MTP (n=2) + PILOT-Next + Adaptive Draft + {'CUDA Graph' if is_win else 'Co-Exec'} + FP8 KV"
        if is_36b_emb_mtp
        else (
            f"36B opt2a .aexp + 0-VRAM PLD++ (n=3) + PILOT-Next + Adaptive Draft + {'CUDA Graph' if is_win else 'Co-Exec'} + FP8 KV"
            if is_35b
            else (
                "122B MTP Kapalı + PILOT-Next + CAR R=1.8 + ColdCap + FP8 KV"
                if is_122b
                else "opt2a .aexp + blk.48 Q2_0 MTP .aexp (n=3) + PILOT-Next + Adaptive Draft + FP8 KV"
            )
        )
    )
    od_kv_note = "FP8 KV + CUDA Graph" if is_win else "Turbo4 (Q4_0+Hadamard) KV + Co-Exec"
    od_hw = (
        f"36B opt2a .aexp + Tam VRAM blk.40 MTP (n=2) + CAR R=2.4 + Entropy-K1 + {od_kv_note}"
        if is_36b_emb_mtp
        else (
            f"36B opt2a .aexp + PLD++ (n=3) + CAR R=2.4 + Entropy-K1 + {od_kv_note}"
            if is_35b
            else (
                "122B MTP Kapalı + CAR R=2.0 + ColdCap + PILOT-Next + Async I/O + FP8 KV"
                if is_122b
                else "opt2a .aexp + blk.48 MTP-q2.aexp (n=3) + CAR R=2.0 + ColdCap + PILOT-Next + Adaptive Draft + FP8 KV"
            )
        )
    )
    od_desc = (
        f"36B (Qwen3.6-35B-A3B-MTP) için v0.18.0 maksimum güç: opt2a .aexp + Tam VRAM blk.40 MTP (n=2), CAR R=2.4, ColdCap, Entropy-K1, SyntaxGuard α=0.30, PILOT-Next, Adaptive Draft ve {od_kv_note}."
        if is_36b_emb_mtp
        else (
            f"36B (Qwen3.6-35B-A3B) için v0.18.0 maksimum güç: opt2a .aexp + PLD++ (n=3), CAR R=2.4, ColdCap, Entropy-K1, SyntaxGuard α=0.30, PILOT-Next, Adaptive Draft ve {od_kv_note}."
            if is_35b
            else (
                "122B (Qwen3.5-122B) için v0.18.0 maksimum güvenli profil: MTP kapalı, CAR R=2.0, ColdCap, PILOT-Next, agresif NVMe ön-yükleme (lead=4, 16-aday) ve FP8 KV."
                if is_122b
                else "38B (Qwen3.8-Flash-Next) için güvenli v0.18.0 maksimum güç: opt2a .aexp + blk.48 Q2_0 MTP (n=3), CAR R=2.0, ColdCap, α=0.15 SyntaxGuard, PILOT-Next, Adaptive Draft, FP8 KV ve agresif NVMe ön-yükleme (Co-Exec/CUDA Graph/Entropy-K1 güvenli kapalı)."
            )
        )
    )

    vel_mtp = "off" if is_122b else ("hybrid" if is_38b else a_velocity["mtp"])
    vel_mtp_loc = None if is_122b else ("hybrid" if is_38b else a_velocity["mtp_loc"])
    vel_mtp_draft_n = 0 if is_122b else (3 if is_38b else a_velocity["mtp_draft_n"])
    vel_mtp_path = a_velocity["mtp_path"] if is_38b else None
    vel_mtp_aexp_path = a_velocity["mtp_aexp_path"] if is_38b else None
    vel_aexp_path = None if is_122b else a_velocity["aexp_path"]

    od_mtp = "off" if is_122b else ("hybrid" if is_38b else a_overdrive["mtp"])
    od_mtp_loc = None if is_122b else ("hybrid" if is_38b else a_overdrive["mtp_loc"])
    od_mtp_draft_n = 0 if is_122b else (3 if is_38b else a_overdrive["mtp_draft_n"])
    od_mtp_path = a_overdrive["mtp_path"] if is_38b else None
    od_mtp_aexp_path = a_overdrive["mtp_aexp_path"] if is_38b else None
    od_aexp_path = None if is_122b else a_overdrive["aexp_path"]
    od_35b_turbo4 = is_35b and (not is_win)

    return [
        {
            "id": "lossless_turbo",
            "name": "Kayıpsız Turbo (Lossless)",
            "badge": "0% Kalite Kaybı",
            "quality_note": "Orijinal tensörlerle birebir (0% kalite kaybı)",
            "hardware_note": lossless_hw,
            "description": "v0.18.0 kayıpsız profil: .aexp DirectExpertArena (io_uring/OVERLAPPED SLRU) veya Zero-Copy Hot-RAM, PILOT-Next ön-yükleme, FP8 KV ve 1024 MB PrefixCache ile sıfır kalite kaybıyla yüksek hız sunar.",
            "overrides": {
                "threads": 8,
                "gpu": True,
                "gpu_layers": None,
                "vram_cache": 3200,
                "vram_layer_cap": "auto",
                "ram_lock_policy": "auto",
                "prompt_cache_mb": 1024,
                "ctx_size": 65536,
                "atlas_kv_quant": "auto",
                "fp8_kv": True,
                "cache_type_k": "f8_e4m3",
                "cache_type_v": "f8_e4m3",
                "cuda_sched": _default_cuda_sched,
                "boost": True,
                "boost_level": 2,
                "expert_k": 5,
                "ffn_chunk_size": 512,
                "no_sync_cache": True,
                "odmoe_quick_evict": True,
                "mtp": "off",
                "mtp_loc": None,
                "mtp_path": None,
                "mtp_draft_n": 0,
                "aexp_path": a_lossless["aexp_path"],
                "mtp_aexp_path": None,
                "atlas_car": False,
                "atlas_car_ratio": 2.0,
                "atlas_coldcap": False,
                "atlas_relax_alpha": 0.0,
                "atlas_entropy_k1": False,
                "atlas_usage_path": "",
                "atlas_export_json": "",
                "atlas_pilot_lookahead": True,
                "atlas_coexec_overlap": is_35b,
                "atlas_cuda_graph": is_35b,
                "atlas_adaptive_draft": False,
                "aggressive_prefetch": False,
                "odmoe_lead": 2,
                "prefetch_candidates": 10,
                "tutti_async_io": False,
                "tutti_queue_depth": 64,
            },
        },
        {
            "id": "balanced_hyper",
            "name": "Dengeli Hiper (Önerilen)",
            "badge": "Önerilen",
            "quality_note": f"Çok düşük ödün ({edge_note})",
            "hardware_note": balanced_hw,
            "description": "v0.18.0 önerilen varsayılan: opt2a Q2_0 konteyneri (varsa), CAR-R1Anc R=2.0, PILOT-Next lookahead, 1024 MB PrefixCache ve FP8 KV ile kaliteyi neredeyse tam koruyarak yüksek TPS sunar.",
            "overrides": {
                "threads": 8,
                "gpu": True,
                "gpu_layers": None,
                "vram_cache": 3200,
                "vram_layer_cap": "auto",
                "ram_lock_policy": "auto",
                "prompt_cache_mb": 1024,
                "ctx_size": 65536,
                "atlas_kv_quant": "auto",
                "fp8_kv": True,
                "cache_type_k": "f8_e4m3",
                "cache_type_v": "f8_e4m3",
                "cuda_sched": _default_cuda_sched,
                "boost": True,
                "boost_level": 2,
                "expert_k": 5,
                "ffn_chunk_size": 512,
                "no_sync_cache": True,
                "odmoe_quick_evict": True,
                "mtp": "off",
                "mtp_loc": None,
                "mtp_path": None,
                "mtp_draft_n": 0,
                "aexp_path": a_balanced["aexp_path"],
                "mtp_aexp_path": None,
                "atlas_car": True,
                "atlas_car_ratio": 2.0,
                "atlas_coldcap": False,
                "atlas_relax_alpha": 0.0,
                "atlas_entropy_k1": False,
                "atlas_usage_path": "",
                "atlas_export_json": "",
                "atlas_pilot_lookahead": True,
                "atlas_coexec_overlap": is_35b,
                "atlas_cuda_graph": is_35b,
                "atlas_adaptive_draft": False,
                "aggressive_prefetch": False,
                "odmoe_lead": 2,
                "prefetch_candidates": 10,
                "tutti_async_io": False,
                "tutti_queue_depth": 64,
            },
        },
        {
            "id": "max_velocity",
            "name": (
                "Maksimum Hız (Tam VRAM MTP)"
                if is_36b_emb_mtp
                else ("Maksimum Hız (PLD++ Turbo)" if is_35b else ("Maksimum Hız (122B Güvenli)" if is_122b else "Maksimum Hız (Hybrid MTP)"))
            ),
            "badge": vel_badge,
            "quality_note": "MTP kapalı — tam kalite" if is_122b else "Hafif ödün (JSON/kod dışı esnek doğrulama)",
            "hardware_note": vel_hw,
            "description": (
                f"36B için opt2a .aexp, Tam VRAM blk.40 NextN MTP (n=2), PILOT-Next, Adaptive Draft, {'CUDA Graph MoE' if is_win else 'Co-Exec Overlap'}, FP8 KV ve α=0.25 SyntaxGuard ile yüksek hız sağlar."
                if is_36b_emb_mtp
                else (
                    f"36B için opt2a .aexp, 0-VRAM PLD++ (n=3), PILOT-Next, Adaptive Draft, {'CUDA Graph MoE' if is_win else 'Co-Exec Overlap'}, FP8 KV ve α=0.25 SyntaxGuard ile yüksek hız sağlar."
                    if is_35b
                    else (
                        "122B için güvenli yüksek hız: MTP kapalı, PILOT-Next lookahead, CAR R=1.8, ColdCap ve FP8 KV kullanır."
                        if is_122b
                        else "38B için opt2a .aexp + blk.48 Q2_0 MTP (n=3), PILOT-Next, Adaptive Draft, CAR R=1.8, ColdCap, α=0.10 SyntaxGuard ve FP8 KV ile yüksek hız sağlar."
                    )
                )
            ),
            "overrides": {
                "threads": 8,
                "gpu": True,
                "gpu_layers": None,
                "vram_cache": 3200,
                "vram_layer_cap": "auto",
                "ram_lock_policy": "auto",
                "prompt_cache_mb": 1024,
                "ctx_size": 65536,
                "atlas_kv_quant": "auto",
                "fp8_kv": True,
                "cache_type_k": "f8_e4m3",
                "cache_type_v": "f8_e4m3",
                "cuda_sched": _default_cuda_sched,
                "boost": True,
                "boost_level": 2,
                "expert_k": 5,
                "ffn_chunk_size": 512,
                "no_sync_cache": True,
                "odmoe_quick_evict": False,
                "mtp": vel_mtp,
                "mtp_loc": vel_mtp_loc,
                "mtp_path": vel_mtp_path,
                "mtp_draft_n": vel_mtp_draft_n,
                "aexp_path": vel_aexp_path,
                "mtp_aexp_path": vel_mtp_aexp_path,
                "atlas_car": True,
                "atlas_car_ratio": 2.0 if is_35b else 1.8,
                "atlas_coldcap": True,
                "atlas_relax_alpha": 0.25 if is_35b else (0.10 if is_38b else 0.0),
                "atlas_entropy_k1": False,
                "atlas_usage_path": "",
                "atlas_export_json": "",
                "atlas_pilot_lookahead": True,
                "atlas_coexec_overlap": (not is_win) if is_35b else False,
                "atlas_cuda_graph": True if (is_35b or is_38b) else False,
                "atlas_adaptive_draft": False if is_122b else True,
                "aggressive_prefetch": False,
                "odmoe_lead": 2,
                "prefetch_candidates": 10,
                "tutti_async_io": False,
                "tutti_queue_depth": 64,
            },
        },
        {
            "id": "overdrive_max",
            "name": "Overdrive Max (Donanım Sınırı)",
            "badge": "MAX GÜÇ",
            "is_extreme": True,
            "quality_note": "Ölçülü kalite ödünü — JSON/kod ({ } [ ] ```) SyntaxGuard ile tam kilitli",
            "hardware_note": od_hw,
            "description": od_desc,
            "overrides": {
                "threads": 8,
                "gpu": True,
                "gpu_layers": None,
                "vram_cache": 3200,
                "vram_layer_cap": "auto",
                "ram_lock_policy": "auto",
                "prompt_cache_mb": 1024,
                "ctx_size": 65536,
                "atlas_kv_quant": "turbo4" if od_35b_turbo4 else "auto",
                "fp8_kv": None if od_35b_turbo4 else True,
                "cache_type_k": None if od_35b_turbo4 else "f8_e4m3",
                "cache_type_v": None if od_35b_turbo4 else "f8_e4m3",
                "cuda_sched": _default_cuda_sched,
                "boost": True,
                "boost_level": 2,
                "expert_k": 5,
                "ffn_chunk_size": 512,
                "no_sync_cache": True,
                "odmoe_quick_evict": False,
                "mtp": od_mtp,
                "mtp_loc": od_mtp_loc,
                "mtp_path": od_mtp_path,
                "mtp_draft_n": od_mtp_draft_n,
                "aexp_path": od_aexp_path,
                "mtp_aexp_path": od_mtp_aexp_path,
                "atlas_car": True,
                "atlas_car_ratio": 2.4 if is_35b else 2.0,
                "atlas_coldcap": True,
                "atlas_relax_alpha": 0.30 if is_35b else (0.15 if is_38b else 0.0),
                "atlas_entropy_k1": True if is_35b else False,
                "atlas_usage_path": "",
                "atlas_export_json": "",
                "atlas_pilot_lookahead": True,
                "atlas_coexec_overlap": (not is_win) if is_35b else False,
                "atlas_cuda_graph": True if (is_35b or is_38b) else False,
                "atlas_adaptive_draft": False if is_122b else True,
                "aggressive_prefetch": True,
                "odmoe_lead": 4,
                "prefetch_candidates": 16,
                "tutti_async_io": True,
                "tutti_queue_depth": 128,
            },
        },
        {
            "id": "long_context",
            "name": "Uzun Bağlam (Turbo4 131K KV)",
            "badge": "Turbo4 KV",
            "quality_note": "Tam orijinal yönlendirme (MTP & CAR kapalı)",
            "hardware_note": "Turbo4 (Q4_0 + Hadamard FA) KV + PILOT-Next + 1024 MB PrefixCache",
            "description": "131K bağlam penceresi: v0.18.0 TurboQuant-Hadamard Q4_0 (turbo4) KV sıkıştırma ile 8 GB VRAM'li 38B dahil 131K'ya kadar OOM olmadan çalışır; kayıpsız .aexp, PILOT-Next ve 1024 MB PrefixCache kullanır.",
            "overrides": {
                "threads": 8,
                "gpu": True,
                "gpu_layers": None,
                "vram_cache": 3200,
                "vram_layer_cap": "auto",
                "ram_lock_policy": "auto",
                "ctx_size": 131072,
                "atlas_kv_quant": "turbo4",
                "fp8_kv": None,
                "cache_type_k": None,
                "cache_type_v": None,
                "cuda_sched": _default_cuda_sched,
                "prompt_cache_mb": 1024,
                "ffn_chunk_size": 512,
                "no_sync_cache": True,
                "odmoe_quick_evict": True,
                "boost": True,
                "boost_level": 2,
                "expert_k": 5,
                "mtp": "off",
                "mtp_loc": None,
                "mtp_path": None,
                "mtp_draft_n": 0,
                "aexp_path": a_lossless["aexp_path"] if a_lossless["aexp_path"] else None,
                "mtp_aexp_path": None,
                "atlas_car": False,
                "atlas_car_ratio": 2.0,
                "atlas_coldcap": False,
                "atlas_relax_alpha": 0.0,
                "atlas_entropy_k1": False,
                "atlas_usage_path": "",
                "atlas_export_json": "",
                "atlas_pilot_lookahead": True,
                "atlas_coexec_overlap": is_35b,
                "atlas_cuda_graph": is_35b,
                "atlas_adaptive_draft": False,
                "aggressive_prefetch": False,
                "odmoe_lead": 2,
                "prefetch_candidates": 10,
                "tutti_async_io": False,
                "tutti_queue_depth": 64,
            },
        },
        {
            "id": "low_vram_safe",
            "name": "Güvenli Düşük VRAM (8GB Koruma)",
            "badge": "8GB Koruma",
            "quality_note": "Tam kalite — masaüstü/VRAM taşma riski sıfır",
            "hardware_note": "1 GPU MoE katmanı + 1536 MiB VRAM cache + FP8 KV + Boost L1",
            "description": "Muhafazakâr 1 GPU katmanı, 1536 MiB VRAM önbelleği, 32K bağlam, Boost Level 1 ve FP8 KV ile 8 GB GPU'larda masaüstü kompozitör veya başka GPU uygulamaları çalışırken bile sıfır OOM riskiyle kararlı çalışır.",
            "overrides": {
                "threads": 8,
                "gpu": True,
                "gpu_layers": 1,
                "vram_cache": 1536,
                "vram_layer_cap": "1",
                "ram_lock_policy": "auto",
                "prompt_cache_mb": 512,
                "ctx_size": 32768,
                "atlas_kv_quant": "fp8",
                "fp8_kv": True,
                "cache_type_k": "f8_e4m3",
                "cache_type_v": "f8_e4m3",
                "cuda_sched": _default_cuda_sched,
                "boost": True,
                "boost_level": 1,
                "expert_k": 5,
                "ffn_chunk_size": 512,
                "no_sync_cache": True,
                "odmoe_quick_evict": True,
                "mtp": "off",
                "mtp_loc": None,
                "mtp_path": None,
                "mtp_draft_n": 0,
                "aexp_path": None,
                "mtp_aexp_path": None,
                "atlas_car": False,
                "atlas_car_ratio": 2.0,
                "atlas_coldcap": False,
                "atlas_relax_alpha": 0.0,
                "atlas_entropy_k1": False,
                "atlas_usage_path": "",
                "atlas_export_json": "",
                "atlas_pilot_lookahead": False,
                "atlas_coexec_overlap": False,
                "atlas_cuda_graph": False,
                "atlas_adaptive_draft": False,
                "aggressive_prefetch": False,
                "odmoe_lead": 2,
                "prefetch_candidates": 10,
                "tutti_async_io": False,
                "tutti_queue_depth": 64,
            },
        },
    ]


def serialize_to_cli_args(
    cfg: EngineSettingsModel,
    platform: Literal["linux", "windows"] = "linux",
) -> Dict[str, Any]:
    """Converts EngineSettingsModel into CLI arg list, copyable shell command, and backend kwargs."""
    args: List[str] = [
        "--host", str(cfg.host),
        "--port", str(cfg.port),
    ]
    if cfg.force:
        args.append("--force")
    if cfg.mock:
        args.append("--mock")
    if cfg.exe_path:
        args.extend(["--exe-path", str(cfg.exe_path)])
    if cfg.model:
        args.extend(["--model", str(cfg.model)])
    elif cfg.model_path:
        args.extend(["--model-path", str(cfg.model_path)])

    args.extend([
        "--threads", str(cfg.threads),
        "--ctx-size", str(cfg.ctx_size),
        "--atlas-parallel", str(cfg.n_parallel),
        "--prompt-cache-mb", str(cfg.prompt_cache_mb),
        "--atlas-k", str(cfg.expert_k),
        "--boost" if cfg.boost else "--no-boost",
    ])
    if cfg.boost_level is not None:
        args.extend(["--boost-level", str(cfg.boost_level)])

    if cfg.gpu:
        args.append("--gpu")
        if cfg.gpu_layers is not None:
            args.extend(["--gpu-layers", str(cfg.gpu_layers)])
        args.extend([
            "--ngl", str(cfg.ngl),
            "--vram-cache", str(cfg.vram_cache),
            "--cuda-sched", str(cfg.cuda_sched),
        ])
    else:
        args.append("--cpu-only")

    ck, cv = cfg.normalized_kv()
    if cfg.fp8_kv is True:
        args.append("--fp8-kv")
    elif cfg.fp8_kv is False:
        args.append("--no-fp8-kv")
    if ck:
        args.extend(["--cache-type-k", ck])
    if cv:
        args.extend(["--cache-type-v", cv])

    if cfg.vram_layer_cap not in (None, ""):
        args.extend(["--vram-layer-cap", str(cfg.vram_layer_cap)])
    if cfg.ram_lock_policy not in (None, ""):
        args.extend(["--ram-lock-policy", str(cfg.ram_lock_policy)])

    args.extend([
        "--moe-cache-mib", str(cfg.moe_cache_mib),
        "--min-p", str(cfg.min_p),
        "--zero-sync-cache" if cfg.no_sync_cache else "--no-zero-sync-cache",
        "--cascading-migration" if cfg.cascading_migration else "--no-cascading-migration",
    ])
    if cfg.moe_cache_cpu_share not in (None, ""):
        args.extend(["--moe-cache-cpu-share", str(cfg.moe_cache_cpu_share)])
    if cfg.ffn_chunk_size is not None:
        args.extend(["--ffn-chunk-size", str(cfg.ffn_chunk_size)])

    args.extend([
        "--odmoe-lead", str(cfg.odmoe_lead),
        "--odmoe-quick-evict" if cfg.odmoe_quick_evict else "--no-odmoe-quick-evict",
        "--spice-conf-high", str(cfg.spice_conf_high),
        "--spice-conf-mid", str(cfg.spice_conf_mid),
        "--tutti-async-io" if cfg.tutti_async_io else "--no-tutti-async-io",
        "--readback-interval", str(cfg.readback_interval),
        "--prefetch-candidates", str(cfg.prefetch_candidates),
        "--tutti-queue-depth", str(cfg.tutti_queue_depth),
    ])
    if cfg.aggressive_prefetch:
        args.append("--aggressive-prefetch")
    if cfg.p2_gpu_binding:
        args.append("--p2-gpu-binding")
    if cfg.p2_vram_budget_mib > 0:
        args.extend(["--p2-vram-budget-mib", str(cfg.p2_vram_budget_mib)])
    if cfg.p3_async_transfer:
        args.extend([
            "--p3-async-transfer",
            "--p3-staging-slots", str(cfg.p3_staging_slots),
            "--p3-queue-depth", str(cfg.p3_queue_depth),
        ])

    if cfg.mtp_mode not in (None, ""):
        if cfg.mtp_mode != cfg.mtp:
            warn_mtp_mode_alias_once(str(cfg.mtp_mode), str(cfg.mtp))
        eff_mtp = cfg.mtp_mode
    else:
        eff_mtp = cfg.mtp
    args.extend(["--mtp", str(eff_mtp)])
    if eff_mtp != "off":
        args.extend(["--mtp-draft-n", str(cfg.mtp_draft_n)])
        if cfg.mtp_loc:
            args.extend(["--mtp-loc", str(cfg.mtp_loc)])
        if cfg.mtp_path:
            args.extend(["--mtp-path", str(cfg.mtp_path)])

    if cfg.tlep:
        args.extend([
            "--tlep",
            "--tlep-depth", str(cfg.tlep_depth),
            "--tlep-guard", str(cfg.tlep_guard),
            "--tlep-bw", str(cfg.tlep_bw),
        ])

    if cfg.aexp_path:
        args.extend(["--aexp-path", str(cfg.aexp_path)])
    if cfg.mtp_aexp_path:
        args.extend(["--mtp-aexp-path", str(cfg.mtp_aexp_path)])
    if cfg.atlas_car:
        args.extend(["--atlas-car", "--atlas-car-ratio", str(cfg.atlas_car_ratio)])
    if cfg.atlas_coldcap:
        args.append("--atlas-coldcap")
    if cfg.atlas_relax_alpha > 0.0:
        args.extend(["--atlas-relax-alpha", str(cfg.atlas_relax_alpha)])
    if cfg.atlas_entropy_k1:
        args.append("--atlas-entropy-k1")
    if cfg.atlas_usage_path:
        args.extend(["--atlas-usage-path", str(cfg.atlas_usage_path)])
    if cfg.atlas_export_json:
        args.extend(["--atlas-export-json", str(cfg.atlas_export_json)])
    args.extend([
        "--atlas-pilot-lookahead", "1" if cfg.atlas_pilot_lookahead else "0",
        "--atlas-coexec-overlap", "1" if cfg.atlas_coexec_overlap else "0",
        "--atlas-kv-quant", str(cfg.atlas_kv_quant),
        "--atlas-cuda-graph", "1" if cfg.atlas_cuda_graph else "0",
        "--atlas-adaptive-draft", "1" if cfg.atlas_adaptive_draft else "0",
    ])

    if platform == "windows":
        def _win_q(s: str) -> str:
            return f'"{s}"' if (" " in s or "\\" in s) else s
        cmd_str = "start_server.cmd " + " ".join(_win_q(a) for a in args)
    else:
        cmd_str = "./start_server.sh " + " ".join(shlex.quote(a) for a in args)

    backend_kwargs: Dict[str, Any] = {
        "threads": cfg.threads,
        "boost": cfg.boost,
        "boost_level": cfg.boost_level,
        "expert_k": cfg.expert_k,
        "gpu": cfg.gpu,
        "gpu_layers": cfg.gpu_layers,
        "ngl": cfg.ngl,
        "vram_cache": cfg.vram_cache,
        "ctx_size": cfg.ctx_size,
        "n_parallel": cfg.n_parallel,
        "odmoe_lead": 4 if cfg.aggressive_prefetch else cfg.odmoe_lead,
        "odmoe_quick_evict": cfg.odmoe_quick_evict,
        "spice_conf_high": cfg.spice_conf_high,
        "spice_conf_mid": cfg.spice_conf_mid,
        "tutti_async_io": True if cfg.aggressive_prefetch else cfg.tutti_async_io,
        "readback_interval": cfg.readback_interval,
        "prefetch_candidates": 16 if cfg.aggressive_prefetch else cfg.prefetch_candidates,
        "tutti_queue_depth": cfg.tutti_queue_depth,
        "p2_gpu_binding": cfg.p2_gpu_binding,
        "p2_vram_budget_mib": cfg.p2_vram_budget_mib,
        "p3_async_transfer": cfg.p3_async_transfer,
        "p3_staging_slots": cfg.p3_staging_slots,
        "p3_queue_depth": cfg.p3_queue_depth,
        "prompt_cache_mb": cfg.prompt_cache_mb,
        "cuda_sched": cfg.cuda_sched,
        "cache_type_k": ck,
        "cache_type_v": cv,
        "mtp": eff_mtp,
        "mtp_draft_n": cfg.mtp_draft_n,
        "mtp_path": cfg.mtp_path or None,
        "mtp_loc": cfg.mtp_loc or None,
        "moe_cache_mib": cfg.moe_cache_mib,
        "min_p": cfg.min_p,
        "tlep": cfg.tlep,
        "tlep_max_depth": cfg.tlep_depth,
        "tlep_min_guard_ms": cfg.tlep_guard,
        "tlep_pf_bw_budget_mb": cfg.tlep_bw,
        "cascading_migration": cfg.cascading_migration,
        "moe_cache_cpu_share": cfg.moe_cache_cpu_share or None,
        "ffn_chunk_size": cfg.ffn_chunk_size,
        "no_sync_cache": cfg.no_sync_cache,
        "fp8_kv": cfg.fp8_kv,
        "vram_layer_cap": cfg.vram_layer_cap or None,
        "ram_lock_policy": cfg.ram_lock_policy or None,
        "aexp_path": cfg.aexp_path or None,
        "mtp_aexp_path": cfg.mtp_aexp_path or None,
        "atlas_car": cfg.atlas_car,
        "atlas_car_ratio": cfg.atlas_car_ratio,
        "atlas_coldcap": cfg.atlas_coldcap,
        "atlas_relax_alpha": cfg.atlas_relax_alpha,
        "atlas_entropy_k1": cfg.atlas_entropy_k1,
        "atlas_usage_path": cfg.atlas_usage_path,
        "atlas_export_json": cfg.atlas_export_json,
        "atlas_pilot_lookahead": cfg.atlas_pilot_lookahead,
        "atlas_coexec_overlap": cfg.atlas_coexec_overlap,
        "atlas_kv_quant": cfg.atlas_kv_quant,
        "atlas_cuda_graph": cfg.atlas_cuda_graph,
        "atlas_adaptive_draft": cfg.atlas_adaptive_draft,
    }
    if cfg.exe_path:
        backend_kwargs["exe_path"] = cfg.exe_path
    if cfg.model_path:
        backend_kwargs["model_path"] = cfg.model_path

    return {
        "args": args,
        "command": cmd_str,
        "platform": platform,
        "backend_kwargs": backend_kwargs,
    }


def settings_from_backend(backend: Any, host: str = "127.0.0.1", port: int = 8000) -> EngineSettingsModel:
    """Extracts an EngineSettingsModel snapshot from a running backend instance."""
    is_mock = backend.__class__.__name__ == "MockAtlasBackend"
    data: Dict[str, Any] = {"host": host, "port": port, "mock": is_mock}
    mapping = [
        "exe_path", "model_path", "threads", "n_parallel", "boost", "boost_level", "expert_k",
        "gpu", "gpu_layers", "ngl", "vram_cache", "ctx_size", "odmoe_lead",
        "odmoe_quick_evict", "spice_conf_high", "spice_conf_mid", "tutti_async_io",
        "readback_interval", "prefetch_candidates", "tutti_queue_depth",
        "p2_gpu_binding", "p2_vram_budget_mib", "p3_async_transfer",
        "p3_staging_slots", "p3_queue_depth", "prompt_cache_mb", "cuda_sched",
        "cache_type_k", "cache_type_v", "mtp", "mtp_draft_n", "mtp_path",
        "mtp_loc", "moe_cache_mib", "min_p", "tlep", "cascading_migration",
        "moe_cache_cpu_share", "ffn_chunk_size", "no_sync_cache", "fp8_kv",
        "vram_layer_cap", "ram_lock_policy",
        "aexp_path", "mtp_aexp_path", "atlas_car", "atlas_car_ratio",
        "atlas_coldcap", "atlas_relax_alpha", "atlas_entropy_k1",
        "atlas_usage_path", "atlas_export_json", "atlas_pilot_lookahead",
        "atlas_coexec_overlap", "atlas_kv_quant", "atlas_cuda_graph", "atlas_adaptive_draft",
    ]
    for attr in mapping:
        if attr == "boost_level" and hasattr(backend, "_explicit_boost_level"):
            data["boost_level"] = getattr(backend, "_explicit_boost_level")
            continue
        if hasattr(backend, attr):
            val = getattr(backend, attr)
            if val is not None or attr in ("boost_level", "gpu_layers", "fp8_kv", "cache_type_k", "cache_type_v", "mtp_path", "mtp_loc", "vram_layer_cap", "ram_lock_policy", "moe_cache_cpu_share", "ffn_chunk_size", "aexp_path", "mtp_aexp_path"):
                data[attr] = val
    if hasattr(backend, "tlep_max_depth"):
        data["tlep_depth"] = getattr(backend, "tlep_max_depth")
    if hasattr(backend, "tlep_min_guard_ms"):
        data["tlep_guard"] = getattr(backend, "tlep_min_guard_ms")
    if hasattr(backend, "tlep_pf_bw_budget_mb"):
        data["tlep_bw"] = getattr(backend, "tlep_pf_bw_budget_mb")
    return EngineSettingsModel(**data)


def compute_settings_diff(old: EngineSettingsModel, new: EngineSettingsModel) -> List[Dict[str, Any]]:
    """Computes field-level diff between two settings models for Hot-Swap UI confirmation."""
    d_old = old.model_dump()
    d_new = new.model_dump()
    diffs: List[Dict[str, Any]] = []
    for k, v_new in d_new.items():
        v_old = d_old.get(k)
        if v_old != v_new:
            diffs.append({"key": k, "old": v_old, "new": v_new})
    return diffs


class ProfileStore:
    """Atomic JSON persistence for Tendou Studio engine profiles."""

    def __init__(self, profile_path: Path = DEFAULT_PROFILE_PATH):
        self.profile_path = Path(profile_path)

    def load(self, fallback: Optional[EngineSettingsModel] = None) -> EngineSettingsModel:
        if self.profile_path.is_file():
            try:
                raw = json.loads(self.profile_path.read_text(encoding="utf-8"))
                raw = normalize_cross_os_paths(raw, repo_root=REPO_ROOT)
                return EngineSettingsModel(**raw)
            except Exception:
                pass
        return fallback if fallback is not None else EngineSettingsModel()

    def save(self, cfg: EngineSettingsModel) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.profile_path.with_name(f"{self.profile_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_path.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
            os.replace(tmp_path, self.profile_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
