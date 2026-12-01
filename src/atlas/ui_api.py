"""
Tendou Studio — FastAPI Control Plane Router (/api/ui/*).

Provides complete engine lifecycle management (start, stop, zero-zombie hot-swap restart),
4 Hz SSE real-time TPS/VRAM/MoE/Swarm telemetry, full 50+ CLI flag configuration &
preset management, local GGUF discovery with AutoTune projections, coding agent
config generation, built-in micro-benchmarking, historical benchmark comparison,
and live console log streaming.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import platform as _platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.atlas.autotune import (
    HardwareProfile,
    compute_auto_plan,
    inspect_model_topology,
    probe_hardware,
    scan_local_models,
)
from src.atlas.ui_chats import (
    ChatCreateRequest,
    ChatMessageRecord,
    ChatStore,
    ChatUpdateRequest,
    DEFAULT_CHATS_DIR,
    build_context_curve,
    export_conversation_markdown,
)
from src.atlas.ui_config import (
    DEFAULT_PROFILE_PATH,
    EngineSettingsModel,
    ProfileStore,
    compute_settings_diff,
    get_presets,
    get_settings_schema,
    sanitize_settings_for_model,
    serialize_to_cli_args,
    settings_from_backend,
    validate_exe_path,
)
from src.atlas.ui_telemetry import TelemetryHub, TelemetryLogHandler

logger = logging.getLogger("atlas.ui_api")
REPO_ROOT = Path(__file__).resolve().parents[2]

_POSIX_BLOCKED_SCAN_ROOTS = (
    "/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/libx32",
    "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/usr", "/var",
)


def _validate_scan_directory(raw_dir: str) -> Path:
    """Validates a user-provided model scan directory, blocking filesystem roots and OS system directories."""
    target_dir = Path(raw_dir).expanduser()
    if not target_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {raw_dir}")
    try:
        resolved = target_dir.resolve(strict=True)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid directory '{raw_dir}': {exc}")

    # Block filesystem root ('/', 'C:\', etc.)
    if resolved == resolved.parent:
        raise HTTPException(status_code=400, detail=f"Scanning filesystem root is not allowed: {resolved}")

    if os.name == "nt":
        win_sys = [
            Path(os.environ.get("SystemRoot", r"C:\Windows")),
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("ProgramData", r"C:\ProgramData")),
        ]
        for blk in win_sys:
            try:
                blk_r = blk.resolve()
                if resolved == blk_r or resolved.is_relative_to(blk_r):
                    raise HTTPException(status_code=400, detail=f"Scanning system directory is not allowed: {resolved}")
            except HTTPException:
                raise
            except (OSError, ValueError):
                continue
    else:
        for blk_str in _POSIX_BLOCKED_SCAN_ROOTS:
            blk = Path(blk_str)
            try:
                if resolved == blk or resolved.is_relative_to(blk):
                    raise HTTPException(status_code=400, detail=f"Scanning system directory is not allowed: {resolved}")
            except HTTPException:
                raise
            except ValueError:
                continue
    return resolved


def _verify_optional_ui_token(request: Request) -> None:
    """Enforces X-Tendou-Token header (or ?token= for SSE) when TENDOU_UI_TOKEN is configured."""
    expected = os.environ.get("TENDOU_UI_TOKEN", "").strip()
    if not expected:
        return
    provided = (request.headers.get("X-Tendou-Token") or request.query_params.get("token") or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Tendou-Token")


class ModelScanRequest(BaseModel):
    directory: str = Field(..., min_length=1, description="Directory path to scan for .gguf models")
    max_depth: int = Field(default=4, ge=0, le=4, description="Maximum directory walk depth (<= 4)")


class EngineActionRequest(BaseModel):
    settings: Optional[Dict[str, Any]] = None
    model_path: Optional[str] = None
    save_profile: bool = True


class QuickBenchmarkRequest(BaseModel):
    prompt: str = Field(
        default="Write a concise Python function to merge two sorted lists with O(n+m) time complexity.",
        min_length=4,
    )
    max_tokens: int = Field(default=64, ge=8, le=512)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class StudioRuntimeContext:
    """Shared mutable control-plane state bridging FastAPI app.state and /api/ui/* routes."""

    def __init__(
        self,
        app: Any,
        backend_factory: Callable[[EngineSettingsModel], Any],
        version: str,
        host: str = "127.0.0.1",
        port: int = 8000,
        profile_path: Path = DEFAULT_PROFILE_PATH,
        chats_dir: Path = DEFAULT_CHATS_DIR,
        telemetry: Optional[TelemetryHub] = None,
        auto_started: bool = True,
    ):
        self.app = app
        self.backend_factory = backend_factory
        self.version = version
        self.host = host
        self.port = port
        self.profile_store = ProfileStore(profile_path)
        self.chat_store = ChatStore(chats_dir)
        self.telemetry = telemetry or TelemetryHub()
        self.lifecycle_lock = asyncio.Lock()
        self.shutdown_event = asyncio.Event()

        self.hw: HardwareProfile = probe_hardware()
        self.extra_model_dirs: List[str] = []
        self.last_error: Optional[str] = None
        self.engine_status: str = "ready" if auto_started else "stopped"

        # Snapshot current backend settings as baseline and load persisted Studio profile
        current_backend = getattr(app.state, "backend", None)
        baseline_settings: EngineSettingsModel = (
            settings_from_backend(current_backend, host=host, port=port)
            if current_backend is not None
            else EngineSettingsModel(host=host, port=port)
        )
        persisted_settings = self.profile_store.load(fallback=baseline_settings)
        # Keep active bind host/port and ensure any persisted exe_path still passes whitelist
        persisted_dump = persisted_settings.model_dump()
        persisted_dump["host"] = host
        persisted_dump["port"] = port
        if persisted_dump.get("exe_path") is not None:
            try:
                persisted_dump["exe_path"] = validate_exe_path(persisted_dump["exe_path"], repo_root=REPO_ROOT)
            except ValueError:
                persisted_dump["exe_path"] = baseline_settings.exe_path
        persisted_dump = sanitize_settings_for_model(
            persisted_dump, persisted_dump.get("model_path"), persisted_dump.get("model")
        )
        try:
            loaded_profile = EngineSettingsModel(**persisted_dump)
        except Exception:
            loaded_profile = baseline_settings.model_copy(deep=True)

        if auto_started:
            self.running_settings: EngineSettingsModel = baseline_settings
            self.saved_settings: EngineSettingsModel = loaded_profile
        else:
            self.saved_settings = loaded_profile
            self.running_settings = loaded_profile.model_copy(deep=True)

        self._autotune_cache_key: Optional[tuple] = None
        self._autotune_cache_val: Optional[Dict[str, Any]] = None
        self._pending_settings: Optional[EngineSettingsModel] = None
        self.last_benchmark_result: Optional[Dict[str, Any]] = None
        self.benchmark_running: bool = False

        # Attach server log handler once
        root_atlas_logger = logging.getLogger("atlas.server")
        if not any(isinstance(h, TelemetryLogHandler) and h.hub is self.telemetry for h in root_atlas_logger.handlers):
            handler = TelemetryLogHandler(self.telemetry)
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
            root_atlas_logger.addHandler(handler)

        # Hook active backend telemetry reference
        self._attach_backend_telemetry(current_backend)

    def _attach_backend_telemetry(self, backend: Any) -> None:
        if backend is not None:
            setattr(backend, "telemetry_hub", self.telemetry)

    def compute_current_status(self) -> str:
        if self.engine_status in ("starting", "stopping", "restarting"):
            return self.engine_status
        backend = getattr(self.app.state, "backend", None)
        if backend is None:
            return "stopped"
        if self.engine_status == "stopped":
            return "stopped"
        if self.engine_status == "error":
            return "error"
        try:
            return "ready" if backend.is_healthy() else "stopped"
        except Exception:
            return "error"

    def active_model_id(self) -> str:
        backend = getattr(self.app.state, "backend", None)
        if backend is not None and hasattr(backend, "get_model_info"):
            try:
                info = backend.get_model_info()
                if info.get("path"):
                    return Path(str(info["path"])).stem
                if info.get("id"):
                    return str(info["id"])
            except Exception:
                pass
        if self.running_settings.model_path:
            return Path(self.running_settings.model_path).stem
        return "tendou-local"

    def active_autotune_plan(self) -> Optional[Dict[str, Any]]:
        mpath = self.running_settings.model_path
        if mpath and os.path.isfile(mpath):
            ck, cv = self.running_settings.normalized_kv()
            try:
                st = os.stat(mpath)
                mtime_ns = st.st_mtime_ns
            except OSError:
                mtime_ns = 0
            cache_key = (
                mpath,
                mtime_ns,
                self.running_settings.ctx_size,
                self.running_settings.gpu_layers,
                self.running_settings.vram_layer_cap,
                ck,
                cv,
                self.running_settings.fp8_kv,
                self.running_settings.atlas_kv_quant,
                self.running_settings.atlas_usage_path,
            )
            if self._autotune_cache_key == cache_key:
                return self._autotune_cache_val
            try:
                topo = inspect_model_topology(mpath)
                plan = compute_auto_plan(
                    self.hw,
                    topo,
                    ctx_size=self.running_settings.ctx_size,
                    explicit_gpu_layers=self.running_settings.gpu_layers,
                    explicit_vram_layer_cap=self.running_settings.vram_layer_cap,
                    explicit_cache_type_k=ck,
                    explicit_cache_type_v=cv,
                    explicit_fp8_kv=self.running_settings.fp8_kv,
                    explicit_kv_quant=self.running_settings.atlas_kv_quant,
                    explicit_usage_path=self.running_settings.atlas_usage_path,
                )
                result = asdict(plan)
                self._autotune_cache_key = cache_key
                self._autotune_cache_val = result
                return result
            except Exception:
                return None
        return None

    def _validate_launch_paths(self, cfg: EngineSettingsModel) -> None:
        """Validates engine binary and model GGUF existence BEFORE stopping a healthy backend."""
        if cfg.mock:
            return
        if cfg.exe_path:
            if not os.path.isfile(cfg.exe_path):
                raise HTTPException(
                    status_code=400,
                    detail=f"Engine binary not found: {cfg.exe_path}. Clear exe_path to auto-resolve.",
                )
        if cfg.model_path:
            if not os.path.isfile(cfg.model_path):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model GGUF file not found: {cfg.model_path}",
                )
        elif not cfg.model:
            raise HTTPException(
                status_code=400,
                detail="No model_path or model alias configured",
            )

    async def start_engine(self, req: Optional[EngineActionRequest] = None) -> Dict[str, Any]:
        async with self.lifecycle_lock:
            target_cfg = self._resolve_target_settings(req)
            self._validate_launch_paths(target_cfg)

            cur = getattr(self.app.state, "backend", None)
            if cur is not None and self.compute_current_status() == "ready" and not compute_settings_diff(self.running_settings, target_cfg):
                if req is None or req.save_profile:
                    self.saved_settings = target_cfg.model_copy(deep=True)
                    try:
                        self.profile_store.save(self.saved_settings)
                    except Exception as exc:
                        logger.warning("Failed to save studio profile: %s", exc)
                return {"status": "ready", "message": "Engine is already running with the requested configuration."}

            self._pending_settings = target_cfg.model_copy(deep=True)
            self.engine_status = "starting"
            self.last_error = None
            await self._drain_active_requests(timeout_s=5.0)
            try:
                if cur is not None:
                    await cur.stop()
                    self.app.state.backend = None
                self.telemetry.reset_engine_session()
                new_backend = self.backend_factory(target_cfg)
                self._attach_backend_telemetry(new_backend)
                await new_backend.start()
                self.app.state.backend = new_backend
                self.running_settings = target_cfg.model_copy(deep=True)
                if req is None or req.save_profile:
                    self.saved_settings = target_cfg.model_copy(deep=True)
                    try:
                        self.profile_store.save(self.saved_settings)
                    except Exception as exc:
                        logger.warning("Failed to save studio profile: %s", exc)
                self.engine_status = "ready"
                proc_obj = getattr(new_backend, "proc", None)
                self.telemetry.set_engine_pid(getattr(proc_obj, "pid", None) if proc_obj is not None else None)
                await asyncio.to_thread(self.telemetry.maybe_refresh_system_metrics, True)
                self.telemetry.push_log(
                    f"[STUDIO] Engine started: model={self.active_model_id()} ctx={target_cfg.ctx_size} gpu_layers={target_cfg.gpu_layers}",
                    source="server",
                    level="INFO",
                )
                return {"status": "ready", "model": self.active_model_id()}
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("[STUDIO] Engine start failed: %s", exc)
                self.app.state.backend = None
                self.engine_status = "error"
                self.last_error = str(exc)
                self.telemetry.set_engine_pid(None)
                self.telemetry.push_log(f"[STUDIO] Engine start failed: {exc}", source="server", level="ERROR")
                raise HTTPException(status_code=500, detail=f"Engine failed to start: {exc}")
            finally:
                self._pending_settings = None

    async def _drain_active_requests(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while getattr(self.app.state, "active_requests", 0) > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    async def stop_engine(self) -> Dict[str, Any]:
        async with self.lifecycle_lock:
            self.engine_status = "stopping"
            cur = getattr(self.app.state, "backend", None)
            if cur is not None:
                cancel_all_fn = getattr(cur, "cancel_all", None)
                if callable(cancel_all_fn):
                    try:
                        await cancel_all_fn()
                    except Exception:
                        pass
            await self._drain_active_requests(timeout_s=1.0)
            if cur is not None:
                try:
                    await cur.stop()
                except Exception as exc:
                    logger.warning("Error stopping engine: %s", exc)
                if isinstance(getattr(cur, "prefix_fork_counts", None), dict):
                    cur.prefix_fork_counts = {"root_anchor": 0, "turn_boundary": 0, "exact": 0, "cold": 0}
                self.app.state.backend = None
            self.engine_status = "stopped"
            self.last_error = None
            self.telemetry.set_engine_pid(None)
            self.telemetry.reset_engine_session()
            await asyncio.to_thread(self.telemetry.maybe_refresh_system_metrics, True)
            self.telemetry.push_log("[STUDIO] Engine stopped cleanly; VRAM released.", source="server", level="INFO")
            return {"status": "stopped"}

    async def restart_engine(self, req: Optional[EngineActionRequest] = None) -> Dict[str, Any]:
        async with self.lifecycle_lock:
            target_cfg = self._resolve_target_settings(req)
            self._validate_launch_paths(target_cfg)
            diffs = compute_settings_diff(self.running_settings, target_cfg)

            self._pending_settings = target_cfg.model_copy(deep=True)
            self.engine_status = "stopping"
            self.last_error = None
            await self._drain_active_requests(timeout_s=5.0)
            self.engine_status = "restarting"
            old_backend = getattr(self.app.state, "backend", None)
            try:
                if old_backend is not None:
                    await old_backend.stop()
                    self.app.state.backend = None
                    if isinstance(getattr(old_backend, "prefix_fork_counts", None), dict):
                        old_backend.prefix_fork_counts = {"root_anchor": 0, "turn_boundary": 0, "exact": 0, "cold": 0}
                self.telemetry.set_engine_pid(None)
                self.telemetry.reset_engine_session()
                new_backend = self.backend_factory(target_cfg)
                self._attach_backend_telemetry(new_backend)
                await new_backend.start()
                self.app.state.backend = new_backend
                self.running_settings = target_cfg.model_copy(deep=True)
                if req is None or req.save_profile:
                    self.saved_settings = target_cfg.model_copy(deep=True)
                    try:
                        self.profile_store.save(self.saved_settings)
                    except Exception as exc:
                        logger.warning("Failed to save studio profile: %s", exc)
                self.engine_status = "ready"
                proc_obj = getattr(new_backend, "proc", None)
                self.telemetry.set_engine_pid(getattr(proc_obj, "pid", None) if proc_obj is not None else None)
                await asyncio.to_thread(self.telemetry.maybe_refresh_system_metrics, True)
                self.telemetry.push_log(
                    f"[STUDIO] Hot-swap restart complete ({len(diffs)} setting(s) updated, model={self.active_model_id()}).",
                    source="server",
                    level="INFO",
                )
                return {
                    "status": "ready",
                    "model": self.active_model_id(),
                    "applied_diff": diffs,
                }
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("[STUDIO] Hot-swap restart failed: %s", exc)
                self.app.state.backend = None
                self.engine_status = "error"
                self.last_error = str(exc)
                self.telemetry.set_engine_pid(None)
                self.telemetry.push_log(f"[STUDIO] Hot-swap restart failed: {exc}", source="server", level="ERROR")
                raise HTTPException(status_code=500, detail=f"Engine restart failed: {exc}")
            finally:
                self._pending_settings = None

    def _resolve_target_settings(self, req: Optional[EngineActionRequest]) -> EngineSettingsModel:
        base = self.saved_settings.model_dump()
        if req is not None:
            if req.settings:
                base.update(req.settings)
                if "mtp" in req.settings and "mtp_mode" not in req.settings:
                    base["mtp_mode"] = None
            if req.model_path:
                base["model_path"] = req.model_path
                base["model"] = None
        if base.get("exe_path") is not None:
            try:
                base["exe_path"] = validate_exe_path(base.get("exe_path"), repo_root=REPO_ROOT)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        base = sanitize_settings_for_model(base, base.get("model_path"), base.get("model"))
        return EngineSettingsModel(**base)


def _load_benchmark_history() -> Dict[str, Any]:
    """Reads verified benchmark JSON reports from docs/json/ for version comparison charts."""
    json_dir = REPO_ROOT / "docs" / "json"
    version_files = [
        ("v0.14.0", json_dir / "benchmark_v14_kubuntu_report.json"),
        ("v0.16.0", json_dir / "benchmark_v16_kubuntu_report.json"),
        ("v0.16.1", json_dir / "benchmark_v16_1_kubuntu_report.json"),
        ("v0.16.2", json_dir / "benchmark_v16_2_kubuntu_report.json"),
        ("v0.16.3", json_dir / "benchmark_v16_3_kubuntu_report.json"),
        ("v0.17.1", json_dir / "benchmark_v17_1_kubuntu_report.json"),
        ("v0.18.0", json_dir / "benchmark_v18_0_kubuntu.json"),
    ]
    versions: List[Dict[str, Any]] = []
    for label, fpath in version_files:
        if not fpath.is_file():
            continue
        try:
            raw = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        results = raw.get("results", {})
        models_summary: Dict[str, Any] = {}
        if isinstance(results, dict) and results:
            for mkey, mval in results.items():
                workloads = []
                for wl in mval.get("workloads", []):
                    wl_entry: Dict[str, Any] = {
                        "workload_id": wl.get("workload_id"),
                        "category": wl.get("category"),
                        "name": wl.get("name"),
                    }
                    for proto in ("opencode", "claude_code", "cline"):
                        p = wl.get(proto)
                        if isinstance(p, dict):
                            wl_entry[proto] = {
                                "cold_ttft_ms": p.get("cold_ttft_ms", 0.0),
                                "warm_ttft_ms": p.get("warm_ttft_ms", 0.0),
                                "warm_decode_tps": p.get("warm_decode_tps", 0.0),
                                "best_decode_tps": p.get("best_decode_tps", 0.0),
                                "cold_decode_tps": p.get("cold_decode_tps", 0.0),
                            }
                    workloads.append(wl_entry)
                models_summary[mkey] = {
                    "vram_peak_mib": mval.get("vram_peak_mib", 0.0),
                    "gpu_layers": (mval.get("plan") or {}).get("gpu_layers"),
                    "cache_type_k": (mval.get("plan") or {}).get("cache_type_k"),
                    "workloads": workloads,
                }
        elif isinstance(raw.get("runs"), list):
            for r in raw["runs"]:
                rlbl = str(r.get("label", ""))
                if rlbl not in ("35b_v18_0_default", "38b_v18_0_default"):
                    continue
                mkey = "qwen3.6-35b-a3b" if rlbl.startswith("35b_") else "qwen3.8-flash-next"
                wls = r.get("workloads") or []
                gen_w = next((w for w in wls if w.get("kind") == "gen"), None)
                tool_w = next((w for w in wls if w.get("kind") == "tool_json"), None)
                workloads = []
                if gen_w:
                    tps = float(gen_w.get("decode_tps", 0.0))
                    ttft = float(gen_w.get("ttft_ms", 0.0))
                    workloads.append({
                        "workload_id": "workload-1-refactor",
                        "category": "gen",
                        "name": "W1 · Code Refactor",
                        "opencode": {"cold_ttft_ms": ttft, "warm_ttft_ms": ttft, "warm_decode_tps": tps, "best_decode_tps": tps, "cold_decode_tps": tps},
                    })
                if tool_w:
                    tps = float(tool_w.get("decode_tps", 0.0))
                    ttft = float(tool_w.get("ttft_ms", 0.0))
                    workloads.append({
                        "workload_id": "workload-3-tool-calling",
                        "category": "tool_json",
                        "name": "W3 · Tool Stream",
                        "opencode": {"cold_ttft_ms": ttft, "warm_ttft_ms": ttft, "warm_decode_tps": tps, "best_decode_tps": tps, "cold_decode_tps": tps},
                    })
                models_summary[mkey] = {
                    "vram_peak_mib": r.get("vram_peak_mib", 0.0),
                    "gpu_layers": 2 if mkey.startswith("qwen3.8") else 6,
                    "cache_type_k": (r.get("flags") or {}).get("kv_quant", "fp8"),
                    "workloads": workloads,
                }
        versions.append({
            "label": label,
            "version": raw.get("version", label),
            "timestamp": raw.get("timestamp"),
            "file": fpath.name,
            "models": models_summary,
        })
    return {"versions": versions, "count": len(versions)}


def _resolve_expert_atlas_export_candidates(ctx: StudioRuntimeContext) -> List[Path]:
    """Returns ordered candidate paths for exported experts_atlas.json files."""
    candidates: List[Path] = []
    for raw in (ctx.running_settings.atlas_export_json, ctx.saved_settings.atlas_export_json):
        s = str(raw or "").strip()
        if s:
            p = Path(s).expanduser()
            if not p.is_absolute():
                p = REPO_ROOT / p
            candidates.append(p)
    candidates.extend([
        REPO_ROOT / "data" / "atlas_usage" / "experts_atlas.json",
        REPO_ROOT / "data" / "experts_atlas.json",
        REPO_ROOT / "experts_atlas.json",
    ])
    seen: set[str] = set()
    unique: List[Path] = []
    for c in candidates:
        key = str(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def _normalize_expert_atlas_payload(
    raw: Optional[Dict[str, Any]],
    *,
    source: str,
    engine_online: bool,
    status: str,
    snap: Dict[str, Any],
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalizes Expert Atlas IPC / file payloads into a stable schema for Studio UI."""
    base_raw = raw if isinstance(raw, dict) else {}
    atlas_obj = base_raw.get("atlas") if isinstance(base_raw.get("atlas"), dict) else base_raw
    layers_raw = atlas_obj.get("layers") if isinstance(atlas_obj.get("layers"), list) else []

    total_specialists = 0
    total_generalists = 0
    total_active_experts = 0
    layer_summaries: List[Dict[str, Any]] = []
    for item in layers_raw:
        if not isinstance(item, dict):
            continue
        spec = int(item.get("specialist_count", 0) or 0)
        gen = int(item.get("generalist_count", 0) or 0)
        act = int(item.get("active_experts", spec + gen) or 0)
        acts = int(item.get("total_activations", 0) or 0)
        conc = float(item.get("concentration_score", 0.0) or 0.0)
        total_specialists += spec
        total_generalists += gen
        total_active_experts += act
        layer_summaries.append({
            "layer": int(item.get("layer", 0) or 0),
            "total_activations": acts,
            "concentration_score": round(conc, 4),
            "specialist_count": spec,
            "generalist_count": gen,
            "active_experts": act,
        })

    layer_summaries.sort(
        key=lambda x: (x["total_activations"], x["concentration_score"]),
        reverse=True,
    )
    top_layer_entry = layer_summaries[0] if layer_summaries else None

    pilot_raw = base_raw.get("pilot_stats") if isinstance(base_raw.get("pilot_stats"), dict) else {}
    coexec_raw = base_raw.get("coexec_stats") if isinstance(base_raw.get("coexec_stats"), dict) else {}
    overlap_raw = base_raw.get("overlap_stats") if isinstance(base_raw.get("overlap_stats"), dict) else {}

    pilot_hit_rate = float(
        base_raw.get("pilot_hit_rate", pilot_raw.get("hit_rate", snap.get("pilot_hit_rate", 0.0))) or 0.0
    )
    pilot_dedup_waits = int(
        base_raw.get("pilot_dedup_waits", pilot_raw.get("dedup_waits", snap.get("pilot_dedup_waits", 0))) or 0
    )
    coexec_overlap_pct = float(
        base_raw.get("coexec_overlap_pct", coexec_raw.get("overlap_pct", snap.get("coexec_overlap_pct", 0.0))) or 0.0
    )
    coexec_gpu_misses = int(
        base_raw.get("coexec_gpu_misses", coexec_raw.get("gpu_misses", snap.get("coexec_gpu_misses", 0))) or 0
    )
    atlas_warm_hydrated = int(
        base_raw.get("atlas_warm_hydrated", snap.get("atlas_warm_hydrated", 0)) or 0
    )
    kv_quant_mode = str(base_raw.get("kv_quant_mode", snap.get("kv_quant_mode", "auto")) or "auto")
    cuda_graph_active = bool(base_raw.get("cuda_graph_active", snap.get("cuda_graph_active", False)))

    return {
        "status": status,
        "source": source,
        "engine_online": engine_online,
        "file_path": file_path,
        "version": int(atlas_obj.get("version", 1) or 1),
        "model_fingerprint": int(atlas_obj.get("model_fingerprint", 0) or 0),
        "model_fingerprint_hex": str(atlas_obj.get("model_fingerprint_hex", "0x0000000000000000")),
        "n_layers": int(atlas_obj.get("n_layers", len(layers_raw)) or 0),
        "n_experts": int(atlas_obj.get("n_experts", 0) or 0),
        "total_tokens": int(atlas_obj.get("total_tokens", 0) or 0),
        "epoch": int(atlas_obj.get("epoch", 0) or 0),
        "domains": list(atlas_obj.get("domains") or ["prose", "code", "tool_json", "reasoning"]),
        "layers": layers_raw,
        "summary": {
            "specialist_count": total_specialists,
            "generalist_count": total_generalists,
            "active_experts": total_active_experts,
            "top_layer": top_layer_entry["layer"] if top_layer_entry else None,
            "top_layer_concentration": top_layer_entry["concentration_score"] if top_layer_entry else 0.0,
            "top_layer_activations": top_layer_entry["total_activations"] if top_layer_entry else 0,
            "top_layers": layer_summaries[:5],
        },
        "pilot_stats": {
            "hit_rate": round(pilot_hit_rate, 4),
            "dedup_waits": pilot_dedup_waits,
            **pilot_raw,
        },
        "coexec_stats": {
            "overlap_pct": round(coexec_overlap_pct, 2),
            "gpu_misses": coexec_gpu_misses,
            **coexec_raw,
        },
        "overlap_stats": overlap_raw,
        "telemetry": {
            "atlas_warm_hydrated": atlas_warm_hydrated,
            "pilot_hit_rate": round(pilot_hit_rate, 4),
            "pilot_dedup_waits": pilot_dedup_waits,
            "coexec_overlap_pct": round(coexec_overlap_pct, 2),
            "coexec_gpu_misses": coexec_gpu_misses,
            "kv_quant_mode": kv_quant_mode,
            "cuda_graph_active": cuda_graph_active,
        },
    }


def create_ui_router(ctx: StudioRuntimeContext) -> APIRouter:
    """Creates the /api/ui/* FastAPI APIRouter bound to StudioRuntimeContext."""
    router = APIRouter(
        prefix="/api/ui",
        tags=["Tendou Studio Control Plane"],
        dependencies=[Depends(_verify_optional_ui_token)],
    )

    @router.get("/state")
    async def get_studio_state():
        backend = getattr(ctx.app.state, "backend", None)
        info = backend.get_model_info() if (backend and hasattr(backend, "get_model_info")) else {}
        status = ctx.compute_current_status()
        snap = ctx.telemetry.snapshot(
            backend=backend,
            engine_status=status,
            active_http_requests=getattr(ctx.app.state, "active_requests", 0),
            record_history=False,
        )
        autotune_plan = await asyncio.to_thread(ctx.active_autotune_plan)
        return {
            "status": status,
            "last_error": ctx.last_error,
            "version": ctx.version,
            "os": "windows" if os.name == "nt" else "linux",
            "platform": _platform.platform(),
            "host": ctx.host,
            "port": ctx.port,
            "exe_path": getattr(backend, "exe_path", None) if backend else ctx.running_settings.exe_path,
            "active_model": {
                "id": ctx.active_model_id(),
                "path": info.get("path") or ctx.running_settings.model_path,
                "backend": info.get("backend", "llama-atlas-engine"),
                "uptime_sec": info.get("uptime_sec", 0),
            },
            "hardware": asdict(ctx.hw),
            "autotune_plan": autotune_plan,
            "settings": ctx.saved_settings.model_dump(),
            "running_settings": ctx.running_settings.model_dump(),
            "pending_restart": len(compute_settings_diff(ctx.running_settings, ctx.saved_settings)) > 0,
            "telemetry": snap,
        }

    @router.get("/expert-atlas")
    async def get_expert_atlas():
        backend = getattr(ctx.app.state, "backend", None)
        status = ctx.compute_current_status()
        engine_online = bool(
            backend is not None
            and status == "ready"
            and (not hasattr(backend, "is_healthy") or backend.is_healthy())
        )
        snap = ctx.telemetry.snapshot(
            backend=backend,
            engine_status=status,
            active_http_requests=getattr(ctx.app.state, "active_requests", 0),
            record_history=False,
        )

        raw_ipc: Optional[Dict[str, Any]] = None
        if engine_online and hasattr(backend, "query_expert_atlas"):
            try:
                raw_ipc = await backend.query_expert_atlas()
            except Exception as exc:
                logger.debug("Expert Atlas IPC query failed: %s", exc)
                raw_ipc = None

        is_mock = backend is not None and backend.__class__.__name__ == "MockAtlasBackend"
        if isinstance(raw_ipc, dict) and (not is_mock or len(raw_ipc.get("layers") or []) > 0):
            normalized = _normalize_expert_atlas_payload(
                raw_ipc,
                source="ipc",
                engine_online=True,
                status=status,
                snap=snap,
            )
            t_v18 = normalized["telemetry"]
            ctx.telemetry.update_v18_metrics(
                atlas_warm_hydrated=t_v18.get("atlas_warm_hydrated"),
                pilot_hit_rate=t_v18.get("pilot_hit_rate"),
                pilot_dedup_waits=t_v18.get("pilot_dedup_waits"),
                coexec_overlap_pct=t_v18.get("coexec_overlap_pct"),
                coexec_gpu_misses=t_v18.get("coexec_gpu_misses"),
                kv_quant_mode=t_v18.get("kv_quant_mode"),
                cuda_graph_active=t_v18.get("cuda_graph_active"),
            )
            return normalized

        for cand in _resolve_expert_atlas_export_candidates(ctx):
            if cand.is_file():
                try:
                    raw_file = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw_file, dict):
                        return _normalize_expert_atlas_payload(
                            raw_file,
                            source="file",
                            engine_online=engine_online,
                            status=status if engine_online else "offline",
                            snap=snap,
                            file_path=str(cand),
                        )
                except Exception as exc:
                    logger.warning("Failed reading Expert Atlas export %s: %s", cand, exc)

        if isinstance(raw_ipc, dict):
            return _normalize_expert_atlas_payload(
                raw_ipc,
                source="mock" if is_mock else "ipc",
                engine_online=engine_online,
                status=status,
                snap=snap,
            )

        return _normalize_expert_atlas_payload(
            None,
            source="offline",
            engine_online=False,
            status="offline",
            snap=snap,
        )

    @router.get("/telemetry/stream")
    async def stream_telemetry(request: Request):
        async def _gen():
            try:
                while not ctx.shutdown_event.is_set():
                    if await request.is_disconnected():
                        break
                    backend = getattr(ctx.app.state, "backend", None)
                    payload = ctx.telemetry.snapshot(
                        backend=backend,
                        engine_status=ctx.compute_current_status(),
                        active_http_requests=getattr(ctx.app.state, "active_requests", 0),
                        record_history=True,
                    )
                    yield f"data: {json.dumps(payload)}\n\n"
                    try:
                        await asyncio.wait_for(ctx.shutdown_event.wait(), timeout=0.25)
                        break
                    except asyncio.TimeoutError:
                        pass
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/models")
    async def list_models(ctx_size: int = Query(default=8192, ge=2048, le=262144)):
        models = await asyncio.to_thread(
            scan_local_models,
            base_dir=REPO_ROOT,
            extra_dirs=ctx.extra_model_dirs,
            hw=ctx.hw,
            ctx_size=ctx_size,
        )
        active_path = os.path.abspath(ctx.running_settings.model_path) if ctx.running_settings.model_path else ""
        for m in models:
            try:
                m["active"] = bool(active_path and os.path.abspath(m["path"]) == active_path)
            except OSError:
                m["active"] = False
        return {
            "models": models,
            "count": len(models),
            "active_model_path": ctx.running_settings.model_path,
            "extra_dirs": ctx.extra_model_dirs,
        }

    @router.post("/models/scan")
    async def scan_models_directory(req: ModelScanRequest):
        resolved_path = _validate_scan_directory(req.directory)
        resolved = str(resolved_path)
        if resolved not in ctx.extra_model_dirs:
            ctx.extra_model_dirs.append(resolved)
        models = await asyncio.to_thread(
            scan_local_models,
            base_dir=REPO_ROOT,
            extra_dirs=ctx.extra_model_dirs,
            hw=ctx.hw,
            ctx_size=ctx.saved_settings.ctx_size,
            max_depth=min(req.max_depth, 4),
        )
        return {
            "scanned": resolved,
            "models": models,
            "count": len(models),
            "extra_dirs": ctx.extra_model_dirs,
        }

    @router.get("/config")
    async def get_config():
        effective_saved = ctx._pending_settings or ctx.saved_settings
        return {
            "settings": effective_saved.model_dump(),
            "running_settings": ctx.running_settings.model_dump(),
            "diff_from_running": compute_settings_diff(ctx.running_settings, effective_saved),
            "cli": {
                "linux": serialize_to_cli_args(effective_saved, platform="linux")["command"],
                "windows": serialize_to_cli_args(effective_saved, platform="windows")["command"],
            },
            "profile_path": str(ctx.profile_store.profile_path),
        }

    @router.put("/config")
    async def update_config(payload: Dict[str, Any]):
        merged = ctx.saved_settings.model_dump()
        merged.update(payload)
        if "mtp" in payload and "mtp_mode" not in payload:
            merged["mtp_mode"] = None
        if merged.get("exe_path") is not None:
            try:
                merged["exe_path"] = validate_exe_path(merged.get("exe_path"), repo_root=REPO_ROOT)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        merged = sanitize_settings_for_model(merged, merged.get("model_path"), merged.get("model"))
        try:
            new_cfg = EngineSettingsModel(**merged)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid settings: {exc}")
        ctx.saved_settings = new_cfg
        try:
            ctx.profile_store.save(new_cfg)
        except Exception as exc:
            logger.warning("Failed to persist config profile: %s", exc)
        return {
            "settings": new_cfg.model_dump(),
            "running_settings": ctx.running_settings.model_dump(),
            "diff_from_running": compute_settings_diff(ctx.running_settings, new_cfg),
            "cli": {
                "linux": serialize_to_cli_args(new_cfg, platform="linux")["command"],
                "windows": serialize_to_cli_args(new_cfg, platform="windows")["command"],
            },
            "profile_path": str(ctx.profile_store.profile_path),
            "saved": True,
        }

    @router.get("/config/schema")
    async def get_config_schema():
        return get_settings_schema(
            ram_total_gb=ctx.hw.ram_total_gb,
            vram_total_mb=ctx.hw.vram_total_mb,
        )

    @router.get("/config/presets")
    async def get_config_presets(model_path: Optional[str] = None):
        target_model = model_path or ctx.saved_settings.model_path or ctx.running_settings.model_path
        target_alias = None if model_path else (ctx.saved_settings.model or ctx.running_settings.model)
        return {"presets": get_presets(model_path=target_model, model_alias=target_alias)}

    @router.post("/engine/start")
    async def engine_start(req: Optional[EngineActionRequest] = None):
        return await ctx.start_engine(req)

    @router.post("/engine/stop")
    async def engine_stop():
        return await ctx.stop_engine()

    @router.post("/engine/restart")
    async def engine_restart(req: Optional[EngineActionRequest] = None):
        return await ctx.restart_engine(req)

    @router.get("/agents/configs")
    async def get_agent_configs():
        base_host = "127.0.0.1" if ctx.host in ("0.0.0.0", "::", "") else ctx.host
        base_url = f"http://{base_host}:{ctx.port}"
        model_id = ctx.active_model_id()

        opencode_json = json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "tendou-local": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Tendou Launcher (Local)",
                        "options": {"baseURL": f"{base_url}/v1", "apiKey": "tendou-local"},
                        "models": {
                            model_id: {
                                "name": f"Tendou {model_id}",
                                "limit": {"context": ctx.running_settings.ctx_size, "output": min(ctx.running_settings.ctx_size, 65536)},
                            }
                        },
                    }
                },
                "model": f"tendou-local/{model_id}",
            },
            indent=2,
        )

        claude_linux = (
            f'export ANTHROPIC_BASE_URL="{base_url}"\n'
            f'export ANTHROPIC_API_KEY="tendou-local"\n'
            f'claude --model "{model_id}"'
        )
        claude_windows = (
            f'$env:ANTHROPIC_BASE_URL = "{base_url}"\n'
            f'$env:ANTHROPIC_API_KEY = "tendou-local"\n'
            f'claude --model "{model_id}"'
        )

        cline_config = {
            "apiProvider": "OpenAI Compatible",
            "baseUrl": f"{base_url}/v1",
            "apiKey": "tendou-local",
            "modelId": model_id,
            "contextWindow": ctx.running_settings.ctx_size,
        }

        curl_snippet = (
            f"curl {base_url}/v1/chat/completions \\\n"
            f'  -H "Content-Type: application/json" \\\n'
            f'  -d \'{{"model": "{model_id}", "messages": [{{"role": "user", "content": "Hello Tendou!"}}], "stream": true}}\''
        )

        python_snippet = (
            "from openai import OpenAI\n\n"
            f'client = OpenAI(base_url="{base_url}/v1", api_key="tendou-local")\n'
            "resp = client.chat.completions.create(\n"
            f'    model="{model_id}",\n'
            '    messages=[{"role": "user", "content": "Explain 3-tier MoE caching in 3 bullets."}],\n'
            "    stream=True,\n"
            ")\n"
            "for chunk in resp:\n"
            '    print(chunk.choices[0].delta.content or "", end="", flush=True)\n'
        )

        return {
            "base_url": base_url,
            "openai_url": f"{base_url}/v1",
            "anthropic_url": f"{base_url}/v1/messages",
            "model_id": model_id,
            "claude_code": {"linux": claude_linux, "windows": claude_windows},
            "opencode": {"filename": "opencode.json", "content": opencode_json},
            "cline": cline_config,
            "curl": curl_snippet,
            "python": python_snippet,
        }

    @router.post("/benchmark/run")
    async def run_quick_benchmark(req: QuickBenchmarkRequest):
        backend = getattr(ctx.app.state, "backend", None)
        if backend is None or ctx.compute_current_status() != "ready":
            raise HTTPException(status_code=503, detail="Engine is not ready. Start the engine before benchmarking.")
        if ctx.benchmark_running:
            raise HTTPException(status_code=409, detail="A benchmark is already in progress.")

        ctx.benchmark_running = True
        ctx.app.state.active_requests = getattr(ctx.app.state, "active_requests", 0) + 1
        backend_has_telemetry = getattr(backend, "telemetry_hub", None) is ctx.telemetry
        try:
            prompt = f"<|im_start|>user\n{req.prompt}<|im_end|>\n<|im_start|>assistant\n"
            est_prompt_tokens = max(8, len(prompt) // 4)

            async def _run_pass(pass_label: str) -> Dict[str, Any]:
                rid = f"studio-bench-{pass_label}-{int(time.time() * 1000)}"
                t0 = time.perf_counter()
                first_tok_t: Optional[float] = None
                tokens = 0
                done_ev: Dict[str, Any] = {}
                out_chunks: List[str] = []
                if not backend_has_telemetry:
                    ctx.telemetry.on_request_start(rid, prompt_tokens=est_prompt_tokens)
                async for ev in backend.generate(
                    prompt=prompt,
                    n_predict=req.max_tokens,
                    temp=req.temperature,
                    top_p=0.9,
                    req_id=rid,
                ):
                    etype = ev.get("event")
                    if etype == "token":
                        now = time.perf_counter()
                        n_tok = int(ev.get("n_tokens", 1))
                        if first_tok_t is None:
                            first_tok_t = now
                            if not backend_has_telemetry:
                                ctx.telemetry.on_prefill_done(
                                    ttft_ms=(now - t0) * 1000.0,
                                    prompt_tokens=est_prompt_tokens,
                                )
                        tokens += n_tok
                        if not backend_has_telemetry:
                            ctx.telemetry.on_token(n_tok)
                        out_chunks.append(ev.get("token", ""))
                    elif etype == "done":
                        done_ev = ev
                    elif etype == "error":
                        raise RuntimeError(ev.get("message", "Engine error"))
                t_end = time.perf_counter()
                eng_ttft = done_ev.get("ttft_ms")
                ttft_ms = round(float(eng_ttft), 2) if isinstance(eng_ttft, (int, float)) and eng_ttft > 0 else round(((first_tok_t or t_end) - t0) * 1000.0, 2)
                eng_toks = done_ev.get("completion_tokens")
                final_tokens = int(eng_toks) if isinstance(eng_toks, (int, float)) and eng_toks > 0 else tokens
                eng_prompt_toks = done_ev.get("prompt_tokens")
                final_prompt_tokens = int(eng_prompt_toks) if isinstance(eng_prompt_toks, (int, float)) and eng_prompt_toks > 0 else est_prompt_tokens
                eng_dec = done_ev.get("decode_tps")
                if isinstance(eng_dec, (int, float)) and eng_dec > 0:
                    dec_tps = round(float(eng_dec), 2)
                else:
                    dec_s = max(0.001, t_end - (first_tok_t or t0))
                    dec_tps = round(max(1, final_tokens - 1) / dec_s, 2) if final_tokens > 1 else round(final_tokens / dec_s, 2)
                eng_spec_eff = done_ev.get("spec_effective_tps")
                spec_eff_tps = round(float(eng_spec_eff), 2) if isinstance(eng_spec_eff, (int, float)) and eng_spec_eff > 0 else None
                eng_spec_acc = done_ev.get("spec_acceptance_rate")
                spec_acc_rate = round(float(eng_spec_acc), 4) if isinstance(eng_spec_acc, (int, float)) and eng_spec_acc >= 0 else None
                spec_drafts = int(done_ev["spec_draft_tokens"]) if isinstance(done_ev.get("spec_draft_tokens"), (int, float)) else None
                spec_accepts = int(done_ev["spec_accepted_tokens"]) if isinstance(done_ev.get("spec_accepted_tokens"), (int, float)) else None
                if not backend_has_telemetry:
                    ctx.telemetry.on_request_done(
                        prompt_tokens=final_prompt_tokens,
                        completion_tokens=final_tokens,
                        ttft_ms=ttft_ms,
                        decode_tps=dec_tps,
                        spec_effective_tps=spec_eff_tps,
                        spec_acceptance_rate=spec_acc_rate,
                        spec_draft_tokens=spec_drafts,
                        spec_accepted_tokens=spec_accepts,
                    )
                return {
                    "pass": pass_label,
                    "ttft_ms": ttft_ms,
                    "decode_tps": dec_tps,
                    "spec_effective_tps": spec_eff_tps,
                    "spec_acceptance_rate": spec_acc_rate,
                    "spec_draft_tokens": spec_drafts,
                    "spec_accepted_tokens": spec_accepts,
                    "tokens": final_tokens,
                    "elapsed_s": round(t_end - t0, 3),
                    "preview": "".join(out_chunks)[:240],
                }

            cold = await _run_pass("cold")
            warm = await _run_pass("warm")
            await asyncio.to_thread(ctx.telemetry.maybe_refresh_system_metrics, True)
            snap = ctx.telemetry.snapshot(backend=backend, engine_status="ready", record_history=False)
            result = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "version": ctx.version,
                "model_id": ctx.active_model_id(),
                "cold": cold,
                "warm": warm,
                "ttft_speedup_x": round(cold["ttft_ms"] / max(0.1, warm["ttft_ms"]), 2),
                "vram_used_mb": snap["gpu"]["used_mb"],
                "vram_peak_mb": snap["gpu"]["peak_mb"],
            }
            ctx.last_benchmark_result = result
            return result
        except Exception as exc:
            if not backend_has_telemetry:
                ctx.telemetry.on_request_done()
            raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}")
        finally:
            ctx.app.state.active_requests = max(0, getattr(ctx.app.state, "active_requests", 1) - 1)
            ctx.benchmark_running = False

    @router.get("/benchmark/history")
    async def get_benchmark_history():
        hist = await asyncio.to_thread(_load_benchmark_history)
        hist["last_live_run"] = ctx.last_benchmark_result
        return hist

    @router.get("/logs/stream")
    async def stream_logs(request: Request, replay: int = Query(default=100, ge=0, le=500)):
        async def _gen():
            sub = ctx.telemetry.subscribe_logs()
            _, q = sub
            try:
                if replay > 0:
                    for entry in ctx.telemetry.get_recent_logs(limit=replay):
                        yield f"data: {json.dumps(entry)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        entry = await asyncio.wait_for(q.get(), timeout=1.0)
                        yield f"data: {json.dumps(entry)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            except asyncio.CancelledError:
                return
            finally:
                ctx.telemetry.unsubscribe_logs(sub)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # -----------------------------------------------------------------------
    # Persistent ChatGPT-Style Chat History & Context-Growth Telemetry API
    # -----------------------------------------------------------------------

    @router.get("/chats")
    async def list_chats(q: Optional[str] = Query(default=None)):
        items = await asyncio.to_thread(ctx.chat_store.list_chats, q)
        return {"chats": items, "count": len(items)}

    @router.post("/chats")
    async def create_chat(req: Optional[ChatCreateRequest] = None):
        payload = req or ChatCreateRequest()
        if not payload.model_id:
            payload.model_id = ctx.active_model_id()
        conv = await asyncio.to_thread(ctx.chat_store.create_chat, payload)
        data = conv.model_dump()
        data["context_curve"] = build_context_curve(conv)
        return data

    @router.get("/chats/{chat_id}")
    async def get_chat(chat_id: str):
        try:
            conv = await asyncio.to_thread(ctx.chat_store.get_chat, chat_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        data = conv.model_dump()
        data["context_curve"] = build_context_curve(conv)
        return data

    @router.put("/chats/{chat_id}")
    async def update_chat(chat_id: str, req: ChatUpdateRequest):
        try:
            conv = await asyncio.to_thread(ctx.chat_store.update_chat, chat_id, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        data = conv.model_dump()
        data["context_curve"] = build_context_curve(conv)
        return data

    @router.post("/chats/{chat_id}/messages")
    async def upsert_chat_message(chat_id: str, msg: ChatMessageRecord):
        try:
            conv = await asyncio.to_thread(ctx.chat_store.upsert_message, chat_id, msg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        data = conv.model_dump()
        data["context_curve"] = build_context_curve(conv)
        return data

    @router.delete("/chats/{chat_id}")
    async def delete_chat(chat_id: str):
        try:
            deleted = await asyncio.to_thread(ctx.chat_store.delete_chat, chat_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not deleted:
            raise HTTPException(status_code=404, detail="Chat not found")
        return {"deleted": True, "id": chat_id}

    @router.get("/chats/{chat_id}/export")
    async def export_chat(chat_id: str):
        try:
            conv = await asyncio.to_thread(ctx.chat_store.get_chat, chat_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if conv is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return {
            "id": conv.id,
            "title": conv.title,
            "markdown": export_conversation_markdown(conv),
        }

    return router
