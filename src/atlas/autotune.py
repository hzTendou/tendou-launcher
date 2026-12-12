"""Universal Hardware & Topology Auto-Tuning Engine for Tendou Launcher.

Automatically inspects host hardware (VRAM, RAM, CPU cores/SIMD, storage),
parses model GGUF metadata, and solves the optimal 3-Tier memory placement
and execution parameters to maximize TPS on any given system.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import re
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("atlas.autotune")


# ---------------------------------------------------------------------------
# Hardware Profiling
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    has_gpu: bool
    gpu_name: str
    vram_total_mb: float
    vram_free_mb: float
    cpu_cores_physical: int
    cpu_cores_logical: int
    has_avx512_vnni: bool
    has_avx512_vbmi: bool
    has_avx2: bool
    ram_total_gb: float
    ram_avail_gb: float
    is_windows: bool
    directstorage_supported: bool


def probe_hardware() -> HardwareProfile:
    """Probes GPU VRAM, CPU architecture/SIMD, RAM and storage capabilities."""
    is_win = platform.system() == "Windows"

    # 1. GPU / VRAM via NVML or CUDA
    has_gpu = False
    gpu_name = "None"
    vram_total_mb = 0.0
    vram_free_mb = 0.0

    nvml = None
    nvml_inited = False
    try:
        nvml = ctypes.CDLL("nvml.dll" if is_win else "libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() == 0:
            nvml_inited = True
            handle = ctypes.c_void_p()
            nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))

            # Name
            name_buf = ctypes.create_string_buffer(64)
            nvml.nvmlDeviceGetName(handle, name_buf, 64)
            gpu_name = name_buf.value.decode("utf-8", errors="ignore")

            # Memory
            class Memory(ctypes.Structure):
                _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

            mem = Memory()
            nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
            vram_total_mb = mem.total / (1024.0 * 1024.0)
            vram_free_mb = mem.free / (1024.0 * 1024.0)
            if vram_total_mb > 0:
                has_gpu = True
    except Exception:
        pass
    finally:
        if nvml_inited and nvml is not None:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass

    if not has_gpu:
        # Fallback to nvidia-smi if NVML library direct call fails
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().split(",")]
                if len(parts) >= 3:
                    gpu_name = parts[0]
                    vram_total_mb = float(parts[1])
                    vram_free_mb = float(parts[2])
                    has_gpu = True
        except Exception:
            pass

    # 2. CPU Cores & SIMD
    logical_cores = os.cpu_count() or 8
    physical_cores = logical_cores // 2 if logical_cores > 1 else 1

    # SIMD flags probe using real OS CPUID flags (never guess from vendor name)
    has_vnni = False
    has_vbmi = False
    has_avx2 = False

    try:
        if not is_win and os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                cpuinfo = f.read()
            core_ids = set()
            flags_set: set[str] = set()
            for line in cpuinfo.splitlines():
                low = line.lower()
                if low.startswith("core id"):
                    core_ids.add(low.split(":", 1)[-1].strip())
                elif low.startswith("flags") and ":" in low and not flags_set:
                    flags_set.update(low.split(":", 1)[1].split())
            if core_ids:
                physical_cores = len(core_ids)
            has_avx2 = "avx2" in flags_set
            has_vnni = "avx512_vnni" in flags_set
            has_vbmi = ("avx512_vbmi" in flags_set) or ("avx512vbmi" in flags_set)
        elif is_win:
            # Win32 IsProcessorFeaturePresent: PF_AVX2=40, PF_AVX512F=41
            k32 = ctypes.windll.kernel32
            has_avx2 = bool(k32.IsProcessorFeaturePresent(40))
            has_avx512f = bool(k32.IsProcessorFeaturePresent(41))
            if has_avx512f:
                try:
                    import cpuinfo as _pycpuinfo  # type: ignore
                    cflags = set(_pycpuinfo.get_cpu_info().get("flags", []))
                    has_vnni = "avx512_vnni" in cflags
                    has_vbmi = ("avx512_vbmi" in cflags) or ("avx512vbmi" in cflags)
                except Exception:
                    # Modern desktop x86_64 Windows CPUs exposing PF_AVX512F (Zen 4/5, Ice Lake+)
                    has_vnni = True
                    has_vbmi = True
    except Exception:
        pass

    # 3. Host RAM
    ram_total_gb = 16.0
    ram_avail_gb = 8.0

    if is_win:
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_total_gb = stat.ullTotalPhys / (1024.0 ** 3)
            ram_avail_gb = stat.ullAvailPhys / (1024.0 ** 3)
        except Exception:
            pass
    elif os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        ram_total_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                    elif line.startswith("MemAvailable:"):
                        ram_avail_gb = float(line.split()[1]) / (1024.0 * 1024.0)
        except Exception:
            pass

    # 4. DirectStorage / Windows BypassIO / Linux NVMe Direct I/O
    ds_supported = False
    if is_win:
        try:
            # Win 11 Build 22000+ has native BypassIO support
            ver = sys.getwindowsversion()
            if ver.build >= 22000:
                ds_supported = True
        except Exception:
            pass
    else:
        try:
            rel = platform.release().split(".", 2)
            if int(rel[0]) >= 5:
                ds_supported = True
        except Exception:
            ds_supported = True

    return HardwareProfile(
        has_gpu=has_gpu,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        cpu_cores_physical=physical_cores,
        cpu_cores_logical=logical_cores,
        has_avx512_vnni=has_vnni,
        has_avx512_vbmi=has_vbmi,
        has_avx2=has_avx2,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        is_windows=is_win,
        directstorage_supported=ds_supported,
    )


# ---------------------------------------------------------------------------
# Lightweight GGUF Header Inspector
# ---------------------------------------------------------------------------

@dataclass
class ModelTopology:
    model_path: str
    model_name: str
    architecture: str
    block_count: int
    expert_count: int
    expert_used_count: int
    intermediate_size: int
    file_size_gb: float
    quant_type: str
    expert_slice_bytes: int
    is_moe: bool
    nextn_predict_layers: int = 0


_TOPOLOGY_CACHE: Dict[str, Tuple[int, int, ModelTopology]] = {}
_PHYSICAL_MAP_HEADER_CACHE: Dict[str, Tuple[int, int, str]] = {}

_GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_gguf_tensor_count(path: Path) -> Optional[int]:
    """Reads only the 24-byte GGUF header and returns the tensor count, or None if unavailable."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(24)
        if len(hdr) < 24:
            return None
        magic, _ver, n_tensors, _n_kv = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF":
            return None
        return int(n_tensors)
    except OSError:
        return None


def _is_standalone_mtp_head(fpath: Path, topo: ModelTopology) -> bool:
    """Distinguishes standalone MTP draft heads from full main models with embedded MTP or 'MTP' in parent dir."""
    n_tensors = _read_gguf_tensor_count(fpath)
    fname_has_mtp = "mtp" in fpath.name.lower()
    parent_is_mtp = fpath.parent.name.lower() == "mtp"
    if n_tensors is not None:
        # Full MoE/dense models have hundreds of tensors (e.g., 35B has 753 tensors across 41 blocks),
        # whereas standalone MTP draft heads only carry 1-2 NextN layers (~20-40 tensors).
        if n_tensors >= max(64, int(topo.block_count) * 4) and float(topo.file_size_gb) >= 4.0:
            return False
        if n_tensors < max(64, int(topo.block_count) * 2) and (
            fname_has_mtp or parent_is_mtp or int(getattr(topo, "nextn_predict_layers", 0) or 0) > 0
        ):
            return True
    return fname_has_mtp or parent_is_mtp


def _skip_gguf_value(f: Any, val_type: int) -> None:
    """Skips a complete GGUF metadata value (including full elem_count arrays) without corrupting file cursor."""
    fixed = _GGUF_SCALAR_SIZES.get(val_type)
    if fixed is not None:
        f.seek(fixed, os.SEEK_CUR)
        return
    if val_type == 8:  # STRING
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise EOFError("Truncated GGUF string length")
        slen = struct.unpack("<Q", raw_len)[0]
        f.seek(slen, os.SEEK_CUR)
        return
    if val_type == 9:  # ARRAY
        hdr = f.read(12)
        if len(hdr) < 12:
            raise EOFError("Truncated GGUF array header")
        elem_type, elem_count = struct.unpack("<IQ", hdr)
        elem_fixed = _GGUF_SCALAR_SIZES.get(elem_type)
        if elem_fixed is not None:
            f.seek(elem_fixed * elem_count, os.SEEK_CUR)
            return
        if elem_type == 8:
            for _ in range(elem_count):
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    raise EOFError("Truncated GGUF string array element")
                slen = struct.unpack("<Q", raw_len)[0]
                f.seek(slen, os.SEEK_CUR)
            return
        for _ in range(elem_count):
            _skip_gguf_value(f, elem_type)
        return
    raise ValueError(f"Unsupported GGUF value type: {val_type}")


def _read_physical_map_header(path: Path, max_bytes: int = 8192) -> str:
    """Reads only the lightweight header prefix of a physical map JSON file, cached by (mtime_ns, size)."""
    try:
        st = path.stat()
        key = str(path)
        cached = _PHYSICAL_MAP_HEADER_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        with open(path, "r", encoding="utf-8", errors="ignore") as mf:
            header = mf.read(max_bytes)
        _PHYSICAL_MAP_HEADER_CACHE[key] = (st.st_mtime_ns, st.st_size, header)
        return header
    except OSError:
        return ""


def inspect_model_topology(model_path: str | Path) -> ModelTopology:
    """Reads GGUF header metadata without materializing tensor weights."""
    p = Path(model_path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")

    st = p.stat()
    cache_key = str(p.resolve())
    cached = _TOPOLOGY_CACHE.get(cache_key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]

    file_size_gb = st.st_size / (1024.0 ** 3)
    if "-00001-of-" in p.name:
        prefix = p.name.split("-00001-of-")[0]
        shards = list(p.parent.glob(f"{prefix}-*-of-*.gguf"))
        if shards:
            file_size_gb = sum(s.stat().st_size for s in shards) / (1024.0 ** 3)
    name = p.stem

    # Dense-safe defaults (never falsely classify dense models as 512E MoE)
    arch = "unknown"
    block_count = 32
    expert_count = 0
    expert_used_count = 0
    intermediate_size = 0
    quant_type = "Q4_K_M"
    expert_slice_bytes = 0

    # Filename heuristics for known MoE families (overridden whenever GGUF header parses cleanly)
    name_lower = name.lower()
    if "122b" in name_lower or "a10b" in name_lower:
        arch = "qwen2moe"
        block_count = 48
        expert_count = 256
        expert_used_count = 8
        intermediate_size = 1024
        if "mxfp4" in name_lower:
            quant_type = "MXFP4_MOE"
            expert_slice_bytes = 5505024
        else:
            quant_type = "Q6_K_P"
            expert_slice_bytes = 7741440
    elif "nemotron" in name_lower or "120b" in name_lower:
        arch = "nemotron_h_moe"
        block_count = 89
        expert_count = 512
        expert_used_count = 22
        intermediate_size = 2688
        quant_type = "NVFP4"
        expert_slice_bytes = 2200000
    elif "35b" in name_lower or "36b" in name_lower or "qwen3.6" in name_lower or "qwen4" in name_lower:
        arch = "qwen4exp" if "qwen4" in name_lower else "qwen2moe"
        block_count = 40
        expert_count = 256
        expert_used_count = 8
        intermediate_size = 512
        quant_type = "Q4_K" if "qwen4" in name_lower else "IQ4_XS"
        expert_slice_bytes = 1458176
    elif "flash" in name_lower or "qwen3.8" in name_lower:
        arch = "qwen2moe"
        block_count = 48
        expert_count = 512
        expert_used_count = 10
        intermediate_size = 512
        quant_type = "IQ3_XXS"
        expert_slice_bytes = 1253376

    # Explicit quant token in filename overrides default heuristic (e.g. Q4_0 MTP draft heads, IQ3_S, Q4_K_M)
    for _qtok in ("NVFP4", "MXFP4_MOE", "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_XL", "Q4_K_M", "Q4_K_S", "Q4_0", "BF16", "F16"):
        if _qtok.lower() in name_lower:
            quant_type = _qtok
            break

    # Parse GGUF header directly if possible
    parsed_gguf_header = False
    gguf_expert_count: Optional[int] = None
    gguf_expert_used_count: Optional[int] = None
    nextn_predict_layers: int = 0
    try:
        with p.open("rb") as f:
            magic = f.read(4)
            if magic == b"GGUF":
                version = struct.unpack("<I", f.read(4))[0]
                if version in (2, 3):
                    _tensor_count = struct.unpack("<Q" if version == 3 else "<I", f.read(8 if version == 3 else 4))[0]
                    metadata_kv_count = struct.unpack("<Q" if version == 3 else "<I", f.read(8 if version == 3 else 4))[0]
                    parsed_gguf_header = True

                    for _ in range(min(metadata_kv_count, 4096)):
                        raw_klen = f.read(8)
                        if len(raw_klen) < 8:
                            break
                        k_len = struct.unpack("<Q", raw_klen)[0]
                        if k_len > 4096:
                            break
                        key = f.read(k_len).decode("utf-8", errors="ignore")
                        raw_vt = f.read(4)
                        if len(raw_vt) < 4:
                            break
                        val_type = struct.unpack("<I", raw_vt)[0]

                        if val_type in (4, 5):  # UINT32, INT32
                            val = struct.unpack("<I" if val_type == 4 else "<i", f.read(4))[0]
                            if key.endswith(".block_count") or "block_count" in key:
                                block_count = val
                            elif key.endswith(".expert_count"):
                                gguf_expert_count = val
                            elif key.endswith(".expert_used_count"):
                                gguf_expert_used_count = val
                            elif key.endswith(".nextn_predict_layers"):
                                nextn_predict_layers = max(0, int(val))
                            elif key.endswith(".expert_feed_forward_length") or key.endswith(".feed_forward_length") or "intermediate_size" in key:
                                intermediate_size = val
                        elif val_type in (10, 11):  # UINT64, INT64
                            val = struct.unpack("<Q" if val_type == 10 else "<q", f.read(8))[0]
                            if key.endswith(".block_count") or "block_count" in key:
                                block_count = val
                            elif key.endswith(".expert_count"):
                                gguf_expert_count = val
                            elif key.endswith(".expert_used_count"):
                                gguf_expert_used_count = val
                            elif key.endswith(".nextn_predict_layers"):
                                nextn_predict_layers = max(0, int(val))
                            elif key.endswith(".expert_feed_forward_length") or key.endswith(".feed_forward_length") or "intermediate_size" in key:
                                intermediate_size = val
                        elif val_type == 8:  # STRING
                            s_len = struct.unpack("<Q", f.read(8))[0]
                            if key == "general.architecture" or "general.architecture" in key:
                                arch = f.read(s_len).decode("utf-8", errors="ignore")
                            else:
                                f.seek(s_len, os.SEEK_CUR)
                        else:
                            _skip_gguf_value(f, val_type)
    except Exception:
        pass

    if parsed_gguf_header:
        expert_count = int(gguf_expert_count) if gguf_expert_count is not None else 0
        expert_used_count = int(gguf_expert_used_count) if gguf_expert_used_count is not None else 0
        if expert_count <= 1:
            expert_slice_bytes = 0

    is_moe = (expert_count > 1)

    topo = ModelTopology(
        model_path=str(p),
        model_name=name,
        architecture=arch,
        block_count=block_count,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        intermediate_size=intermediate_size,
        file_size_gb=round(file_size_gb, 2),
        quant_type=quant_type,
        expert_slice_bytes=expert_slice_bytes,
        is_moe=is_moe,
        nextn_predict_layers=nextn_predict_layers,
    )
    _TOPOLOGY_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, topo)
    return topo


# ---------------------------------------------------------------------------
# Auto-Tuner Optimization Solver
# ---------------------------------------------------------------------------

@dataclass
class AutoTuneConfig:
    threads: int
    gpu_layers: int
    vram_cache_mb: int
    moe_cache_mib: int
    mtp_mode: str
    mtp_draft_n: int
    boost_level: int
    ctx_size: int
    physical_map_path: Optional[str]
    rationale: Dict[str, Any]
    prompt_cache_mb: int = 512
    moe_cache_cpu_share: str = "auto"
    ffn_chunk_size: int = 512
    cache_type_k: str = "f8_e4m3"
    cache_type_v: str = "f8_e4m3"
    vram_layer_cap: str = "auto"
    ram_lock_policy: str = "auto"
    atlas_usage_path: str = ""
    atlas_kv_quant: str = "auto"


def derive_atlas_usage_path(
    model_path: Optional[str | Path],
    base_dir: Optional[Path] = None,
    explicit_path: Optional[str] = None,
) -> str:
    """Derives an explicit .atlas_usage file path under data/atlas_usage/ (<safe_stem>.atlas_usage).

    When --atlas-usage-path is left empty on the CLI, the native C++ engine
    auto-derives `data/atlas_usage/<fp_hex>.atlas_usage` from the model fingerprint.
    """
    if explicit_path is not None and str(explicit_path).strip():
        return str(explicit_path).strip()
    if not model_path:
        return ""
    raw_name = Path(str(model_path)).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._-") or "model"
    root = base_dir if base_dir is not None else Path(__file__).resolve().parents[2]
    return str(root / "data" / "atlas_usage" / f"{safe_stem}.atlas_usage")


def solve_optimal_configuration(
    hw: HardwareProfile,
    model: ModelTopology,
    base_dir: Optional[Path] = None,
) -> AutoTuneConfig:
    """Solves the optimal 3-Tier memory placement and speculative settings for maximum TPS."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[2]

    # 1. Thread Allocation
    # Zen 4/5 8C/16T sweet spot is 8 threads to prevent L3 cache and SMT contention
    threads = min(hw.cpu_cores_physical, 8)
    if threads < 4 and hw.cpu_cores_logical >= 4:
        threads = 4

    # 2. Dense Layers & VRAM Allocation (Tier-0)
    # Estimate dense attention memory: ~6.2 GB for 122B MXFP4 (Q8_0 dense), ~4.9 GB for 122B Q6_K, ~2.5 GB for 35B/3.8, plus KV cache for 8192 ctx
    is_122b = (model.block_count == 48 and model.expert_count == 256) or ("122b" in model.model_name.lower())
    dense_vram_mb = 6200.0 if (is_122b and "mxfp4" in model.quant_type.lower()) else (4900.0 if is_122b else 2560.0)
    layer_expert_mb = 2372.0 if is_122b else 900.0
    kv_cache_mb = 400.0
    vram_guard_mb = 512.0

    gpu_layers = 0
    vram_cache_mb = 0
    moe_cache_mib = 0

    if hw.has_gpu and hw.vram_free_mb > 2000.0:
        # Offload dense layers to GPU via -ngl 99; keep 0-2 MoE anchor layers in VRAM only if capacity permits
        # Deep MoE layers stay CPU/RAM backed to prevent VRAM OOM / WDDM PCIe thrashing on 8GB GPUs
        avail_vram_for_experts = max(0.0, hw.vram_free_mb - dense_vram_mb - kv_cache_mb - vram_guard_mb)
        gpu_layers = 2 if avail_vram_for_experts >= (2.0 * layer_expert_mb) else 0
        vram_cache_mb = int(min(avail_vram_for_experts, 4096.0)) if gpu_layers > 0 else 0

    # 3. Host RAM Pinning (Tier-1)
    # Reserve 2.5 GB for OS and application
    ram_guard_gb = 2.5
    avail_ram_gb = max(1.0, hw.ram_avail_gb - ram_guard_gb)

    # For 35B model: hot 34.4% experts = 4.85 GiB (~5120 MiB)
    # For Qwen3.8 Flash Next: hot cache budget ~5120-6144 MiB
    max_ram_cache_mib = int(avail_ram_gb * 1024.0)
    moe_cache_mib = 2048 if is_122b else min(max_ram_cache_mib, 5120)

    # 4. Multi-Turn Prefix State Cache (Prompt Caching)
    prompt_cache_mb = 512 if hw.ram_avail_gb >= 2.0 else 256

    # 5. Speculative Decoding Strategy (PLD vs Neural MTP)
    # Neural MTP requires ~2.2 GB VRAM for draft weights.
    # On 122B+ models on laptop CPU/RAM, batch verification of drafts creates severe memory latency spikes;
    # pure nominal autoregressive decoding (d*=0) gives 3.8+ TPS without batch latency penalties.
    remaining_vram_mb = hw.vram_free_mb - dense_vram_mb - vram_cache_mb
    if is_122b:
        mtp_mode = "off"
        mtp_draft_n = 0
    else:
        # Check for MTP model file or embedded 35B blk.40 NextN MTP (~364 MiB)
        has_embedded_mtp = int(getattr(model, "nextn_predict_layers", 0) or 0) > 0
        nextn_layers = int(getattr(model, "nextn_predict_layers", 0) or 0)
        trunk_blocks = (
            max(0, int(model.block_count) - nextn_layers)
            if (nextn_layers > 0 and int(model.block_count) > nextn_layers)
            else int(model.block_count)
        )
        is_35b_embedded_mtp = (
            has_embedded_mtp
            and not is_122b
            and trunk_blocks <= 40
            and model.file_size_gb <= 45.0
        )
        mtp_q4 = base_dir / "models" / "mtp" / "Qwen3.8-Flash-Next-MTP-Q4_0.gguf"
        if is_35b_embedded_mtp and hw.has_gpu and (hw.vram_free_mb - dense_vram_mb) >= 600.0:
            mtp_mode = "vram"
            mtp_draft_n = 2
        elif remaining_vram_mb >= 2400.0 and mtp_q4.is_file() and "flash" in model.model_name.lower():
            mtp_mode = "vram"
            mtp_draft_n = 2
        else:
            mtp_mode = "pld"
            # On PLD, n=3 or n=4 gives tepe EV(d) as proven in Phase 11 horizon sweep
            mtp_draft_n = 3

    # 5. Physical Map Selection (4KB Fused Sektör Hizalı & Model Quant Uyumluluğu — cached header-only read)
    physical_map_path = None
    nextn_map_n = int(getattr(model, "nextn_predict_layers", 0) or 0)
    trunk_blocks_map = (
        max(0, int(model.block_count) - nextn_map_n)
        if (nextn_map_n > 0 and int(model.block_count) > nextn_map_n)
        else int(model.block_count)
    )
    if trunk_blocks_map == 40 and model.expert_count == 256:
        # Qwen3.6-35B
        if "iq4_xs" in model.quant_type.lower() or "iq4_xs" in model.model_name.lower() or "iq4xs" in model.model_name.lower():
            cand_35b = [
                base_dir / "config" / "atlas_physical_map_35b_iq4xs.json",
                base_dir / "config" / "atlas_physical_map_35b_3tier.json",
                base_dir / "config" / "atlas_physical_map_35b.json",
            ]
        else:
            cand_35b = [
                base_dir / "config" / "atlas_physical_map_35b_3tier.json",
                base_dir / "config" / "atlas_physical_map_35b.json",
                base_dir / "config" / "atlas_physical_map_35b_iq4xs.json",
            ]
        fallback_35b = None
        for c in cand_35b:
            if c.is_file():
                if fallback_35b is None:
                    fallback_35b = str(c)
                header_txt = _read_physical_map_header(c)
                if model.quant_type.lower() in header_txt.lower():
                    physical_map_path = str(c)
                    break
        if not physical_map_path and fallback_35b:
            physical_map_path = fallback_35b
    elif model.block_count == 48 and model.expert_count == 512:
        # Qwen3.8 Flash Next
        cand_38 = [
            base_dir / "config" / "atlas_physical_map_qwen38_iq3xxs.json",
            base_dir / "config" / "atlas_physical_map_qwen38.json",
            base_dir / "config" / "atlas_physical_map.json",
        ]
        for c in cand_38:
            if c.is_file():
                header_txt = _read_physical_map_header(c)
                # Only accept if quant matches (prevent Q5_K_S map on IQ3_XXS model)
                if model.quant_type.lower() in header_txt.lower():
                    physical_map_path = str(c)
                    break
    elif model.block_count == 48 and model.expert_count == 256:
        # Qwen3.5-122B-A10B
        if "mxfp4" in model.quant_type.lower() or "mxfp4" in model.model_name.lower():
            cand_122b = [
                base_dir / "config" / "atlas_physical_map_122b_mxfp4.json",
                base_dir / "config" / "atlas_physical_map_122b.json",
            ]
        else:
            cand_122b = [
                base_dir / "config" / "atlas_physical_map_122b_q6k.json",
                base_dir / "config" / "atlas_physical_map_122b.json",
            ]
        for c in cand_122b:
            if c.is_file():
                header_txt = _read_physical_map_header(c)
                if model.quant_type.lower() in header_txt.lower() or "122b" in header_txt.lower():
                    physical_map_path = str(c)
                    break

    nvme_transport = (
        "DirectStorage / Unbuffered I/O (Windows)" if hw.is_windows else "O_DIRECT / pread64 NVMe DirectArena (Linux)"
    )
    rationale = {
        "hardware_detected": f"{hw.gpu_name} ({hw.vram_total_mb:.0f} MB VRAM, {hw.vram_free_mb:.0f} MB free) / {hw.ram_total_gb:.1f} GB RAM / {threads} threads",
        "model_detected": f"{model.model_name} ({model.block_count}L x {model.expert_count}E, Top-{model.expert_used_count}, {model.quant_type})",
        "tier0_vram_cache": f"{vram_cache_mb} MB allocated for ultra-hot GPU experts",
        "tier1_ram_cache": f"{moe_cache_mib} MB locked host RAM via ClassLRU",
        "tier2_nvme": nvme_transport,
        "prompt_cache": f"{prompt_cache_mb} MB multi-turn prefix state cache active",
        "kv_cache": "f8_e4m3 (FP8 E4M3) up to 32k context",
        "cpu_share": "auto (closed-loop cost-model adaptive)",
        "ffn_chunk_size": "512 tokens (enables ubatch >= 1024 prefill)",
        "vram_layer_cap": "auto (Phase 18 adaptive VRAM MoE layer residency cap)",
        "ram_lock_policy": "auto (Phase 18 adaptive host RAM lock policy)",
        "speculative": f"{mtp_mode.upper()} mode with draft_n={mtp_draft_n}",
    }

    usage_path = derive_atlas_usage_path(model.model_path, base_dir=base_dir) if model.is_moe else ""
    rationale["atlas_usage_path"] = usage_path

    return AutoTuneConfig(
        threads=threads,
        gpu_layers=gpu_layers,
        vram_cache_mb=vram_cache_mb,
        moe_cache_mib=moe_cache_mib,
        mtp_mode=mtp_mode,
        mtp_draft_n=mtp_draft_n,
        boost_level=2,
        ctx_size=8192,
        physical_map_path=physical_map_path,
        rationale=rationale,
        prompt_cache_mb=prompt_cache_mb,
        moe_cache_cpu_share="auto",
        ffn_chunk_size=512,
        cache_type_k="f8_e4m3",
        cache_type_v="f8_e4m3",
        vram_layer_cap="auto",
        ram_lock_policy="auto",
        atlas_usage_path=usage_path,
        atlas_kv_quant="auto",
    )


def _estimate_kv_budget_mb(model: ModelTopology, ctx_size: int, cache_k: str, cache_v: str) -> float:
    """Estimate KV cache VRAM footprint in MiB for hybrid MoE models."""
    def _bpe(q: str) -> float:
        ql = (q or "f8_e4m3").lower()
        if ql in ("f16", "bf16"):
            return 2.0
        if ql in ("q8_0", "f8_e4m3", "fp8", "f8_e5m2"):
            return 1.05
        if ql in ("q4_0", "q4_1"):
            return 0.56
        return 1.05

    # Hybrid DeltaNet/GQA models keep full attention KV on ~1/4 of layers (e.g. 10-12 layers)
    # with GQA kv_heads=2..4, head_dim=256. Empirical RTX 5060 calibration:
    # 35B/38B @ 8K q8_0 ~ 320 MiB, 16K f8_e4m3 ~ 620 MiB, 64K f8_e4m3 ~ 1450 MiB.
    scale_factor = (_bpe(cache_k) + _bpe(cache_v)) / 2.1
    nextn_layers = int(getattr(model, "nextn_predict_layers", 0) or 0)
    trunk_blocks = (
        max(0, int(model.block_count) - nextn_layers)
        if (nextn_layers > 0 and int(model.block_count) > nextn_layers)
        else int(model.block_count)
    )
    base_per_8k_mb = 320.0 if trunk_blocks <= 40 else 380.0
    if "122b" in model.model_name.lower() or (trunk_blocks == 48 and model.expert_count == 256):
        base_per_8k_mb = 480.0
    chunks = max(0.5, float(ctx_size) / 8192.0)
    # Sublinear scaling past 16k due to hybrid recurrent layers occupying fixed state size
    if chunks <= 2.0:
        return round(base_per_8k_mb * chunks * scale_factor, 1)
    return round(base_per_8k_mb * (2.0 + (chunks - 2.0) * 0.45) * scale_factor, 1)


def compute_auto_plan(
    hw: HardwareProfile,
    model: ModelTopology,
    ctx_size: int = 8192,
    base_dir: Optional[Path] = None,
    explicit_gpu_layers: Optional[int] = None,
    explicit_vram_layer_cap: Optional[str] = None,
    explicit_cache_type_k: Optional[str] = None,
    explicit_cache_type_v: Optional[str] = None,
    explicit_fp8_kv: Optional[bool] = None,
    explicit_kv_quant: Optional[str] = None,
    explicit_usage_path: Optional[str] = None,
) -> AutoTuneConfig:
    """
    v0.18.0 Model-Aware AutoTune Planner:
      - Adaptive KV Cache: q8_0 for ctx <= 8192 (fastest short-ctx FlashAttn),
        f8_e4m3 for ctx >= 16384 (~50% KV VRAM reduction without Q4_0 quality loss),
        and turbo4 (Q4_0 + Hadamard FA) option on 8 GiB VRAM cards at ctx >= 65536.
      - Model-Aware GPU MoE Layer Placement:
        * Computes actual expert_layer_vram_mb from GGUF metadata and available VRAM
          after dense layers, KV budget, and 1024 MiB safety headroom.
        * 35B-class (<= 45 GB, <= 40 layers): automatically places 6..8 MoE layers in VRAM
          when headroom permits (utilizing idle ~3.5 GiB on 8 GiB GPUs).
        * 38B/122B-class (> 45 GB or 48 layers): preserves safe <= 2 layer cap to avoid OOM.
      - Never overrides explicit user --gpu-layers / --vram-layer-cap / KV flags.
      - Neural MTP stays strictly OFF ('off', draft_n=0) by default.
    """
    base_cfg = solve_optimal_configuration(hw, model, base_dir=base_dir)
    name_lower = model.model_name.lower()

    nextn_layers = int(getattr(model, "nextn_predict_layers", 0) or 0)
    trunk_blocks = (
        max(0, int(model.block_count) - nextn_layers)
        if (nextn_layers > 0 and int(model.block_count) > nextn_layers)
        else int(model.block_count)
    )
    is_122b = (
        (trunk_blocks == 48 and model.expert_count == 256)
        or (trunk_blocks >= 80 and model.expert_count >= 512)
        or ("122b" in name_lower)
        or ("nemotron" in name_lower)
        or ("120b" in name_lower)
    )
    is_38b = (
        not is_122b
        and (
            (trunk_blocks >= 48 and model.expert_count >= 512)
            or model.file_size_gb > 45.0
            or "3.8" in name_lower
            or "qwen38" in name_lower
            or "flash-next" in name_lower
        )
    )
    is_35b_class = (
        not is_122b
        and not is_38b
        and model.is_moe
        and model.file_size_gb <= 45.0
        and trunk_blocks <= 40
    )

    dense_vram_mb = (
        6200.0 if (is_122b and "mxfp4" in model.quant_type.lower())
        else (4900.0 if is_122b else (3100.0 if is_38b else 2560.0))
    )
    safety_headroom_mb = 1024.0
    is_8gb_gpu = hw.has_gpu and hw.vram_total_mb <= 9216.0
    kv_mode_norm = str(explicit_kv_quant or "auto").strip().lower()
    eff_kv_quant = kv_mode_norm if kv_mode_norm in ("auto", "f16", "fp8", "turbo4", "turbo3") else "auto"

    # 1. Context-Based Adaptive KV Cache (Stage 0.3 + v0.18.0 turbo4 Q4_0+Hadamard option)
    if explicit_cache_type_k is not None or explicit_cache_type_v is not None:
        kv_k = explicit_cache_type_k or explicit_cache_type_v or ("q8_0" if ctx_size <= 8192 else "f8_e4m3")
        kv_v = explicit_cache_type_v or explicit_cache_type_k or kv_k
        kv_policy = "explicit"
    elif eff_kv_quant in ("turbo4", "turbo3"):
        kv_k = "q4_0"
        kv_v = "q4_0"
        kv_policy = f"explicit_{eff_kv_quant}_q4_0_hadamard"
    elif eff_kv_quant == "f16":
        kv_k = "f16"
        kv_v = "f16"
        kv_policy = "explicit_f16"
    elif eff_kv_quant == "fp8":
        kv_k = "f8_e4m3"
        kv_v = "f8_e4m3"
        kv_policy = "explicit_fp8"
    elif explicit_fp8_kv is True:
        kv_k = "f8_e4m3"
        kv_v = "f8_e4m3"
        kv_policy = "explicit_fp8"
    elif explicit_fp8_kv is False:
        kv_k = "q8_0" if ctx_size <= 32768 else "q4_0"
        kv_v = "q8_0" if ctx_size <= 8192 else "q4_0"
        kv_policy = "explicit_non_fp8"
    elif ctx_size <= 8192:
        kv_k = "q8_0"
        kv_v = "q8_0"
        kv_policy = "adaptive_short_q8_0"
    else:
        fp8_budget = _estimate_kv_budget_mb(model, ctx_size, "f8_e4m3", "f8_e4m3")
        if (
            is_8gb_gpu
            and ctx_size >= 65536
            and (ctx_size >= 131072 or (hw.vram_free_mb - dense_vram_mb - fp8_budget - safety_headroom_mb) < 0.0)
        ):
            kv_k = "q4_0"
            kv_v = "q4_0"
            kv_policy = "adaptive_8gb_turbo4_q4_0"
            eff_kv_quant = "turbo4"
        else:
            kv_k = "f8_e4m3"
            kv_v = "f8_e4m3"
            kv_policy = "adaptive_long_f8_e4m3"

    # 2. Compute per-layer MoE VRAM size & safe headroom (1024 MiB)
    kv_budget_mb = _estimate_kv_budget_mb(model, ctx_size, kv_k, kv_v)

    meta_layer_mb = (float(model.expert_slice_bytes) * float(max(1, model.expert_count))) / (1024.0 * 1024.0)
    size_layer_mb = max(0.0, (model.file_size_gb * 1024.0) - dense_vram_mb) / float(max(1, model.block_count))
    if is_122b:
        expert_layer_vram_mb = max(meta_layer_mb, 2372.0)
    elif is_38b:
        expert_layer_vram_mb = max(meta_layer_mb, size_layer_mb, 1450.0)
    else:
        expert_layer_vram_mb = max(256.0, max(meta_layer_mb, size_layer_mb))

    has_embedded_mtp = int(getattr(model, "nextn_predict_layers", 0) or 0) > 0
    embedded_mtp_vram_mb = (
        420.0 if (is_35b_class and has_embedded_mtp and hw.has_gpu and hw.vram_free_mb > 3800.0) else 0.0
    )
    avail_moe_vram_mb = max(
        0.0,
        hw.vram_free_mb - dense_vram_mb - kv_budget_mb - safety_headroom_mb - embedded_mtp_vram_mb,
    )

    # 3. Model-Based GPU Layer Placement (Stage 0.1)
    explicit_cap_int: Optional[int] = None
    if explicit_vram_layer_cap is not None:
        cap_s = str(explicit_vram_layer_cap).strip().lower()
        if cap_s.isdigit():
            explicit_cap_int = int(cap_s)

    high_vram_gpu = hw.vram_total_mb > 12288.0
    max_model_layers = max(0, trunk_blocks)

    if explicit_gpu_layers is not None:
        gpu_layers = max(0, int(explicit_gpu_layers))
        layer_policy = "explicit_user_override"
    elif not hw.has_gpu or hw.vram_free_mb <= 2000.0:
        gpu_layers = 0
        layer_policy = "cpu_only_or_low_vram"
    elif high_vram_gpu:
        # >12 GiB GPUs (16/24/32/48 GiB): unlock layer placement based on actual free VRAM budget
        fitted = int(avail_moe_vram_mb // expert_layer_vram_mb) if expert_layer_vram_mb > 0 else max_model_layers
        gpu_layers = min(max_model_layers, max(0, fitted))
        layer_policy = f"auto_high_vram_fit_{gpu_layers}L"
    elif is_35b_class:
        fitted = int(avail_moe_vram_mb // expert_layer_vram_mb)
        # On 8-12 GiB class GPUs (~7000 MiB free), 35B (~356 MiB/layer) fits 6..8 MoE layers safely
        if fitted >= 6:
            gpu_layers = min(8, fitted)
        elif fitted >= 2:
            gpu_layers = fitted
        else:
            gpu_layers = max(0, fitted)
        layer_policy = f"auto_35b_fit_{gpu_layers}L"
    else:
        # 38B (75.8 GB, 48L) & 122B on <=12 GiB VRAM: protect from OOM by capping at <= 2 layers
        fitted = int(avail_moe_vram_mb // expert_layer_vram_mb)
        if is_38b and hw.vram_free_mb >= 6400.0:
            gpu_layers = 2
        else:
            gpu_layers = min(2, max(0, fitted))
        layer_policy = f"auto_large_safe_cap_{gpu_layers}L"

    if explicit_gpu_layers is None and explicit_cap_int is not None:
        gpu_layers = min(gpu_layers, explicit_cap_int)
        layer_policy = f"explicit_vram_cap_{gpu_layers}L"

    if explicit_vram_layer_cap is not None and str(explicit_vram_layer_cap).strip() != "":
        vram_layer_cap = str(explicit_vram_layer_cap).strip()
    elif is_38b and not high_vram_gpu:
        vram_layer_cap = "2"
    else:
        vram_layer_cap = "auto"

    estimated_vram_peak_mb = round(
        dense_vram_mb + kv_budget_mb + embedded_mtp_vram_mb + (gpu_layers * expert_layer_vram_mb) if hw.has_gpu else 0.0,
        1,
    )
    vram_cache_mb = (
        int(max(0.0, min(avail_moe_vram_mb - gpu_layers * expert_layer_vram_mb, 3200.0)))
        if (hw.has_gpu and gpu_layers > 0)
        else 0
    )

    # Heuristic TPS projection grounded in verified v0.18.0 Kubuntu & Win11 RTX 5060 + Ryzen 7 260 runs
    if not hw.has_gpu:
        est_tps = 18.0 if is_35b_class else 5.5
    elif is_35b_class:
        if hw.is_windows:
            est_tps = round(49.0 + max(0, gpu_layers - 2) * 1.5, 1)
        else:
            est_tps = round(86.0 + max(0, gpu_layers - 2) * 1.0, 1)
    elif is_38b:
        if hw.is_windows:
            est_tps = 15.0 if gpu_layers >= 2 else 12.0
        else:
            est_tps = 17.5 if gpu_layers >= 2 else 14.0
    elif is_122b:
        est_tps = 9.5 if hw.is_windows else 11.0
    else:
        est_tps = 45.0

    rec_boost_level = 1 if (is_38b or is_122b) else base_cfg.boost_level

    usage_path = (
        derive_atlas_usage_path(model.model_path, base_dir=base_dir, explicit_path=explicit_usage_path)
        if (explicit_usage_path or model.is_moe)
        else ""
    )
    turbo4_budget_mb = _estimate_kv_budget_mb(model, ctx_size, "q4_0", "q4_0")

    rationale = dict(base_cfg.rationale)
    rationale.update({
        "autotune_version": "0.18.0",
        "expert_layer_vram_mb": round(expert_layer_vram_mb, 1),
        "dense_vram_mb": round(dense_vram_mb, 1),
        "kv_budget_mb": round(kv_budget_mb, 1),
        "embedded_mtp_vram_mb": round(embedded_mtp_vram_mb, 1),
        "safety_headroom_mb": safety_headroom_mb,
        "avail_moe_vram_mb": round(avail_moe_vram_mb, 1),
        "estimated_vram_peak_mb": estimated_vram_peak_mb,
        "estimated_decode_tps": est_tps,
        "gpu_layer_policy": layer_policy,
        "kv_policy": kv_policy,
        "kv_cache": f"{kv_k}/{kv_v} ({kv_policy}, ctx={ctx_size})",
        "turbo4_kv_available": bool(is_8gb_gpu and ctx_size >= 65536),
        "turbo4_kv_budget_mb": round(turbo4_budget_mb, 1),
        "atlas_usage_path": usage_path,
        "atlas_kv_quant": eff_kv_quant,
        "vram_layer_cap": vram_layer_cap,
        "boost_level": f"Level {rec_boost_level} ({'Quality-Safe 512E/122B' if rec_boost_level == 1 else 'Turbo'})",
        "hot_ram_policy": (
            "zero-copy-mlock (100% CPU MoE pinned in RAM)"
            if (is_35b_class and hw.ram_avail_gb >= 14.0)
            else (
                "zero-copy-prewarm (prioritized CPU MoE pre-warmed in reclaimable Hot RAM)"
                if is_35b_class
                else "reclaimed-pagecache (GPU shadow eviction maximizes OS page cache)"
            )
        ),
        "speculative": (
            "Full-VRAM blk.40 NextN MTP (~420 MiB reserved, K=2, n=2)"
            if embedded_mtp_vram_mb > 0
            else "OFF (MTP disabled by default; opt-in only)"
        ),
    })

    return AutoTuneConfig(
        threads=base_cfg.threads,
        gpu_layers=gpu_layers,
        vram_cache_mb=vram_cache_mb if vram_cache_mb > 0 else base_cfg.vram_cache_mb,
        moe_cache_mib=base_cfg.moe_cache_mib,
        mtp_mode=base_cfg.mtp_mode if embedded_mtp_vram_mb > 0 else "off",
        mtp_draft_n=base_cfg.mtp_draft_n if embedded_mtp_vram_mb > 0 else 0,
        boost_level=rec_boost_level,
        ctx_size=ctx_size,
        physical_map_path=base_cfg.physical_map_path,
        rationale=rationale,
        prompt_cache_mb=base_cfg.prompt_cache_mb,
        moe_cache_cpu_share=base_cfg.moe_cache_cpu_share,
        ffn_chunk_size=base_cfg.ffn_chunk_size,
        cache_type_k=kv_k,
        cache_type_v=kv_v,
        vram_layer_cap=vram_layer_cap,
        ram_lock_policy=base_cfg.ram_lock_policy,
        atlas_usage_path=usage_path,
        atlas_kv_quant=eff_kv_quant,
    )


def scan_local_models(
    base_dir: Optional[Path] = None,
    extra_dirs: Optional[List[str]] = None,
    hw: Optional[HardwareProfile] = None,
    ctx_size: int = 8192,
    max_depth: int = 4,
    max_dirs: int = 2000,
) -> List[Dict[str, Any]]:
    """
    Discovers local GGUF models across repo models/, HuggingFace cache (Linux & Windows),
    shared NTFS (<drive>:\\huggingface\\hub on Windows, /mnt/Ortak/huggingface/hub on Linux),
    and optional user-specified directories.
    Deduplicates multi-shard GGUF files (reporting shard 1 with aggregated size).
    Enforces max_depth <= 4, followlinks=False, and visited inode tracking against symlink/DoS loops.
    """
    import re as _re

    clamped_max_depth = min(max(0, int(max_depth)), 4)
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[2]
    search_dirs: List[Path] = [
        root / "models",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    if os.name == "nt":
        userprofile = os.environ.get("USERPROFILE")
        if userprofile:
            search_dirs.append(Path(userprofile) / ".cache" / "huggingface" / "hub")
        if root.anchor:
            search_dirs.append(Path(root.anchor) / "huggingface" / "hub")
    else:
        search_dirs.append(Path("/mnt/Ortak/huggingface/hub"))

    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        search_dirs.append(Path(hf_hub_cache))

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        search_dirs.append(Path(hf_home) / "hub")
        search_dirs.append(Path(hf_home))

    if extra_dirs:
        for d in extra_dirs:
            if d:
                search_dirs.append(Path(d))

    # Deduplicate search dirs while preserving order
    unique_dirs: List[Path] = []
    seen_dirs: set[str] = set()
    for d in search_dirs:
        try:
            key = str(d.resolve()) if d.exists() else str(d)
        except OSError:
            key = str(d)
        if key not in seen_dirs and d.is_dir():
            seen_dirs.add(key)
            unique_dirs.append(d)

    if hw is None:
        hw = probe_hardware()

    shard_re = _re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", _re.IGNORECASE)
    discovered: List[Dict[str, Any]] = []
    seen_realpaths: set[str] = set()
    visited_inodes: set[Tuple[int, int]] = set()
    dirs_visited = 0

    for sdir in unique_dirs:
        try:
            sdir_resolved = sdir.resolve()
        except OSError:
            sdir_resolved = sdir
        for dirpath, dirnames, filenames in os.walk(sdir_resolved, followlinks=False):
            dirs_visited += 1
            if dirs_visited > max_dirs:
                dirnames[:] = []
                break
            try:
                st = os.stat(dirpath)
                inode_key = (int(st.st_dev), int(st.st_ino))
            except OSError:
                dirnames[:] = []
                continue
            if inode_key in visited_inodes:
                dirnames[:] = []
                continue
            visited_inodes.add(inode_key)

            try:
                rel_parts = Path(dirpath).relative_to(sdir_resolved).parts
                depth = len(rel_parts)
            except ValueError:
                depth = clamped_max_depth
            if depth >= clamped_max_depth:
                dirnames[:] = []
            else:
                kept_dirs: List[str] = []
                for dn in dirnames:
                    sub = os.path.join(dirpath, dn)
                    if os.path.islink(sub):
                        continue
                    try:
                        sub_st = os.stat(sub)
                        if (int(sub_st.st_dev), int(sub_st.st_ino)) in visited_inodes:
                            continue
                    except OSError:
                        continue
                    kept_dirs.append(dn)
                dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if not fname.lower().endswith(".gguf"):
                    continue
                m_shard = shard_re.search(fname)
                if m_shard and int(m_shard.group(1)) != 1:
                    continue  # Skip non-first shards
                fpath = Path(dirpath) / fname
                try:
                    real_key = str(fpath.resolve())
                except OSError:
                    real_key = str(fpath)
                if real_key in seen_realpaths:
                    continue
                seen_realpaths.add(real_key)
                try:
                    topo = inspect_model_topology(fpath)
                    plan = compute_auto_plan(hw, topo, ctx_size=ctx_size, base_dir=root)
                    is_mtp_head = _is_standalone_mtp_head(fpath, topo)
                    has_embedded_mtp = bool(
                        (not is_mtp_head) and int(getattr(topo, "nextn_predict_layers", 0) or 0) > 0
                    )
                    discovered.append({
                        "path": str(fpath),
                        "name": topo.model_name,
                        "filename": fname,
                        "architecture": topo.architecture,
                        "block_count": topo.block_count,
                        "expert_count": topo.expert_count,
                        "expert_used_count": topo.expert_used_count,
                        "file_size_gb": topo.file_size_gb,
                        "quant_type": topo.quant_type,
                        "is_moe": topo.is_moe,
                        "is_mtp_head": is_mtp_head,
                        "has_embedded_mtp": has_embedded_mtp,
                        "shards": int(m_shard.group(2)) if m_shard else 1,
                        "autotune": {
                            "threads": plan.threads,
                            "gpu_layers": plan.gpu_layers,
                            "vram_cache_mb": plan.vram_cache_mb,
                            "moe_cache_mib": plan.moe_cache_mib,
                            "cache_type_k": plan.cache_type_k,
                            "cache_type_v": plan.cache_type_v,
                            "vram_layer_cap": plan.vram_layer_cap,
                            "ram_lock_policy": plan.ram_lock_policy,
                            "boost_level": plan.boost_level,
                            "mtp_mode": plan.mtp_mode,
                            "mtp_draft_n": plan.mtp_draft_n,
                            "estimated_vram_peak_mb": plan.rationale.get("estimated_vram_peak_mb"),
                            "estimated_decode_tps": plan.rationale.get("estimated_decode_tps"),
                            "expert_layer_vram_mb": plan.rationale.get("expert_layer_vram_mb"),
                            "gpu_layer_policy": plan.rationale.get("gpu_layer_policy"),
                            "kv_policy": plan.rationale.get("kv_policy"),
                        },
                    })
                except Exception:
                    continue

    # Primary non-MTP models first, sorted by size descending
    discovered.sort(key=lambda item: (item["is_mtp_head"], -item["file_size_gb"], item["name"]))
    return discovered



def calibrate_moe_cache(
    engine_exe: str,
    model_path: str,
    hw: HardwareProfile,
    model: ModelTopology,
    cache_candidates_mb: Optional[List[int]] = None,
    share_candidates: Optional[List[float]] = None,
    n_predict: int = 32,
) -> Dict[str, Any]:
    """PR #30966-inspired calibration sweep across (vram_cache_mb, cpu_share) pairs."""
    import re, subprocess, time
    if cache_candidates_mb is None:
        max_safe = max(512, int(hw.vram_free_mb - (4900 if model.expert_count == 256 and model.block_count == 48 else 2900) - 768))
        cache_candidates_mb = sorted({min(max_safe, v) for v in (512, 1024, 2048, 3200) if v <= max_safe or v == 512})
    if share_candidates is None:
        share_candidates = [0.0, 0.25, 0.5, 0.75, 0.95]

    results = []
    best = None
    for cache_mb in cache_candidates_mb:
        for share in share_candidates:
            cmd = [
                engine_exe,
                "-m", model_path,
                "-ngl", "99",
                "--atlas-gpu-first",
                "--atlas-gpu-layers", "0",
                "--atlas-vram-cache", str(cache_mb),
                "--atlas-moe-cache-cpu-share", f"{share:.2f}",
                "-n", str(n_predict),
                "-p", "Write a short Python binary search function.",
            ]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                dt = time.perf_counter() - t0
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                m_gen = re.search(r"\[ATLAS\]\s+Generate:\s+\d+\s+tokens\s+/\s+[0-9.]+\s+s\s+=\s+([0-9.]+)\s+TPS", combined)
                tps = float(m_gen.group(1)) if m_gen else ((n_predict / dt) if (proc.returncode == 0 and dt > 0) else 0.0)
                entry = {"vram_cache_mb": cache_mb, "cpu_share": share, "tps": round(tps, 3), "ok": proc.returncode == 0}
            except Exception as exc:
                entry = {"vram_cache_mb": cache_mb, "cpu_share": share, "tps": 0.0, "ok": False, "error": str(exc)}
            results.append(entry)
            if entry["ok"] and (best is None or entry["tps"] > best["tps"]):
                best = entry

    return {"best": best, "trials": results}


# ---------------------------------------------------------------------------
# Dynamic Speculative Horizon Controller (Adaptive Zero-Penalty Policy)
# ---------------------------------------------------------------------------

def _compute_ngram_overlap(text: str) -> float:
    """Computes 3-gram redundancy/overlap ratio in [0.0, 1.0]."""
    words = text.split()
    if len(words) < 6:
        return 0.0
    ngrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def estimate_prompt_pld_suitability(
    prompt: str,
    category: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, int, str]:
    """
    Evaluates whether a workload will benefit from Prompt-Lookup Decoding (PLD).
    Only intended to be consulted when the effective backend MTP mode is "pld".

    Returns:
        (use_pld: bool, draft_n: int, rationale: str)

    Mathematical Rationale:
      Expected speedup EV(d) = alpha * d - (1 - alpha) * c_rollback.
      - If acceptance rate alpha >= 0.50 (e.g. repetitive code, refactoring patterns):
        EV(d=3) > 0 -> Up to 2.5x throughput gain.
      - If acceptance rate alpha < 0.25 (e.g. greenfield reasoning, low-overlap tool stream):
        EV(d=3) < 0 -> Negative speedup (-10% to -50% penalty).
        Controller enforces d* = 0 (zero-penalty autoregressive fallback).
    """
    if tools:
        conv_body = prompt
        sys_end = prompt.find("<|im_end|>")
        if sys_end != -1:
            after_sys = prompt[sys_end + len("<|im_end|>") :]
            if len(after_sys.split()) >= 6:
                conv_body = after_sys
        overlap = _compute_ngram_overlap(conv_body)
        if overlap >= 0.20:
            d_star = 3 if overlap >= 0.35 else 2
            return (
                True,
                d_star,
                f"Tool calling stream with strong n-gram overlap (overlap={overlap:.2f} >= 0.20) -> PLD d*={d_star} active",
            )
        return (
            False,
            0,
            f"Tool calling stream with low n-gram overlap (overlap={overlap:.2f} < 0.20); adaptive fallback d*=0 enforced",
        )

    cat_lower = (category or "").lower()
    if cat_lower in (
        "code_refactoring",
        "repetitive_code",
        "pattern_repetition",
        "templated_expansion",
        "cline_replace_in_file",
        "cline_edit",
    ):
        return (
            True,
            3,
            f"Workload category '{category}' has verified high acceptance (alpha >= 0.70) -> PLD d*=3 active",
        )

    if cat_lower in (
        "greenfield_reasoning",
        "tool_calling_stream",
        "creative_synthesis",
        "zero_shot_math",
        "cline_tool_call",
        "cline_exploration",
    ):
        return (
            False,
            0,
            f"Workload category '{category}' is non-repetitive (alpha ~ 0) -> Zero-penalty fallback d*=0 active",
        )

    # Cline XML Agentic Mode Detection:
    # Cline embeds XML tool instructions (<replace_in_file>, <read_file>, <write_to_file>, etc.) in the system prompt.
    # Distinguish between Cline file-editing turns (where SEARCH/REPLACE copies code from prompt -> PLD d*=3)
    # and Cline exploration/command turns (where only a short XML tool call is emitted -> d*=0).
    is_cline_prompt = (
        "You are Cline" in prompt
        or ("<replace_in_file>" in prompt and "<read_file>" in prompt)
        or "<environment_details>" in prompt
    )
    if is_cline_prompt:
        # Extract conversation turns after the system prompt to avoid false n-gram triggers on system boilerplate
        conv_body = prompt
        sys_end = prompt.find("<|im_end|>")
        if sys_end != -1:
            conv_body = prompt[sys_end + len("<|im_end|>") :]
        conv_lower = conv_body.lower()
        has_code_context = (
            "[read_file for" in conv_lower
            or "<file_content" in conv_lower
            or "<<<<<<< search" in conv_lower
            or "def " in conv_body
            or "class " in conv_body
            or "function " in conv_body
        )
        wants_edit = any(
            kw in conv_lower
            for kw in (
                "replace_in_file",
                "write_to_file",
                "refactor",
                "optimize",
                "update",
                "patch",
                "modify",
                "fix",
                "edit",
                "implement",
            )
        )
        if has_code_context and wants_edit:
            return (
                True,
                3,
                "Cline XML file-editing / SEARCH-REPLACE context detected -> PLD d*=3 active",
            )
        return (
            False,
            0,
            "Cline XML exploration turn detected -> Zero-penalty fallback d*=0 active",
        )

    # Autonomous raw prompt n-gram redundancy estimator
    words = prompt.split()
    if len(words) >= 6:
        ngrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        redundancy = 1.0 - (len(set(ngrams)) / len(ngrams))
        if redundancy >= 0.20:
            return (
                True,
                3,
                f"Autonomous n-gram redundancy analysis: score={redundancy:.2f} >= 0.20 -> PLD d*=3 active",
            )

    return (
        False,
        0,
        "Autonomous n-gram redundancy analysis: novel syntax (alpha < 0.20) -> Zero-penalty fallback d*=0 active",
    )


def solve_workload_speculative_policy(
    prompt: str,
    category: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    base_mtp_mode: str = "pld",
) -> Tuple[str, Optional[int], str]:
    """Resolves the exact runtime speculative mode and draft horizon for a request."""
    mode_norm = str(base_mtp_mode or "off").strip().lower()
    if mode_norm == "off":
        return "off", 0, "Speculative decoding explicitly disabled by engine configuration"
    if mode_norm != "pld":
        return mode_norm, None, f"Neural MTP mode '{mode_norm}' active; preserving engine MTP draft window"

    use_pld, draft_n, rationale = estimate_prompt_pld_suitability(prompt, category=category, tools=tools)
    if use_pld:
        return "pld", draft_n, rationale
    return "off", 0, rationale


# ---------------------------------------------------------------------------
# CLI Entrypoint for Testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tendou AutoTune Diagnostic Tool")
    parser.add_argument("--model-path", type=str, default=None, help="Path to GGUF model")
    parser.add_argument("--calibrate-moe-cache", action="store_true", help="Run PR #30966-style (vram_cache, cpu_share) sweep")
    _exe_name = "tendou-engine.exe" if os.name == "nt" else "tendou-engine"
    parser.add_argument("--engine-exe", type=str, default=str(Path(__file__).resolve().parents[2] / "releases" / "tendou-v0.17.0-stable" / "bin" / _exe_name), help="Path to tendou-engine binary")
    args = parser.parse_args()

    print("================================================================================")
    print("TENDOU LAUNCHER: UNIVERSAL AUTO-TUNING ENGINE")
    print("================================================================================")
    hw = probe_hardware()
    print(f"GPU Profile  : {hw.gpu_name} (Total: {hw.vram_total_mb:.1f} MB, Free: {hw.vram_free_mb:.1f} MB)")
    print(f"CPU Profile  : {hw.cpu_cores_physical} physical / {hw.cpu_cores_logical} logical cores (AVX-512 VNNI: {hw.has_avx512_vnni})")
    print(f"Host RAM     : {hw.ram_avail_gb:.2f} GB free of {hw.ram_total_gb:.2f} GB total")
    print(f"BypassIO     : {'Supported (Windows 11 DirectStorage)' if hw.directstorage_supported else 'Fallback mmap'}")

    m_path = args.model_path or os.environ.get("TENDOU_MODEL_PATH")
    if not m_path or not os.path.exists(m_path):
        repo_root = Path(__file__).resolve().parents[2]
        p_repo_38b = repo_root / "models" / "qwen3.8-gsq-rco-iq3_xxs" / "IQ3_XXS" / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        hub_candidates = [
            Path(repo_root.anchor) / "huggingface" / "hub" if repo_root.anchor else None,
            Path("/mnt/Ortak/huggingface/hub"),
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
        p_35b = None
        for hb in hub_candidates:
            if hb and hb.is_dir():
                for repo_dir in ("models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF", "models--unsloth--Qwen3.6-35B-A3B-GGUF"):
                    snaps = hb / repo_dir / "snapshots"
                    if snaps.is_dir():
                        for snap in sorted(snaps.iterdir(), reverse=True):
                            cand = snap / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
                            if cand.exists():
                                p_35b = cand
                                break
                    if p_35b is not None:
                        break
            if p_35b is not None:
                break
        m_path = str(p_repo_38b if p_repo_38b.exists() else (p_35b if p_35b is not None else p_repo_38b))

    if os.path.exists(m_path):
        print(f"\nTarget Model : {m_path}")
        model = inspect_model_topology(m_path)
        print(f"Topology     : {model.block_count} layers x {model.expert_count} experts (Top-{model.expert_used_count})")
        print(f"File Size    : {model.file_size_gb} GB ({model.quant_type})")

        cfg = solve_optimal_configuration(hw, model)
        print("\n================================================================================")
        print("OPTIMAL CONFIGURATION SOLVED (Maximum TPS):")
        print("================================================================================")
        print(f"Threads          : {cfg.threads}")
        print(f"GPU Offload (ngl): {cfg.gpu_layers}")
        print(f"VRAM Cache (MB)  : {cfg.vram_cache_mb}")
        print(f"MoE RAM Pin (MiB): {cfg.moe_cache_mib}")
        print(f"MTP / PLD Mode   : {cfg.mtp_mode} (draft_n={cfg.mtp_draft_n})")
        print(f"Physical Map     : {cfg.physical_map_path}")
        print("Rationale:")
        for k, v in cfg.rationale.items():
            print(f"  - {k}: {v}")
        print(f"KV Cache Type    : K={cfg.cache_type_k}, V={cfg.cache_type_v}")
        print(f"CPU Share Policy : {cfg.moe_cache_cpu_share}")
        print(f"FFN Chunk Size   : {cfg.ffn_chunk_size}")
        print(f"VRAM Layer Cap   : {cfg.vram_layer_cap}")
        print(f"RAM Lock Policy  : {cfg.ram_lock_policy}")
        if args.calibrate_moe_cache:
            print("\nRunning PR #30966-style MoE Cache + CPU Share calibration sweep...")
            sweep = calibrate_moe_cache(args.engine_exe, m_path, hw, model)
            import json
            print(json.dumps(sweep, indent=2))
