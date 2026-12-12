"""
Tendou Launcher v0.19.0 — Contiguous 4 KiB-Aligned .aexp (v1 / v2) MoE Expert Packager.

Reads a GGUF model shard READ-ONLY (never modifying the original GGUF) and writes a
single contiguous, 4 KiB-aligned .aexp file where each (layer, expert) stores:
  - v1: [gate_e (64B aligned)  | up_e (64B aligned)  | down_e (64B aligned)]  -> padded to 4 KiB
  - v2: [gate_e (256B aligned) | up_e (256B aligned) | down_e (256B aligned)] -> padded to 4 KiB
        (enabling single-copy H2D DMA into Dual-Pool Tier-0 VRAM & per-slot mixed precision).

Modes:
  --mode lossless    : Copies all MoE expert tensors verbatim (0% quality loss).
  --mode opt2a       : Keeps already-2-bit tensors verbatim and re-quantizes >2.5 bpw
                       tensors to MSE-optimized Q2_0 (protecting edge layers by default).
  --mode mtp-q2      : Packs NextN/MTP MoE layers into Q2_0.
  --mode atlas-mixed : Atlas-driven per-expert mixed-precision v2 packer. Keeps edge
                       layers, hot experts, and protected down_proj verbatim; quantizes
                       cold projections to IQ2_XS (for Q8_K-dot sources) or Q2_0 (for
                       Q8_0-dot sources like IQ4_NL/Q4_0/MXFP4) via official ggml-base.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
import hashlib
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

AEXP_MAGIC = b"AEXP0001"
AEXP_VERSION = 1
AEXP_VERSION_V1 = 1
AEXP_VERSION_V2 = 2
AEXP_HEADER_FMT = "<8sIIIIQQQ16s"  # 64 bytes
AEXP_ENTRY_FMT = "<QIIIIIIIHHHHI"  # 48 bytes (natural C struct alignment, zero hidden padding)

AEXP_FLAG_OPT2A = 1 << 0       # 0x0001
AEXP_FLAG_REORDERED = 1 << 1   # 0x0002
AEXP_FLAG_ALIGN_256 = 1 << 2   # 0x0004
AEXP_FLAG_MIXED_PREC = 1 << 3  # 0x0008

AEXP_ENTRY_HOT = 1 << 0        # AexpEntry.reserved_u16 bit 0

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
GGML_TYPE_NVFP4 = 40
GGML_TYPE_Q2_0 = 42

GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
    39: "MXFP4",
    40: "NVFP4",
    42: "Q2_0",
}

TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 110), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (256, 56), 25: (256, 64), 26: (256, 74), 27: (256, 82),
    28: (1, 8), 29: (256, 110), 30: (1, 2), 39: (32, 17), 40: (64, 36), 42: (64, 18),
}
# Exact per-ggml block sizes verified against ggml-base (ggml_blck_size, ggml_type_size):
GGML_TYPE_TRAITS_FALLBACK: Dict[int, Tuple[int, int]] = {
    2: (32, 18),    # Q4_0
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    14: (256, 210), # Q6_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    42: (64, 18),   # Q2_0
}

HEAVY_TYPES_OPT2A = {
    GGML_TYPE_Q4_0,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_MXFP4,
    GGML_TYPE_NVFP4,
}

# Source types whose CPU vec_dot_type is GGML_TYPE_Q8_0: cold tensors must use Q2_0
# (not IQ2_XS, which requires Q8_K) so CPU type_compat is 100% preserved.
Q8_0_DOT_TYPES: Set[int] = {
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q8_0,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_MXFP4,
    GGML_TYPE_NVFP4,
}

# Source types whose CPU vec_dot_type is GGML_TYPE_Q8_K: compatible with IQ2_XS and Q2_0.
Q8_K_DOT_TYPES: Set[int] = {
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_IQ2_XXS,
    GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ4_XS,
}

# >2.5 bpw quantized types eligible for cold compression in --mode atlas-mixed.
HEAVY_TYPES_ATLAS_MIXED: Set[int] = HEAVY_TYPES_OPT2A | {
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_NVFP4,
}

assert struct.calcsize(AEXP_HEADER_FMT) == 64
assert struct.calcsize(AEXP_ENTRY_FMT) == 48


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def resolve_cold_type(src_type: int, requested_cold_type: str, ne0: int) -> int:
    """
    Resolves the runtime-compatible cold GGML quantization type for a source tensor.
    - Q8_0-dot sources (IQ4_NL, Q4_0, MXFP4, etc.) ALWAYS map to Q2_0 (never IQ2_XS)
      so CPU vec_dot_type compatibility is preserved.
    - Q8_K-dot sources (IQ4_XS, IQ3_XXS, IQ3_S, Q4_K, Q6_K, etc.) map to IQ2_XS when
      requested_cold_type == 'iq2_xs' and ne0 % 256 == 0, else Q2_0.
    """
    if src_type not in HEAVY_TYPES_ATLAS_MIXED:
        return src_type
    req = requested_cold_type.lower()
    if req == "iq2_xs":
        if src_type in Q8_0_DOT_TYPES:
            return GGML_TYPE_Q2_0 if (ne0 % 64 == 0) else src_type
        if src_type in Q8_K_DOT_TYPES and ne0 % 256 == 0:
            return GGML_TYPE_IQ2_XS
        return GGML_TYPE_Q2_0 if (ne0 % 64 == 0) else src_type
    if req == "q2_0":
        return GGML_TYPE_Q2_0 if (ne0 % 64 == 0) else src_type
    raise ValueError(f"Unsupported cold_type {requested_cold_type!r} (expected 'iq2_xs' or 'q2_0')")


def _load_ggml_base_lib() -> ctypes.CDLL:
    """Locates and loads libggml-base.so (Linux) or ggml-base.dll (Windows)."""
    if os.name == "nt":
        cands = [
            ROOT / "llama.cpp" / "build" / "bin" / "Release" / "ggml-base.dll",
            ROOT / "llama.cpp" / "build-win" / "bin" / "ggml-base.dll",
            ROOT / "releases" / "tendou-v0.19.0-stable" / "bin" / "ggml-base.dll",
            ROOT / "releases" / "tendou-v0.18.0-stable" / "bin" / "ggml-base.dll",
            ROOT / "releases" / "tendou-v0.17.1-stable" / "bin" / "ggml-base.dll",
            ROOT / "releases" / "tendou-v0.17.0-stable" / "bin" / "ggml-base.dll",
            ROOT / "releases" / "tendou-v0.16.3-stable" / "bin" / "ggml-base.dll",
        ]
    else:
        search_dirs = [
            ROOT / "llama.cpp" / "build-linux" / "bin",
            ROOT / "llama.cpp" / "build" / "bin" / "Release",
            ROOT / "releases" / "tendou-v0.19.0-stable" / "bin",
            ROOT / "releases" / "tendou-v0.18.0-stable" / "bin",
            ROOT / "releases" / "tendou-v0.17.1-stable" / "bin",
            ROOT / "releases" / "tendou-v0.17.0-stable" / "bin",
            ROOT / "releases" / "tendou-v0.16.3-stable" / "bin",
        ]
        cands = [d / "libggml-base.so" for d in search_dirs]
        for d in search_dirs:
            if d.is_dir():
                cands.extend(sorted(d.glob("libggml-base.so*")))
    for c in cands:
        if c.is_file():
            if os.name == "nt":
                os.add_dll_directory(str(c.parent))
            return ctypes.CDLL(str(c))
    raise FileNotFoundError(f"Could not find ggml-base shared library in {cands}")


class _GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


class GgmlCodec:
    """Loads official ggml_get_type_traits from ggml-base DLL/.so for exact dequantization."""

    def __init__(self, lib: Optional[ctypes.CDLL] = None) -> None:
        self._lib = lib if lib is not None else self._load_lib()
        self._get_traits = self._lib.ggml_get_type_traits
        self._get_traits.argtypes = [ctypes.c_int]
        self._get_traits.restype = ctypes.POINTER(_GgmlTypeTraits)
        self._blck_size = self._lib.ggml_blck_size
        self._blck_size.argtypes = [ctypes.c_int]
        self._blck_size.restype = ctypes.c_int64
        self._type_size = self._lib.ggml_type_size
        self._type_size.argtypes = [ctypes.c_int]
        self._type_size.restype = ctypes.c_size_t
        self._to_float_fn_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
        self._to_float_cache: Dict[int, Any] = {}

    def type_layout(self, ggml_type: int) -> Tuple[int, int]:
        bs = int(self._blck_size(ggml_type))
        ts = int(self._type_size(ggml_type))
        if bs <= 0 or ts <= 0:
            raise ValueError(f"Invalid ggml_type layout from ggml-base for type={ggml_type}: blck_size={bs}, type_size={ts}")
        return bs, ts

    @staticmethod
    def _load_lib() -> ctypes.CDLL:
        return _load_ggml_base_lib()

    def dequantize(self, raw_bytes: Union[bytes, bytearray, memoryview], ggml_type: int, n_elems: int) -> np.ndarray:
        fn = self._to_float_cache.get(ggml_type)
        if fn is None:
            tr = self._get_traits(ggml_type).contents
            if not tr.to_float:
                raise RuntimeError(f"No to_float trait for ggml_type={ggml_type}")
            fn = self._to_float_fn_type(tr.to_float)
            self._to_float_cache[ggml_type] = fn
        out = np.empty(n_elems, dtype=np.float32)
        src_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        fn(src_arr.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elems)
        return out


class GgmlQuantizer:
    """
    ctypes binding to official ggml-base quantization routines:
      - void   ggml_quantize_init(enum ggml_type)
      - bool   ggml_quantize_requires_imatrix(enum ggml_type)
      - size_t ggml_quantize_chunk(enum ggml_type, const float *, void *, int64_t, int64_t, int64_t, const float *)
      - size_t ggml_row_size(enum ggml_type, int64_t)

    IMPORTANT: Call `init_type(ggml_type)` ONCE on the main thread before spawning
    ThreadPoolExecutor workers so lookup tables (IQ2_XS / IQ3_XXS / IQ3_S) are
    initialized without thread contention.
    """

    def __init__(self, lib: Optional[ctypes.CDLL] = None) -> None:
        self._lib = lib if lib is not None else _load_ggml_base_lib()

        self._quantize_init = self._lib.ggml_quantize_init
        self._quantize_init.argtypes = [ctypes.c_int]
        self._quantize_init.restype = None

        self._quantize_free = self._lib.ggml_quantize_free
        self._quantize_free.argtypes = []
        self._quantize_free.restype = None

        self._requires_imatrix = self._lib.ggml_quantize_requires_imatrix
        self._requires_imatrix.argtypes = [ctypes.c_int]
        self._requires_imatrix.restype = ctypes.c_bool

        self._quantize_chunk = self._lib.ggml_quantize_chunk
        self._quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        self._quantize_chunk.restype = ctypes.c_size_t

        self._row_size = self._lib.ggml_row_size
        self._row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self._row_size.restype = ctypes.c_size_t

        self._initialized_types: Set[int] = set()
        self._ones_cache: Dict[int, np.ndarray] = {}

    def init_type(self, ggml_type: int) -> None:
        """Initializes quantization lookup tables for `ggml_type` (call once on main thread)."""
        t = int(ggml_type)
        if t not in self._initialized_types:
            self._quantize_init(t)
            self._initialized_types.add(t)

    def row_size(self, ggml_type: int, ne0: int) -> int:
        return int(self._row_size(int(ggml_type), int(ne0)))

    def requires_imatrix(self, ggml_type: int) -> bool:
        return bool(self._requires_imatrix(int(ggml_type)))

    def _default_imatrix(self, n_per_row: int) -> np.ndarray:
        arr = self._ones_cache.get(n_per_row)
        if arr is None:
            arr = np.ones(n_per_row, dtype=np.float32)
            self._ones_cache[n_per_row] = arr
        return arr

    def quantize_chunk(
        self,
        arr_f32: np.ndarray,
        ggml_type: int,
        nrows: int,
        n_per_row: int,
        imatrix: Optional[np.ndarray] = None,
    ) -> bytes:
        """
        Quantizes `arr_f32` (nrows x n_per_row float32) into `ggml_type` bytes using
        `ggml_quantize_chunk`. Automatically supplies unit positive importance weights
        when `ggml_quantize_requires_imatrix(ggml_type)` is True and `imatrix` is None.
        """
        t = int(ggml_type)
        if t not in self._initialized_types:
            self.init_type(t)

        expected_elems = int(nrows) * int(n_per_row)
        src = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if src.size != expected_elems:
            raise ValueError(
                f"quantize_chunk element count mismatch: src.size={src.size} vs nrows*n_per_row={expected_elems}"
            )

        row_sz = self.row_size(t, n_per_row)
        total_bytes = int(nrows) * row_sz
        if total_bytes <= 0:
            raise ValueError(f"Invalid ggml_row_size({t}, {n_per_row})={row_sz} for nrows={nrows}")

        im_arr: Optional[np.ndarray] = None
        if imatrix is not None:
            im_cand = np.ascontiguousarray(imatrix, dtype=np.float32).reshape(-1)
            if im_cand.size == n_per_row:
                im_clean = np.maximum(im_cand, 0.0)
                if np.any(im_clean > 0.0):
                    im_arr = im_clean
        if im_arr is None and self.requires_imatrix(t):
            im_arr = self._default_imatrix(int(n_per_row))

        dst = np.empty(total_bytes, dtype=np.uint8)
        im_ptr = (
            im_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if im_arr is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        written = int(
            self._quantize_chunk(
                t,
                src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dst.ctypes.data_as(ctypes.c_void_p),
                0,
                int(nrows),
                int(n_per_row),
                im_ptr,
            )
        )
        if written != total_bytes:
            raise RuntimeError(
                f"ggml_quantize_chunk(type={t}, nrows={nrows}, n_per_row={n_per_row}) "
                f"wrote {written} bytes, expected {total_bytes}"
            )
        return dst.tobytes()


def load_imatrix(path: Path) -> Dict[str, np.ndarray]:
    """
    Loads importance matrix weights from either GGML GGUF imatrix format
    (*.in_sum2 / *.counts F32 tensors) or legacy binary llama-imatrix .dat format.
    Returns mapping tensor_name -> float32 array (1D [ne0] or 2D [n_experts, ne0]).
    """
    raw_magic = path.read_bytes()[:4]
    if raw_magic == b"GGUF":
        return _load_imatrix_gguf(path)
    return _load_imatrix_legacy(path)


def _load_imatrix_legacy(path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        hdr = f.read(4)
        if len(hdr) < 4:
            raise ValueError(f"Empty/truncated legacy imatrix file: {path}")
        n_entries = struct.unpack("<i", hdr)[0]
        if n_entries < 1:
            raise ValueError(f"No entries in legacy imatrix file: {path}")
        for _ in range(n_entries):
            name_len = struct.unpack("<i", f.read(4))[0]
            name = f.read(name_len).decode("utf-8", "replace")
            ncall, nval = struct.unpack("<ii", f.read(8))
            if nval < 1:
                raise ValueError(f"Invalid nval={nval} for imatrix entry {name!r}")
            vals = np.frombuffer(f.read(nval * 4), dtype=np.float32).copy()
            if ncall > 0:
                vals /= float(ncall)
            out[name] = vals
    return out


def _load_imatrix_gguf(path: Path) -> Dict[str, np.ndarray]:
    fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    sums_meta: Dict[str, Tuple[Tuple[int, ...], int]] = {}
    counts_meta: Dict[str, Tuple[Tuple[int, ...], int]] = {}

    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF imatrix file: {path}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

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
                raise ValueError(f"Unsupported GGUF imatrix value type {t}")

        alignment = 32
        for _ in range(n_kv):
            key = rstr()
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype in (0, 1, 2, 3, 4, 5, 10, 11):
                raw_align = int(struct.unpack(fmts[vtype], f.read(struct.calcsize(fmts[vtype])))[0])
                if raw_align > 0 and (raw_align & (raw_align - 1)) == 0:
                    alignment = raw_align
            else:
                skip_val(vtype)

        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            if ttype != GGML_TYPE_F32:
                continue
            if name.endswith(".in_sum2"):
                sums_meta[name[: -len(".in_sum2")]] = (dims, off)
            elif name.endswith(".counts"):
                counts_meta[name[: -len(".counts")]] = (dims, off)

        data_off = align_up(f.tell(), alignment)
        out: Dict[str, np.ndarray] = {}
        for base, (s_dims, s_off) in sums_meta.items():
            if base not in counts_meta:
                continue
            c_dims, c_off = counts_meta[base]
            nval = int(np.prod(s_dims)) if s_dims else 0
            ncounts = int(np.prod(c_dims)) if c_dims else 0
            if nval <= 0 or ncounts <= 0 or (nval % ncounts) != 0:
                continue
            f.seek(data_off + s_off)
            sums = np.frombuffer(f.read(nval * 4), dtype=np.float32).copy()
            f.seek(data_off + c_off)
            counts = np.frombuffer(f.read(ncounts * 4), dtype=np.float32).copy()
            ne0 = nval // ncounts
            sums_2d = sums.reshape(ncounts, ne0)
            out_2d = np.ones_like(sums_2d)
            for j in range(ncounts):
                c = float(counts[j])
                if c > 0.0:
                    out_2d[j] = sums_2d[j] / c
            out[base] = out_2d if ncounts > 1 else out_2d.reshape(ne0)
    return out


def _lookup_imatrix_for_expert(
    imatrix_map: Optional[Dict[str, np.ndarray]],
    layer: int,
    kind: str,
    expert_idx: int,
    ne0: int,
) -> Optional[np.ndarray]:
    if not imatrix_map:
        return None
    for key in (
        f"blk.{layer}.ffn_{kind}_exps.weight",
        f"blk.{layer}.ffn_{kind}_exps.{expert_idx}.weight",
        f"blk.{layer}.ffn_{kind}.{expert_idx}.weight",
    ):
        arr = imatrix_map.get(key)
        if arr is None:
            continue
        if arr.ndim == 2 and expert_idx < arr.shape[0] and arr.shape[1] == ne0:
            return arr[expert_idx]
        if arr.ndim == 1:
            if arr.size == ne0:
                return arr
            if arr.size >= (expert_idx + 1) * ne0 and (arr.size % ne0) == 0:
                return arr[expert_idx * ne0 : (expert_idx + 1) * ne0]
    return None


_Q2_0_MULTS = np.array(
    [-0.90, -0.75, -0.62, -0.52, 0.52, 0.62, 0.75, 0.90, 1.00],
    dtype=np.float32,
)
_Q2_0_BLOCK_DTYPE = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])


def _quantize_q2_0_tile_fallback(x_tile: np.ndarray, amax_tile: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Low-memory per-multiplier NumPy fallback (bit-exact with tiled vectorized path)."""
    tb = x_tile.shape[0]
    best_err = np.full(tb, np.inf, dtype=np.float32)
    best_d16 = np.zeros(tb, dtype=np.float16)
    best_q = np.zeros((tb, 64), dtype=np.uint8)
    for m in _Q2_0_MULTS:
        d16 = (amax_tile * m).astype(np.float16)
        d = d16.astype(np.float32)
        inv_d = np.where(np.abs(d) > 0.0, 1.0 / d, 0.0)[:, None]
        q = np.clip(np.rint(x_tile * inv_d).astype(np.int32) + 1, 0, 3)
        recon = (q - 1).astype(np.float32) * d[:, None]
        err = np.sum((x_tile - recon) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_d16[better] = d16[better]
            best_q[better] = q[better].astype(np.uint8)
    return best_d16, best_q


def quantize_q2_0_mse_numpy(arr_f32: np.ndarray, tile_blocks: int = 256) -> bytes:
    """
    MSE-optimized GGML_TYPE_Q2_0 encoder (block_q2_0: QK2_0=64, fp16 d + 16B qs).
    Levels for code q in {0,1,2,3} are (q - 1) * d = {-d, 0, +d, +2*d}.
    Tiled L2-resident vectorized search over all 9 signed scale multipliers with
    a safe low-memory NumPy fallback; 100% bit-compatible with GGML block_q2_0.
    """
    n_elems = arr_f32.size
    assert n_elems % 64 == 0
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 64)
    nb = x.shape[0]
    blocks = np.empty(nb, dtype=_Q2_0_BLOCK_DTYPE)
    if nb == 0:
        return blocks.tobytes()

    row_idx = np.arange(tile_blocks)
    for start in range(0, nb, tile_blocks):
        end = min(start + tile_blocks, nb)
        tb = end - start
        xt = x[start:end]
        amax = np.max(np.abs(xt), axis=1)  # (tb,)
        try:
            # Vectorized (M=9, tb, 64) tile fits comfortably in L2 cache (~576 KiB for tb=256)
            d16_all = (amax[None, :] * _Q2_0_MULTS[:, None]).astype(np.float16)  # (9, tb)
            d_all = d16_all.astype(np.float32)  # (9, tb)
            inv_d = np.where(np.abs(d_all) > 0.0, 1.0 / d_all, 0.0)[:, :, None]  # (9, tb, 1)
            q_all = np.clip(np.rint(xt[None, :, :] * inv_d).astype(np.int32) + 1, 0, 3)  # (9, tb, 64)
            diff = xt[None, :, :] - (q_all - 1).astype(np.float32) * d_all[:, :, None]
            err_all = np.sum(diff * diff, axis=2)  # (9, tb)
            best_idx = np.argmin(err_all, axis=0)  # (tb,) — first min preserves strict `<` tie-break
            idx = row_idx[:tb]
            best_d16 = d16_all[best_idx, idx]
            best_q = q_all[best_idx, idx, :].astype(np.uint8)
        except MemoryError:
            best_d16, best_q = _quantize_q2_0_tile_fallback(xt, amax)

        q4 = best_q.reshape(tb, 16, 4)
        packed_qs = (
            q4[:, :, 0]
            | (q4[:, :, 1] << 2)
            | (q4[:, :, 2] << 4)
            | (q4[:, :, 3] << 6)
        ).astype(np.uint8)
        blocks["d"][start:end] = best_d16
        blocks["qs"][start:end] = packed_qs

    return blocks.tobytes()


_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def discover_gguf_shards(path: Path, auto_shards: bool = True) -> List[Path]:
    """Discovers sibling split GGUF shards (e.g. model-00001-of-00003.gguf) in deterministic shard order."""
    if not auto_shards:
        return [path]
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, _cur_s, total_s = m.group(1), m.group(2), m.group(3)
    total = int(total_s)
    if total <= 1:
        return [path]
    shards: List[Path] = []
    for idx in range(1, total + 1):
        cand = path.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
        if cand.is_file():
            shards.append(cand)
    return shards if shards else [path]


def parse_gguf_moe_tensors(path: Path, codec: Optional[GgmlCodec] = None) -> Tuple[int, Dict[Tuple[int, str], Dict[str, Any]], int, int]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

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
                raise ValueError(f"Unsupported GGUF value type {t}")

        alignment = 32
        for _ in range(n_kv):
            key = rstr()
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype in (0, 1, 2, 3, 4, 5, 10, 11):
                raw_align = int(struct.unpack(fmts[vtype], f.read(struct.calcsize(fmts[vtype])))[0])
                if raw_align > 0 and (raw_align & (raw_align - 1)) == 0:
                    alignment = raw_align
            else:
                skip_val(vtype)

        pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
        scale_pat = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.scale$")
        moe: Dict[Tuple[int, str], Dict[str, Any]] = {}
        max_layer = -1
        n_experts = 0
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            m = pat.match(name)
            ms = scale_pat.match(name) if not m else None
            if m and len(dims) == 3:
                layer = int(m.group(1))
                kind = m.group(2)
                bs, ts = codec.type_layout(ttype) if codec is not None else (GGML_TYPE_TRAITS_FALLBACK.get(ttype) or TYPE_INFO[ttype])
                ne0, ne1, ne2 = dims
                expert_bytes = ((ne0 * ne1) // bs) * ts
                moe[(layer, kind)] = {
                    "name": name,
                    "layer": layer,
                    "kind": kind,
                    "dims": dims,
                    "type": ttype,
                    "rel_off": off,
                    "shard_path": path,
                    "expert_bytes": expert_bytes,
                    "ne_per_expert": ne0 * ne1,
                    "ne0": ne0,
                    "ne1": ne1,
                }
                max_layer = max(max_layer, layer)
                n_experts = max(n_experts, ne2)
            elif ms and len(dims) == 1:
                layer = int(ms.group(1))
                kind = f"{ms.group(2)}_scale"
                moe[(layer, kind)] = {
                    "name": name,
                    "layer": layer,
                    "kind": kind,
                    "dims": dims,
                    "type": ttype,
                    "rel_off": off,
                    "shard_path": path,
                    "n_experts": int(dims[0]),
                }

        data_off = align_up(f.tell(), alignment)
        for info in moe.values():
            info["data_off"] = data_off
            info["abs_off"] = data_off + info["rel_off"]
        return data_off, moe, (max_layer + 1 if max_layer >= 0 else 0), n_experts


def parse_gguf_moe_tensors_multi(
    paths: Sequence[Path], codec: Optional[GgmlCodec] = None
) -> Tuple[int, Dict[Tuple[int, str], Dict[str, Any]], int, int]:
    """Parses and merges MoE expert tensors across one or more GGUF shards."""
    merged_moe: Dict[Tuple[int, str], Dict[str, Any]] = {}
    first_data_off = 0
    max_layers = 0
    n_experts = 0
    for idx, p in enumerate(paths):
        d_off, shard_moe, s_layers, s_experts = parse_gguf_moe_tensors(p, codec=codec)
        if idx == 0:
            first_data_off = d_off
        merged_moe.update(shard_moe)
        max_layers = max(max_layers, s_layers)
        n_experts = max(n_experts, s_experts)
    return first_data_off, merged_moe, max_layers, n_experts


def detect_gguf_mtp_layers(path: Path) -> Tuple[int, int]:
    """Returns (trunk_layer_count, nextn_predict_layers) from GGUF KV metadata."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return 0, 0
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
                raise ValueError(f"Unsupported GGUF value type {t}")

        arch = ""
        kv_ints: Dict[str, int] = {}
        for _ in range(n_kv):
            key = rstr()
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.architecture" and vtype == 8:
                arch = rstr()
            elif vtype in (4, 5, 10, 11) and (key.endswith(".block_count") or key.endswith(".nextn_predict_layers")):
                kv_ints[key] = int(struct.unpack(fmts[vtype], f.read(struct.calcsize(fmts[vtype])))[0])
            else:
                skip_val(vtype)

        if not arch:
            return 0, 0
        block_count = kv_ints.get(f"{arch}.block_count", 0)
        nextn = kv_ints.get(f"{arch}.nextn_predict_layers", 0)
        if block_count > nextn > 0:
            return block_count - nextn, nextn
        return block_count, 0


def compute_fingerprint(moe: Dict[Tuple[int, str], Dict[str, Any]], n_layers: int, n_experts: int) -> int:
    h = hashlib.sha256()
    h.update(f"AEXP0001:{n_layers}:{n_experts}".encode("utf-8"))
    for k in sorted(moe.keys()):
        info = moe[k]
        h.update(f"|{info['name']}:{tuple(info['dims'])}:{info['type']}".encode("utf-8"))
    val = struct.unpack("<Q", h.digest()[:8])[0]
    return val if val != 0 else 1


def _load_reuse_aexp(
    reuse_path: Path, n_layers_expected: int, n_experts_expected: int
) -> Tuple[Any, List[Tuple[int, ...]]]:
    fp = open(reuse_path, "rb")
    hdr_raw = fp.read(64)
    if len(hdr_raw) != 64:
        fp.close()
        raise ValueError(f"--reuse-q2-from header truncated: {reuse_path}")
    hdr = struct.unpack(AEXP_HEADER_FMT, hdr_raw)
    if hdr[0] != AEXP_MAGIC or hdr[3] != n_layers_expected or hdr[4] != n_experts_expected:
        fp.close()
        raise ValueError(
            f"--reuse-q2-from header mismatch in {reuse_path}: "
            f"magic={hdr[0]!r}, layers={hdr[3]} vs {n_layers_expected}, experts={hdr[4]} vs {n_experts_expected}"
        )
    dir_off = hdr[6]
    fp.seek(dir_off)
    count = n_layers_expected * n_experts_expected
    entries = [struct.unpack(AEXP_ENTRY_FMT, fp.read(48)) for _ in range(count)]
    return fp, entries


ATLU_MAGIC = b"ATLU"
ATLU_VERSION = 1
ATLU_HEADER_FMT = "<4sIQIIQQ"   # 40 bytes
ATLU_RECORD_FMT = "<fQQ4I8H8I" # 84 bytes
ATLU_HEADER_BYTES = struct.calcsize(ATLU_HEADER_FMT)
ATLU_RECORD_BYTES = struct.calcsize(ATLU_RECORD_FMT)
ATLU_FNV1A_OFFSET = 14695981039346656037
ATLU_FNV1A_PRIME = 1099511628211

assert ATLU_HEADER_BYTES == 40
assert ATLU_RECORD_BYTES == 84


def _fnv1a_64(data: bytes) -> int:
    h = ATLU_FNV1A_OFFSET
    for b in data:
        h = ((h ^ b) * ATLU_FNV1A_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def parse_atlas_usage(atlas_path: Path) -> Dict[str, Any]:
    """Parses and validates a versioned .atlas_usage file (magic 'ATLU' + FNV-1a checksum)."""
    raw = atlas_path.read_bytes()
    if len(raw) < ATLU_HEADER_BYTES + 8:
        raise ValueError(f".atlas_usage file truncated ({len(raw)} bytes): {atlas_path}")

    magic, version, model_fp, n_layers, n_experts, total_tokens, epoch = struct.unpack(
        ATLU_HEADER_FMT, raw[:ATLU_HEADER_BYTES]
    )
    if magic != ATLU_MAGIC:
        raise ValueError(f"Invalid .atlas_usage magic {magic!r} (expected {ATLU_MAGIC!r}): {atlas_path}")
    if version != ATLU_VERSION:
        raise ValueError(f"Unsupported .atlas_usage version {version} (expected {ATLU_VERSION}): {atlas_path}")
    if n_layers == 0 or n_layers > 128 or n_experts == 0 or n_experts > 512:
        raise ValueError(f"Invalid .atlas_usage dimensions ({n_layers}x{n_experts}): {atlas_path}")

    expected_bytes = ATLU_HEADER_BYTES + n_layers * n_experts * ATLU_RECORD_BYTES + 8
    if len(raw) != expected_bytes:
        raise ValueError(
            f".atlas_usage size mismatch: got {len(raw)} bytes, expected {expected_bytes} "
            f"({n_layers}x{n_experts}): {atlas_path}"
        )

    expected_csum = struct.unpack("<Q", raw[-8:])[0]
    actual_csum = _fnv1a_64(raw[:-8])
    if actual_csum != expected_csum:
        raise ValueError(
            f".atlas_usage FNV-1a checksum mismatch (got 0x{actual_csum:016x}, expected 0x{expected_csum:016x}): {atlas_path}"
        )

    layers: List[List[Dict[str, Any]]] = []
    pos = ATLU_HEADER_BYTES
    for _l in range(n_layers):
        recs: List[Dict[str, Any]] = []
        for _e in range(n_experts):
            unpacked = struct.unpack(ATLU_RECORD_FMT, raw[pos : pos + ATLU_RECORD_BYTES])
            pos += ATLU_RECORD_BYTES
            recs.append(
                {
                    "ema_heat": float(unpacked[0]),
                    "count": int(unpacked[1]),
                    "last_epoch": int(unpacked[2]),
                    "domain_counts": unpacked[3:7],
                    "cooc_next_ids": unpacked[7:15],
                    "cooc_next_counts": unpacked[15:23],
                }
            )
        layers.append(recs)

    return {
        "fingerprint": int(model_fp),
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "total_tokens": int(total_tokens),
        "epoch": int(epoch),
        "layers": layers,
    }


def compute_atlas_layer_order(atlas_data: Dict[str, Any], layer_idx: int) -> List[int]:
    """
    Orders experts for `layer_idx` by descending ema_heat blended with co-activation
    clustering (L-1 -> L shared predecessors and L -> L+1 shared successors) for
    NVMe sequential locality, without changing logical directory indexing.
    """
    n_layers = atlas_data["n_layers"]
    n_experts = atlas_data["n_experts"]
    if layer_idx < 0 or layer_idx >= n_layers:
        return list(range(n_experts))

    layers = atlas_data["layers"]
    recs = layers[layer_idx]

    # Build undirected co-activation affinity between experts in `layer_idx`.
    aff: Dict[int, Dict[int, float]] = collections.defaultdict(lambda: collections.defaultdict(float))

    def _add_clique_affinity(items: List[Tuple[int, int]]) -> None:
        if len(items) < 2:
            return
        for i in range(len(items)):
            u, cu = items[i]
            if not (0 <= u < n_experts) or cu <= 0:
                continue
            for j in range(i + 1, len(items)):
                v, cv = items[j]
                if not (0 <= v < n_experts) or cv <= 0 or u == v:
                    continue
                w = float(min(cu, cv))
                aff[u][v] += w
                aff[v][u] += w

    # 1) Experts co-activated in layer_idx from a shared predecessor in layer_idx - 1.
    if layer_idx > 0:
        for prec in layers[layer_idx - 1]:
            items = [
                (int(cid), int(cnt))
                for cid, cnt in zip(prec["cooc_next_ids"], prec["cooc_next_counts"])
                if cnt > 0 and cid < n_experts
            ]
            _add_clique_affinity(items)

    # 2) Experts in layer_idx sharing common L+1 downstream targets.
    downstream_owners: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
    for e, rec in enumerate(recs):
        for cid, cnt in zip(rec["cooc_next_ids"], rec["cooc_next_counts"]):
            if cnt > 0 and cid < n_experts:
                downstream_owners[int(cid)].append((e, int(cnt)))
    for owners in downstream_owners.values():
        if 1 < len(owners) <= 32:
            _add_clique_affinity(owners)

    max_aff = 0.0
    for nbrs in aff.values():
        for w in nbrs.values():
            if w > max_aff:
                max_aff = w

    active = [e for e in range(n_experts) if recs[e]["ema_heat"] > 0.0 or recs[e]["count"] > 0]
    inactive = [e for e in range(n_experts) if recs[e]["ema_heat"] <= 0.0 and recs[e]["count"] == 0]

    if not active:
        return list(range(n_experts))

    active.sort(key=lambda e: (-recs[e]["ema_heat"], -recs[e]["count"], e))
    remaining = set(active)
    ordered: List[int] = []

    # Anchor with the hottest expert overall.
    cur = active[0]
    remaining.remove(cur)
    ordered.append(cur)

    while remaining:
        cur_nbrs = aff.get(cur)
        best_e = -1
        best_key = (-1.0, -1.0, -1, 0)
        for cand in remaining:
            heat = recs[cand]["ema_heat"]
            base = heat if heat > 0.0 else float(recs[cand]["count"]) * 1e-6
            boost = 0.0
            if cur_nbrs and max_aff > 0.0:
                boost = 0.25 * (cur_nbrs.get(cand, 0.0) / max_aff)
            blended = base * (1.0 + boost)
            key = (blended, heat, recs[cand]["count"], -cand)
            if best_e < 0 or key > best_key:
                best_key = key
                best_e = cand
        remaining.remove(best_e)
        ordered.append(best_e)
        cur = best_e

    ordered.extend(inactive)
    return ordered


def classify_layer_experts(
    n_experts: int,
    atlas_data: Optional[Dict[str, Any]],
    atlas_layer_idx: int,
    hot_ratio: float,
) -> Tuple[Set[int], Set[int]]:
    """
    Classifies experts in a layer into (hot_set, warm_set) with hot_set <= warm_set.
    - hot_k  = round(n_experts * hot_ratio) (min 1 when hot_ratio > 0)
    - warm_k = round(n_experts * max(2 * hot_ratio, 0.35)) (>= hot_k)
    Uses descending (ema_heat, count) from .atlas_usage when available; falls back
    deterministically to expert index order when usage telemetry is absent.
    """
    hr = max(0.0, min(1.0, float(hot_ratio)))
    hot_k = min(n_experts, max(1, int(round(n_experts * hr)))) if (hr > 0.0 and n_experts > 0) else 0
    warm_ratio = max(2.0 * hr, 0.35)
    warm_k = min(n_experts, max(hot_k, int(round(n_experts * warm_ratio))))

    ranked: List[int]
    if atlas_data is not None and 0 <= atlas_layer_idx < atlas_data["n_layers"]:
        recs = atlas_data["layers"][atlas_layer_idx]
        if any(r["ema_heat"] > 0.0 or r["count"] > 0 for r in recs):
            ranked = sorted(range(n_experts), key=lambda e: (-recs[e]["ema_heat"], -recs[e]["count"], e))
        else:
            ranked = list(range(n_experts))
    else:
        ranked = list(range(n_experts))

    return set(ranked[:hot_k]), set(ranked[:warm_k])


def _format_aexp_flags(flags: int) -> str:
    names: List[str] = []
    if flags & AEXP_FLAG_OPT2A:
        names.append("OPT2A")
    if flags & AEXP_FLAG_REORDERED:
        names.append("REORDERED")
    if flags & AEXP_FLAG_ALIGN_256:
        names.append("ALIGN_256")
    if flags & AEXP_FLAG_MIXED_PREC:
        names.append("MIXED_PREC")
    return "|".join(names) if names else "NONE"


def pack_aexp(
    gguf_path: Path,
    out_path: Path,
    mode: str,
    layer_offset: int = 0,
    verify_samples: int = 8,
    reuse_q2_from: Optional[Path] = None,
    protect_edges: bool = True,
    auto_shards: bool = True,
    workers: int = 8,
    chunk_experts: int = 64,
    reorder_atlas: Optional[Path] = None,
    fmt: Optional[str] = None,
    atlas_usage: Optional[Path] = None,
    hot_ratio: float = 0.18,
    protect_down: str = "warm",
    cold_type: str = "iq2_xs",
    imatrix: Optional[Path] = None,
) -> Dict[str, Any]:
    eff_fmt = ("v2" if mode == "atlas-mixed" else "v1") if fmt is None else fmt.lower()
    if eff_fmt not in ("v1", "v2"):
        raise ValueError(f"Unsupported --format {fmt!r} (expected 'v1' or 'v2')")
    is_v2 = eff_fmt == "v2"
    aexp_version = AEXP_VERSION_V2 if is_v2 else AEXP_VERSION_V1
    internal_align = 256 if is_v2 else 64

    protect_down_norm = protect_down.lower()
    if protect_down_norm not in ("all", "warm", "hot", "none"):
        raise ValueError(f"Unsupported --protect-down {protect_down!r} (expected all|warm|hot|none)")
    cold_type_norm = cold_type.lower()
    if cold_type_norm not in ("iq2_xs", "q2_0"):
        raise ValueError(f"Unsupported --cold-type {cold_type!r} (expected iq2_xs|q2_0)")

    try:
        codec: Optional[GgmlCodec] = GgmlCodec()
    except FileNotFoundError:
        if mode in ("opt2a", "mtp-q2", "atlas-mixed"):
            raise
        codec = None

    shard_paths = discover_gguf_shards(gguf_path, auto_shards=auto_shards)
    _data_off, moe, _n_layers_raw, n_experts = parse_gguf_moe_tensors_multi(shard_paths, codec=codec)
    layers = sorted({k[0] for k in moe.keys() if (k[0], "up") in moe and (k[0], "down") in moe})
    trunk_layers, nextn_layers = detect_gguf_mtp_layers(shard_paths[0])
    if nextn_layers > 0 and trunk_layers > 0 and layers and layers[0] < trunk_layers:
        if mode == "mtp-q2":
            layers = [l for l in layers if l >= trunk_layers]
        else:
            layers = [l for l in layers if l < trunk_layers]
        layer_set = set(layers)
        moe = {k: v for k, v in moe.items() if k[0] in layer_set}
    if not layers or n_experts <= 0:
        raise ValueError(f"No complete MoE (gate/up/down) expert layers found in {[str(p) for p in shard_paths]}")
    n_layers = len(layers)
    min_layer = layers[0]
    if layer_offset == 0 and min_layer > 0:
        layer_offset = min_layer
    fp = compute_fingerprint(moe, n_layers, n_experts)

    # Load optional explicit --reorder-atlas (strict validation preserved)
    reorder_atlas_data: Optional[Dict[str, Any]] = None
    if reorder_atlas is not None:
        reorder_atlas_data = parse_atlas_usage(reorder_atlas)
        if reorder_atlas_data["n_experts"] != n_experts:
            raise ValueError(
                f"--reorder-atlas expert count mismatch: atlas has {reorder_atlas_data['n_experts']}, "
                f"GGUF has {n_experts}"
            )

    # Load optional --atlas-usage (graceful fallback if omitted or missing on disk)
    usage_atlas_data: Optional[Dict[str, Any]] = None
    usage_atlas_source: Optional[Path] = None
    if atlas_usage is not None:
        if atlas_usage.is_file():
            try:
                parsed_usage = parse_atlas_usage(atlas_usage)
                if parsed_usage["n_experts"] != n_experts:
                    print(
                        f"[AEXP] Warning: --atlas-usage expert count mismatch "
                        f"(atlas={parsed_usage['n_experts']} vs GGUF={n_experts}); falling back to heuristic.",
                        flush=True,
                    )
                else:
                    usage_atlas_data = parsed_usage
                    usage_atlas_source = atlas_usage
            except ValueError as exc:
                print(f"[AEXP] Warning: ignoring invalid --atlas-usage ({exc}); falling back to heuristic.", flush=True)
        else:
            print(
                f"[AEXP] Warning: --atlas-usage path not found ({atlas_usage}); "
                f"protecting edge layers and falling back to deterministic heuristic.",
                flush=True,
            )
    elif reorder_atlas_data is not None and mode == "atlas-mixed":
        usage_atlas_data = reorder_atlas_data
        usage_atlas_source = reorder_atlas

    # Auto-enable Atlas payload reordering whenever --atlas-usage is valid & mode == atlas-mixed
    active_reorder_data: Optional[Dict[str, Any]] = reorder_atlas_data
    active_reorder_src: Optional[Path] = reorder_atlas
    if active_reorder_data is None and mode == "atlas-mixed" and usage_atlas_data is not None:
        active_reorder_data = usage_atlas_data
        active_reorder_src = usage_atlas_source

    layer_orders: Optional[List[List[int]]] = None
    if active_reorder_data is not None:
        layer_orders = []
        for l_idx, layer in enumerate(layers):
            atlas_l = layer if layer < active_reorder_data["n_layers"] else l_idx
            if 0 <= atlas_l < active_reorder_data["n_layers"]:
                layer_orders.append(compute_atlas_layer_order(active_reorder_data, atlas_l))
            else:
                layer_orders.append(list(range(n_experts)))
        src_name = active_reorder_src.name if active_reorder_src is not None else "atlas_usage"
        print(
            f"[AEXP] Reordering payload per-layer experts via {src_name} "
            f"(tokens={active_reorder_data['total_tokens']}, atlas_layers={active_reorder_data['n_layers']})",
            flush=True,
        )

    imatrix_map: Optional[Dict[str, np.ndarray]] = None
    if imatrix is not None:
        imatrix_map = load_imatrix(imatrix)
        print(f"[AEXP] Loaded imatrix from {imatrix.name} ({len(imatrix_map)} tensor entries)", flush=True)

    flags = 0
    if mode in ("opt2a", "mtp-q2"):
        flags |= AEXP_FLAG_OPT2A
    if layer_orders is not None:
        flags |= AEXP_FLAG_REORDERED
    if is_v2:
        flags |= AEXP_FLAG_ALIGN_256
    if mode == "atlas-mixed":
        flags |= AEXP_FLAG_MIXED_PREC

    # Pre-plan per-layer, per-expert target types & hot flags so we can:
    #   1) Initialize ggml_quantize_init() ONCE on the main thread before spawning workers
    #   2) Accurately count hot/warm/cold/edge experts and detect mixed precision
    layer_plans: List[List[Tuple[int, int, int, bool]]] = []
    tier_counts: Dict[str, int] = {"edge": 0, "hot": 0, "warm": 0, "cold": 0, "hot_marked": 0}
    ggml_quant_types_needed: Set[int] = set()

    for l_idx, layer in enumerate(layers):
        g_meta = moe.get((layer, "gate"))
        u_meta = moe[(layer, "up")]
        d_meta = moe[(layer, "down")]
        g_src = g_meta["type"] if g_meta is not None else u_meta["type"]
        u_src, d_src = u_meta["type"], d_meta["type"]

        is_edge_layer = bool(
            protect_edges
            and mode in ("opt2a", "atlas-mixed")
            and n_layers > 4
            and (l_idx < 2 or l_idx >= n_layers - 2)
        )

        hot_set: Set[int] = set()
        warm_set: Set[int] = set()
        if mode == "atlas-mixed" or (is_v2 and usage_atlas_data is not None):
            atlas_l = layer if (usage_atlas_data is not None and layer < usage_atlas_data["n_layers"]) else l_idx
            hot_set, warm_set = classify_layer_experts(n_experts, usage_atlas_data, atlas_l, hot_ratio)

        cold_g = resolve_cold_type(g_src, cold_type_norm, g_meta["ne0"]) if (mode == "atlas-mixed" and g_meta is not None) else g_src
        cold_u = resolve_cold_type(u_src, cold_type_norm, u_meta["ne0"]) if mode == "atlas-mixed" else u_src
        cold_d = resolve_cold_type(d_src, cold_type_norm, d_meta["ne0"]) if mode == "atlas-mixed" else d_src

        e_plan: List[Tuple[int, int, int, bool]] = []
        for e in range(n_experts):
            is_hot = e in hot_set
            if is_hot:
                tier_counts["hot_marked"] += 1

            if mode == "lossless":
                gt_e, ut_e, dt_e = g_src, u_src, d_src
                if is_hot:
                    tier_counts["hot"] += 1
                else:
                    tier_counts["cold"] += 1
            elif mode == "opt2a":
                gt_e = GGML_TYPE_Q2_0 if (not is_edge_layer and g_src in HEAVY_TYPES_OPT2A) else g_src
                ut_e = GGML_TYPE_Q2_0 if (not is_edge_layer and u_src in HEAVY_TYPES_OPT2A) else u_src
                dt_e = GGML_TYPE_Q2_0 if (not is_edge_layer and d_src in HEAVY_TYPES_OPT2A) else d_src
                tier_counts["edge" if is_edge_layer else "cold"] += 1
            elif mode == "mtp-q2":
                gt_e = GGML_TYPE_Q2_0 if g_src != GGML_TYPE_Q2_0 else g_src
                ut_e = GGML_TYPE_Q2_0 if u_src != GGML_TYPE_Q2_0 else u_src
                dt_e = GGML_TYPE_Q2_0 if d_src != GGML_TYPE_Q2_0 else d_src
                tier_counts["cold"] += 1
            elif mode == "atlas-mixed":
                if is_edge_layer:
                    gt_e, ut_e, dt_e = g_src, u_src, d_src
                    tier_counts["edge"] += 1
                else:
                    if is_hot:
                        gt_e, ut_e = g_src, u_src
                        tier_counts["hot"] += 1
                    elif e in warm_set:
                        gt_e, ut_e = cold_g, cold_u
                        tier_counts["warm"] += 1
                    else:
                        gt_e, ut_e = cold_g, cold_u
                        tier_counts["cold"] += 1

                    if protect_down_norm == "all":
                        dt_e = d_src
                    elif protect_down_norm == "warm":
                        dt_e = d_src if (e in warm_set) else cold_d
                    elif protect_down_norm == "hot":
                        dt_e = d_src if is_hot else cold_d
                    else:  # "none"
                        dt_e = cold_d
            else:
                raise ValueError(f"Unsupported mode {mode!r}")

            if gt_e != g_src and gt_e != GGML_TYPE_Q2_0:
                ggml_quant_types_needed.add(gt_e)
            if ut_e != u_src and ut_e != GGML_TYPE_Q2_0:
                ggml_quant_types_needed.add(ut_e)
            if dt_e != d_src and dt_e != GGML_TYPE_Q2_0:
                ggml_quant_types_needed.add(dt_e)

            e_plan.append((gt_e, ut_e, dt_e, is_hot))
        layer_plans.append(e_plan)

    quantizer: Optional[GgmlQuantizer] = None
    if ggml_quant_types_needed:
        if codec is None:
            raise RuntimeError("GgmlQuantizer requires ggml-base shared library")
        quantizer = GgmlQuantizer(lib=codec._lib)
        # Critical thread-safety: initialize GGML lookup tables ONCE on main thread
        # before spawning ThreadPoolExecutor workers.
        for qt in sorted(ggml_quant_types_needed):
            quantizer.init_type(qt)

    reuse_fp = None
    reuse_entries: Optional[List[Tuple[int, ...]]] = None
    if reuse_q2_from is not None and mode == "opt2a":
        if codec is None:
            raise RuntimeError("--reuse-q2-from requires GgmlCodec for byte-for-byte verification")
        reuse_fp, reuse_entries = _load_reuse_aexp(reuse_q2_from, n_layers, n_experts)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".aexp.tmp")

    t0 = time.perf_counter()
    shard_label = f"{len(shard_paths)} shards starting at {shard_paths[0].name}" if len(shard_paths) > 1 else gguf_path.name
    print(
        f"[AEXP] Source: {shard_label} ({n_layers} layers [{min_layer}..{layers[-1]}], {n_experts} experts), "
        f"format={eff_fmt} (align={internal_align}B), mode={mode}, fp=0x{fp:016x}"
    )

    dir_entries: List[Tuple[int, ...]] = [(0,) * 13] * (n_layers * n_experts)
    header_size = 64
    dir_bytes = n_layers * n_experts * 48
    cur_data_off = align_up(header_size + dir_bytes, 4096)

    cos_samples_by_type: Dict[int, List[float]] = collections.defaultdict(list)
    type_tensor_counts: Dict[int, int] = collections.defaultdict(int)
    type_byte_counts: Dict[int, int] = collections.defaultdict(int)
    distinct_types_written: Set[int] = set()
    total_src_bytes = 0
    total_dst_bytes = 0
    verified_reuse = False

    max_workers = max(1, int(workers))
    max_in_flight = max(max_workers * 2, 16)
    chunk_sz = max(1, min(int(chunk_experts), n_experts))

    shard_handles: Dict[Path, Any] = {}
    try:
        for sp in shard_paths:
            shard_handles[sp] = open(sp, "rb")

        with open(tmp_path, "wb") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fout.write(b"\x00" * cur_data_off)
            fout.seek(cur_data_off)

            for l_idx, layer in enumerate(layers):
                g_meta = moe.get((layer, "gate"))
                u_meta = moe[(layer, "up")]
                d_meta = moe[(layer, "down")]
                g_fin = shard_handles[g_meta["shard_path"]] if g_meta is not None else None
                u_fin = shard_handles[u_meta["shard_path"]]
                d_fin = shard_handles[d_meta["shard_path"]]
                e_plan = layer_plans[l_idx]

                def _load_scale_vec(skind: str) -> Optional[np.ndarray]:
                    sm = moe.get((layer, skind))
                    if sm is None or sm.get("type") != 0:
                        return None
                    sf = shard_handles[sm["shard_path"]]
                    sf.seek(sm["abs_off"])
                    return np.frombuffer(sf.read(4 * sm["n_experts"]), dtype=np.float32).copy()

                u_scale_vec = _load_scale_vec("up_scale")
                d_scale_vec = _load_scale_vec("down_scale")

                total_src_bytes += ((g_meta["expert_bytes"] if g_meta is not None else 0) + u_meta["expert_bytes"] + d_meta["expert_bytes"]) * n_experts

                g_reused: Optional[List[bytes]] = None
                u_reused: Optional[List[bytes]] = None
                d_reused: Optional[List[bytes]] = None

                if reuse_fp is not None and reuse_entries is not None and mode == "opt2a":
                    q2_bs, q2_ts = codec.type_layout(GGML_TYPE_Q2_0)  # type: ignore[union-attr]
                    gt_dst_l, ut_dst_l, dt_dst_l, _ = e_plan[0]

                    def _try_reuse(kind_idx: int, meta: Dict[str, Any], fin_h: Any, dst_t: int) -> Optional[List[bytes]]:
                        nonlocal verified_reuse
                        if dst_t != GGML_TYPE_Q2_0 or meta["type"] not in HEAVY_TYPES_OPT2A:
                            return None
                        expected_q2_bytes = (meta["ne_per_expert"] // q2_bs) * q2_ts
                        off_idx = (3, 5, 7)[kind_idx]
                        pos_idx = (2, 4, 6)[kind_idx]
                        typ_idx = (8, 9, 10)[kind_idx]
                        slices: List[bytes] = []
                        base_e = l_idx * n_experts
                        for e in range(n_experts):
                            ent = reuse_entries[base_e + e]
                            if ent[typ_idx] != GGML_TYPE_Q2_0 or ent[off_idx] != expected_q2_bytes:
                                return None
                            reuse_fp.seek(ent[0] + ent[pos_idx])
                            b = reuse_fp.read(expected_q2_bytes)
                            if len(b) != expected_q2_bytes:
                                return None
                            slices.append(b)
                        if not verified_reuse:
                            fin_h.seek(meta["abs_off"])
                            raw_0 = fin_h.read(meta["expert_bytes"])
                            f_0 = codec.dequantize(raw_0, meta["type"], meta["ne_per_expert"])  # type: ignore[union-attr]
                            q_ref_0 = quantize_q2_0_mse_numpy(f_0)
                            if q_ref_0 != slices[0]:
                                raise RuntimeError(
                                    f"--reuse-q2-from verification FAILED on L{layer} kind={kind_idx} e=0 (0-byte diff required)"
                                )
                            verified_reuse = True
                            print(
                                f"[AEXP] Verified 0-byte diff on --reuse-q2-from (L{layer} kind={kind_idx} e=0); "
                                f"copying precomputed Q2_0 layers...",
                                flush=True,
                            )
                        return slices

                    g_reused = _try_reuse(0, g_meta, g_fin, gt_dst_l) if (g_meta is not None and g_fin is not None) else None
                    u_reused = _try_reuse(1, u_meta, u_fin, ut_dst_l)
                    d_reused = _try_reuse(2, d_meta, d_fin, dt_dst_l)

                need_quant = any(
                    (g_meta is not None and gt_e != g_meta["type"] and g_reused is None)
                    or (ut_e != u_meta["type"] and u_reused is None)
                    or (dt_e != d_meta["type"] and d_reused is None)
                    for gt_e, ut_e, dt_e, _ in e_plan
                )

                # Choose up to 2 quantized experts per layer for cosine sampling (deterministic, race-free)
                sample_experts: Set[int] = set()
                if verify_samples > 0 and sum(len(v) for v in cos_samples_by_type.values()) < verify_samples:
                    for e in range(n_experts):
                        gt_e, ut_e, dt_e, _ = e_plan[e]
                        if (g_meta is not None and gt_e != g_meta["type"]) or ut_e != u_meta["type"] or dt_e != d_meta["type"]:
                            sample_experts.add(e)
                            if len(sample_experts) >= 2:
                                break

                expert_order = layer_orders[l_idx] if layer_orders is not None else None
                layer_dst_types: Set[int] = set()

                # Stream experts in bounded chunks so peak RAM stays bounded on 70B+ models
                for e_start in range(0, n_experts, chunk_sz):
                    e_end = min(e_start + chunk_sz, n_experts)
                    cnt = e_end - e_start

                    if expert_order is None:
                        chunk_e: Sequence[int] = range(e_start, e_end)
                        if g_meta is not None and g_fin is not None:
                            g_fin.seek(g_meta["abs_off"] + e_start * g_meta["expert_bytes"])
                            g_buf = g_fin.read(g_meta["expert_bytes"] * cnt)
                        else:
                            g_buf = b""
                        u_fin.seek(u_meta["abs_off"] + e_start * u_meta["expert_bytes"])
                        u_buf = u_fin.read(u_meta["expert_bytes"] * cnt)
                        d_fin.seek(d_meta["abs_off"] + e_start * d_meta["expert_bytes"])
                        d_buf = d_fin.read(d_meta["expert_bytes"] * cnt)
                    else:
                        chunk_e = expert_order[e_start:e_end]
                        g_chunks: List[bytes] = []
                        u_chunks: List[bytes] = []
                        d_chunks: List[bytes] = []
                        g_eb = g_meta["expert_bytes"] if g_meta is not None else 0
                        u_eb = u_meta["expert_bytes"]
                        d_eb = d_meta["expert_bytes"]
                        for e in chunk_e:
                            if g_meta is not None and g_fin is not None:
                                g_fin.seek(g_meta["abs_off"] + e * g_eb)
                                g_chunks.append(g_fin.read(g_eb))
                            u_fin.seek(u_meta["abs_off"] + e * u_eb)
                            u_chunks.append(u_fin.read(u_eb))
                            d_fin.seek(d_meta["abs_off"] + e * d_eb)
                            d_chunks.append(d_fin.read(d_eb))
                        g_buf = b"".join(g_chunks) if g_meta is not None else b""
                        u_buf = b"".join(u_chunks)
                        d_buf = b"".join(d_chunks)

                    g_mv = memoryview(g_buf)
                    u_mv = memoryview(u_buf)
                    d_mv = memoryview(d_buf)

                    def _quantize_proj(
                        raw_slice: memoryview,
                        meta: Dict[str, Any],
                        dst_type: int,
                        reused_list: Optional[List[bytes]],
                        e_idx: int,
                        kind: str,
                        want_cos: bool,
                        scale_vec: Optional[np.ndarray] = None,
                    ) -> Tuple[Union[bytes, memoryview], Optional[Tuple[int, float]]]:
                        if reused_list is not None:
                            out_b: Union[bytes, memoryview] = reused_list[e_idx]
                            if want_cos:
                                f_arr = codec.dequantize(raw_slice, meta["type"], meta["ne_per_expert"])  # type: ignore[union-attr]
                                if scale_vec is not None:
                                    f_arr = f_arr * float(scale_vec[e_idx])
                                rec = codec.dequantize(out_b, dst_type, meta["ne_per_expert"])  # type: ignore[union-attr]
                                cos = float(np.dot(f_arr, rec) / (np.linalg.norm(f_arr) * np.linalg.norm(rec) + 1e-12))
                                return out_b, (dst_type, cos)
                            return out_b, None

                        if dst_type == meta["type"] and scale_vec is None:
                            return raw_slice, None

                        f_arr = codec.dequantize(raw_slice, meta["type"], meta["ne_per_expert"])  # type: ignore[union-attr]
                        if scale_vec is not None:
                            f_arr = f_arr * float(scale_vec[e_idx])
                        if dst_type == GGML_TYPE_Q2_0:
                            out_b = quantize_q2_0_mse_numpy(f_arr)
                        else:
                            assert quantizer is not None
                            im_vec = _lookup_imatrix_for_expert(imatrix_map, layer, kind, e_idx, meta["ne0"])
                            out_b = quantizer.quantize_chunk(
                                f_arr,
                                dst_type,
                                nrows=meta["ne1"],
                                n_per_row=meta["ne0"],
                                imatrix=im_vec,
                            )
                        if want_cos:
                            rec = codec.dequantize(out_b, dst_type, meta["ne_per_expert"])  # type: ignore[union-attr]
                            cos = float(np.dot(f_arr, rec) / (np.linalg.norm(f_arr) * np.linalg.norm(rec) + 1e-12))
                            return out_b, (dst_type, cos)
                        return out_b, None

                    def _process_one(local_i: int, e: int):
                        u_raw = u_mv[local_i * u_meta["expert_bytes"] : (local_i + 1) * u_meta["expert_bytes"]]
                        d_raw = d_mv[local_i * d_meta["expert_bytes"] : (local_i + 1) * d_meta["expert_bytes"]]
                        gt_e, ut_e, dt_e, is_hot_e = e_plan[e]
                        want_cos = e in sample_experts
                        cos_vals: List[Tuple[int, float]] = []

                        if g_meta is not None:
                            g_raw = g_mv[local_i * g_meta["expert_bytes"] : (local_i + 1) * g_meta["expert_bytes"]]
                            g_out, c_g = _quantize_proj(g_raw, g_meta, gt_e, g_reused, e, "gate", want_cos)
                            if c_g is not None:
                                cos_vals.append(c_g)
                        else:
                            g_out = b""
                        u_out, _ = _quantize_proj(u_raw, u_meta, ut_e, u_reused, e, "up", False, u_scale_vec)
                        d_out, c_d = _quantize_proj(d_raw, d_meta, dt_e, d_reused, e, "down", want_cos, d_scale_vec)
                        if c_d is not None:
                            cos_vals.append(c_d)

                        g_off = 0
                        g_len = len(g_out)
                        u_off = align_up(g_off + g_len, internal_align)
                        u_len = len(u_out)
                        d_off = align_up(u_off + u_len, internal_align)
                        d_len = len(d_out)
                        raw_span = d_off + d_len
                        span_4k = align_up(raw_span, 4096)

                        payload = bytearray(span_4k)
                        if g_len > 0:
                            payload[g_off : g_off + g_len] = g_out
                        payload[u_off : u_off + u_len] = u_out
                        payload[d_off : d_off + d_len] = d_out
                        return (
                            e, payload, raw_span, span_4k,
                            g_off, g_len, u_off, u_len, d_off, d_len,
                            gt_e, ut_e, dt_e, is_hot_e, cos_vals,
                        )

                    def _emit_result(res: Tuple[Any, ...]) -> None:
                        nonlocal cur_data_off, total_dst_bytes
                        (
                            e, payload, raw_span, span_4k,
                            g_off, g_len, u_off, u_len, d_off, d_len,
                            gt_e, ut_e, dt_e, is_hot_e, cos_vals,
                        ) = res
                        for c_type, c_val in cos_vals:
                            if sum(len(v) for v in cos_samples_by_type.values()) < verify_samples:
                                cos_samples_by_type[c_type].append(c_val)
                        fout.write(payload)
                        reserved_u16 = AEXP_ENTRY_HOT if is_hot_e else 0
                        dir_entries[l_idx * n_experts + e] = (
                            cur_data_off,
                            span_4k,
                            g_off,
                            g_len,
                            u_off,
                            u_len,
                            d_off,
                            d_len,
                            gt_e,
                            ut_e,
                            dt_e,
                            reserved_u16,
                            0,
                        )
                        cur_data_off += span_4k
                        total_dst_bytes += raw_span
                        for t_id, t_bytes in ((gt_e, g_len), (ut_e, u_len), (dt_e, d_len)):
                            type_tensor_counts[t_id] += 1
                            type_byte_counts[t_id] += t_bytes
                            distinct_types_written.add(t_id)
                            layer_dst_types.add(t_id)

                    if need_quant and max_workers > 1:
                        in_flight: collections.deque[concurrent.futures.Future] = collections.deque()
                        for local_i, e in enumerate(chunk_e):
                            in_flight.append(pool.submit(_process_one, local_i, e))
                            if len(in_flight) >= max_in_flight:
                                _emit_result(in_flight.popleft().result())
                        while in_flight:
                            _emit_result(in_flight.popleft().result())
                    else:
                        for local_i, e in enumerate(chunk_e):
                            _emit_result(_process_one(local_i, e))

                    g_mv.release()
                    u_mv.release()
                    d_mv.release()

                elapsed = time.perf_counter() - t0
                dst_summary = ",".join(GGML_TYPE_NAMES.get(t, str(t)) for t in sorted(layer_dst_types))
                print(
                    f"  Layer {layer:2d} ({l_idx+1}/{n_layers}) src=({g_meta['type'] if g_meta is not None else -1},{u_meta['type']},{d_meta['type']}) "
                    f"dst=[{dst_summary}] file={cur_data_off/(1024**3):.2f} GiB elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if is_v2 and len(distinct_types_written) > 1:
                flags |= AEXP_FLAG_MIXED_PREC

            # Write header and directory
            fout.seek(0)
            hdr = struct.pack(
                AEXP_HEADER_FMT,
                AEXP_MAGIC,
                aexp_version,
                (flags & 0xFFFF) | ((layer_offset & 0xFFFF) << 16),
                n_layers,
                n_experts,
                fp,
                header_size,
                align_up(header_size + dir_bytes, 4096),
                b"\x00" * 16,
            )
            fout.write(hdr)
            for ent in dir_entries:
                fout.write(struct.pack(AEXP_ENTRY_FMT, *ent))
            fout.flush()
            os.fsync(fout.fileno())
    finally:
        for h in shard_handles.values():
            try:
                h.close()
            except Exception:
                pass
        if reuse_fp is not None:
            reuse_fp.close()

    os.replace(tmp_path, out_path)
    dt = time.perf_counter() - t0
    final_bytes = os.path.getsize(out_path)
    all_cos = [c for vals in cos_samples_by_type.values() for c in vals]

    print(
        f"[AEXP] DONE -> {out_path} (v{aexp_version}, flags=0x{flags:04x} [{_format_aexp_flags(flags)}], "
        f"{final_bytes/(1024**3):.2f} GiB, raw_payload={total_dst_bytes/(1024**3):.2f} vs "
        f"src={total_src_bytes/(1024**3):.2f} GiB) in {dt:.1f}s"
    )
    print(
        f"[AEXP] Expert tiers: edge={tier_counts['edge']}, hot={tier_counts['hot']}, "
        f"warm={tier_counts['warm']}, cold={tier_counts['cold']} (AEXP_ENTRY_HOT={tier_counts['hot_marked']})"
    )
    breakdown = ", ".join(
        f"{GGML_TYPE_NAMES.get(t, f'T{t}')}={type_tensor_counts[t]} tensors ({type_byte_counts[t]/(1024**3):.3f} GiB)"
        for t in sorted(type_tensor_counts.keys())
    )
    print(f"[AEXP] Per-type breakdown: {breakdown}")
    if all_cos:
        per_t_cos = ", ".join(
            f"{GGML_TYPE_NAMES.get(t, f'T{t}')}: min={min(vals):.4f}/mean={sum(vals)/len(vals):.4f} (n={len(vals)})"
            for t, vals in sorted(cos_samples_by_type.items())
            if vals
        )
        print(
            f"[AEXP] Sampled cosine quality (n={len(all_cos)}): "
            f"min={min(all_cos):.4f}, mean={sum(all_cos)/len(all_cos):.4f} [{per_t_cos}]"
        )

    return {
        "version": aexp_version,
        "flags": flags,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "final_bytes": final_bytes,
        "raw_payload_bytes": total_dst_bytes,
        "src_bytes": total_src_bytes,
        "tier_counts": dict(tier_counts),
        "type_tensor_counts": dict(type_tensor_counts),
        "type_byte_counts": dict(type_byte_counts),
        "cosine_samples": {t: list(v) for t, v in cos_samples_by_type.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True, help="Source GGUF path (auto-discovers split *-00001-of-0000N.gguf shards)")
    p.add_argument("--out", required=True, help="Output .aexp path")
    p.add_argument(
        "--mode",
        choices=["lossless", "opt2a", "mtp-q2", "atlas-mixed"],
        default="lossless",
        help="Packing mode (lossless, opt2a, mtp-q2, or v2 atlas-mixed)",
    )
    p.add_argument(
        "--format",
        dest="fmt",
        choices=["v1", "v2"],
        default=None,
        help="Container format version (default: v2 for atlas-mixed, v1 for legacy modes; explicit v2 works with any mode)",
    )
    p.add_argument("--layer-offset", type=int, default=0, help="Override layer offset (default auto from min layer)")
    p.add_argument("--reuse-q2-from", default=None, help="Reuse precomputed heavy Q2_0 slices from existing .aexp after e=0 verification")
    p.add_argument("--protect-edges", action=argparse.BooleanOptionalAction, default=True, help="Keep first 2 & last 2 MoE layers lossless in opt2a / atlas-mixed modes")
    p.add_argument("--auto-shards", action=argparse.BooleanOptionalAction, default=True, help="Auto-discover sibling multi-shard GGUF files")
    p.add_argument("--workers", type=int, default=8, help="Max worker threads for bounded streaming quantization")
    p.add_argument("--reorder-atlas", default=None, help="Optional .atlas_usage file (ATLU) to reorder per-layer experts in payload by descending ema_heat/co-activation")
    p.add_argument("--atlas-usage", default=None, help="Optional .atlas_usage file (ATLU) for atlas-mixed hot/warm/cold classification (auto-enables payload reordering)")
    p.add_argument("--hot-ratio", type=float, default=0.18, help="Fraction of hottest experts per layer kept verbatim & marked AEXP_ENTRY_HOT (default: 0.18)")
    p.add_argument(
        "--protect-down",
        choices=["all", "warm", "hot", "none"],
        default="warm",
        help="down_proj protection tier in atlas-mixed (default: warm = edge layers + top max(2*hot_ratio, 0.35) experts)",
    )
    p.add_argument(
        "--cold-type",
        choices=["iq2_xs", "q2_0"],
        default="iq2_xs",
        help="Target cold quantization type in atlas-mixed (Q8_0-dot sources automatically map to q2_0 for CPU compatibility)",
    )
    p.add_argument("--imatrix", default=None, help="Optional GGML imatrix file (.gguf or legacy .dat) for IQ2_XS importance weighting")
    args = p.parse_args()
    pack_aexp(
        Path(args.gguf),
        Path(args.out),
        args.mode,
        layer_offset=args.layer_offset,
        reuse_q2_from=Path(args.reuse_q2_from) if args.reuse_q2_from else None,
        protect_edges=bool(args.protect_edges),
        auto_shards=bool(args.auto_shards),
        workers=args.workers,
        reorder_atlas=Path(args.reorder_atlas) if args.reorder_atlas else None,
        fmt=args.fmt,
        atlas_usage=Path(args.atlas_usage) if args.atlas_usage else None,
        hot_ratio=args.hot_ratio,
        protect_down=args.protect_down,
        cold_type=args.cold_type,
        imatrix=Path(args.imatrix) if args.imatrix else None,
    )


if __name__ == "__main__":
    main()
