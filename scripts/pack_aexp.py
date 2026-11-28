"""
Tendou Launcher v0.17.0 — Contiguous 4 KiB-Aligned .aexp MoE Expert Packager.

Reads a GGUF model shard READ-ONLY (never modifying the original GGUF) and writes a
single contiguous, 4 KiB-aligned .aexp file where each (layer, expert) stores:
    [gate_e (64B aligned) | up_e (64B aligned) | down_e (64B aligned)] -> padded to 4 KiB.

Modes:
  --mode lossless : Copies all MoE expert tensors verbatim (0% quality loss).
  --mode opt2a    : Keeps already-2-bit tensors (Q2_0, IQ2_XXS, IQ2_XS, IQ2_S) verbatim
                    and re-quantizes ONLY >2.5 bpw tensors (IQ4_NL, IQ3_S, IQ3_XXS, Q4_0)
                    to MSE-optimized Q2_0 (using official ggml dequant traits via ctypes).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

AEXP_MAGIC = b"AEXP0001"
AEXP_VERSION = 1
AEXP_HEADER_FMT = "<8sIIIIQQQ16s"  # 64 bytes
AEXP_ENTRY_FMT = "<QIIIIIIIHHHHI"  # 48 bytes (natural C struct alignment, zero hidden padding)

GGML_TYPE_Q4_0 = 2
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_Q2_0 = 42

TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 110), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (256, 56), 25: (256, 64), 26: (256, 74), 27: (256, 82),
    28: (1, 8), 29: (256, 110), 30: (1, 2), 39: (32, 17), 42: (64, 18),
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
    42: (64, 18),   # Q2_0
}

HEAVY_TYPES_OPT2A = {GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS}

assert struct.calcsize(AEXP_HEADER_FMT) == 64
assert struct.calcsize(AEXP_ENTRY_FMT) == 48


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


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

    def __init__(self) -> None:
        self._lib = self._load_lib()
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
        if os.name == "nt":
            cands = [
                ROOT / "llama.cpp" / "build" / "bin" / "Release" / "ggml-base.dll",
                ROOT / "llama.cpp" / "build-win" / "bin" / "ggml-base.dll",
                ROOT / "releases" / "tendou-v0.17.1-stable" / "bin" / "ggml-base.dll",
                ROOT / "releases" / "tendou-v0.17.0-stable" / "bin" / "ggml-base.dll",
                ROOT / "releases" / "tendou-v0.16.3-stable" / "bin" / "ggml-base.dll",
            ]
        else:
            cands = [
                ROOT / "llama.cpp" / "build-linux" / "bin" / "libggml-base.so",
                ROOT / "llama.cpp" / "build" / "bin" / "Release" / "libggml-base.so",
                ROOT / "releases" / "tendou-v0.17.1-stable" / "bin" / "libggml-base.so",
                ROOT / "releases" / "tendou-v0.17.0-stable" / "bin" / "libggml-base.so",
                ROOT / "releases" / "tendou-v0.16.3-stable" / "bin" / "libggml-base.so",
            ]
            for d in [
                ROOT / "llama.cpp" / "build-linux" / "bin",
                ROOT / "llama.cpp" / "build" / "bin" / "Release",
                ROOT / "releases" / "tendou-v0.17.1-stable" / "bin",
                ROOT / "releases" / "tendou-v0.17.0-stable" / "bin",
                ROOT / "releases" / "tendou-v0.16.3-stable" / "bin",
            ]:
                if d.is_dir():
                    cands.extend(sorted(d.glob("libggml-base.so*")))
        for c in cands:
            if c.is_file():
                if os.name == "nt":
                    os.add_dll_directory(str(c.parent))
                return ctypes.CDLL(str(c))
        raise FileNotFoundError(f"Could not find ggml-base shared library in {cands}")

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
        moe: Dict[Tuple[int, str], Dict[str, Any]] = {}
        max_layer = -1
        n_experts = 0
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            m = pat.match(name)
            if m and len(dims) == 3:
                layer = int(m.group(1))
                kind = m.group(2)
                bs, ts = codec.type_layout(ttype) if codec is not None else GGML_TYPE_TRAITS_FALLBACK[ttype]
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
) -> None:
    try:
        codec: Optional[GgmlCodec] = GgmlCodec()
    except FileNotFoundError:
        if mode in ("opt2a", "mtp-q2"):
            raise
        codec = None

    shard_paths = discover_gguf_shards(gguf_path, auto_shards=auto_shards)
    _data_off, moe, _n_layers_raw, n_experts = parse_gguf_moe_tensors_multi(shard_paths, codec=codec)
    layers = sorted({k[0] for k in moe.keys() if (k[0], "gate") in moe and (k[0], "up") in moe and (k[0], "down") in moe})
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
    flags = 1 if mode in ("opt2a", "mtp-q2") else 0
    fp = compute_fingerprint(moe, n_layers, n_experts)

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
    print(f"[AEXP] Source: {shard_label} ({n_layers} layers [{min_layer}..{layers[-1]}], {n_experts} experts), mode={mode}, fp=0x{fp:016x}")

    dir_entries: List[Tuple[int, ...]] = [(0,) * 13] * (n_layers * n_experts)
    header_size = 64
    dir_bytes = n_layers * n_experts * 48
    cur_data_off = align_up(header_size + dir_bytes, 4096)

    mse_samples: List[float] = []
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
                g_meta = moe[(layer, "gate")]
                u_meta = moe[(layer, "up")]
                d_meta = moe[(layer, "down")]
                g_fin = shard_handles[g_meta["shard_path"]]
                u_fin = shard_handles[u_meta["shard_path"]]
                d_fin = shard_handles[d_meta["shard_path"]]

                is_edge_layer = bool(protect_edges and mode == "opt2a" and n_layers > 4 and (l_idx < 2 or l_idx >= n_layers - 2))

                def target_type_for(src_type: int) -> int:
                    if mode == "opt2a" and not is_edge_layer and src_type in HEAVY_TYPES_OPT2A:
                        return GGML_TYPE_Q2_0
                    if mode == "mtp-q2" and src_type != GGML_TYPE_Q2_0:
                        return GGML_TYPE_Q2_0
                    return src_type

                gt_dst = target_type_for(g_meta["type"])
                ut_dst = target_type_for(u_meta["type"])
                dt_dst = target_type_for(d_meta["type"])

                total_src_bytes += (g_meta["expert_bytes"] + u_meta["expert_bytes"] + d_meta["expert_bytes"]) * n_experts

                g_reused: Optional[List[bytes]] = None
                u_reused: Optional[List[bytes]] = None
                d_reused: Optional[List[bytes]] = None

                if reuse_fp is not None and reuse_entries is not None and mode == "opt2a":
                    q2_bs, q2_ts = codec.type_layout(GGML_TYPE_Q2_0)  # type: ignore[union-attr]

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
                            print(f"[AEXP] Verified 0-byte diff on --reuse-q2-from (L{layer} kind={kind_idx} e=0); copying precomputed Q2_0 layers...", flush=True)
                        return slices

                    g_reused = _try_reuse(0, g_meta, g_fin, gt_dst)
                    u_reused = _try_reuse(1, u_meta, u_fin, ut_dst)
                    d_reused = _try_reuse(2, d_meta, d_fin, dt_dst)

                need_quant = (
                    (gt_dst != g_meta["type"] and g_reused is None)
                    or (ut_dst != u_meta["type"] and u_reused is None)
                    or (dt_dst != d_meta["type"] and d_reused is None)
                )

                # Stream experts in bounded chunks so peak RAM stays bounded on 70B+ models
                for e_start in range(0, n_experts, chunk_sz):
                    e_end = min(e_start + chunk_sz, n_experts)
                    cnt = e_end - e_start

                    g_fin.seek(g_meta["abs_off"] + e_start * g_meta["expert_bytes"])
                    g_buf = g_fin.read(g_meta["expert_bytes"] * cnt)
                    u_fin.seek(u_meta["abs_off"] + e_start * u_meta["expert_bytes"])
                    u_buf = u_fin.read(u_meta["expert_bytes"] * cnt)
                    d_fin.seek(d_meta["abs_off"] + e_start * d_meta["expert_bytes"])
                    d_buf = d_fin.read(d_meta["expert_bytes"] * cnt)

                    g_mv = memoryview(g_buf)
                    u_mv = memoryview(u_buf)
                    d_mv = memoryview(d_buf)

                    def _process_one(local_i: int, e: int):
                        g_raw = g_mv[local_i * g_meta["expert_bytes"] : (local_i + 1) * g_meta["expert_bytes"]]
                        u_raw = u_mv[local_i * u_meta["expert_bytes"] : (local_i + 1) * u_meta["expert_bytes"]]
                        d_raw = d_mv[local_i * d_meta["expert_bytes"] : (local_i + 1) * d_meta["expert_bytes"]]
                        cos_vals: List[float] = []

                        if g_reused is not None:
                            g_out: Union[bytes, memoryview] = g_reused[e]
                            if verify_samples > 0 and e == 0 and l_idx < 4:
                                f_arr = codec.dequantize(g_raw, g_meta["type"], g_meta["ne_per_expert"])  # type: ignore[union-attr]
                                rec = codec.dequantize(g_out, GGML_TYPE_Q2_0, g_meta["ne_per_expert"])  # type: ignore[union-attr]
                                cos_vals.append(float(np.dot(f_arr, rec) / (np.linalg.norm(f_arr) * np.linalg.norm(rec) + 1e-12)))
                        elif gt_dst != g_meta["type"]:
                            f_arr = codec.dequantize(g_raw, g_meta["type"], g_meta["ne_per_expert"])  # type: ignore[union-attr]
                            g_out = quantize_q2_0_mse_numpy(f_arr)
                            if verify_samples > 0 and e == 0 and l_idx < 4:
                                rec = codec.dequantize(g_out, GGML_TYPE_Q2_0, g_meta["ne_per_expert"])  # type: ignore[union-attr]
                                cos_vals.append(float(np.dot(f_arr, rec) / (np.linalg.norm(f_arr) * np.linalg.norm(rec) + 1e-12)))
                        else:
                            g_out = g_raw

                        if u_reused is not None:
                            u_out: Union[bytes, memoryview] = u_reused[e]
                        elif ut_dst != u_meta["type"]:
                            f_arr = codec.dequantize(u_raw, u_meta["type"], u_meta["ne_per_expert"])  # type: ignore[union-attr]
                            u_out = quantize_q2_0_mse_numpy(f_arr)
                        else:
                            u_out = u_raw

                        if d_reused is not None:
                            d_out: Union[bytes, memoryview] = d_reused[e]
                            if verify_samples > 0 and e == 1 and l_idx < 4:
                                f_arr = codec.dequantize(d_raw, d_meta["type"], d_meta["ne_per_expert"])  # type: ignore[union-attr]
                                rec = codec.dequantize(d_out, GGML_TYPE_Q2_0, d_meta["ne_per_expert"])  # type: ignore[union-attr]
                                cos_vals.append(float(np.dot(f_arr, rec) / (np.linalg.norm(f_arr) * np.linalg.norm(rec) + 1e-12)))
                        elif dt_dst != d_meta["type"]:
                            f_arr = codec.dequantize(d_raw, d_meta["type"], d_meta["ne_per_expert"])  # type: ignore[union-attr]
                            d_out = quantize_q2_0_mse_numpy(f_arr)
                            if verify_samples > 0 and e == 1 and l_idx < 4:
                                rec = codec.dequantize(d_out, GGML_TYPE_Q2_0, d_meta["ne_per_expert"])  # type: ignore[union-attr]
                                cos_vals.append(float(np.dot(f_arr, rec) / (np.linalg.norm(f_arr) * np.linalg.norm(rec) + 1e-12)))
                        else:
                            d_out = d_raw

                        g_off = 0
                        g_len = len(g_out)
                        u_off = align_up(g_off + g_len, 64)
                        u_len = len(u_out)
                        d_off = align_up(u_off + u_len, 64)
                        d_len = len(d_out)
                        raw_span = d_off + d_len
                        span_4k = align_up(raw_span, 4096)

                        payload = bytearray(span_4k)
                        payload[g_off : g_off + g_len] = g_out
                        payload[u_off : u_off + u_len] = u_out
                        payload[d_off : d_off + d_len] = d_out
                        return (e, payload, raw_span, span_4k, g_off, g_len, u_off, u_len, d_off, d_len, cos_vals)

                    def _emit_result(res: Tuple[Any, ...]) -> None:
                        nonlocal cur_data_off, total_dst_bytes
                        e, payload, raw_span, span_4k, g_off, g_len, u_off, u_len, d_off, d_len, cos_vals = res
                        if cos_vals and len(mse_samples) < verify_samples:
                            mse_samples.extend(cos_vals[: max(0, verify_samples - len(mse_samples))])
                        fout.write(payload)
                        dir_entries[l_idx * n_experts + e] = (
                            cur_data_off,
                            span_4k,
                            g_off,
                            g_len,
                            u_off,
                            u_len,
                            d_off,
                            d_len,
                            gt_dst,
                            ut_dst,
                            dt_dst,
                            0,
                            0,
                        )
                        cur_data_off += span_4k
                        total_dst_bytes += raw_span

                    if need_quant and max_workers > 1:
                        in_flight: collections.deque[concurrent.futures.Future] = collections.deque()
                        for local_i, e in enumerate(range(e_start, e_end)):
                            in_flight.append(pool.submit(_process_one, local_i, e))
                            if len(in_flight) >= max_in_flight:
                                _emit_result(in_flight.popleft().result())
                        while in_flight:
                            _emit_result(in_flight.popleft().result())
                    else:
                        for local_i, e in enumerate(range(e_start, e_end)):
                            _emit_result(_process_one(local_i, e))

                    g_mv.release()
                    u_mv.release()
                    d_mv.release()

                elapsed = time.perf_counter() - t0
                print(
                    f"  Layer {layer:2d} ({l_idx+1}/{n_layers}) types=({g_meta['type']}->{gt_dst},{u_meta['type']}->{ut_dst},{d_meta['type']}->{dt_dst}) "
                    f"file={cur_data_off/(1024**3):.2f} GiB elapsed={elapsed:.1f}s",
                    flush=True,
                )

            # Write header and directory
            fout.seek(0)
            hdr = struct.pack(
                AEXP_HEADER_FMT,
                AEXP_MAGIC,
                AEXP_VERSION,
                flags | (layer_offset << 16),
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
    print(
        f"[AEXP] DONE -> {out_path} ({os.path.getsize(out_path)/(1024**3):.2f} GiB, "
        f"raw_payload={total_dst_bytes/(1024**3):.2f} vs src={total_src_bytes/(1024**3):.2f} GiB) in {dt:.1f}s"
    )
    if mse_samples:
        print(f"[AEXP] Sampled Q2_0 cosine similarity (n={len(mse_samples)}): min={min(mse_samples):.4f}, mean={sum(mse_samples)/len(mse_samples):.4f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True, help="Source GGUF path (auto-discovers split *-00001-of-0000N.gguf shards)")
    p.add_argument("--out", required=True, help="Output .aexp path")
    p.add_argument("--mode", choices=["lossless", "opt2a", "mtp-q2"], default="lossless")
    p.add_argument("--layer-offset", type=int, default=0, help="Override layer offset (default auto from min layer)")
    p.add_argument("--reuse-q2-from", default=None, help="Reuse precomputed heavy Q2_0 slices from existing .aexp after e=0 verification")
    p.add_argument("--protect-edges", action=argparse.BooleanOptionalAction, default=True, help="Keep first 2 & last 2 MoE layers lossless in opt2a mode")
    p.add_argument("--auto-shards", action=argparse.BooleanOptionalAction, default=True, help="Auto-discover sibling multi-shard GGUF files")
    p.add_argument("--workers", type=int, default=8, help="Max worker threads for bounded streaming quantization")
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
    )


if __name__ == "__main__":
    main()
