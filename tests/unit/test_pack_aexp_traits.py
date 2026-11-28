from __future__ import annotations

import pytest

from scripts.pack_aexp import (
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q2_0,
    GGML_TYPE_TRAITS_FALLBACK,
    HEAVY_TYPES_OPT2A,
    GgmlCodec,
)


@pytest.mark.parametrize("ggml_type", [2, 16, 17, 18, 20, 21, 22, 23, 42])
def test_pack_aexp_type_traits_match_ggml_base(ggml_type: int) -> None:
    try:
        codec = GgmlCodec()
    except FileNotFoundError as exc:
        pytest.skip(f"ggml-base shared library not built yet: {exc}")
    assert GGML_TYPE_TRAITS_FALLBACK[ggml_type] == codec.type_layout(ggml_type)


def test_pack_aexp_opt2a_includes_iq4_xs_and_protects_edges() -> None:
    assert GGML_TYPE_IQ4_XS in HEAVY_TYPES_OPT2A
    assert GGML_TYPE_IQ3_S in HEAVY_TYPES_OPT2A
    assert GGML_TYPE_Q2_0 not in HEAVY_TYPES_OPT2A


def test_detect_gguf_mtp_layers_reads_nextn_kv(tmp_path) -> None:
    import struct
    from scripts.pack_aexp import detect_gguf_mtp_layers

    def _wstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    gguf_file = tmp_path / "Qwen3.6-35B-A3B-MTP-fake.gguf"
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, 3)  # ver=3, n_tensors=0, n_kv=3
    buf += _wstr("general.architecture") + struct.pack("<I", 8) + _wstr("qwen35moe")
    buf += _wstr("qwen35moe.block_count") + struct.pack("<II", 4, 41)
    buf += _wstr("qwen35moe.nextn_predict_layers") + struct.pack("<II", 4, 1)
    gguf_file.write_bytes(bytes(buf))

    assert detect_gguf_mtp_layers(gguf_file) == (40, 1)


def _write_synthetic_moe_gguf(
    path,
    layers: list[int],
    n_experts: int = 2,
    ne0: int = 64,
    ne1: int = 4,
    alignment: int = 64,
    seed: int = 123,
) -> dict[tuple[int, str, int], "np.ndarray"]:
    import struct
    import numpy as np
    from scripts.pack_aexp import GGML_TYPE_Q4_0, align_up

    def _wstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Build Q4_0 blocks (QK4_0=32, 18 bytes: fp16 d + 16B nibbles) from deterministic floats
    rng = np.random.default_rng(seed)
    n_elems = ne0 * ne1
    assert n_elems % 32 == 0
    nb = n_elems // 32
    expert_bytes = nb * 18

    def _encode_q4_0(arr: np.ndarray) -> bytes:
        x = arr.reshape(-1, 32).astype(np.float32)
        amax = np.max(np.abs(x), axis=1)
        d = (amax / 7.0).astype(np.float16)
        d32 = d.astype(np.float32)
        inv = np.where(d32 > 0, 1.0 / d32, 0.0)[:, None]
        q = np.clip(np.rint(x * inv).astype(np.int32) + 8, 0, 15).astype(np.uint8)
        lo = q[:, :16]
        hi = q[:, 16:]
        qs = (lo | (hi << 4)).astype(np.uint8)
        dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
        blk = np.empty(x.shape[0], dtype=dt)
        blk["d"] = d
        blk["qs"] = qs
        return blk.tobytes()

    tensors = []
    ref_floats: dict[tuple[int, str, int], np.ndarray] = {}
    cur_off = 0
    blobs: list[bytes] = []
    for l in layers:
        for kind in ("gate", "up", "down"):
            name = f"blk.{l}.ffn_{kind}_exps.weight"
            chunks = []
            for e in range(n_experts):
                vals = rng.standard_normal(n_elems).astype(np.float32)
                ref_floats[(l, kind, e)] = vals
                chunks.append(_encode_q4_0(vals))
            raw = b"".join(chunks)
            assert len(raw) == expert_bytes * n_experts
            tensors.append((name, (ne0, ne1, n_experts), GGML_TYPE_Q4_0, cur_off))
            blobs.append(raw)
            cur_off = align_up(cur_off + len(raw), alignment)

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, len(tensors), 1)
    hdr += _wstr("general.alignment") + struct.pack("<II", 4, alignment)
    for name, dims, ttype, off in tensors:
        hdr += _wstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ttype, off)

    data_off = align_up(len(hdr), alignment)
    hdr += b"\x00" * (data_off - len(hdr))
    out = bytearray(hdr)
    for (_, _, _, off), blob in zip(tensors, blobs):
        target = data_off + off
        if len(out) < target:
            out += b"\x00" * (target - len(out))
        out += blob
    path.write_bytes(bytes(out))
    return ref_floats


def test_pack_aexp_q2_0_roundtrip_edge_protection_and_multishard(tmp_path) -> None:
    import struct
    import numpy as np
    from scripts.pack_aexp import (
        AEXP_ENTRY_FMT,
        AEXP_HEADER_FMT,
        AEXP_MAGIC,
        GGML_TYPE_Q2_0,
        GGML_TYPE_Q4_0,
        GgmlCodec,
        _Q2_0_BLOCK_DTYPE,
        _quantize_q2_0_tile_fallback,
        discover_gguf_shards,
        pack_aexp,
        parse_gguf_moe_tensors_multi,
        quantize_q2_0_mse_numpy,
    )

    try:
        codec = GgmlCodec()
    except FileNotFoundError as exc:
        pytest.skip(f"ggml-base shared library not built yet: {exc}")

    # 1. Bit-exact parity between tiled vectorized Q2_0 MSE and fallback loop
    rng = np.random.default_rng(7)
    sample_f32 = rng.standard_normal(128 * 64).astype(np.float32)
    b_tiled = quantize_q2_0_mse_numpy(sample_f32, tile_blocks=32)
    x = sample_f32.reshape(-1, 64)
    d16, q = _quantize_q2_0_tile_fallback(x, np.max(np.abs(x), axis=1))
    q4 = q.reshape(-1, 16, 4)
    pqs = (q4[:, :, 0] | (q4[:, :, 1] << 2) | (q4[:, :, 2] << 4) | (q4[:, :, 3] << 6)).astype(np.uint8)
    bl = np.empty(x.shape[0], dtype=_Q2_0_BLOCK_DTYPE)
    bl["d"] = d16
    bl["qs"] = pqs
    assert b_tiled == bl.tobytes()

    # 2. Multi-shard GGUF (6 layers across 2 shards, alignment=64) -> opt2a with protect_edges=True
    s1 = tmp_path / "toy-00001-of-00002.gguf"
    s2 = tmp_path / "toy-00002-of-00002.gguf"
    refs1 = _write_synthetic_moe_gguf(s1, [0, 1, 2], n_experts=2, alignment=64, seed=11)
    refs2 = _write_synthetic_moe_gguf(s2, [3, 4, 5], n_experts=2, alignment=64, seed=22)
    refs = {**refs1, **refs2}

    shards = discover_gguf_shards(s1, auto_shards=True)
    assert shards == [s1, s2]
    _, moe_all, n_l_raw, n_e = parse_gguf_moe_tensors_multi(shards, codec=codec)
    assert n_l_raw == 6 and n_e == 2 and len(moe_all) == 18

    out_aexp = tmp_path / "toy-opt2a.aexp"
    pack_aexp(s1, out_aexp, mode="opt2a", protect_edges=True, workers=2, chunk_experts=2)
    assert out_aexp.is_file()

    # 3. Verify AexpHeader, deterministic non-zero fingerprint, edge protection, and Q2_0 round-trip quality
    raw = out_aexp.read_bytes()
    hdr = struct.unpack(AEXP_HEADER_FMT, raw[:64])
    magic, version, flags_off, n_layers, n_experts, fp, dir_off, data_off, _ = hdr
    assert magic == AEXP_MAGIC
    assert version == 1
    assert (flags_off & 0xFFFF) == 1
    assert n_layers == 6 and n_experts == 2
    assert fp != 0
    assert dir_off == 64
    assert data_off % 4096 == 0 and data_off >= dir_off + n_layers * n_experts * 48

    for l in range(6):
        is_edge = l in (0, 1, 4, 5)
        expected_type = GGML_TYPE_Q4_0 if is_edge else GGML_TYPE_Q2_0
        for e in range(2):
            idx = l * n_experts + e
            ent = struct.unpack(AEXP_ENTRY_FMT, raw[dir_off + idx * 48 : dir_off + (idx + 1) * 48])
            f_off, span_4k, g_off, g_len, u_off, u_len, d_off, d_len, gt, ut, dt, _, _ = ent
            assert f_off % 4096 == 0 and span_4k % 4096 == 0
            assert (gt, ut, dt) == (expected_type, expected_type, expected_type)
            if not is_edge:
                g_slice = raw[f_off + g_off : f_off + g_off + g_len]
                rec = codec.dequantize(g_slice, GGML_TYPE_Q2_0, 64 * 4)
                orig = refs[(l, "gate", e)]
                cos = float(np.dot(orig, rec) / (np.linalg.norm(orig) * np.linalg.norm(rec) + 1e-12))
                assert cos > 0.85, f"Low Q2_0 round-trip cosine on L{l} e={e}: {cos}"
