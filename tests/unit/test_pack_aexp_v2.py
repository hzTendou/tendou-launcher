from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

from scripts.pack_aexp import (
    AEXP_ENTRY_FMT,
    AEXP_ENTRY_HOT,
    AEXP_FLAG_ALIGN_256,
    AEXP_FLAG_MIXED_PREC,
    AEXP_FLAG_OPT2A,
    AEXP_FLAG_REORDERED,
    AEXP_HEADER_FMT,
    AEXP_MAGIC,
    ATLU_HEADER_FMT,
    ATLU_MAGIC,
    ATLU_RECORD_FMT,
    ATLU_VERSION,
    GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_MXFP4,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GgmlCodec,
    GgmlQuantizer,
    _fnv1a_64,
    align_up,
    pack_aexp,
    resolve_cold_type,
)

ROOT = Path(__file__).resolve().parents[2]


def _wstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_moe_gguf_typed(
    path: Path,
    layer_types: Sequence[Tuple[int, int]],
    n_experts: int,
    ne0: int,
    ne1: int,
    quantizer: GgmlQuantizer,
    codec: GgmlCodec,
    alignment: int = 64,
    seed: int = 42,
) -> Dict[Tuple[int, str, int], np.ndarray]:
    """
    Creates a valid GGUF with 3D MoE expert tensors quantized via official ggml_quantize_chunk.
    Returns dequantized source float32 reference arrays keyed by (layer, kind, expert).
    """
    rng = np.random.default_rng(seed)
    n_elems = ne0 * ne1
    for _l, ttype in layer_types:
        quantizer.init_type(ttype)

    tensors: List[Tuple[str, Tuple[int, int, int], int, int]] = []
    blobs: List[bytes] = []
    src_dequant: Dict[Tuple[int, str, int], np.ndarray] = {}
    cur_off = 0

    for layer, ttype in layer_types:
        expected_eb = ne1 * quantizer.row_size(ttype, ne0)
        for kind in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{kind}_exps.weight"
            chunks: List[bytes] = []
            for e in range(n_experts):
                vals = (rng.standard_normal(n_elems).astype(np.float32)) * 0.25
                q_bytes = quantizer.quantize_chunk(vals, ttype, nrows=ne1, n_per_row=ne0)
                assert len(q_bytes) == expected_eb
                src_dequant[(layer, kind, e)] = codec.dequantize(q_bytes, ttype, n_elems)
                chunks.append(q_bytes)
            raw = b"".join(chunks)
            tensors.append((name, (ne0, ne1, n_experts), ttype, cur_off))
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
    for (_name, _dims, _tt, off), blob in zip(tensors, blobs):
        target = data_off + off
        if len(out) < target:
            out += b"\x00" * (target - len(out))
        out += blob
    path.write_bytes(bytes(out))
    return src_dequant


def _write_synthetic_atlas_usage(
    path: Path,
    n_layers: int,
    n_experts: int,
    heat_by_layer: Sequence[Sequence[float]],
    fingerprint: int = 0x123456789ABCDEF0,
    total_tokens: int = 4096,
    epoch: int = 7,
) -> None:
    """Writes a valid versioned ATLU .atlas_usage file with FNV-1a checksum."""
    buf = bytearray()
    buf += struct.pack(
        ATLU_HEADER_FMT,
        ATLU_MAGIC,
        ATLU_VERSION,
        fingerprint,
        n_layers,
        n_experts,
        total_tokens,
        epoch,
    )
    for l_idx in range(n_layers):
        heats = heat_by_layer[l_idx]
        assert len(heats) == n_experts
        for e in range(n_experts):
            heat = float(heats[e])
            cnt = int(round(heat * 1000.0))
            cooc_ids = (0, 0, 0, 0, 0, 0, 0, 0)
            cooc_cnts = (0, 0, 0, 0, 0, 0, 0, 0)
            buf += struct.pack(
                ATLU_RECORD_FMT,
                heat,
                cnt,
                epoch,
                cnt,
                0,
                0,
                0,
                *cooc_ids,
                *cooc_cnts,
            )
    csum = _fnv1a_64(bytes(buf))
    buf += struct.pack("<Q", csum)
    path.write_bytes(bytes(buf))


def _read_aexp(path: Path):
    raw = path.read_bytes()
    hdr = struct.unpack(AEXP_HEADER_FMT, raw[:64])
    magic, version, flags_off, n_layers, n_experts, fp, dir_off, data_off, _res = hdr
    flags = flags_off & 0xFFFF
    layer_offset = (flags_off >> 16) & 0xFFFF
    entries = []
    for idx in range(n_layers * n_experts):
        ent = struct.unpack(AEXP_ENTRY_FMT, raw[dir_off + idx * 48 : dir_off + (idx + 1) * 48])
        entries.append(ent)
    return raw, {
        "magic": magic,
        "version": version,
        "flags": flags,
        "layer_offset": layer_offset,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "fingerprint": fp,
        "dir_offset": dir_off,
        "data_offset": data_off,
    }, entries


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def test_pack_aexp_v2_atlas_mixed_iq2_xs_and_cli(tmp_path: Path) -> None:
    try:
        codec = GgmlCodec()
        quantizer = GgmlQuantizer(lib=codec._lib)
    except FileNotFoundError as exc:
        pytest.skip(f"ggml-base shared library not built yet: {exc}")

    n_layers = 6
    n_experts = 8
    ne0, ne1 = 256, 64

    # Mix IQ4_XS (even layers) and IQ3_XXS (odd layers) across the 6 layers
    layer_types = [(l, GGML_TYPE_IQ4_XS if (l % 2 == 0) else GGML_TYPE_IQ3_XXS) for l in range(n_layers)]
    gguf_path = tmp_path / "toy-6L-8E-iq4xs-iq3xxs.gguf"
    src_dequant = _write_synthetic_moe_gguf_typed(
        gguf_path,
        layer_types=layer_types,
        n_experts=n_experts,
        ne0=ne0,
        ne1=ne1,
        quantizer=quantizer,
        codec=codec,
        seed=101,
    )

    # Custom non-monotonic expert heat per layer:
    # hot (top 2 = 25%): experts 6, 3
    # warm (rank 2..3 = top 50%): experts 1, 7
    # cold (rank 4..7): experts 0, 2, 4, 5
    per_layer_heat = [0.02, 0.45, 0.03, 0.85, 0.01, 0.04, 0.99, 0.30]
    hot_expected = {6, 3}
    warm_only_expected = {1, 7}
    cold_expected = {0, 2, 4, 5}

    atlas_path = tmp_path / "toy.atlas_usage"
    _write_synthetic_atlas_usage(
        atlas_path,
        n_layers=n_layers,
        n_experts=n_experts,
        heat_by_layer=[per_layer_heat for _ in range(n_layers)],
    )

    out_v2 = tmp_path / "toy-v2.aexp"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "pack_aexp.py"),
        "--gguf",
        str(gguf_path),
        "--out",
        str(out_v2),
        "--format",
        "v2",
        "--mode",
        "atlas-mixed",
        "--atlas-usage",
        str(atlas_path),
        "--hot-ratio",
        "0.25",
        "--protect-down",
        "warm",
        "--cold-type",
        "iq2_xs",
        "--workers",
        "4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"pack_aexp CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_v2.is_file()
    assert "Expert tiers:" in proc.stdout
    assert "Per-type breakdown:" in proc.stdout
    assert "Sampled cosine quality" in proc.stdout

    raw, hdr, entries = _read_aexp(out_v2)
    assert hdr["magic"] == AEXP_MAGIC
    assert hdr["version"] == 2
    assert hdr["flags"] & AEXP_FLAG_ALIGN_256
    assert hdr["flags"] & AEXP_FLAG_MIXED_PREC
    assert hdr["flags"] & AEXP_FLAG_REORDERED
    assert hdr["n_layers"] == n_layers
    assert hdr["n_experts"] == n_experts
    assert hdr["dir_offset"] == 64
    assert hdr["data_offset"] % 4096 == 0

    iq2_cosines: List[float] = []
    for l_idx, src_type in layer_types:
        is_edge = l_idx in (0, 1, 4, 5)
        layer_file_offsets: Dict[int, int] = {}

        for e in range(n_experts):
            ent = entries[l_idx * n_experts + e]
            f_off, span_4k, g_off, g_len, u_off, u_len, d_off, d_len, gt, ut, dt, res_u16, res_u32 = ent
            layer_file_offsets[e] = f_off

            # Binary v2 alignment contract
            assert f_off % 4096 == 0
            assert span_4k > 0 and span_4k % 4096 == 0
            assert g_off == 0
            assert u_off == align_up(g_len, 256) and u_off % 256 == 0
            assert d_off == align_up(u_off + u_len, 256) and d_off % 256 == 0
            assert align_up(d_off + d_len, 256) <= span_4k
            assert res_u32 == 0

            # Hot bit set iff expert in hot_expected
            if e in hot_expected:
                assert (res_u16 & AEXP_ENTRY_HOT) == AEXP_ENTRY_HOT
            else:
                assert (res_u16 & AEXP_ENTRY_HOT) == 0

            # Per-tier mixed-precision assignment
            if is_edge or e in hot_expected:
                assert (gt, ut, dt) == (src_type, src_type, src_type)
            elif e in warm_only_expected:
                assert gt == GGML_TYPE_IQ2_XS
                assert ut == GGML_TYPE_IQ2_XS
                assert dt == src_type  # warm down_proj protected!
            else:
                assert e in cold_expected
                assert (gt, ut, dt) == (GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS)

            # Verify dequantized quality against source weights
            for kind, off, length, t_out in (
                ("gate", g_off, g_len, gt),
                ("up", u_off, u_len, ut),
                ("down", d_off, d_len, dt),
            ):
                blob = raw[f_off + off : f_off + off + length]
                rec = codec.dequantize(blob, t_out, ne0 * ne1)
                ref = src_dequant[(l_idx, kind, e)]
                cos = _cosine(ref, rec)
                if t_out == src_type:
                    assert cos > 0.999999, f"Verbatim tensor mismatch on L{l_idx} e={e} {kind}: {cos}"
                else:
                    assert t_out == GGML_TYPE_IQ2_XS
                    iq2_cosines.append(cos)
                    assert cos > 0.90, f"Low IQ2_XS cosine on L{l_idx} e={e} {kind}: {cos}"

        # Hottest expert (e=6) must be placed first on disk in each layer
        assert layer_file_offsets[6] < layer_file_offsets[3] < layer_file_offsets[1] < layer_file_offsets[0]

    assert len(iq2_cosines) > 0
    assert min(iq2_cosines) > 0.90


def test_pack_aexp_v2_q8_0_compat_fallback_and_imatrix(tmp_path: Path) -> None:
    try:
        codec = GgmlCodec()
        quantizer = GgmlQuantizer(lib=codec._lib)
    except FileNotFoundError as exc:
        pytest.skip(f"ggml-base shared library not built yet: {exc}")

    # Direct unit check of CPU vec_dot_type compatibility mapping
    assert resolve_cold_type(GGML_TYPE_IQ4_NL, "iq2_xs", 256) == GGML_TYPE_Q2_0
    assert resolve_cold_type(GGML_TYPE_Q4_0, "iq2_xs", 256) == GGML_TYPE_Q2_0
    assert resolve_cold_type(GGML_TYPE_MXFP4, "iq2_xs", 256) == GGML_TYPE_Q2_0
    assert resolve_cold_type(GGML_TYPE_IQ4_XS, "iq2_xs", 256) == GGML_TYPE_IQ2_XS
    assert resolve_cold_type(GGML_TYPE_IQ3_XXS, "iq2_xs", 256) == GGML_TYPE_IQ2_XS
    assert resolve_cold_type(GGML_TYPE_IQ4_XS, "q2_0", 256) == GGML_TYPE_Q2_0

    # End-to-end check: Q8_0-dot source (IQ4_NL) with --cold-type iq2_xs MUST emit Q2_0 (42), never IQ2_XS (17)
    gguf_q80 = tmp_path / "toy-iq4nl.gguf"
    _write_synthetic_moe_gguf_typed(
        gguf_q80,
        layer_types=[(l, GGML_TYPE_IQ4_NL) for l in range(6)],
        n_experts=4,
        ne0=256,
        ne1=32,
        quantizer=quantizer,
        codec=codec,
        seed=55,
    )
    out_q80 = tmp_path / "toy-iq4nl-v2.aexp"
    # Pass a missing --atlas-usage path to verify graceful fallback without crashing
    stats = pack_aexp(
        gguf_q80,
        out_q80,
        mode="atlas-mixed",
        fmt="v2",
        atlas_usage=tmp_path / "does-not-exist.atlas_usage",
        hot_ratio=0.25,
        protect_down="warm",
        cold_type="iq2_xs",
        workers=2,
    )
    assert stats["version"] == 2
    _raw, hdr, entries = _read_aexp(out_q80)
    assert hdr["flags"] & AEXP_FLAG_ALIGN_256
    assert hdr["flags"] & AEXP_FLAG_MIXED_PREC
    assert (hdr["flags"] & AEXP_FLAG_REORDERED) == 0

    for l_idx in range(6):
        is_edge = l_idx in (0, 1, 4, 5)
        for e in range(4):
            ent = entries[l_idx * 4 + e]
            gt, ut, dt = ent[8], ent[9], ent[10]
            assert GGML_TYPE_IQ2_XS not in (gt, ut, dt)
            if is_edge or e == 0:
                assert (gt, ut, dt) == (GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL)
            else:
                assert gt == GGML_TYPE_Q2_0 and ut == GGML_TYPE_Q2_0


def test_pack_aexp_v1_backward_compat_and_explicit_v2_legacy_modes(tmp_path: Path) -> None:
    try:
        codec = GgmlCodec()
        quantizer = GgmlQuantizer(lib=codec._lib)
    except FileNotFoundError as exc:
        pytest.skip(f"ggml-base shared library not built yet: {exc}")

    gguf_path = tmp_path / "toy-compat.gguf"
    _write_synthetic_moe_gguf_typed(
        gguf_path,
        layer_types=[(l, GGML_TYPE_IQ4_XS) for l in range(6)],
        n_experts=2,
        ne0=256,
        ne1=32,
        quantizer=quantizer,
        codec=codec,
        seed=77,
    )

    # 1. Legacy v1 lossless
    out_v1_lossless = tmp_path / "v1-lossless.aexp"
    pack_aexp(gguf_path, out_v1_lossless, mode="lossless", workers=2)
    _, hdr_v1l, ent_v1l = _read_aexp(out_v1_lossless)
    assert hdr_v1l["version"] == 1
    assert hdr_v1l["flags"] == 0
    for ent in ent_v1l:
        assert ent[2] == 0
        assert ent[4] == align_up(ent[3], 64)
        assert ent[6] == align_up(ent[4] + ent[5], 64)

    # 2. Legacy v1 opt2a
    out_v1_opt2a = tmp_path / "v1-opt2a.aexp"
    pack_aexp(gguf_path, out_v1_opt2a, mode="opt2a", protect_edges=True, workers=2)
    _, hdr_v1o, ent_v1o = _read_aexp(out_v1_opt2a)
    assert hdr_v1o["version"] == 1
    assert hdr_v1o["flags"] == AEXP_FLAG_OPT2A
    assert (ent_v1o[0][8], ent_v1o[4][8]) == (GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0)

    # 3. Explicit --format v2 with lossless & opt2a
    out_v2_lossless = tmp_path / "v2-lossless.aexp"
    pack_aexp(gguf_path, out_v2_lossless, mode="lossless", fmt="v2", workers=2)
    _, hdr_v2l, ent_v2l = _read_aexp(out_v2_lossless)
    assert hdr_v2l["version"] == 2
    assert hdr_v2l["flags"] == AEXP_FLAG_ALIGN_256
    for ent in ent_v2l:
        assert ent[2] == 0 and ent[4] % 256 == 0 and ent[6] % 256 == 0

    out_v2_opt2a = tmp_path / "v2-opt2a.aexp"
    pack_aexp(gguf_path, out_v2_opt2a, mode="opt2a", fmt="v2", protect_edges=True, workers=2)
    _, hdr_v2o, ent_v2o = _read_aexp(out_v2_opt2a)
    assert hdr_v2o["version"] == 2
    assert hdr_v2o["flags"] & AEXP_FLAG_OPT2A
    assert hdr_v2o["flags"] & AEXP_FLAG_ALIGN_256
    assert hdr_v2o["flags"] & AEXP_FLAG_MIXED_PREC
    for ent in ent_v2o:
        assert ent[2] == 0 and ent[4] % 256 == 0 and ent[6] % 256 == 0


def test_pack_aexp_v2_with_legacy_imatrix(tmp_path: Path) -> None:
    try:
        codec = GgmlCodec()
        quantizer = GgmlQuantizer(lib=codec._lib)
    except FileNotFoundError as exc:
        pytest.skip(f"ggml-base shared library not built yet: {exc}")

    ne0, ne1 = 256, 32
    gguf_path = tmp_path / "toy-im.gguf"
    _write_synthetic_moe_gguf_typed(
        gguf_path,
        layer_types=[(l, GGML_TYPE_IQ4_XS) for l in range(6)],
        n_experts=4,
        ne0=ne0,
        ne1=ne1,
        quantizer=quantizer,
        codec=codec,
        seed=99,
    )

    # Write a minimal legacy .dat imatrix covering layer 2 gate weights
    im_path = tmp_path / "toy.imatrix"
    im_name = b"blk.2.ffn_gate_exps.weight"
    im_vals = np.linspace(1.0, 4.0, ne0, dtype=np.float32) * 10.0
    im_buf = bytearray()
    im_buf += struct.pack("<i", 1)  # n_entries
    im_buf += struct.pack("<i", len(im_name)) + im_name
    im_buf += struct.pack("<ii", 10, ne0)  # ncall=10, nval=ne0
    im_buf += im_vals.tobytes()
    im_path.write_bytes(bytes(im_buf))

    out_im = tmp_path / "toy-im-v2.aexp"
    stats = pack_aexp(
        gguf_path,
        out_im,
        mode="atlas-mixed",
        fmt="v2",
        hot_ratio=0.25,
        protect_down="warm",
        cold_type="iq2_xs",
        imatrix=im_path,
        workers=2,
    )
    assert stats["version"] == 2
    assert GGML_TYPE_IQ2_XS in stats["cosine_samples"]
    assert min(stats["cosine_samples"][GGML_TYPE_IQ2_XS]) > 0.90


def test_ui_config_resolve_v17_assets_prefers_v2_aexp_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    import src.atlas.ui_config as ui_cfg

    monkeypatch.setattr(ui_cfg, "REPO_ROOT", tmp_path)

    # Create v1 opt2a and lossless files under synthetic repo root
    d38 = tmp_path / "models" / "qwen3.8-gsq-rco-iq3_xxs"
    d36 = tmp_path / "models" / "qwen3.6-35b-a3b"
    d38.mkdir(parents=True)
    d36.mkdir(parents=True)
    (d38 / "Qwen3.8-Flash-Next-opt2a.aexp").write_bytes(b"v1")
    (d38 / "Qwen3.8-Flash-Next-lossless.aexp").write_bytes(b"lossless")
    (d36 / "Qwen3.6-35B-A3B-opt2a.aexp").write_bytes(b"v1")

    m38 = str(d38 / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS.gguf")
    m36 = str(d36 / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")

    # 1. Without *-v2.aexp on disk -> fallback cleanly to *-opt2a.aexp; lossless/long_context stay lossless/None
    for prof in ("balanced_hyper", "max_velocity", "overdrive_max"):
        assert ui_cfg.resolve_v17_assets_for_model(m38, prof)["aexp_path"] == (
            "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-opt2a.aexp"
        )
        assert ui_cfg.resolve_v17_assets_for_model(m36, prof)["aexp_path"] == (
            "models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-opt2a.aexp"
        )
    for prof in ("lossless_turbo", "long_context"):
        assert ui_cfg.resolve_v17_assets_for_model(m38, prof)["aexp_path"] == (
            "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-lossless.aexp"
        )
        assert ui_cfg.resolve_v17_assets_for_model(m36, prof)["aexp_path"] is None

    # 2. With *-v2.aexp on disk -> fast profiles prefer *-v2.aexp, lossless/long_context unchanged
    (d38 / "Qwen3.8-Flash-Next-v2.aexp").write_bytes(b"v2")
    (d36 / "Qwen3.6-35B-A3B-v2.aexp").write_bytes(b"v2")
    for prof in ("balanced_hyper", "max_velocity", "overdrive_max"):
        assert ui_cfg.resolve_v17_assets_for_model(m38, prof)["aexp_path"] == (
            "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-v2.aexp"
        )
        assert ui_cfg.resolve_v17_assets_for_model(m36, prof)["aexp_path"] == (
            "models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-v2.aexp"
        )
    for prof in ("lossless_turbo", "long_context"):
        assert ui_cfg.resolve_v17_assets_for_model(m38, prof)["aexp_path"] == (
            "models/qwen3.8-gsq-rco-iq3_xxs/Qwen3.8-Flash-Next-lossless.aexp"
        )
        assert ui_cfg.resolve_v17_assets_for_model(m36, prof)["aexp_path"] is None

    # 3. Generic sibling <stem>-v2.aexp discovery (with shard suffix stripping)
    dgen = tmp_path / "models" / "custom-moe"
    dgen.mkdir(parents=True)
    mgen = dgen / "CustomMoE-40B-00001-of-00002.gguf"
    mgen.write_bytes(b"")
    (dgen / "CustomMoE-40B-opt2a.aexp").write_bytes(b"v1")
    assert ui_cfg.resolve_v17_assets_for_model(str(mgen), "balanced_hyper")["aexp_path"] == (
        "models/custom-moe/CustomMoE-40B-opt2a.aexp"
    )
    (dgen / "CustomMoE-40B-v2.aexp").write_bytes(b"v2")
    assert ui_cfg.resolve_v17_assets_for_model(str(mgen), "balanced_hyper")["aexp_path"] == (
        "models/custom-moe/CustomMoE-40B-v2.aexp"
    )
    assert ui_cfg.resolve_v17_assets_for_model(str(mgen), "lossless_turbo")["aexp_path"] is None

