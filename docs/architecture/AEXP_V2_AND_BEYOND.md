# `.aexp v2` Container Architecture & `v0.20` Next-Gen Roadmap

> **Scope:** Authoritative technical specification for the Tendou Launcher `v0.19.0` `.aexp v2` expert container format, Dual-Pool Tier-0 VRAM arena, native Linux `io_uring` + coalesced NVMe streaming, Atlas-driven per-expert mixed-precision quantization (`IQ2_XS` / `Q2_0`), and the `v0.20` Blackwell (`sm_120a`) roadmap.

---

## 1. `.aexp v2` Binary Layout Contract

`.aexp v2` preserves the exact 64-byte `AexpHeader` and 48-byte `AexpEntry` struct sizes of `v1` for zero-friction backward compatibility (`DirectExpertArena` accepts both `version == 1` and `version == 2`), while introducing 256-byte internal projection alignment, per-expert hot hints, and heterogeneous per-expert quantization metadata.

### 1.1 `AexpHeader` (64 Bytes, Little-Endian `<8sIIIIQQQ16s`)

| Offset | Size | Field | Description |
|-------:|-----:|-------|-------------|
| `0x00` | 8 | `magic[8]` | Constant `"AEXP0001"` |
| `0x08` | 4 | `version` | `1` (legacy 64B internal align) or `2` (256B internal align + mixed-prec metadata) |
| `0x0C` | 4 | `flags_and_off` | `(flags & 0xFFFFu) \| ((layer_offset & 0xFFFFu) << 16)` |
| `0x10` | 4 | `n_layers` | Packed MoE layer count (`1..128`) |
| `0x14` | 4 | `n_experts` | Experts per layer (`1..512`) |
| `0x18` | 8 | `fingerprint` | Non-zero 64-bit SHA-256 prefix over `(n_layers, n_experts, tensor names/dims/types)` |
| `0x20` | 8 | `dir_offset` | Directory start byte offset (`64`) |
| `0x28` | 8 | `data_offset` | 4 KiB-aligned payload start (`align_up(64 + n_layers * n_experts * 48, 4096)`) |
| `0x30` | 16 | `reserved[16]` | Zero-filled for future extensions |

**Header Flag Bits (`flags = flags_and_off & 0xFFFFu`):**

| Bit | Constant | Meaning |
|----:|----------|---------|
| `0` | `AEXP_FLAG_OPT2A = (1u << 0)` | Legacy uniform `opt2a` / `mtp-q2` Q2_0 container |
| `1` | `AEXP_FLAG_REORDERED = (1u << 1)` | On-disk expert payloads ordered per layer by `.atlas_usage` EMA heat + co-activation clustering (logical `(l, e)` directory index is unchanged) |
| `2` | `AEXP_FLAG_ALIGN_256 = (1u << 2)` | All internal slices satisfy 256-byte alignment (`gate_off == 0`, `up_off == align_256(gate_len)`, `down_off == align_256(up_off + up_len)`), enabling **single-copy H2D DMA** directly into CUDA Tier-0 VRAM slabs |
| `3` | `AEXP_FLAG_MIXED_PREC = (1u << 3)` | Mixed GGML types exist across or within layers (`atlas-mixed` or heterogeneous `v2`) |

### 1.2 `AexpEntry` (48 Bytes, Little-Endian `<QIIIIIIIHHHHI`)

Indexed logically by `idx = l_idx * n_experts + expert_id`:

| Offset | Size | Field | Description |
|-------:|-----:|-------|-------------|
| `0x00` | 8 | `file_offset` | 4 KiB-aligned byte offset in `.aexp` (`file_offset >= data_offset`) |
| `0x08` | 4 | `span_4k` | 4 KiB-aligned **byte** length of the on-disk record (`span_4k % 4096 == 0`) |
| `0x0C` | 4 | `gate_off` | Always `0` |
| `0x10` | 4 | `gate_len` | Raw byte length of `gate_proj` |
| `0x14` | 4 | `up_off` | `align_up(gate_len, 256)` in `v2` (`64` in `v1`) |
| `0x18` | 4 | `up_len` | Raw byte length of `up_proj` |
| `0x1C` | 4 | `down_off` | `align_up(up_off + up_len, 256)` in `v2` (`64` in `v1`) |
| `0x20` | 4 | `down_len` | Raw byte length of `down_proj` |
| `0x24` | 2 | `gate_type` | `enum ggml_type` for `gate_proj` |
| `0x26` | 2 | `up_type` | `enum ggml_type` for `up_proj` |
| `0x28` | 2 | `down_type` | `enum ggml_type` for `down_proj` |
| `0x2A` | 2 | `reserved_u16` | Bit `0`: `AEXP_ENTRY_HOT = (1u << 0)` marks Atlas hot experts for Tier-0 VRAM priority |
| `0x2C` | 4 | `reserved_u32` | Reserved (`0`) |

**Payload Invariant (`AEXP_FLAG_ALIGN_256`):**
```text
[ gate_proj (off=0) | pad->256B | up_proj (off%256==0) | pad->256B | down_proj (off%256==0) | zero-pad->4 KiB ]
  total_256 = align_up(down_off + down_len, 256) <= span_4k
```
Because CUDA Tier-0 VRAM slabs require 256-byte base alignment for coalesced global loads (`ld.global.v4`), matching the on-disk/RAM layout to 256B turns every Tier-0 VRAM promotion and Co-Exec staging transfer from **3 separate `cuMemcpyHtoDAsync` calls** into **1 contiguous DMA copy** (with automatic 3-copy fallback for `v1` files).

---

## 2. Dual-Pool Tier-0 VRAM Slab Arena & Per-Slot Mixed Precision

### 2.1 Eliminating Single-Stride VRAM Waste
In `v1`, `UnifiedTieredExpertCache` allocated every Tier-0 VRAM slot at `max_slot_stride`. On heterogeneous models (`Qwen3.6-35B-A3B` mixing `Q6_K`/`IQ4_XS` edge layers with 2-bit interior layers, or `atlas-mixed` mixing hot `IQ4_XS`/`IQ3_XXS` experts with cold `IQ2_XS` experts), uniform max-stride slots wasted **20%–55.2% of Tier-0 VRAM** on padding.

`v0.19.0` introduces a **Dual-Pool Tier-0 VRAM Slab Arena**:
- **`pool[0]` (Small Slab Pool):** `stride = align_256(median_expert_size)` — houses cold/warm 2-bit experts at near-zero padding overhead.
- **`pool[1]` (Large Slab Pool):** `stride = align_256(max_expert_size)` — houses hot/edge full-precision experts (`AEXP_ENTRY_HOT`).
- Automatically collapses to a single pool when `small_stride >= 0.85 * large_stride`.
- Tier-0 VRAM budget is partitioned across `pool[0]` and `pool[1]` proportionally to the container's expert size distribution.

### 2.2 LUT Encoding & Per-Slot Dispatch (`AtlasVramSlotMeta`)
- `d_vram_lut[l][e]` encodes `-1` for a miss or `(pool_id << 24) | slot_idx` (always non-negative, preserving CPU `g_atlas_gpu_slot_lut >= 0` compatibility). All GPU kernels unpack `pool_id = (packed >> 24) & 1` and `slot_idx = packed & 0x00FFFFFF`.
- Alongside `d_vram_lut`, the runtime maintains `d_slot_meta[2]` (plus `d_scratch_meta[16]` for Co-Exec scratch slots) holding `AtlasVramSlotMeta { gate_off, up_off, down_off, gate_type, up_type, down_type }`, uploaded asynchronously on `sync_stream`.
- **Zero Warp Divergence:** Each CUDA thread block (`blockIdx.y`) evaluates a single expert, so reading `slot_meta` and dispatching `vec_dot_*_q8_1` on `slot_meta.{gate,up,down}_type` executes uniformly across every warp in the block.
- **CPU Compatibility (`ggml-cpu.c`):** `atlas_resolve_expert_aexp()` generalizes `type_compat` to permit any expert quant `t` whose CPU `vec_dot_type` matches `src0->type` (`Q8_K` <-> `Q8_K` for `IQ2_XS` inside `IQ4_XS`/`IQ3_XXS`/`IQ3_S`/`Q4_K`/`Q6_K` layers; `Q2_0` allowed on both `Q8_K` and `Q8_0` sources), preserving `1x4` / `x4` SIMD dispatch on `eff_type`.

---

## 3. `DirectExpertArena`: Native `io_uring`, Coalescing & Bounded Pinned Staging

### 3.1 Native Linux `io_uring` with `ntfs3` Safety
- On Linux, `DirectExpertArena` drives NVMe reads directly via `io_uring` (ring depth 64–128) instead of 8 blocking `::pread()` threads:
  - Attempts `IORING_SETUP_SQPOLL` with automatic fallback to standard `io_uring`.
  - Registers a **32–64 MiB fixed bounce buffer pool** (`IORING_REGISTER_BUFFERS`, e.g., 8–16 × 4 MiB chunks), falling back cleanly to unregistered `io_uring_prep_read` if `RLIMIT_MEMLOCK` rejects registration, and to `pread` if `io_uring_queue_init` fails.
  - **`ntfs3` `O_DIRECT` Resilience:** If `O_DIRECT` + `io_uring` returns `-EINVAL` on kernel `ntfs3` mounts, the arena automatically clears `O_DIRECT` on the file descriptor and retries via buffered `io_uring` without aborting initialization.

### 3.2 Contiguous-Run Coalescing
- Because `atlas-mixed` automatically enables `AEXP_FLAG_REORDERED` (placing hottest and co-activated experts adjacent on disk), `hydrate_from_atlas()` and multi-miss batch fetches sort pending reads by `file_offset` and merge adjacent or near-adjacent (`gap <= 64 KiB`) spans up to **4 MiB** into a single `IORING_OP_READ_FIXED` submission, then scatter each expert into its target SLRU RAM slot.
- Exposes `io_uring_reads()` and `coalesced_reads()` telemetry counters.

### 3.3 Bounded CUDA-Pinned Staging (`cudaHostRegister`)
- To prevent desktop OOM on 16 GiB laptops while eliminating intermediate CPU `memcpy` bounces on hot promotions and Co-Exec misses, `atlas-engine.cpp` wires `register_pinned_range_cb` / `unregister_pinned_range_cb` into `DirectExpertArena`.
- The pinned range is strictly capped at `min(10% MemAvailable, 1024 MiB Linux / 512 MiB Windows)`.
- Whenever a resident expert pointer lies inside the registered pinned window, both Tier-0 VRAM promotion and Co-Exec `stage_miss_async` issue direct H2D DMA from the SLRU slot without staging bounce copies.

---

## 4. Atlas Mixed-Precision Packing & `IQ2_XS` (`scripts/pack_aexp.py`)

### 4.1 Exploiting Zipf Expert Skew
Production `.atlas_usage` telemetry shows extreme expert concentration: on `Qwen3.8-38B`, the top 10% of experts account for **68.6%** of activations and top 20% for **87.2%** (on `Qwen3.6-35B`, top 10% = **89.6%**, top 20% = **99.1%**). Uniform `opt2a` `Q2_0` destroys quality on the heavily visited hot tail and sensitive `down_proj` matrices to save space on rarely touched cold experts.

`--mode atlas-mixed` (`--format v2`) replaces uniform `Q2_0` with tiered per-expert mixed precision:

| Expert Tier | Selection Criterion | `gate_proj` / `up_proj` | `down_proj` (`--protect-down warm`) | `AEXP_ENTRY_HOT` |
|-------------|---------------------|-------------------------|-------------------------------------|------------------|
| **Edge Layers** | `L0, L1, L-2, L-1` (`--protect-edges`) | Original verbatim | Original verbatim | Set on top `hot_ratio` |
| **Hot** | Top `--hot-ratio` (default `0.18`) per layer | Original verbatim | Original verbatim | `1` |
| **Warm** | Next experts up to `max(2 * hot_ratio, 0.35)` | Cold (`IQ2_XS` / `Q2_0`) | **Original verbatim** | `0` |
| **Cold** | Remaining tail experts | Cold (`IQ2_XS` / `Q2_0`) | Cold (`IQ2_XS` / `Q2_0`) | `0` |

### 4.2 Official `GgmlQuantizer` (`IQ2_XS`) & CPU `vec_dot_type` Safety
- `GgmlQuantizer` binds `ggml_quantize_init`, `ggml_quantize_requires_imatrix`, `ggml_quantize_chunk`, and `ggml_row_size` from `libggml-base.so` / `ggml-base.dll` via `ctypes`.
- **Thread-Safety:** `ggml_quantize_init(GGML_TYPE_IQ2_XS)` is called **once on the main thread** prior to launching `ThreadPoolExecutor` workers; `ctypes` releases the GIL inside `ggml_quantize_chunk`, scaling across all CPU threads.
- **Imatrix Handling:** `ggml_quantize_chunk(GGML_TYPE_IQ2_XS)` asserts `imatrix != NULL`. When `--imatrix <path>` (GGUF or legacy `.dat`) is provided, per-tensor/per-expert importance weights are passed directly; when omitted, `GgmlQuantizer` supplies positive unit weights `ones(ne0)` so GGML's internal `sqrt(sigma2 + x^2)` outlier weighting still yields **~0.95+ cosine similarity** at **2.31 bpw** (vs ~0.91–0.92 for uniform `Q2_0` at 2.25 bpw).
- **100% CPU `vec_dot_type` Preservation:**
  - `Q8_K`-dot sources (`IQ4_XS=23`, `IQ3_XXS=18`, `IQ3_S=21`, `Q4_K=12`, `Q6_K=14`, etc.) quantize cold tensors to **`IQ2_XS` (`17`)**.
  - `Q8_0`-dot sources (`IQ4_NL=20`, `Q4_0=2`, `MXFP4=39`, `NVFP4=40`) automatically quantize cold tensors to **`Q2_0` (`42`)** rather than `IQ2_XS`, guaranteeing every expert passes CPU `type_compat` without activation re-quantization.

### 4.3 Asset Auto-Selection (`src/atlas/ui_config.py`)
`resolve_v17_assets_for_model()` prefers `*-v2.aexp` on disk (`Qwen3.6-35B-A3B-v2.aexp`, `Qwen3.8-Flash-Next-v2.aexp`, or sibling `<stem>-v2.aexp`) for `balanced_hyper`, `max_velocity`, and `overdrive_max`, falling back cleanly to `*-opt2a.aexp` (`v1`) when `v2` is absent, while `lossless_turbo` and `long_context` preserve `*-lossless.aexp` (or `None`).

### 4.4 Production Speed-First `fast-v2` Containers & Kubuntu RTX 5060 Verification
While `--mode atlas-mixed` prioritizes hot-expert quality (`IQ2_XS` + verbatim `IQ3_XXS`/`IQ4_XS`), production speed-first packaging (**`fast-v2`**: `--format v2 --mode opt2a --reorder-atlas`, plus `--no-protect-edges` on `38B`) pairs `AEXP_FLAG_ALIGN_256 | AEXP_FLAG_REORDERED` (100% 1-copy H2D DMA + coalesced startup `io_uring` hydration + freed bounce buffers after load) with uniform compact `Q2_0` slots and AVX2 VNNI `_ntok` kernels (`ggml-cpu.c`), avoiding `IQ4_XS`/`IQ3_XXS` slot bloat.

- **Verified On-Disk Containers:** `Qwen3.6-35B-A3B-v2.aexp` (`9.4 GiB`, `9860` slots) and `Qwen3.8-Flash-Next-v2.aexp` (`32.08 GiB` / `33G`, `6463` RAM slots, `stride=1511424 B`).
- **Native & Unit Suite:** `atlas-native-tests` Gates 1–71 **PASS (`SKIP=0`)**, `atlas-partition-tests` **PASS**, `pytest tests/unit tests/integration/test_openai_server.py` **`166 passed, 4 skipped`**.
- **10-Arm Kubuntu RTX 5060 H2H (`docs/json/benchmark_v19_0_kubuntu.json`, `ctx=65536, t=8`):**
  - `36B balanced_hyper`: `v0.19.0 fast-v2` reaches `41.52 dec TPS` (`wall=7.24s, ttft=2444.4ms`, `T0=3099` vs `v0.18.0` `43.99`, `wall=7.33s, ttft=2807.7ms`) and **`40.93` `tool_json`** (**+4.3%** vs `39.24`), `972/0` 1-copy H2D.
  - `36B overdrive_max`: `v0.19.0 fast-v2` reaches `79.93 / 89.27 eff` (`T0=1577` vs `v0.18.0` `81.35 / 91.11`, `v0.19.0 v1` `66.83 / 73.81`) and **`76.29 / 85.67 eff` `tool_json`** (**+9.3% / +8.1%** vs `69.77 / 79.26`).
  - `38B overdrive_max`: `v0.19.0 fast-v2 cg=0` finishes `tool_json` cleanly (`16.54 / 17.29 eff, valid_json=True, wall=8.89s` vs `v0.18.0` `valid_json=False, wall=13.73s`), `long_cpp_1500` `1500/1500` (`21.06 / 22.21 eff, nvme=247.7MB, loop=False`), and **`fast-v2 cg=1`** hits **`14.91 / 15.42 eff`** (**+3.5% / +3.8%** vs `v0.18.0 cg=0` `14.40 / 14.86`).
  - **Studio E2E (`python -m atlas.server --port 8019`, no `--exe-path`):** Auto-selects `v0.19.0-stable` engine + `*-v2.aexp`; `36B overdrive_max` delivers **`74.48 dec / 82.50 eff TPS`** (`wall=4.58s`), `38B overdrive_max` delivers **`12.87 dec / 13.25 eff TPS`** (`wall=21.43s`), `0` zombies.

---

## 5. `v0.20` Next-Gen Roadmap (Blackwell `sm_120a` & Beyond)

### 5.1 Blackwell `sm_120a` Native `NVFP4` / `MXFP4` Tensor Core MoE Kernels
- **Native FP4 MMA (`BLACKWELL_MMA_AVAILABLE`):** Extend `atlas-moe-cache.cu` beyond scalar/dp4a `vec_dot_*_q8_1` to invoke Blackwell `sm_120a` native `NVFP4` (E2M1 + E4M3 micro-scales) and `MXFP4` Tensor Core MMA instructions directly from Tier-0 VRAM slabs.
- **Multi-Token Weight Reuse (`n_tokens >= 2`):** Refactor `atlas_moe_cached_gate_up_kernel` / `down_reduce` so batched MTP verification (`n = 2..4`), parallel requests, and Tier-0 prefill load each active expert's weights **once per tile** across multiple tokens instead of re-reading GDDR6 per `grid.z` token. Expected impact: **+20–40% GPU MoE compute speedup** on MTP/batch and **~30% lower TTFT** on Tier-0 prefill.
- **Fused SiLU + Activation Quantization:** Fuse `silu(gate) * up -> Q8_1 / FP4` inside the `gate_up` epilogue to eliminate the intermediate `interm_f32` global VRAM write + re-read round-trip before `down_reduce`.
- **CPU Parity:** Add AVX-512 `x4` kernels for `MXFP4`/`NVFP4` in `ggml-cpu.c` so CPU-offloaded misses match GPU format fidelity.

### 5.2 2-Stage `L+1 / L+2` PILOT Lookahead
- Current PILOT lookahead predicts only `L -> L+1` (~0.7 ms compute lead on 38B), which can still expose NVMe queue latency (`0.5–1.2 ms` for 4–6 cold experts) at the `ith == 0` synchronization barrier.
- **v0.20 2-Stage PILOT:**
  1. Keep **lightweight router gate weights permanently VRAM-resident** for exact `L+1` residual projection.
  2. Chain a second stage using the **`.atlas_usage` Markov co-activation transition table (`L+1 -> L+2` top-4)** to issue `io_uring` NVMe prefetches **2 full layers (~1.5–2.0 ms) early**, strictly gated by `prefetch_guard` + adaptive confidence floor to prevent SLRU RAM pollution.
  - Expected impact: **+10–18% TPS** on NVMe-bound 38B decode.

### 5.3 Explicitly Skipped Approaches (Low / Negative ROI)
- **LZ4 / Zstd Weight Compression:** Quantized 2–4 bit weights exhibit **7.7–7.95 bits/byte Shannon entropy**. General-purpose compression yields **<3–6% size reduction** while burning Ryzen 7 260 CPU cycles and adding decompression latency on the critical path (net negative TPS vs raw `io_uring`/`O_DIRECT`). *(Narrow future exception: sparse/pruned 1-bit/ternary `Q1_0` bitmasks or uncompressed FP16 scale sidecars only.)*
- **SVD / Low-Rank Delta-Experts:** Adding low-rank `U * V^T` residual matmuls introduces extra synchronization, kernel launches, and memory traffic that degrade `n_tokens = 1` memory-bound decode latency. Atlas per-expert mixed precision (`IQ4_XS`/`IQ3_XXS` on hot experts + protected `down_proj` + `IQ2_XS` on cold tail) strictly dominates SVD delta-experts in both quality-per-byte and runtime simplicity using native GGML quant types.
