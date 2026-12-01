# DeepSeek-V4.1-Flash-1017 Phase 4 Integration & Optimization Plan

**Target Hardware Baseline:** AMD Ryzen 7 260 (8C/16T, Zen 4 AVX-512 VNNI, DDR5-5600), 16 GiB System RAM (~15.29 GiB usable), NVIDIA RTX 5060 Laptop GPU (8151 MiB GDDR6), NVMe SSD (Windows DirectStorage/Overlapped & Linux `io_uring`/`O_DIRECT`).

**Scope:** Architecture specification, local `llama.cpp` baseline audit, upstream integration roadmap, Tendou `EngramLruCache` design, runtime/CUDA/Python/UI workstreams, and Gate 62 + live verification protocol for **DeepSeek-V4.1-Flash-1017**.

---

## 1. Architecture Specification: DeepSeek-V4.1-Flash-1017

| Component / Parameter | Specification | Notes |
|---|---|---|
| **Total Parameters** | **~750–763B** | ~552B MoE backbone + ~196B Engram conditional memory + vision encoder |
| **Asymmetric Active Params** | **~8B prefill / ~16B decode** | Prefill & decode paths activate asymmetric sparse capacity |
| **Layer Topology** | **40 layers** (20 causal encoder + 20 decoder) + **embedded MTP (`nextn`)** | `blk.0..39` trunk + `nextn` speculative head |
| **Routed / Shared Experts** | **384 routed experts/layer (Top-6)** + **shared experts (`shexp`)** | Hash-routed early layers (`il < dsv4_hash_layer_count`) via `ffn_gate_tid2eid` |
| **MoE Gating Function** | **`sqrtsoftplus`** (`LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS`) | `probs = sqrt(softplus(logits))` with F32 matmul precision |
| **Engram Conditional Memory** | **~196B total (`2 × 384M` rows at Layers 1 & 14)** | 2–4-gram deterministic token hash lookup + learned gating |
| **Hyper-Connections (mHC)** | **Manifold-Constrained Hyper-Connections (`hc_mult = 4`)** | Birkhoff polytope doubly-stochastic Sinkhorn mixing (`dsv4_hc_sinkhorn_iters`, `dsv4_hc_eps`) |
| **Sparse Attention (DSA / QSA)** | **Compression ratios `0`, `4` (`DSV4_CSA_RATIO`), `128` (`DSV4_HCA_RATIO`)** | Paired with learned token indexer (`indexer_top_k`) |
| **Native Context Length** | **1M tokens** | Enabled by DSA/QSA hierarchical/compressed KV states |

---

## 2. Local Baseline Audit

The local `llama.cpp` tree already contains core DeepSeek-V4 graph and tensor primitives, while Tendou's `src/atlas/` runtime layer currently has zero `deepseek4` or `engram` wiring:

### 2.1 Verified Local `llama.cpp` Support
- **Architecture registration:** `LLM_ARCH_DEEPSEEK4` (`"deepseek4"`) in [`llama-arch.h`](../../llama.cpp/src/llama-arch.h#L87) and [`llama-arch.cpp`](../../llama.cpp/src/llama-arch.cpp#L82).
- **Hparams & gating validation** ([`deepseek4.cpp`](../../llama.cpp/src/models/deepseek4.cpp#L19-L80)):
  - `dsv4_hc_mult` (`L48`), `dsv4_hc_sinkhorn_iters` (`L49`), `dsv4_hc_eps` (`L50`), `dsv4_hash_layer_count` (`L51`), `indexer_top_k` (`L43`, used at `L672`), `dsv4_compress_ratios` (`L55-L61`), and strict `LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS` check (`L63-L66`).
- **Tensor loading & hash routing** ([`deepseek4.cpp`](../../llama.cpp/src/models/deepseek4.cpp#L82-L183)):
  - Loads `ffn_gate_tid2eid` for `i < hparams.dsv4_hash_layer_count` (`L157-L159`) and `ffn_exp_probs_b` for learned-router layers (`L160`), plus `ffn_exp_probs_b_vl` (`L163`) for vision tokens.
  - Graph construction at `L1290-L1293` performs deterministic token lookup `selected_experts = ggml_get_rows(ctx0, layer.ffn_gate_tid2eid, res->t_inp_tokens)` for `il < dsv4_hash_layer_count` and passes `selected_experts` to `build_moe_ffn` (`L1295-L1311`).
- **DSA/QSA compression & grouped output projection** ([`deepseek4.cpp`](../../llama.cpp/src/models/deepseek4.cpp#L132-L154), `L266-L267`, `L1210-L1218`):
  - Enforces compression ratios `0`, `4` (`DSV4_CSA_RATIO`), and `128` (`DSV4_HCA_RATIO`).
  - `layer.wo_a` (`{n_head * n_embd_head / o_groups, o_lora_rank, o_groups}`, `L122`) is multiplied after `ggml_permute(ctx0, out, 0, 2, 1, 3)` (`L1211-L1215`).
- **mHC Sinkhorn & CUDA ops** ([`deepseek4.cpp`](../../llama.cpp/src/models/deepseek4.cpp#L290-L440), [`dsv4-hc.cu`](../../llama.cpp/ggml/src/ggml-cuda/dsv4-hc.cu#L1-L90), [`ggml-cuda.cu`](../../llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2391-L2399)):
  - `build_hc_pre`, `build_hc_sinkhorn`, and `build_hc_post` support fused `GGML_OP_DSV4_HC_COMB`, `GGML_OP_DSV4_HC_PRE`, and `GGML_OP_DSV4_HC_POST`.
- **Embedded MTP (`graph_mtp`)** ([`deepseek4.cpp`](../../llama.cpp/src/models/deepseek4.cpp#L174-L190), `L1363-L1502`):
  - `build_arch_graph` dispatches `LLM_GRAPH_TYPE_DECODER_MTP` to `graph_mtp` (`L185-L190`), consuming `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, and optional `embed_tokens` / `shared_head_*`.
- **`sqrtsoftplus` in `build_moe_ffn`** ([`llama-graph.cpp`](../../llama.cpp/src/llama-graph.cpp#L2181-L2211)):
  - Computes `ggml_mul_mat_set_prec(logits, GGML_PREC_F32)` and `probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits))`.

### 2.2 Tendou Runtime Gaps Identified
- `src/atlas/atlas-ple-cache.h` (`PleLruCache`) is bound exclusively to `"per_layer_token_embd.weight"` in [`atlas-engine.cpp`](../../src/atlas/atlas-engine.cpp#L6504-L6523) (`kMaxRowBytes = 128`); no `EngramLruCache` exists yet for `2 × 384M` Engram tables.
- `llama.cpp/ggml/src/ggml-cuda/atlas-hc.cu` implements `atlas_cuda_hc_mix_collapse_f32` and `atlas_cuda_hc_combine_f32` (`L201-L251`), separate from `dsv4-hc.cu` Sinkhorn iterations.
- `llama-graph.cpp:2341` gates `atlas-moe-cache` on `hparams.swiglu_clamp_exp[il] <= 1e-6f`, and `n_expert = 384` sits between the `< 128` and `>= 512` heuristics (`L2370-L2376`).
- `scripts/pack_aexp.py`, `src/atlas/autotune.py`, `src/atlas/ui_config.py`, and `src/atlas/server.py` do not yet handle DeepSeek-V4.1 multi-shard Engram exclusion, 384E Top-6 quality floors, unified Engram + DirectArena RAM budgeting, or DeepSeek-V4.1 `<think>` + tool-call formatting.

---

## 3. Upstream `ggml-org/llama.cpp` Integration Steps

1. **PR #30817 — `deepseek41` (`DeepseekV41ForCausalLM`) & Engram On-Demand Loading:**
   - Cherry-pick / rebase the `deepseek41` architecture extensions, GGUF metadata keys, and companion Engram shard descriptor / on-demand tensor loading protocol into `llama.cpp/src/models/deepseek4.cpp`, `llama-arch.{h,cpp}`, and `llama-hparams.h`.
   - Ensure companion Engram shard tensors (`2 × 384M` rows at Layers 1 & 14) remain excluded from eager `mlock` / full-RAM allocation so Tendou's unbuffered `EngramLruCache` owns all I/O.
2. **Issue #30944 — Engram N-Gram Prefix-Cache Reuse Single-Token Corruption Fix:**
   - When KV/prefix-cache reuse resumes generation from a cached prefix, the 2–4-gram deterministic Engram hash window at the boundary must be seeded with the trailing `1..3` token IDs of the cached prefix rather than zero/BOS padding.
   - Verify that single-token continuation (`n_tokens == 1` after prefix hit) produces identical Engram row IDs and logits to full uncached evaluation.
3. **Issue #32197 — Non-Contiguous `attn_wo_a` CPU/AMX Fix:**
   - In [`deepseek4.cpp`](../../llama.cpp/src/models/deepseek4.cpp#L1210-L1215), `out` is permuted (`ggml_permute(ctx0, out, 0, 2, 1, 3)`) before `ggml_mul_mat(ctx0, layer.wo_a, out)`.
   - Apply the upstream contiguity/strided-input fix (or `ggml_cont` / `ggml-cpu` AMX stride guard) so hybrid CPU/AMX fallback layers never miscompute or fault on non-contiguous `attn_wo_a` inputs.

---

## 4. Tendou `EngramLruCache` (`src/atlas/atlas-engram-cache.h`)

Derived directly from [`PleLruCache`](../../src/atlas/atlas-ple-cache.h#L49-L731), `atlas::EngramLruCache` eliminates OS page-cache thrashing on 16 GiB RAM systems when streaming sparse lookups from the ~196B Engram companion shard.

### 4.1 Core Cache & Unbuffered Direct-I/O Architecture
- **4-Way Set-Associative Compact SoA Pool:**
  - Separates `SlotTag` metadata from packed row payload (`data_pool_`), scaled to **128–512 MiB** (`engram_cache_mb`, default `256` MiB on 16 GiB RAM) across two shard-backed table views (Layer 1 & Layer 14, `384M` rows each) or unified `(table_id << 40) | row_id` keys.
  - Supports Engram row widths beyond PLE's `kMaxRowBytes = 128` via parameterized `row_bytes_` and `kReadSpan` sized to cover unaligned 4 KiB sector straddles.
- **Zero OS Page-Cache Thrashing:**
  - **Windows:** `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS` and `kWorkers = 8` concurrent `OVERLAPPED` reads (`_aligned_malloc(..., 4096)`).
  - **Linux:** `open(..., O_RDONLY | O_DIRECT)` with `posix_memalign(..., 4096)` buffers, dispatching via `io_uring` (`src/atlas/atlas-iouring-dma.h` when available) or parallel `pread` worker pool (graceful `EINVAL` buffered fallback matching `PleLruCache` `L593-L663`).

### 4.2 100% Deterministic Layer-0-Prior Token-ID Prefetch
Because both **Engram 2–4-gram hash rows** (Layers 1 & 14) and **hash-routed MoE experts** (`il < dsv4_hash_layer_count` via `ffn_gate_tid2eid`) depend strictly on deterministic input token IDs known before Layer 0 begins:
1. **Before Layer 0 GPU/CPU execution** (graph input hook analogous to `atlas_ple_prefetch_hook` in `atlas-engine.cpp:34`):
   - Compute exact 2–4-gram Engram hash row IDs for Layer 1 and Layer 14 (using prefix-context tail tokens per Issue #30944).
   - Resolve deterministic `ffn_gate_tid2eid` expert IDs for all `il < dsv4_hash_layer_count`.
2. **Async Batch Overlap:**
   - Filter out hits already resident in `EngramLruCache` / `DirectExpertArena` and submit all cold Layer 1 & Layer 14 Engram rows + `il < dsv4_hash_layer_count` experts concurrently in a single QD=8..16 unbuffered async batch.
   - Reads complete in parallel behind Layer 0 attention/MoE compute, eliminating serial random 4 KiB read stalls at Layers 1 and 14 with **0% speculation error** (100% hit accuracy on prefetched IDs).

---

## 5. Tendou Runtime, CUDA & Tooling Tasks

### 5.1 Multi-Shard `.aexp` Packing (`scripts/pack_aexp.py`)
- Extend `discover_gguf_shards` / `parse_gguf_moe_tensors_multi` (`scripts/pack_aexp.py:246-358`) to recognize DeepSeek-V4.1 shard sets and **explicitly skip/exclude the Engram companion shard** so the ~196B Engram tables stay untouched in their native GGUF shard for `EngramLruCache`.
- Pack trunk layers `blk.0..39` (`384` routed experts/layer) plus embedded `nextn` MTP block (`blk.40` when present in shard) into `.aexp`.
- Support **`MXFP4`** passthrough alongside **`IQ2_XXS`** and MSE-optimized **`Q2_0`** (`--mode opt2a`, `--reuse-q2-from`, `--auto-shards`) with 4 KiB slot alignment.

### 5.2 CUDA Sinkhorn mHC Fusion (`llama.cpp/ggml/src/ggml-cuda/atlas-hc.cu` & `dsv4-hc.cu`)
- Fuse DeepSeek-V4.1's `hc_mult = 4` Birkhoff polytope Sinkhorn hyper-connections (`GGML_OP_DSV4_HC_PRE`, `GGML_OP_DSV4_HC_COMB`, `GGML_OP_DSV4_HC_POST`) in `atlas-hc.cu` / `dsv4-hc.cu`:
  - Merge `atlas_cuda_hc_mix_collapse_f32` / `atlas_cuda_hc_combine_f32` vectorized `float4` paths with in-register `4×4` Sinkhorn row/column normalization (`dsv4_hc_sinkhorn_iters`, `dsv4_hc_eps`).
  - Ensure full `cudaStreamIsCapturing` safety so mHC pre/comb/post ops participate cleanly in CUDA Graph decode capture.

### 5.3 MoE Cache & Graph Compatibility (`llama.cpp/ggml/src/ggml-cuda/atlas-moe-cache.cu` & `llama-graph.cpp`)
- **`sqrtsoftplus` gating:** Verify `atlas-moe-cache.cu` and `atlas_moe_renorm_weights_kernel` (`L856`) preserve `sqrt(softplus(logits))` weight scaling without double-softmax or sigmoid distortion.
- **`ffn_gate_tid2eid` deterministic routing:** Ensure `build_moe_ffn` (`llama-graph.cpp:2262-2390`) passes `selected_experts_in` cleanly through `ATLAS_CUDA_OP_MOE_CACHE` and bypasses router-lookahead / speculative entropy collapse on hash-routed layers (`il < dsv4_hash_layer_count`).
- **`MXFP4` & `swiglu_clamp_exp`:** `atlas-moe-cache.cu` already dispatches `GGML_TYPE_MXFP4` via `vec_dot_mxfp4_q8_1` (`L25, L53, L426, L452, L497`); audit `swiglu_clamp_exp` (`llama-graph.cpp:2341`) and add clamp support or guarded fallback if DeepSeek-V4.1 GGUF sets non-zero `swiglu_clamp_exp`.
- **384E Top-6 tuning:** Ensure `n_expert = 384` uses `attach_sel_car` / `attach_w_renorm` (`n_expert >= 128`) without triggering `512E`-specific pruning assumptions.

### 5.4 Autotune, UI Config, Server & Unified RAM Budget (`src/atlas/{autotune.py,ui_config.py,server.py}`)
- **Quality Floors for 384E Top-6 (`autotune.py`, `ui_config.py`):**
  - Enforce expert keep floor **`K >= 4..5`** (never collapse below 4 active routed experts out of Top-6).
  - Force **`atlas_entropy_k1 = False`** (Entropy-K1 collapse disabled on 384E Top-6).
  - Set conservative CAR threshold **`atlas_car_ratio <= 1.8`** (`R <= 1.8`).
- **Unified RAM Budget (`autotune.py`, `ui_config.py`, `atlas-direct-arena.h`):**
  - Enforce the joint constraint across `EngramLruCache` and `DirectExpertArena`:
    ```text
    EngramLruCache (128..512 MiB) + DirectExpertArena <= avail_ram - os_guard
    ```
  - Coordinate with `DirectExpertArena::init` (`src/atlas/atlas-direct-arena.h:365-374`) so `engram_cache_mb` is deducted before computing `DirectExpertArena`'s `target_bytes`, preventing 16 GiB RAM overcommitment.
- **Server Protocol & Parsers (`src/atlas/server.py`):**
  - Add DeepSeek-V4.1 chat template + `<think>` reasoning block streaming parser + DeepSeek-V4.1 tool-call parser alongside existing Qwen XML/ChatML handlers (`server.py:2281-2440`), exposing OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and Cline XML compatibility.

---

## 6. Verification & Benchmark Specification

### 6.1 Native Gate 62 (`tests/native/test_async_prefetch.cpp`)
Add **Gate 62** (extending the existing Gate suite after Gates 58–61):
1. **Engram Direct-I/O & 0-Diff Parity:** Initialize `atlas::EngramLruCache` (`128–512 MiB`) over a synthetic/sliced Engram binary fixture with `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`; verify 0-byte diff against reference mmap reads across cold misses, sector-straddling rows, evictions, and warm hits.
2. **Deterministic Layer-0-Prior Prefetch Parity:** Validate that pre-Layer-0 token-ID prefetch accurately populates both Layer 1 & Layer 14 2–4-gram hash rows and `il < dsv4_hash_layer_count` (`ffn_gate_tid2eid`) expert IDs with zero stale-epoch leakage.
3. **Issue #30944 Prefix-Reuse Single-Token Test:** Evaluate a `prompt_prefix + 1_token` sequence via prefix-cache resume and assert bit-exact Engram row IDs and output parity against a full non-cached pass.

### 6.2 Python Unit Suite (`pytest`)
Run via `.venv-audit\Scripts\python.exe -m pytest tests/unit -q` (plus `tests/integration/test_openai_server.py`):
- `pack_aexp.py`: multi-shard discovery excluding Engram companion shard; `blk.0..39` + `nextn` packing; `MXFP4` / `IQ2_XXS` / `Q2_0` validation.
- `autotune.py` & `ui_config.py`: DeepSeek-V4.1 `384E` Top-6 detection, `K >= 4..5`, `atlas_entropy_k1 == False`, `atlas_car_ratio <= 1.8`, and `EngramLruCache + DirectExpertArena <= avail_ram - os_guard`.
- `server.py`: `<think>` reasoning extraction and DeepSeek-V4.1 tool-call parsing (streaming & non-streaming).

### 6.3 Live Hardware Benchmark Protocol (RTX 5060 8 GiB + 16 GiB RAM)
Target platform: Ryzen 7 260 + 16 GiB DDR5 + RTX 5060 Laptop 8 GiB (Windows 11 & Kubuntu 26.04):
1. **Memory & Thrash Guard:** Confirm `EngramLruCache (128–512 MiB) + DirectExpertArena + KV/compute <= avail_ram - os_guard`, VRAM peak `< 7.8 GiB`, and zero Windows Standby/OS page-cache thrashing during multi-turn 32k–128k context runs.
2. **Metrics Recorded (per-quant `MXFP4` / `IQ2_XXS` / `Q2_0`):**
   - Cold TTFT (ms) & Warm TTFT (ms, with Issue #30944 prefix-reuse active)
   - Cold Decode TPS & Warm Decode TPS
   - `EngramLruCache` hit rate (%) & deterministic prefetch overlap latency (ms)
   - `DirectExpertArena` SLRU hit rate (%) & NVMe read bandwidth (GB/s)
   - Greedy token parity (0 divergence vs reference) + `<think>` / tool-call accuracy smoke suite.
3. Persist verified hardware outputs as structured JSON under `docs/json/`.
