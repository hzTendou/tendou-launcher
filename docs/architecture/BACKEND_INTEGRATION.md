# llama.cpp Backend Integration (`v0.17.1-stable`)

`tendou-engine` (`src/atlas/atlas-engine.cpp`, synced into `llama.cpp/examples/atlas-engine/`) integrates with `llama.cpp` and `ggml` as the low-level tensor execution backend (`patches/llama.cpp.patch`):

- **3-Tier Hybrid MoE Memory Hierarchy:** Tier-0 CUDA VRAM (`UnifiedTieredExpertCache` + fused `atlas-moe-cache.cu` kernels with 128-layer mask ABI), Tier-1 Managed DirectExpertArena (`.aexp` SLRU dual-pool) & Zero-Copy Hot-RAM THP (`mlock`/prewarm), and Tier-2 Async NVMe DMA (`io_uring` on Linux / DirectStorage & Overlapped I/O on Windows 11).
- **Dynamic Routing, CAR & Renormalization:** Active runtime hooks support Dynamic-K bands (`--atlas-dynamic-k-*`), Cache-Aware Routing (`--atlas-car`), ColdCap (`--atlas-coldcap`), Entropy-K1 (`--atlas-entropy-k1`), and synchronized CPU/CUDA weight renormalization (`ggml.c` + `atlas-moe-cache.cu` with clamped `[0.25, 2.5]` scale and TOCTOU snapshot guards).
- **Multi-Slot Continuous Batching (`--atlas-parallel 1..8`):** Persistent line-delimited JSON IPC multiplexes concurrent `req_id` streams across `seq_id = 0..n_parallel-1` with shared-prefix KV reuse (`llama_memory_seq_cp`), per-slot cancellation (`llama_memory_seq_rm`), and isolated speculative/recurrent state.
- **FP8 E4M3 KV & FlashAttention:** Fused RoPE + `SET_ROWS` FP8 E4M3 writes and 16B FlashAttention-Vec kernels (`GGML_CUDA_FA_ALL_QUANTS=ON`) with Hadamard KV rotation.

## Supported MoE & Hybrid Architectures

The patched `llama.cpp` backend natively implements `qwen3next`, `qwen35moe`, and `qwen4exp` (`src/models/qwen4exp.cpp` + fused Hyper-Connections CUDA kernels in `ggml-cuda/atlas-hc.cu`), including embedded and sidecar Neural MTP (`blk.48` / `nextn_predict_layers`) and hybrid DeltaNet + Attention KV state caching (`AtlasHybridStateCache` & `PrefixCache`).
