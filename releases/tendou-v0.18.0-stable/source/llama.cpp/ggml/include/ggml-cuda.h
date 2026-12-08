#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

// Phase 17: Atlas Unified Tier-0 VRAM MoE Cache CUDA Hooks
GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_arena(uint64_t vram_dev_base, size_t slot_stride_bytes, int n_layers);
GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_layer_meta(
    int layer, int32_t gate_type, int32_t up_type, int32_t down_type,
    int64_t n_embd, int64_t n_ff,
    uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_sync_lut(const int32_t * lut_flat, int n_layers, int max_experts);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_active(int active);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_decode(int is_decode);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_layer_mask(uint64_t layer_mask);
GGML_BACKEND_API uint64_t ggml_backend_cuda_atlas_moe_get_layer_mask(void);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_get_layer_mask_128(uint64_t * out_lo, uint64_t * out_hi);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_ram_bitmap(const uint64_t * bits_layers_x8);
GGML_BACKEND_API int  ggml_backend_cuda_atlas_moe_is_active(void);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_shutdown(void);

// Phase 2/3 Atlas CUDA Router Lookahead & Co-Exec Miss Staging Hooks
GGML_BACKEND_API int  ggml_backend_cuda_atlas_poll_pilot_mailbox(int target_layer, int32_t * out_ids, int max_ids);
GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_stage_miss_async(
    int layer, int expert,
    const void * gate_ptr, size_t gate_bytes,
    const void * up_ptr, size_t up_bytes,
    const void * down_ptr, size_t down_bytes);
GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_clear_scratch_layer(int layer);

// Stage A Track A1: CUDA Graph pre/post launch sync & dynamic step parameter update hooks
GGML_BACKEND_API void ggml_backend_cuda_atlas_graph_pre_launch(void * cuda_stream, int n_tokens);
GGML_BACKEND_API void ggml_backend_cuda_atlas_graph_post_launch(void * cuda_stream);

// Phase 18: FlashAttention kernel-selection inspection helper
GGML_BACKEND_API bool ggml_backend_cuda_fattn_uses_vec_for_shape(
    int device, int head_dim, int n_kv, int gqa_ratio, int n_q,
    enum ggml_type type_k, enum ggml_type type_v);

#ifdef  __cplusplus
}
#endif
