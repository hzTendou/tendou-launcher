#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_ATLAS_MAX_LAYERS 128

// Faz 1: Contiguous 4 KiB-aligned .aexp Direct Managed RAM Arena hooks
// kind: 0 = ffn_gate_exps, 1 = ffn_up_exps, 2 = ffn_down_exps
typedef int (*ggml_atlas_aexp_acquire_fn)(
    int kind,
    int layer,
    int expert,
    int prefetch_only,
    const void ** out_ptr,
    int32_t * out_type,
    size_t * out_row_bytes);

typedef void (*ggml_atlas_aexp_prefetch_batch_fn)(
    int layer,
    const int32_t * expert_ids,
    int n_ids);

GGML_API void ggml_atlas_set_aexp_hooks(
    ggml_atlas_aexp_acquire_fn acquire_fn,
    ggml_atlas_aexp_prefetch_batch_fn prefetch_fn);

GGML_API int ggml_atlas_aexp_acquire_expert(
    int kind,
    int layer,
    int expert,
    int prefetch_only,
    const void ** out_ptr,
    int32_t * out_type,
    size_t * out_row_bytes);

GGML_API void ggml_atlas_aexp_prefetch_batch(
    int layer,
    const int32_t * expert_ids,
    int n_ids);

GGML_API int ggml_atlas_aexp_is_active(void);

GGML_API void ggml_atlas_set_ram_bitmap_ptr(const uint64_t * bits_layers_x8);
GGML_API int  ggml_atlas_is_ram_resident(int layer, int expert);
GGML_API void ggml_atlas_set_vram_resident_bit(int layer, int expert, int resident);
GGML_API void ggml_atlas_sync_vram_lut_i32(const int32_t * lut_flat, int n_layers, int max_experts);
GGML_API void ggml_atlas_clear_vram_resident(void);
GGML_API int  ggml_atlas_is_expert_resident(int layer, int expert);

// Faz 2 & Faz 3: CAR-R1Anc-Top10, Overdrive Entropy-K1, and JSON/Code Syntax Guard
GGML_API void  ggml_atlas_set_car_config(int enabled, float ratio);
GGML_API int   ggml_atlas_get_car_enabled(void);
GGML_API float ggml_atlas_get_car_ratio(void);
GGML_API void  ggml_atlas_set_entropy_k1(int enabled);
GGML_API int   ggml_atlas_get_entropy_k1(void);
GGML_API void  ggml_atlas_set_syntax_guard(int active);
GGML_API int   ggml_atlas_get_syntax_guard(void);
GGML_API int   ggml_atlas_get_decode_step(void);
GGML_API void  ggml_atlas_set_coldcap(int enabled);
GGML_API int   ggml_atlas_get_coldcap(void);
GGML_API int   ggml_atlas_get_is_decode(void);
GGML_API void  ggml_atlas_set_n_layers(int n_layers);
GGML_API int   ggml_atlas_get_n_layers(void);
GGML_API void  ggml_atlas_set_is_speculative(int is_speculative);
GGML_API int   ggml_atlas_get_is_speculative(void);
GGML_API void  ggml_atlas_set_moe_dynamic_k_band(int start_layer, int end_layer, int k_min, int k_max, float min_weight);
GGML_API void  ggml_atlas_reset_executed_experts(void);
GGML_API void  ggml_atlas_record_executed_experts(int n_experts_run, int n_layer_tokens);
GGML_API void  ggml_atlas_get_executed_experts(uint64_t * out_experts, uint64_t * out_layer_tokens);

GGML_API void ggml_atlas_moe_car_select_eval(
    int layer, int64_t n_as, int is_122b,
    const int32_t * sel_in, const float * w_in, int32_t * sel_out,
    int K, int n_tokens, size_t ids_s0, size_t ids_s1,
    size_t w_s1, size_t w_s2, size_t dst_s0, size_t dst_s1);

GGML_API void ggml_atlas_moe_renorm_eval(
    int layer, int64_t n_as, int is_122b,
    const float * w_in, const int32_t * sel_in, float * w_out,
    int K, int n_tokens, size_t w_s1, size_t w_s2,
    size_t ids_s0, size_t ids_s1, size_t dst_s1, size_t dst_s2);

#ifdef __cplusplus
}
#endif
