#pragma once

#include "common.cuh"
#include "ggml.h"
#include <cstdint>

#define ATLAS_CUDA_CUSTOM_MAGIC_LO 0x41544C41 /* "ATLA" */
#define ATLAS_CUDA_OP_HC_MIX       0x48434D58 /* "HCMX" */
#define ATLAS_CUDA_OP_HC_COMB      0x48434342 /* "HCCB" */
#define ATLAS_CUDA_OP_MOE_CACHE      0x534D4F45 /* "SMOE" */
#define ATLAS_CUDA_OP_MOE_RENORM     0x4D524E4D /* "MRNM" */
#define ATLAS_CUDA_OP_MOE_CAR_SELECT 0x4D434152 /* "MCAR" */

struct ggml_atlas_moe_layer_meta_cuh {
    int32_t  gate_type;
    int32_t  up_type;
    int32_t  down_type;
    int32_t  reserved0;
    int64_t  n_embd;
    int64_t  n_ff;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
};

void ggml_cuda_op_atlas_moe_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_atlas_moe_cache_supports_op(const ggml_tensor * op);
void ggml_cuda_op_atlas_moe_renorm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_atlas_moe_car_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
