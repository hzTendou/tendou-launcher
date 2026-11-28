#include "atlas-moe-cache.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "ggml-cuda.h"
#include "ggml-atlas.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

typedef float (*atlas_vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ atlas_vec_dot_q_cuda_t atlas_get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int atlas_get_vdr(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

static bool atlas_is_supported_quant_type(int32_t t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

namespace {
constexpr int ATLAS_MAX_LAYERS  = GGML_ATLAS_MAX_LAYERS;
constexpr int ATLAS_MAX_EXPERTS = 512;
constexpr int kCarMaxTokens     = 64;
constexpr int kCarStateStride   = 18; // [0]=mode, [1]=keep_k, [2..17]=perm[0..15]

static inline bool atlas_layer_mask_enabled(uint64_t mask_lo, uint64_t mask_hi, int layer) {
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS) {
        return false;
    }
    return (layer < 64) ? (((mask_lo >> layer) & 1ULL) != 0ULL)
                        : (((mask_hi >> (layer - 64)) & 1ULL) != 0ULL);
}

struct AtlasCudaMoeState {
    std::mutex                    mtx;
    std::atomic<int>              active{0};
    std::atomic<int>              is_decode{0};
    std::atomic<uint64_t>         active_layer_mask{~0ULL};
    std::atomic<uint64_t>         active_layer_mask_hi{~0ULL};
    int                           n_layers = 0;
    const char *                  vram_dev_base = nullptr;
    size_t                        slot_stride_bytes = 0;
    int32_t *                     d_vram_lut = nullptr;
    int32_t *                     d_flags = nullptr; // [0]=active, [1]=is_decode (CUDA-graph safe)
    uint64_t *                    d_ram_resident_bits = nullptr;
    int8_t *                      d_car_state = nullptr; // [kCarMaxTokens][kCarStateStride]
    bool                          last_car_valid = false;
    int                           last_car_layer = -1;
    int                           last_car_K = 0;
    int                           last_car_ntok = 0;
    int                           last_car_keep_k = 0;
    const void *                  last_car_sel_ptr = nullptr;
    const void *                  last_car_w_ptr = nullptr;
    int32_t *                     h_lut_pinned = nullptr;
    int32_t *                     h_flags_pinned = nullptr;
    uint64_t *                    h_ram_bitmap_pinned = nullptr;
    cudaStream_t                  sync_stream = nullptr;
    cudaEvent_t                   sync_event = nullptr;
    cudaEvent_t                   compute_done_event = nullptr;
    bool                          has_compute_event = false;
    uint64_t                      pending_sync_gen = 0;
    uint64_t                      last_waited_gen = 0;
    uint64_t                      ram_bitmap_shadow[ATLAS_MAX_LAYERS * 8] = {};
    int32_t                       lut_shadow[ATLAS_MAX_LAYERS][ATLAS_MAX_EXPERTS];
    int                           layer_cached_count[ATLAS_MAX_LAYERS] = {};
    int                           layer_has_meta[ATLAS_MAX_LAYERS] = {};
    ggml_atlas_moe_layer_meta_cuh layer_meta[ATLAS_MAX_LAYERS] = {};
};

static AtlasCudaMoeState g_state;

static bool atlas_ensure_sync_resources_locked() {
    if (!g_state.sync_stream) {
        if (cudaStreamCreateWithFlags(&g_state.sync_stream, cudaStreamNonBlocking) != cudaSuccess) {
            g_state.sync_stream = nullptr;
            return false;
        }
    }
    if (!g_state.sync_event) {
        if (cudaEventCreateWithFlags(&g_state.sync_event, cudaEventDisableTiming) != cudaSuccess) {
            g_state.sync_event = nullptr;
            return false;
        }
    }
    if (!g_state.compute_done_event) {
        if (cudaEventCreateWithFlags(&g_state.compute_done_event, cudaEventDisableTiming) != cudaSuccess) {
            g_state.compute_done_event = nullptr;
            return false;
        }
    }
    return true;
}

static void atlas_sync_stream_prepare_h2d_locked() {
    if (g_state.sync_stream) {
        // Wait for any previous H2D from pinned staging to complete before mutating pinned memory.
        cudaStreamSynchronize(g_state.sync_stream);
        if (g_state.has_compute_event && g_state.compute_done_event) {
            cudaStreamWaitEvent(g_state.sync_stream, g_state.compute_done_event, 0);
        }
    }
}

static void atlas_sync_stream_finish_h2d_locked() {
    if (g_state.sync_stream && g_state.sync_event) {
        cudaEventRecord(g_state.sync_event, g_state.sync_stream);
        ++g_state.pending_sync_gen;
    }
}

static void atlas_stream_wait_sync_event(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (g_state.sync_event && g_state.pending_sync_gen != g_state.last_waited_gen) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, g_state.sync_event, 0));
        g_state.last_waited_gen = g_state.pending_sync_gen;
    }
}

static void atlas_stream_record_compute_done(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (g_state.compute_done_event) {
        CUDA_CHECK(cudaEventRecord(g_state.compute_done_event, stream));
        g_state.has_compute_event = true;
    }
}
} // namespace

template <ggml_type type, bool fused_gate_up>
__launch_bounds__(128, 1)
static __global__ void atlas_moe_cached_gate_up_kernel(
        const char * __restrict__ vram_base,
        const size_t slot_stride_bytes,
        const uint64_t up_offset,
        const uint64_t gate_offset,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const block_q8_1 * __restrict__ cur_q8_1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int K,
        const int ids_stride,
        const int cur_tok_blocks_stride,
        const int tok_offset) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int k_idx = blockIdx.y;
    const int tok   = tok_offset + blockIdx.z;

    const size_t out_idx = ((size_t) tok * K + k_idx) * nrows + row;
    if (!d_flags || !d_flags[0] || !d_flags[1]) {
        if (threadIdx.x == 0) {
            dst[out_idx] = 0.0f;
        }
        return;
    }

    const int32_t expert_id = ids[k_idx + tok * ids_stride];
    const int32_t slot      = (expert_id >= 0 && expert_id < ATLAS_MAX_EXPERTS) ? d_lut_layer[expert_id] : -1;
    if (slot < 0) {
        if (threadIdx.x == 0) {
            dst[out_idx] = 0.0f;
        }
        return;
    }

    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);

    const char * slot_base   = vram_base + (size_t) slot * slot_stride_bytes;
    const void * vx_up       = slot_base + up_offset;
    const void * vx_gate     = slot_base + gate_offset;
    const block_q8_1 * y     = cur_q8_1 + (size_t) tok * cur_tok_blocks_stride;

    const int blocks_per_row  = ncols / qk;
    const int kbx_offset      = row * blocks_per_row;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    float acc_up   = 0.0f;
    float acc_gate = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        if constexpr (fused_gate_up) {
            acc_gate += vec_dot(vx_gate, &y[kby], kbx_offset + kbx, kqs);
            acc_up   += vec_dot(vx_up,   &y[kby], kbx_offset + kbx, kqs);
        } else {
            acc_up   += vec_dot(vx_up,   &y[kby], kbx_offset + kbx, kqs);
        }
    }

    acc_up = warp_reduce_sum<warp_size>(acc_up);
    if constexpr (fused_gate_up) {
        acc_gate = warp_reduce_sum<warp_size>(acc_gate);
        if (threadIdx.x == 0) {
            dst[out_idx] = ggml_cuda_op_silu_single(acc_gate) * acc_up;
        }
    } else {
        if (threadIdx.x == 0) {
            dst[out_idx] = acc_up;
        }
    }
}

__launch_bounds__(256, 1)
static __global__ void atlas_moe_swiglu_elem_kernel(
        const float * __restrict__ gate,
        float * __restrict__ up_and_dst,
        const size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        up_and_dst[idx] = ggml_cuda_op_silu_single(gate[idx]) * up_and_dst[idx];
    }
}

template <ggml_type type>
__launch_bounds__(128, 1)
static __global__ void atlas_moe_cached_down_reduce_kernel(
        const char * __restrict__ vram_base,
        const size_t slot_stride_bytes,
        const uint64_t down_offset,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const block_q8_1 * __restrict__ interm_q8_1,
        const int32_t * __restrict__ ids,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int K,
        const int ids_stride,
        const int w_s1,
        const int w_s2,
        const int dst_s1,
        const int interm_tok_k_blocks_stride,
        const int tok_offset) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int tok = tok_offset + blockIdx.y;
    const size_t dst_idx = (size_t) tok * dst_s1 + row;
    if (!d_flags || !d_flags[0] || !d_flags[1]) {
        if (threadIdx.x == 0) {
            dst[dst_idx] = 0.0f;
        }
        return;
    }

    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);

    const int blocks_per_row = ncols / qk;
    const int kbx_offset     = row * blocks_per_row;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    float total = 0.0f;
    for (int k_idx = 0; k_idx < K; ++k_idx) {
        const int32_t expert_id = ids[k_idx + tok * ids_stride];
        if (expert_id < 0 || expert_id >= ATLAS_MAX_EXPERTS) {
            continue;
        }
        const int32_t slot = d_lut_layer[expert_id];
        if (slot < 0) {
            continue;
        }

        const void * vx_down = vram_base + (size_t) slot * slot_stride_bytes + down_offset;
        const block_q8_1 * y = interm_q8_1 + ((size_t) tok * K + k_idx) * interm_tok_k_blocks_stride;

        float acc = 0.0f;
        for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi / vdr));
            acc += vec_dot(vx_down, &y[kby], kbx_offset + kbx, kqs);
        }

        acc = warp_reduce_sum<warp_size>(acc);
        if (threadIdx.x == 0) {
            const float w = weights[k_idx * w_s1 + tok * w_s2];
            total += acc * w;
        }
    }

    if (threadIdx.x == 0) {
        dst[dst_idx] = total;
    }
}

template <ggml_type type, bool fused_gate_up>
static void atlas_launch_gate_up_typed(
        const ggml_atlas_moe_layer_meta_cuh & meta,
        const int32_t * d_lut_layer,
        const int32_t * d_flags,
        const block_q8_1 * cur_q8_1,
        const int32_t * ids,
        float * dst,
        int K, int n_tokens, int ids_stride, int cur_tok_blocks_stride,
        cudaStream_t stream) {
    const uint64_t up_off   = meta.up_offset;
    const uint64_t gate_off = meta.gate_offset;
    for (int t0 = 0; t0 < n_tokens; t0 += 32768) {
        const int nt = std::min(n_tokens - t0, 32768);
        const dim3 grid((meta.n_ff + 3) / 4, K, nt);
        const dim3 block(32, 4, 1);
        atlas_moe_cached_gate_up_kernel<type, fused_gate_up><<<grid, block, 0, stream>>>(
            g_state.vram_dev_base, g_state.slot_stride_bytes, up_off, gate_off,
            d_lut_layer, d_flags, cur_q8_1, ids, dst,
            (int) meta.n_embd, (int) meta.n_ff, K, ids_stride, cur_tok_blocks_stride, t0);
    }
}

static void atlas_dispatch_gate_up(
        ggml_type type, bool fused, const ggml_atlas_moe_layer_meta_cuh & meta,
        const int32_t * d_lut_layer, const int32_t * d_flags, const block_q8_1 * cur_q8_1, const int32_t * ids, float * dst,
        int K, int n_tokens, int ids_stride, int cur_tok_blocks_stride, cudaStream_t stream) {
#define ATLAS_CASE_GU(T, F) case T: atlas_launch_gate_up_typed<T, F>(meta, d_lut_layer, d_flags, cur_q8_1, ids, dst, K, n_tokens, ids_stride, cur_tok_blocks_stride, stream); break
    if (fused) {
        switch (type) {
            ATLAS_CASE_GU(GGML_TYPE_Q1_0, true);
            ATLAS_CASE_GU(GGML_TYPE_Q2_0, true);
            ATLAS_CASE_GU(GGML_TYPE_Q4_0, true);
            ATLAS_CASE_GU(GGML_TYPE_Q4_1, true);
            ATLAS_CASE_GU(GGML_TYPE_Q5_0, true);
            ATLAS_CASE_GU(GGML_TYPE_Q5_1, true);
            ATLAS_CASE_GU(GGML_TYPE_Q8_0, true);
            ATLAS_CASE_GU(GGML_TYPE_MXFP4, true);
            ATLAS_CASE_GU(GGML_TYPE_Q2_K, true);
            ATLAS_CASE_GU(GGML_TYPE_Q3_K, true);
            ATLAS_CASE_GU(GGML_TYPE_Q4_K, true);
            ATLAS_CASE_GU(GGML_TYPE_Q5_K, true);
            ATLAS_CASE_GU(GGML_TYPE_Q6_K, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ2_XXS, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ2_XS, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ2_S, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ3_XXS, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ1_S, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ1_M, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ4_NL, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ4_XS, true);
            ATLAS_CASE_GU(GGML_TYPE_IQ3_S, true);
            default: GGML_ABORT("atlas_dispatch_gate_up unsupported type");
        }
    } else {
        switch (type) {
            ATLAS_CASE_GU(GGML_TYPE_Q1_0, false);
            ATLAS_CASE_GU(GGML_TYPE_Q2_0, false);
            ATLAS_CASE_GU(GGML_TYPE_Q4_0, false);
            ATLAS_CASE_GU(GGML_TYPE_Q4_1, false);
            ATLAS_CASE_GU(GGML_TYPE_Q5_0, false);
            ATLAS_CASE_GU(GGML_TYPE_Q5_1, false);
            ATLAS_CASE_GU(GGML_TYPE_Q8_0, false);
            ATLAS_CASE_GU(GGML_TYPE_MXFP4, false);
            ATLAS_CASE_GU(GGML_TYPE_Q2_K, false);
            ATLAS_CASE_GU(GGML_TYPE_Q3_K, false);
            ATLAS_CASE_GU(GGML_TYPE_Q4_K, false);
            ATLAS_CASE_GU(GGML_TYPE_Q5_K, false);
            ATLAS_CASE_GU(GGML_TYPE_Q6_K, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ2_XXS, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ2_XS, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ2_S, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ3_XXS, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ1_S, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ1_M, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ4_NL, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ4_XS, false);
            ATLAS_CASE_GU(GGML_TYPE_IQ3_S, false);
            default: GGML_ABORT("atlas_dispatch_gate_up unsupported type");
        }
    }
#undef ATLAS_CASE_GU
}

static void atlas_dispatch_down(
        ggml_type type, const ggml_atlas_moe_layer_meta_cuh & meta,
        const int32_t * d_lut_layer, const int32_t * d_flags, const block_q8_1 * interm_q8_1,
        const int32_t * ids, const float * weights, float * dst,
        int K, int n_tokens, int ids_stride, int w_s1, int w_s2, int dst_s1, int interm_tok_k_blocks_stride,
        cudaStream_t stream) {
#define ATLAS_CASE_DN(T) case T: \
    for (int t0 = 0; t0 < n_tokens; t0 += 32768) { \
        const int nt = std::min(n_tokens - t0, 32768); \
        const dim3 grid((meta.n_embd + 3) / 4, nt, 1); \
        const dim3 block(32, 4, 1); \
        atlas_moe_cached_down_reduce_kernel<T><<<grid, block, 0, stream>>>( \
            g_state.vram_dev_base, g_state.slot_stride_bytes, meta.down_offset, \
            d_lut_layer, d_flags, interm_q8_1, ids, weights, dst, \
            (int) meta.n_ff, (int) meta.n_embd, K, ids_stride, w_s1, w_s2, dst_s1, interm_tok_k_blocks_stride, t0); \
    } break
    switch (type) {
        ATLAS_CASE_DN(GGML_TYPE_Q1_0);
        ATLAS_CASE_DN(GGML_TYPE_Q2_0);
        ATLAS_CASE_DN(GGML_TYPE_Q4_0);
        ATLAS_CASE_DN(GGML_TYPE_Q4_1);
        ATLAS_CASE_DN(GGML_TYPE_Q5_0);
        ATLAS_CASE_DN(GGML_TYPE_Q5_1);
        ATLAS_CASE_DN(GGML_TYPE_Q8_0);
        ATLAS_CASE_DN(GGML_TYPE_MXFP4);
        ATLAS_CASE_DN(GGML_TYPE_Q2_K);
        ATLAS_CASE_DN(GGML_TYPE_Q3_K);
        ATLAS_CASE_DN(GGML_TYPE_Q4_K);
        ATLAS_CASE_DN(GGML_TYPE_Q5_K);
        ATLAS_CASE_DN(GGML_TYPE_Q6_K);
        ATLAS_CASE_DN(GGML_TYPE_IQ2_XXS);
        ATLAS_CASE_DN(GGML_TYPE_IQ2_XS);
        ATLAS_CASE_DN(GGML_TYPE_IQ2_S);
        ATLAS_CASE_DN(GGML_TYPE_IQ3_XXS);
        ATLAS_CASE_DN(GGML_TYPE_IQ1_S);
        ATLAS_CASE_DN(GGML_TYPE_IQ1_M);
        ATLAS_CASE_DN(GGML_TYPE_IQ4_NL);
        ATLAS_CASE_DN(GGML_TYPE_IQ4_XS);
        ATLAS_CASE_DN(GGML_TYPE_IQ3_S);
        default: GGML_ABORT("atlas_dispatch_down unsupported type");
    }
#undef ATLAS_CASE_DN
}

bool ggml_cuda_atlas_moe_cache_supports_op(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    if ((uint32_t) op->op_params[6] != ATLAS_CUDA_CUSTOM_MAGIC_LO ||
        (uint32_t) op->op_params[7] != ATLAS_CUDA_OP_MOE_CACHE) {
        return false;
    }
    if (!op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    const int layer = op->op_params[8];
    const uint64_t mask_lo = g_state.active_layer_mask.load(std::memory_order_acquire);
    const uint64_t mask_hi = g_state.active_layer_mask_hi.load(std::memory_order_acquire);
    if (!atlas_layer_mask_enabled(mask_lo, mask_hi, layer)) {
        return false;
    }
    return op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_I32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           op->type == GGML_TYPE_F32;
}

void ggml_cuda_op_atlas_moe_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * cur = dst->src[0];
    const ggml_tensor * sel = dst->src[1];
    const ggml_tensor * w   = dst->src[2];

    const int layer        = dst->op_params[8];
    const int64_t n_as_gpu = dst->op_params[9];
    const int is_122b_gpu  = dst->op_params[10];
    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const int64_t K        = sel->ne[0];
    const int64_t eff_K    = (n_as_gpu > 0)
        ? std::max<int64_t>(0, std::min<int64_t>(K, ggml_atlas_get_moe_keep_k(layer, (int) K, n_as_gpu, is_122b_gpu, n_tokens, ggml_atlas_get_is_speculative())))
        : K;

    constexpr int64_t ATLAS_GPU_MOE_MAX_DECODE_TOKENS = 8;
    const int is_active = g_state.active.load(std::memory_order_acquire);
    const int is_decode = g_state.is_decode.load(std::memory_order_acquire);
    const uint64_t layer_mask_lo = g_state.active_layer_mask.load(std::memory_order_acquire);
    const uint64_t layer_mask_hi = g_state.active_layer_mask_hi.load(std::memory_order_acquire);

    const char * vram_dev_base = nullptr;
    int32_t * d_vram_lut = nullptr;
    int32_t * d_flags = nullptr;
    int cached_count = 0;
    int has_meta = 0;
    ggml_atlas_moe_layer_meta_cuh meta = {};
    if (layer >= 0 && layer < ATLAS_MAX_LAYERS) {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        vram_dev_base = g_state.vram_dev_base;
        d_vram_lut    = g_state.d_vram_lut;
        d_flags       = g_state.d_flags;
        cached_count  = g_state.layer_cached_count[layer];
        has_meta      = g_state.layer_has_meta[layer];
        if (has_meta) {
            meta = g_state.layer_meta[layer];
        }
    }

    if (!is_active || !is_decode || !vram_dev_base || !d_vram_lut || !d_flags ||
        !atlas_layer_mask_enabled(layer_mask_lo, layer_mask_hi, layer) ||
        cached_count == 0 ||
        !has_meta ||
        n_embd <= 0 || n_tokens < 1 || n_tokens > ATLAS_GPU_MOE_MAX_DECODE_TOKENS ||
        K <= 0 || eff_K <= 0 || sel->ne[1] < n_tokens ||
        cur->ne[0] != n_embd || (cur->ne[1] < n_tokens && cur->ne[2] < n_tokens)) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }

    atlas_stream_wait_sync_event(stream);

    if (meta.n_embd != n_embd || meta.n_ff <= 0 ||
        !atlas_is_supported_quant_type(meta.gate_type) ||
        !atlas_is_supported_quant_type(meta.up_type) ||
        !atlas_is_supported_quant_type(meta.down_type)) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }

    const int64_t n_embd_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    const int64_t n_ff_padded   = GGML_PAD(meta.n_ff, MATRIX_ROW_PADDING);

    ggml_cuda_pool_alloc<block_q8_1> cur_q8_1(ctx.pool(), (size_t) n_tokens * (n_embd_padded / QK8_1));
    {
        const int64_t cur_s12 = (cur->ne[2] >= n_tokens && cur->ne[1] == 1)
            ? (cur->nb[2] / sizeof(float))
            : (cur->nb[1] / sizeof(float));
        quantize_row_q8_1_cuda(
            (const float *) cur->data, nullptr, cur_q8_1.get(), GGML_TYPE_Q4_0,
            n_embd, 0, cur_s12, 0, n_embd_padded, 1, n_tokens, 1, stream);
    }

    const int32_t * d_lut_layer = d_vram_lut + (size_t) layer * ATLAS_MAX_EXPERTS;
    const int32_t * ids_d       = (const int32_t *) sel->data;
    const int ids_stride        = (int) (sel->nb[1] / sizeof(int32_t));
    const int cur_tok_blocks    = (int) (n_embd_padded / QK8_1);

    ggml_cuda_pool_alloc<float> interm_f32(ctx.pool(), (size_t) n_tokens * eff_K * meta.n_ff);
    if (meta.gate_type == meta.up_type) {
        atlas_dispatch_gate_up(
            (ggml_type) meta.gate_type, true, meta, d_lut_layer, d_flags, cur_q8_1.get(), ids_d,
            interm_f32.get(), (int) eff_K, (int) n_tokens, ids_stride, cur_tok_blocks, stream);
    } else {
        ggml_cuda_pool_alloc<float> gate_f32(ctx.pool(), (size_t) n_tokens * eff_K * meta.n_ff);
        ggml_atlas_moe_layer_meta_cuh gate_meta = meta;
        gate_meta.up_offset = meta.gate_offset;
        atlas_dispatch_gate_up(
            (ggml_type) meta.gate_type, false, gate_meta, d_lut_layer, d_flags, cur_q8_1.get(), ids_d,
            gate_f32.get(), (int) eff_K, (int) n_tokens, ids_stride, cur_tok_blocks, stream);
        atlas_dispatch_gate_up(
            (ggml_type) meta.up_type, false, meta, d_lut_layer, d_flags, cur_q8_1.get(), ids_d,
            interm_f32.get(), (int) eff_K, (int) n_tokens, ids_stride, cur_tok_blocks, stream);
        const size_t n_total = (size_t) n_tokens * eff_K * meta.n_ff;
        atlas_moe_swiglu_elem_kernel<<<(n_total + 255) / 256, 256, 0, stream>>>(
            gate_f32.get(), interm_f32.get(), n_total);
    }

    ggml_cuda_pool_alloc<block_q8_1> interm_q8_1(ctx.pool(), (size_t) n_tokens * eff_K * (n_ff_padded / QK8_1));
    quantize_row_q8_1_cuda(
        interm_f32.get(), nullptr, interm_q8_1.get(), GGML_TYPE_Q4_0,
        meta.n_ff, meta.n_ff, meta.n_ff * eff_K, meta.n_ff * eff_K * n_tokens,
        n_ff_padded, eff_K, n_tokens, 1, stream);

    const bool w_is_3d = (w->ne[0] == 1 && w->ne[1] == K && (n_tokens == 1 || w->ne[2] == n_tokens));
    const int w_s1 = w_is_3d ? (int)(w->nb[1] / sizeof(float)) : (int)(w->nb[0] / sizeof(float));
    const int w_s2 = w_is_3d ? (int)(w->nb[2] / sizeof(float)) : (int)(w->nb[1] / sizeof(float));
    const int dst_s1 = (int)(dst->nb[1] / sizeof(float));
    atlas_dispatch_down(
        (ggml_type) meta.down_type, meta, d_lut_layer, d_flags, interm_q8_1.get(), ids_d,
        (const float *) w->data, (float *) dst->data, (int) eff_K, (int) n_tokens, ids_stride,
        w_s1, w_s2, dst_s1, (int)(n_ff_padded / QK8_1), stream);
    CUDA_CHECK(cudaGetLastError());
    atlas_stream_record_compute_done(stream);
}

static __device__ __forceinline__ bool atlas_is_expert_resident_dev(
        const int32_t * __restrict__ d_lut_layer,
        const uint64_t * __restrict__ d_ram_bits_layer,
        int32_t eid) {
    if (eid < 0 || eid >= ATLAS_MAX_EXPERTS) {
        return false;
    }
    if (d_lut_layer && d_lut_layer[eid] >= 0) {
        return true;
    }
    if (d_ram_bits_layer && ((d_ram_bits_layer[eid >> 6] >> (eid & 63)) & 1ULL) != 0ULL) {
        return true;
    }
    return false;
}

static __device__ __forceinline__ bool atlas_can_entropy_k1_dev(
        const float * w_loc,
        const int K,
        const int keep_k,
        const int entropy_k1_active) {
    if (!entropy_k1_active || keep_k < 2 || K < 2) {
        return false;
    }
    const int top5_n = (K < 5) ? K : 5;
    float sum_top5 = 0.0f;
    for (int k = 0; k < top5_n; ++k) {
        sum_top5 += w_loc[k];
    }
    return (isfinite(w_loc[0]) && isfinite(sum_top5) && w_loc[0] > 0.0f &&
            w_loc[0] >= 0.45f * sum_top5 && w_loc[0] >= 2.5f * w_loc[1]);
}

template <int MAX_K>
static __device__ __forceinline__ int atlas_car_rank1_anchor_swap_dev(
        int32_t * ids_loc,
        float * w_loc,
        int8_t * perm_loc,
        const int K,
        const int keep_k,
        const int n_tokens,
        const int is_512e,
        const int car_enabled,
        const int coldcap_active,
        const float car_ratio,
        const int32_t * __restrict__ d_lut_layer,
        const uint64_t * __restrict__ d_ram_bits_layer) {
    if ((!car_enabled && !coldcap_active) || n_tokens < 1 || n_tokens > kCarMaxTokens || keep_k < 2 || keep_k >= K || K > MAX_K) {
        return 0;
    }
    uint32_t res_mask = 0u;
    for (int k = 0; k < K; ++k) {
        if (atlas_is_expert_resident_dev(d_lut_layer, d_ram_bits_layer, ids_loc[k])) {
            res_mask |= (1u << k);
        }
    }
    const bool rank0_cold = ((res_mask & 1u) == 0u);
    const bool coldcap_boost = (coldcap_active != 0 && rank0_cold);
    float eff_ratio = (coldcap_boost && car_ratio < 5.0f) ? 5.0f : car_ratio;
    float eff_floor = coldcap_boost ? 0.03f : 0.05f;
    if (is_512e) {
        eff_ratio = coldcap_boost ? fminf(car_ratio, 2.5f) : car_ratio;
        eff_floor = 0.08f;
    }
    uint32_t used_mask = 0u;
    for (int k = 0; k < keep_k; ++k) {
        used_mask |= (1u << k);
    }
    int swaps = 0;
    // Slot k=0 (Rank-0) is unconditionally anchored.
    for (int k = 1; k < keep_k; ++k) {
        if ((res_mask >> k) & 1u) {
            continue;
        }
        int best_j = -1;
        float best_w = -1.0f;
        for (int j = keep_k; j < K; ++j) {
            if ((used_mask >> j) & 1u) {
                continue;
            }
            if (((res_mask >> j) & 1u) == 0u) {
                continue;
            }
            const int32_t cand_id = ids_loc[j];
            bool dup = false;
            for (int m = 0; m < keep_k; ++m) {
                if (m != k && ids_loc[m] == cand_id) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            const float cand_w = w_loc[j];
            if (isfinite(cand_w) && cand_w >= eff_floor && cand_w * eff_ratio >= w_loc[k] && cand_w > best_w) {
                best_w = cand_w;
                best_j = j;
            }
        }
        if (best_j >= 0) {
            const int32_t tmp_id = ids_loc[k]; ids_loc[k] = ids_loc[best_j]; ids_loc[best_j] = tmp_id;
            const float   tmp_w  = w_loc[k];   w_loc[k]   = w_loc[best_j];   w_loc[best_j]   = tmp_w;
            if (perm_loc) {
                const int8_t tmp_p = perm_loc[k]; perm_loc[k] = perm_loc[best_j]; perm_loc[best_j] = tmp_p;
            }
            const uint32_t bit_k = (res_mask >> k) & 1u;
            const uint32_t bit_j = (res_mask >> best_j) & 1u;
            if (bit_k != bit_j) {
                res_mask ^= (1u << k) | (1u << best_j);
            }
            used_mask |= (1u << best_j);
            swaps++;
        }
    }
    return swaps;
}

__launch_bounds__(128, 1)
static __global__ void atlas_moe_car_select_kernel(
        const int32_t * __restrict__ src_ids,
        const float * __restrict__ src_w,
        int32_t * __restrict__ dst_ids,
        const int32_t * __restrict__ d_lut_layer,
        const uint64_t * __restrict__ d_ram_bits_layer,
        int8_t * __restrict__ d_car_state,
        const int K,
        const int keep_k,
        const int n_tokens,
        const int is_512e,
        const int car_enabled,
        const int coldcap_active,
        const int entropy_k1_active,
        const float car_ratio,
        const int ids_s0,
        const int ids_s1,
        const int w_s1,
        const int w_s2,
        const int dst_s0,
        const int dst_s1) {
    const int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens) {
        return;
    }
    constexpr int MAX_K = 16;
    int8_t * state_row = (d_car_state && tok < kCarMaxTokens) ? (d_car_state + tok * kCarStateStride) : nullptr;
    if ((!car_enabled && !coldcap_active && !entropy_k1_active) ||
        n_tokens < 1 || n_tokens > kCarMaxTokens || keep_k < 2 || keep_k >= K || K > MAX_K || src_w == nullptr) {
        for (int k = 0; k < K; ++k) {
            dst_ids[(size_t) k * dst_s0 + (size_t) tok * dst_s1] =
                src_ids[(size_t) k * ids_s0 + (size_t) tok * ids_s1];
            if (state_row && k < MAX_K) {
                state_row[2 + k] = (int8_t) k;
            }
        }
        if (state_row) {
            state_row[0] = 0;
            state_row[1] = (int8_t) keep_k;
        }
        return;
    }
    int32_t ids_loc[MAX_K];
    float   w_loc[MAX_K];
    int8_t  perm_loc[MAX_K];
    for (int k = 0; k < K; ++k) {
        ids_loc[k]  = src_ids[(size_t) k * ids_s0 + (size_t) tok * ids_s1];
        w_loc[k]    = src_w[(size_t) k * w_s1 + (size_t) tok * w_s2];
        perm_loc[k] = (int8_t) k;
    }
    if (atlas_can_entropy_k1_dev(w_loc, K, keep_k, entropy_k1_active && !is_512e)) {
        dst_ids[0 * dst_s0 + (size_t) tok * dst_s1] = ids_loc[0];
        for (int k = 1; k < K; ++k) {
            dst_ids[(size_t) k * dst_s0 + (size_t) tok * dst_s1] = -1;
        }
        if (state_row) {
            state_row[0] = 1;
            state_row[1] = (int8_t) keep_k;
            for (int k = 0; k < K; ++k) state_row[2 + k] = (int8_t) k;
        }
        return;
    }
    int swapped = 0;
    if (car_enabled || coldcap_active) {
        swapped = atlas_car_rank1_anchor_swap_dev<MAX_K>(
            ids_loc, w_loc, perm_loc, K, keep_k, n_tokens, is_512e, car_enabled, coldcap_active, car_ratio, d_lut_layer, d_ram_bits_layer);
    }
    for (int k = 0; k < K; ++k) {
        dst_ids[(size_t) k * dst_s0 + (size_t) tok * dst_s1] = ids_loc[k];
        if (state_row) {
            state_row[2 + k] = perm_loc[k];
        }
    }
    if (state_row) {
        state_row[0] = (swapped > 0) ? 2 : 0;
        state_row[1] = (int8_t) keep_k;
    }
}

__launch_bounds__(128, 1)
static __global__ void atlas_moe_renorm_weights_kernel(
        const float * __restrict__ src,
        const int32_t * __restrict__ src_ids,
        float * __restrict__ dst,
        const int32_t * __restrict__ d_lut_layer,
        const uint64_t * __restrict__ d_ram_bits_layer,
        const int8_t * __restrict__ d_car_state,
        const int use_car_state,
        const int K,
        const int keep_k,
        const int n_tokens,
        const int is_512e,
        const int car_enabled,
        const int coldcap_active,
        const int entropy_k1_active,
        const float car_ratio,
        const int src_s1,
        const int src_s2,
        const int ids_s0,
        const int ids_s1,
        const int dst_s1,
        const int dst_s2) {
    const int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tokens) {
        return;
    }
    if (keep_k <= 1 || keep_k >= K) {
        for (int k = 0; k < K; ++k) {
            dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] =
                src[(size_t) k * src_s1 + (size_t) tok * src_s2];
        }
        return;
    }
    constexpr int MAX_K = 16;
    if (use_car_state && d_car_state && tok < kCarMaxTokens && K <= MAX_K) {
        const int8_t * state_row = d_car_state + tok * kCarStateStride;
        float w_orig[MAX_K];
        float w_loc[MAX_K];
        float sum_all = 0.0f;
        float orig_kept_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float v = src[(size_t) k * src_s1 + (size_t) tok * src_s2];
            w_orig[k] = v;
            sum_all += v;
            if (k < keep_k) {
                orig_kept_sum += v;
            }
        }
        const int mode = (int) state_row[0];
        if (mode == 1) {
            const float max_s = is_512e ? 1.8f : 1.35f;
            float s = (w_orig[0] > 1e-8f) ? (sum_all / w_orig[0]) : 1.0f;
            if (!isfinite(s) || s < 0.25f) s = 1.0f;
            if (s > max_s) s = max_s;
            dst[0 * dst_s1 + (size_t) tok * dst_s2] = w_orig[0] * s;
            for (int k = 1; k < K; ++k) {
                dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = 0.0f;
            }
            return;
        }
        for (int k = 0; k < K; ++k) {
            const int pk = (int) state_row[2 + k];
            w_loc[k] = (pk >= 0 && pk < K) ? w_orig[pk] : w_orig[k];
        }
        if (!is_512e) {
            if (mode == 2) {
                float new_kept_sum = 0.0f;
                for (int k = 0; k < keep_k; ++k) {
                    new_kept_sum += w_loc[k];
                }
                float scale = (new_kept_sum > 1e-8f) ? (orig_kept_sum / new_kept_sum) : 1.0f;
                if (!isfinite(scale) || scale < 1.0f) scale = 1.0f;
                if (scale > 1.25f) scale = 1.25f;
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < keep_k) ? (w_loc[k] * scale) : 0.0f;
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = w_orig[k];
                }
            }
            return;
        }
        float sum_kept = 0.0f;
        for (int k = 0; k < keep_k; ++k) {
            sum_kept += w_loc[k];
        }
        float scale = (sum_kept > 1e-8f || sum_kept < -1e-8f) ? (sum_all / sum_kept) : 1.0f;
        if (!isfinite(scale)) {
            scale = 1.0f;
        } else if (scale < 0.25f) {
            scale = 0.25f;
        } else if (scale > 2.5f) {
            scale = 2.5f;
        }
        for (int k = 0; k < K; ++k) {
            dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < keep_k) ? (w_loc[k] * scale) : 0.0f;
        }
        return;
    }
    if ((car_enabled || coldcap_active || entropy_k1_active) &&
        n_tokens >= 1 && n_tokens <= kCarMaxTokens && src_ids != nullptr && K <= MAX_K) {
        int32_t ids_loc[MAX_K];
        float   w_loc[MAX_K];
        float sum_all = 0.0f;
        float orig_kept_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            ids_loc[k] = src_ids[(size_t) k * ids_s0 + (size_t) tok * ids_s1];
            const float v = src[(size_t) k * src_s1 + (size_t) tok * src_s2];
            w_loc[k] = v;
            sum_all += v;
            if (k < keep_k) {
                orig_kept_sum += v;
            }
        }
        if (atlas_can_entropy_k1_dev(w_loc, K, keep_k, entropy_k1_active && !is_512e)) {
            const float max_s = is_512e ? 1.8f : 1.35f;
            float s = (w_loc[0] > 1e-8f) ? (sum_all / w_loc[0]) : 1.0f;
            if (!isfinite(s) || s < 0.25f) s = 1.0f;
            if (s > max_s) s = max_s;
            dst[0 * dst_s1 + (size_t) tok * dst_s2] = w_loc[0] * s;
            for (int k = 1; k < K; ++k) {
                dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = 0.0f;
            }
            return;
        }
        int swapped = 0;
        if (car_enabled || coldcap_active) {
            swapped = atlas_car_rank1_anchor_swap_dev<MAX_K>(
                ids_loc, w_loc, nullptr, K, keep_k, n_tokens, is_512e, car_enabled, coldcap_active, car_ratio, d_lut_layer, d_ram_bits_layer);
        }
        if (!is_512e) {
            if (swapped > 0) {
                float new_kept_sum = 0.0f;
                for (int k = 0; k < keep_k; ++k) {
                    new_kept_sum += w_loc[k];
                }
                float scale = (new_kept_sum > 1e-8f) ? (orig_kept_sum / new_kept_sum) : 1.0f;
                if (!isfinite(scale) || scale < 1.0f) scale = 1.0f;
                if (scale > 1.25f) scale = 1.25f;
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < keep_k) ? (w_loc[k] * scale) : 0.0f;
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] =
                        src[(size_t) k * src_s1 + (size_t) tok * src_s2];
                }
            }
            return;
        }
        float sum_kept = 0.0f;
        for (int k = 0; k < keep_k; ++k) {
            sum_kept += w_loc[k];
        }
        float scale = (sum_kept > 1e-8f || sum_kept < -1e-8f) ? (sum_all / sum_kept) : 1.0f;
        if (!isfinite(scale)) {
            scale = 1.0f;
        } else if (scale < 0.25f) {
            scale = 0.25f;
        } else if (scale > 2.5f) {
            scale = 2.5f;
        }
        for (int k = 0; k < K; ++k) {
            dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < keep_k) ? (w_loc[k] * scale) : 0.0f;
        }
        return;
    }
    if (!is_512e) {
        for (int k = 0; k < K; ++k) {
            dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] =
                src[(size_t) k * src_s1 + (size_t) tok * src_s2];
        }
        return;
    }
    float sum_all = 0.0f;
    float sum_kept = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float v = src[(size_t) k * src_s1 + (size_t) tok * src_s2];
        sum_all += v;
        if (k < keep_k) {
            sum_kept += v;
        }
    }
    float scale = (sum_kept > 1e-8f || sum_kept < -1e-8f) ? (sum_all / sum_kept) : 1.0f;
    if (!isfinite(scale)) {
        scale = 1.0f;
    } else if (scale < 0.25f) {
        scale = 0.25f;
    } else if (scale > 2.5f) {
        scale = 2.5f;
    }
    for (int k = 0; k < K; ++k) {
        dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < keep_k)
            ? (src[(size_t) k * src_s1 + (size_t) tok * src_s2] * scale)
            : 0.0f;
    }
}

void ggml_cuda_op_atlas_moe_car_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * sel = dst->src[0];
    const ggml_tensor * w   = dst->src[1];
    const int layer         = dst->op_params[8];
    const int64_t n_as      = dst->op_params[9];
    const int is_122b       = dst->op_params[10];
    const int K             = (int) dst->ne[0];
    const int n_tokens      = (int) dst->ne[1];
    const int keep_k        = ggml_atlas_get_moe_keep_k(layer, K, n_as, is_122b, n_tokens, ggml_atlas_get_is_speculative());

    const int ids_s0 = (int) (sel->nb[0] / sizeof(int32_t));
    const int ids_s1 = (int) (sel->nb[1] / sizeof(int32_t));
    const int w_s1   = w ? (int) (w->nb[1] / sizeof(float)) : 0;
    const int w_s2   = w ? (int) (w->nb[2] / sizeof(float)) : 0;
    const int dst_s0 = (int) (dst->nb[0] / sizeof(int32_t));
    const int dst_s1 = (int) (dst->nb[1] / sizeof(int32_t));

    const int32_t * d_lut_layer = (g_state.d_vram_lut && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (g_state.d_vram_lut + (size_t) layer * ATLAS_MAX_EXPERTS) : nullptr;
    const uint64_t * d_ram_layer = (g_state.d_ram_resident_bits && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (g_state.d_ram_resident_bits + (size_t) layer * 8) : nullptr;

    const int is_512e = (n_as >= 512) ? 1 : 0;
    const int n_layers_opt = ggml_atlas_get_n_layers();
    const int max_opt_layer = (n_layers_opt > 4) ? (n_layers_opt - 2) : 46;
    const int in_window = (ggml_atlas_get_is_decode() && ggml_atlas_get_decode_step() > 4 && layer >= 2 && layer < max_opt_layer) ? 1 : 0;
    const int car_active = (in_window && ggml_atlas_get_car_enabled()) ? 1 : 0;
    const int coldcap_active = (in_window && ggml_atlas_get_coldcap() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;
    const int ek1_active = (in_window && !is_512e && ggml_atlas_get_entropy_k1() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;

    if (!g_state.d_car_state) {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        if (!g_state.d_car_state) {
            if (cudaMalloc(&g_state.d_car_state, (size_t) kCarMaxTokens * kCarStateStride) != cudaSuccess) {
                g_state.d_car_state = nullptr;
            }
        }
    }

    atlas_stream_wait_sync_event(ctx.stream());
    const int blocks = (n_tokens + 127) / 128;
    atlas_moe_car_select_kernel<<<blocks, 128, 0, ctx.stream()>>>(
        (const int32_t *) sel->data,
        w ? (const float *) w->data : nullptr,
        (int32_t *) dst->data,
        d_lut_layer,
        d_ram_layer,
        g_state.d_car_state,
        K,
        keep_k,
        n_tokens,
        is_512e,
        car_active,
        coldcap_active,
        ek1_active,
        ggml_atlas_get_car_ratio(),
        ids_s0,
        ids_s1,
        w_s1,
        w_s2,
        dst_s0,
        dst_s1);
    CUDA_CHECK(cudaGetLastError());
    {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        g_state.last_car_valid   = (g_state.d_car_state != nullptr && n_tokens >= 1 && n_tokens <= kCarMaxTokens && K <= 16);
        g_state.last_car_layer   = layer;
        g_state.last_car_K       = K;
        g_state.last_car_ntok    = n_tokens;
        g_state.last_car_keep_k  = keep_k;
        g_state.last_car_sel_ptr = sel->data;
        g_state.last_car_w_ptr   = w ? w->data : nullptr;
    }
    atlas_stream_record_compute_done(ctx.stream());
}

void ggml_cuda_op_atlas_moe_renorm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const ggml_tensor * sel = (dst->src[1] && dst->src[1]->type == GGML_TYPE_I32) ? dst->src[1] : nullptr;
    const int layer         = dst->op_params[8];
    const int64_t n_as      = dst->op_params[9];
    const int is_122b       = dst->op_params[10];
    const int K             = (int) dst->ne[1];
    const int n_tokens      = (int) dst->ne[2];

    int use_car_state = 0;
    int keep_k = 0;
    {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        if (g_state.last_car_valid &&
            g_state.d_car_state != nullptr &&
            g_state.last_car_layer == layer &&
            g_state.last_car_K == K &&
            g_state.last_car_ntok == n_tokens &&
            sel != nullptr &&
            g_state.last_car_sel_ptr == sel->data &&
            g_state.last_car_w_ptr == src->data &&
            n_tokens >= 1 && n_tokens <= kCarMaxTokens && K <= 16) {
            use_car_state = 1;
            keep_k = g_state.last_car_keep_k;
        }
        g_state.last_car_valid = false;
    }
    if (!use_car_state) {
        keep_k = ggml_atlas_get_moe_keep_k(layer, K, n_as, is_122b, n_tokens, ggml_atlas_get_is_speculative());
    }

    const int src_s1 = (int) (src->nb[1] / sizeof(float));
    const int src_s2 = (int) (src->nb[2] / sizeof(float));
    const int ids_s0 = sel ? (int) (sel->nb[0] / sizeof(int32_t)) : 0;
    const int ids_s1 = sel ? (int) (sel->nb[1] / sizeof(int32_t)) : 0;
    const int dst_s1 = (int) (dst->nb[1] / sizeof(float));
    const int dst_s2 = (int) (dst->nb[2] / sizeof(float));

    const int32_t * d_lut_layer = (g_state.d_vram_lut && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (g_state.d_vram_lut + (size_t) layer * ATLAS_MAX_EXPERTS) : nullptr;
    const uint64_t * d_ram_layer = (g_state.d_ram_resident_bits && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (g_state.d_ram_resident_bits + (size_t) layer * 8) : nullptr;

    const int is_512e = (n_as >= 512) ? 1 : 0;
    const int n_layers_opt = ggml_atlas_get_n_layers();
    const int max_opt_layer = (n_layers_opt > 4) ? (n_layers_opt - 2) : 46;
    const int in_window = (ggml_atlas_get_is_decode() && ggml_atlas_get_decode_step() > 4 && layer >= 2 && layer < max_opt_layer) ? 1 : 0;
    const int car_active = (in_window && ggml_atlas_get_car_enabled()) ? 1 : 0;
    const int coldcap_active = (in_window && ggml_atlas_get_coldcap() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;
    const int ek1_active = (in_window && !is_512e && ggml_atlas_get_entropy_k1() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;

    if (!use_car_state) {
        atlas_stream_wait_sync_event(ctx.stream());
    }
    const int blocks = (n_tokens + 127) / 128;
    atlas_moe_renorm_weights_kernel<<<blocks, 128, 0, ctx.stream()>>>(
        (const float *) src->data,
        sel ? (const int32_t *) sel->data : nullptr,
        (float *) dst->data,
        d_lut_layer,
        d_ram_layer,
        g_state.d_car_state,
        use_car_state,
        K,
        keep_k,
        n_tokens,
        is_512e,
        car_active,
        coldcap_active,
        ek1_active,
        ggml_atlas_get_car_ratio(),
        src_s1,
        src_s2,
        ids_s0,
        ids_s1,
        dst_s1,
        dst_s2);
    CUDA_CHECK(cudaGetLastError());
    atlas_stream_record_compute_done(ctx.stream());
}

extern "C" {

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_arena(
        uint64_t vram_dev_base, size_t slot_stride_bytes, int n_layers) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (vram_dev_base == 0 || slot_stride_bytes == 0 || n_layers <= 0) {
        g_state.vram_dev_base     = nullptr;
        g_state.slot_stride_bytes = 0;
        g_state.n_layers          = 0;
        g_state.last_car_valid    = false;
        ggml_atlas_clear_vram_resident();
        std::memset(g_state.layer_has_meta, 0, sizeof(g_state.layer_has_meta));
        std::memset(g_state.layer_cached_count, 0, sizeof(g_state.layer_cached_count));
        std::fill(&g_state.lut_shadow[0][0], &g_state.lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
        if (g_state.d_vram_lut) {
            if (atlas_ensure_sync_resources_locked()) {
                atlas_sync_stream_prepare_h2d_locked();
                cudaMemsetAsync(g_state.d_vram_lut, 0xFF, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, g_state.sync_stream);
                atlas_sync_stream_finish_h2d_locked();
            } else {
                cudaMemset(g_state.d_vram_lut, 0xFF, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS);
            }
        }
        return true;
    }
    if (!atlas_ensure_sync_resources_locked()) {
        return false;
    }
    if (!g_state.d_vram_lut) {
        if (cudaMalloc(&g_state.d_vram_lut, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS) != cudaSuccess) {
            g_state.d_vram_lut = nullptr;
            return false;
        }
    }
    if (!g_state.h_lut_pinned) {
        if (cudaHostAlloc(&g_state.h_lut_pinned, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_lut_pinned = nullptr;
            return false;
        }
    }
    if (!g_state.d_flags) {
        if (cudaMalloc(&g_state.d_flags, sizeof(int32_t) * 2) != cudaSuccess) {
            g_state.d_flags = nullptr;
            return false;
        }
    }
    if (!g_state.h_flags_pinned) {
        if (cudaHostAlloc(&g_state.h_flags_pinned, sizeof(int32_t) * 2, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_flags_pinned = nullptr;
            return false;
        }
    }
    atlas_sync_stream_prepare_h2d_locked();
    g_state.h_flags_pinned[0] = g_state.active.load(std::memory_order_acquire);
    g_state.h_flags_pinned[1] = g_state.is_decode.load(std::memory_order_acquire);
    cudaMemcpyAsync(g_state.d_flags, g_state.h_flags_pinned, sizeof(int32_t) * 2, cudaMemcpyHostToDevice, g_state.sync_stream);
    cudaMemsetAsync(g_state.d_vram_lut, 0xFF, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, g_state.sync_stream);
    atlas_sync_stream_finish_h2d_locked();

    std::fill(&g_state.lut_shadow[0][0], &g_state.lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
    std::memset(g_state.layer_has_meta, 0, sizeof(g_state.layer_has_meta));
    std::memset(g_state.layer_cached_count, 0, sizeof(g_state.layer_cached_count));
    g_state.vram_dev_base     = (const char *) (uintptr_t) vram_dev_base;
    g_state.slot_stride_bytes = slot_stride_bytes;
    g_state.n_layers          = std::min(n_layers, ATLAS_MAX_LAYERS);
    return true;
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_layer_meta(
        int layer, int32_t gate_type, int32_t up_type, int32_t down_type,
        int64_t n_embd, int64_t n_ff,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS || n_embd <= 0 || n_ff <= 0) {
        return false;
    }
    if (!atlas_is_supported_quant_type(gate_type) ||
        !atlas_is_supported_quant_type(up_type) ||
        !atlas_is_supported_quant_type(down_type)) {
        g_state.layer_has_meta[layer] = 0;
        return false;
    }
    if (n_embd % ggml_blck_size((ggml_type) gate_type) != 0 ||
        n_embd % ggml_blck_size((ggml_type) up_type)   != 0 ||
        n_ff   % ggml_blck_size((ggml_type) down_type) != 0) {
        g_state.layer_has_meta[layer] = 0;
        return false;
    }
    ggml_atlas_moe_layer_meta_cuh m{};
    m.gate_type   = gate_type;
    m.up_type     = up_type;
    m.down_type   = down_type;
    m.n_embd      = n_embd;
    m.n_ff        = n_ff;
    m.gate_offset = gate_offset;
    m.up_offset   = up_offset;
    m.down_offset = down_offset;
    g_state.layer_meta[layer]     = m;
    g_state.layer_has_meta[layer] = 1;
    return true;
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_sync_lut(
        const int32_t * lut_flat, int n_layers, int max_experts) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (!lut_flat || !g_state.d_vram_lut || n_layers <= 0 || max_experts <= 0) {
        return;
    }
    if (!atlas_ensure_sync_resources_locked()) {
        return;
    }
    if (!g_state.h_lut_pinned) {
        if (cudaHostAlloc(&g_state.h_lut_pinned, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_lut_pinned = nullptr;
            return;
        }
    }
    const int nl = std::min(n_layers, ATLAS_MAX_LAYERS);
    const int ne = std::min(max_experts, ATLAS_MAX_EXPERTS);
    bool any_dirty = false;
    for (int l = 0; l < nl; ++l) {
        const int32_t * row = lut_flat + (size_t) l * max_experts;
        if (std::memcmp(g_state.lut_shadow[l], row, size_t(ne) * sizeof(int32_t)) != 0) {
            if (!any_dirty) {
                atlas_sync_stream_prepare_h2d_locked();
                any_dirty = true;
            }
            int cnt = 0;
            int32_t * pinned_row = g_state.h_lut_pinned + (size_t) l * ATLAS_MAX_EXPERTS;
            for (int e = 0; e < ne; ++e) {
                g_state.lut_shadow[l][e] = row[e];
                pinned_row[e] = row[e];
                if (row[e] >= 0) {
                    ++cnt;
                }
            }
            g_state.layer_cached_count[l] = cnt;
            cudaMemcpyAsync(
                g_state.d_vram_lut + (size_t) l * ATLAS_MAX_EXPERTS,
                pinned_row,
                size_t(ne) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                g_state.sync_stream);
        }
    }
    if (any_dirty) {
        atlas_sync_stream_finish_h2d_locked();
        ggml_atlas_sync_vram_lut_i32(lut_flat, nl, max_experts);
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_active(int active) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    const int v = active ? 1 : 0;
    g_state.active.store(v, std::memory_order_release);
    if (g_state.d_flags && atlas_ensure_sync_resources_locked()) {
        if (!g_state.h_flags_pinned) {
            if (cudaHostAlloc(&g_state.h_flags_pinned, sizeof(int32_t) * 2, cudaHostAllocDefault) != cudaSuccess) {
                g_state.h_flags_pinned = nullptr;
                return;
            }
        }
        atlas_sync_stream_prepare_h2d_locked();
        g_state.h_flags_pinned[0] = v;
        cudaMemcpyAsync(g_state.d_flags, &g_state.h_flags_pinned[0], sizeof(int32_t), cudaMemcpyHostToDevice, g_state.sync_stream);
        atlas_sync_stream_finish_h2d_locked();
    }
}

GGML_BACKEND_API int ggml_backend_cuda_atlas_moe_is_active(void) {
    return (g_state.active.load(std::memory_order_acquire) != 0 &&
            g_state.vram_dev_base != nullptr &&
            g_state.d_vram_lut != nullptr) ? 1 : 0;
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_decode(int is_decode) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    const int v = is_decode ? 1 : 0;
    g_state.is_decode.store(v, std::memory_order_release);
    if (g_state.d_flags && atlas_ensure_sync_resources_locked()) {
        if (!g_state.h_flags_pinned) {
            if (cudaHostAlloc(&g_state.h_flags_pinned, sizeof(int32_t) * 2, cudaHostAllocDefault) != cudaSuccess) {
                g_state.h_flags_pinned = nullptr;
                return;
            }
        }
        atlas_sync_stream_prepare_h2d_locked();
        g_state.h_flags_pinned[1] = v;
        cudaMemcpyAsync(g_state.d_flags + 1, &g_state.h_flags_pinned[1], sizeof(int32_t), cudaMemcpyHostToDevice, g_state.sync_stream);
        atlas_sync_stream_finish_h2d_locked();
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_layer_mask(uint64_t layer_mask) {
    g_state.active_layer_mask.store(layer_mask, std::memory_order_release);
}

GGML_BACKEND_API uint64_t ggml_backend_cuda_atlas_moe_get_layer_mask(void) {
    return g_state.active_layer_mask.load(std::memory_order_acquire);
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_get_layer_mask_128(uint64_t * out_lo, uint64_t * out_hi) {
    if (out_lo) {
        *out_lo = g_state.active_layer_mask.load(std::memory_order_acquire);
    }
    if (out_hi) {
        *out_hi = g_state.active_layer_mask_hi.load(std::memory_order_acquire);
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_ram_bitmap(const uint64_t * bits_layers_x8) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (!bits_layers_x8) {
        if (g_state.d_ram_resident_bits && atlas_ensure_sync_resources_locked()) {
            atlas_sync_stream_prepare_h2d_locked();
            cudaMemsetAsync(g_state.d_ram_resident_bits, 0, sizeof(g_state.ram_bitmap_shadow), g_state.sync_stream);
            atlas_sync_stream_finish_h2d_locked();
        }
        std::memset(g_state.ram_bitmap_shadow, 0, sizeof(g_state.ram_bitmap_shadow));
        return;
    }
    if (!atlas_ensure_sync_resources_locked()) {
        return;
    }
    if (!g_state.d_ram_resident_bits) {
        if (cudaMalloc(&g_state.d_ram_resident_bits, sizeof(g_state.ram_bitmap_shadow)) != cudaSuccess) {
            g_state.d_ram_resident_bits = nullptr;
            return;
        }
        std::memset(g_state.ram_bitmap_shadow, 0xFF, sizeof(g_state.ram_bitmap_shadow));
    }
    if (!g_state.h_ram_bitmap_pinned) {
        if (cudaHostAlloc(&g_state.h_ram_bitmap_pinned, sizeof(g_state.ram_bitmap_shadow), cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_ram_bitmap_pinned = nullptr;
            return;
        }
    }
    const int cfg_layers = (g_state.n_layers > 0) ? g_state.n_layers : ggml_atlas_get_n_layers();
    const int copy_layers = std::max(1, std::min(cfg_layers, ATLAS_MAX_LAYERS));
    const size_t copy_bytes = (size_t) copy_layers * 8u * sizeof(uint64_t);
    bool dirty = (std::memcmp(g_state.ram_bitmap_shadow, bits_layers_x8, copy_bytes) != 0);
    if (!dirty && copy_layers < ATLAS_MAX_LAYERS) {
        for (int i = copy_layers * 8; i < ATLAS_MAX_LAYERS * 8; ++i) {
            if (g_state.ram_bitmap_shadow[i] != 0ULL) {
                dirty = true;
                break;
            }
        }
    }
    if (dirty) {
        atlas_sync_stream_prepare_h2d_locked();
        std::memcpy(g_state.ram_bitmap_shadow, bits_layers_x8, copy_bytes);
        if (copy_bytes < sizeof(g_state.ram_bitmap_shadow)) {
            std::memset((char *) g_state.ram_bitmap_shadow + copy_bytes, 0, sizeof(g_state.ram_bitmap_shadow) - copy_bytes);
        }
        std::memcpy(g_state.h_ram_bitmap_pinned, g_state.ram_bitmap_shadow, sizeof(g_state.ram_bitmap_shadow));
        cudaMemcpyAsync(
            g_state.d_ram_resident_bits,
            g_state.h_ram_bitmap_pinned,
            sizeof(g_state.ram_bitmap_shadow),
            cudaMemcpyHostToDevice,
            g_state.sync_stream);
        atlas_sync_stream_finish_h2d_locked();
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    g_state.active.store(0, std::memory_order_release);
    g_state.is_decode.store(0, std::memory_order_release);
    g_state.vram_dev_base     = nullptr;
    g_state.slot_stride_bytes = 0;
    g_state.n_layers          = 0;

    if (g_state.sync_stream) {
        if (g_state.has_compute_event && g_state.compute_done_event) {
            cudaStreamWaitEvent(g_state.sync_stream, g_state.compute_done_event, 0);
        }
        cudaStreamSynchronize(g_state.sync_stream);
    }
    if (g_state.d_vram_lut) {
        cudaFree(g_state.d_vram_lut);
        g_state.d_vram_lut = nullptr;
    }
    if (g_state.d_flags) {
        cudaFree(g_state.d_flags);
        g_state.d_flags = nullptr;
    }
    if (g_state.d_ram_resident_bits) {
        cudaFree(g_state.d_ram_resident_bits);
        g_state.d_ram_resident_bits = nullptr;
    }
    if (g_state.d_car_state) {
        cudaFree(g_state.d_car_state);
        g_state.d_car_state = nullptr;
    }
    g_state.last_car_valid = false;
    ggml_atlas_clear_vram_resident();
    if (g_state.h_lut_pinned) {
        cudaFreeHost(g_state.h_lut_pinned);
        g_state.h_lut_pinned = nullptr;
    }
    if (g_state.h_flags_pinned) {
        cudaFreeHost(g_state.h_flags_pinned);
        g_state.h_flags_pinned = nullptr;
    }
    if (g_state.h_ram_bitmap_pinned) {
        cudaFreeHost(g_state.h_ram_bitmap_pinned);
        g_state.h_ram_bitmap_pinned = nullptr;
    }
    if (g_state.sync_event) {
        cudaEventDestroy(g_state.sync_event);
        g_state.sync_event = nullptr;
    }
    if (g_state.compute_done_event) {
        cudaEventDestroy(g_state.compute_done_event);
        g_state.compute_done_event = nullptr;
    }
    if (g_state.sync_stream) {
        cudaStreamDestroy(g_state.sync_stream);
        g_state.sync_stream = nullptr;
    }
    g_state.has_compute_event = false;
    g_state.pending_sync_gen  = 0;
    g_state.last_waited_gen   = 0;
    std::memset(g_state.layer_has_meta, 0, sizeof(g_state.layer_has_meta));
    std::memset(g_state.layer_cached_count, 0, sizeof(g_state.layer_cached_count));
    std::memset(g_state.ram_bitmap_shadow, 0, sizeof(g_state.ram_bitmap_shadow));
    std::fill(&g_state.lut_shadow[0][0], &g_state.lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
}

} // extern "C"
