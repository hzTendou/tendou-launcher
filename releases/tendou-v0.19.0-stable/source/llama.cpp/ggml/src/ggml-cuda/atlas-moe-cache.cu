#include "atlas-moe-cache.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "ggml-cuda.h"
#include "ggml-atlas.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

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

static bool atlas_is_active_atlas_quant_type(int32_t t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

static bool atlas_is_grouped_homog_quant_type(int32_t t) {
    if (atlas_is_active_atlas_quant_type(t)) {
        return true;
    }
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static bool atlas_is_grouped_gate_up_quant_type(int32_t t) {
    return (t != GGML_TYPE_Q2_0) && atlas_is_active_atlas_quant_type(t);
}

#ifndef ATLAS_CUDA_OP_ROUTER_LOOKAHEAD
#define ATLAS_CUDA_OP_ROUTER_LOOKAHEAD 0x524C4B48 /* "RLKH" */
#endif

namespace {
constexpr int ATLAS_MAX_LAYERS       = GGML_ATLAS_MAX_LAYERS;
constexpr int ATLAS_MAX_EXPERTS      = 512;
constexpr int ATLAS_SCRATCH_SLOTS    = 16;
constexpr int ATLAS_PILOT_RING_SLOTS = 4;
constexpr int ATLAS_PILOT_MAX_K      = 16;
constexpr int ATLAS_MAX_TRACKED_STREAMS = 8;
constexpr int kCarMaxTokens          = 64;
constexpr int kCarStateStride        = 18; // [0]=mode, [1]=keep_k, [2..17]=perm[0..15]

static inline bool atlas_layer_mask_enabled(uint64_t mask_lo, uint64_t mask_hi, int layer) {
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS) {
        return false;
    }
    return (layer < 64) ? (((mask_lo >> layer) & 1ULL) != 0ULL)
                        : (((mask_hi >> (layer - 64)) & 1ULL) != 0ULL);
}

static inline bool atlas_stream_is_capturing(cudaStream_t stream) {
    if (ggml_atlas_get_cuda_graph_moe() == 0) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone);
}

struct AtlasLayerMetaSlot {
    std::atomic<uint64_t>         seq{0}; // even=stable, odd=writing
    int32_t                       has_meta = 0;
    ggml_atlas_moe_layer_meta_cuh meta{};
};

struct AtlasPilotLayerMailbox {
    cudaEvent_t           done_events[ATLAS_PILOT_RING_SLOTS] = {};
    uint64_t              slot_seqs[ATLAS_PILOT_RING_SLOTS] = {};
    int                   slot_n_ids[ATLAS_PILOT_RING_SLOTS] = {};
    std::atomic<uint64_t> write_seq{0};
    std::atomic<uint64_t> polled_seq{0};
    std::atomic<bool>     via_graph{false};
    std::atomic<int>      graph_n_ids{0};
};

struct AtlasStreamSyncSlot {
    std::atomic<uintptr_t> stream_key{0}; // (uintptr_t)stream + 1; 0 = empty
    std::atomic<uint64_t>  waited_sync_gen{0};
    std::atomic<uint64_t>  waited_h2d_gen{0};
    cudaEvent_t            compute_done_evt{nullptr};
    std::atomic<bool>      has_compute_evt{false};
};

// Stage A Track A1: Compact 64B live per-step dynamic controls for CUDA Graph replay without recapture
struct AtlasStepDynamicParams {
    int32_t active;
    int32_t is_decode;
    int32_t decode_step;
    int32_t is_speculative;
    int32_t syntax_guard;
    int32_t car_enabled;
    int32_t coldcap_enabled;
    int32_t ek1_enabled;
    int32_t n_layers;
    int32_t boost_level;
    int32_t dyn_k_level;
    int32_t mtp_k;
    int32_t spec_k;
    int32_t pf_k_cap;
    int32_t reasoning_k;
    float   car_ratio;
};
static_assert(sizeof(AtlasStepDynamicParams) == 64, "AtlasStepDynamicParams must be 64 bytes");

static int atlas_parse_env_int_host(const char * name, int def_val, int min_val, int max_val) {
    const char * env = std::getenv(name);
    if (!env || env[0] == '\0') {
        return def_val;
    }
    char * endp = nullptr;
    const long v = std::strtol(env, &endp, 10);
    if (endp == env) {
        return def_val;
    }
    if (v < (long) min_val) {
        return min_val;
    }
    if (v > (long) max_val) {
        return max_val;
    }
    return (int) v;
}

static __device__ __forceinline__ int atlas_device_get_moe_keep_k(
        const AtlasStepDynamicParams * p,
        int layer,
        int K,
        int64_t n_as,
        int is_122b,
        int n_tokens) {
    (void) n_tokens;
    if (K <= 1 || !p) {
        return K;
    }
    const int cur_n_layers = p->n_layers;
    const int n_trunk = (cur_n_layers >= 4 && cur_n_layers <= ATLAS_MAX_LAYERS) ? cur_n_layers : 48;
    if (layer >= n_trunk) {
        if (p->mtp_k > 0) {
            return (K < p->mtp_k) ? K : p->mtp_k;
        }
        if (n_as >= 256) {
            return (K < 2) ? K : 2;
        }
        return (K < 4) ? K : 4;
    }

    const int dyn_k       = p->dyn_k_level;
    const int spec_k      = p->spec_k;
    const int pf_k_cap    = p->pf_k_cap;
    const int reasoning_k = p->reasoning_k;

    if (!p->is_decode) {
        if (dyn_k <= 0) {
            return K;
        }
        if (layer >= 0 && layer < n_trunk && layer < ATLAS_MAX_LAYERS) {
            if (pf_k_cap > 0 && pf_k_cap < K) {
                if (is_122b && pf_k_cap == 2 && layer >= 2 && layer < n_trunk - 2) {
                    return 1;
                }
                const int eff = (n_as >= 512 && pf_k_cap < 2) ? 2 : pf_k_cap;
                return (K < eff) ? K : eff;
            }
            if (n_as >= 512) {
                return (K > 5) ? 5 : K;
            }
            if (K > 4) {
                return 4;
            }
        }
        return K;
    }

    if (p->is_speculative && spec_k > 0) {
        const int eff = (n_as >= 512 && spec_k < 2) ? 2 : spec_k;
        return (K < eff) ? K : eff;
    }

    if (dyn_k <= 0 || layer < 0 || layer >= n_trunk || layer >= ATLAS_MAX_LAYERS) {
        return K;
    }

    const int decode_step = p->decode_step;
    const int tail_2 = (n_trunk > 2) ? (n_trunk - 2) : 46;
    const int tail_4 = (n_trunk > 4) ? (n_trunk - 4) : 44;
    int res_k = K;

    if (is_122b && n_as <= 256) {
        if (layer < 2 || layer >= tail_2) {
            res_k = 2;
        } else if (decode_step > 48 && layer >= 20 && layer <= 25) {
            res_k = 2;
        } else {
            res_k = 1;
        }
        if (res_k < 1) res_k = 1;
        return (K < res_k) ? K : res_k;
    }

    if (n_as >= 512) {
        if (layer < 2) {
            return (K < 5) ? K : 5;
        }
        const int shifted_out_k2 = (layer == 16 || layer == 19 || layer == 25 || layer == 27);
        const int shifted_in_k3  = (layer == 32 || layer == 34 || layer == 35 || layer == 43);
        if (dyn_k >= 2) {
            if (layer >= 15 && layer <= 30 && !shifted_out_k2) {
                res_k = (decode_step <= 2) ? 5 : 4;
            } else if ((layer >= tail_4) || (layer >= 37 && layer < 40) || shifted_in_k3) {
                res_k = 4;
            } else {
                res_k = 3;
            }
        } else {
            if (layer >= 15 && layer <= 30) {
                res_k = (reasoning_k > 5) ? reasoning_k : 5;
            } else if ((layer >= tail_4) || (layer >= 37 && layer < 40) || (layer < 4) || shifted_in_k3) {
                res_k = 5;
            } else {
                res_k = 4;
            }
        }
        if (res_k < 1) res_k = 1;
        return (K < res_k) ? K : res_k;
    }

    if (layer < 2) {
        return (K < 2) ? K : 2;
    }
    if (dyn_k == 2) {
        if (layer >= 15 && layer <= 30) {
            res_k = reasoning_k;
        } else if ((layer >= tail_4) || (layer >= 37 && layer < 40)) {
            res_k = 2;
        } else {
            res_k = 1;
        }
    } else if (dyn_k >= 3) {
        if (layer >= 15 && layer <= 30) {
            res_k = reasoning_k;
        } else if (layer >= tail_4) {
            res_k = 2;
        } else {
            res_k = 1;
        }
    } else {
        if (layer >= 15 && layer <= 30) {
            res_k = reasoning_k;
        } else if ((layer >= tail_4) || (layer >= 37 && layer < 40) || (layer < 4)) {
            res_k = 3;
        } else {
            res_k = 2;
        }
    }
    if (res_k < 1) res_k = 1;
    return (K < res_k) ? K : res_k;
}

struct AtlasCudaMoeState {
    std::mutex                    mtx;
    std::atomic<int>              active{0};
    std::atomic<int>              is_decode{0};
    std::atomic<uint64_t>         active_layer_mask{~0ULL};
    std::atomic<uint64_t>         active_layer_mask_hi{~0ULL};
    std::atomic<int>              n_layers{0};
    // v0.19 .aexp v2: Dual-Pool Tier-0 VRAM Slab Arena (pool[0]=small, pool[1]=large)
    std::atomic<const char *>     vram_dev_base[2]{{nullptr}, {nullptr}};
    std::atomic<size_t>           slot_stride_bytes[2]{{0}, {0}};
    std::atomic<int>              vram_pool_slots[2]{{0}, {0}};
    std::atomic<AtlasVramSlotMeta *> d_slot_meta[2]{{nullptr}, {nullptr}};
    AtlasVramSlotMeta *           h_slot_meta_pinned[2] = {nullptr, nullptr};
    int                           slot_meta_cap[2] = {0, 0};
    std::vector<AtlasVramSlotMeta> slot_meta_shadow[2];
    std::atomic<int32_t *>        d_vram_lut{nullptr};
    std::atomic<int32_t *>        d_flags{nullptr}; // [0]=active, [1]=is_decode, [2]=pilot_lookahead
    std::atomic<uint64_t *>       d_ram_resident_bits{nullptr};
    std::atomic<int8_t *>         d_car_state{nullptr}; // [kCarMaxTokens][kCarStateStride]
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
    std::atomic<cudaEvent_t>      sync_event{nullptr};
    cudaEvent_t                   sync_meta_done_evt[2] = {nullptr, nullptr};
    cudaEvent_t                   sync_lut_done_evt = nullptr;
    std::atomic<uint64_t>         pending_sync_gen{0};
    std::atomic<int>              last_pilot_flag_synced{-1};
    AtlasStreamSyncSlot           stream_slots[ATLAS_MAX_TRACKED_STREAMS];
    uint64_t                      ram_bitmap_shadow[ATLAS_MAX_LAYERS * 8] = {};
    int32_t                       lut_shadow[ATLAS_MAX_LAYERS][ATLAS_MAX_EXPERTS];
    std::atomic<int>              layer_cached_count[ATLAS_MAX_LAYERS];
    AtlasLayerMetaSlot            layer_meta_slots[ATLAS_MAX_LAYERS];

    // Phase 3 / v0.19 .aexp v2: Co-Exec GPU scratch staging + per-slot mixed-precision metadata
    std::mutex                    scratch_mtx;
    std::atomic<const char *>     d_scratch_base{nullptr};
    std::atomic<int32_t *>        d_scratch_lut{nullptr};
    std::atomic<AtlasVramSlotMeta *> d_scratch_meta{nullptr};
    std::atomic<bool>             scratch_has_mixed_meta{false};
    AtlasVramSlotMeta *           h_scratch_meta_pinned = nullptr;
    std::atomic<int>              layer_scratch_count[ATLAS_MAX_LAYERS];
    std::atomic<size_t>           scratch_slot_stride{0};
    std::atomic<uint64_t>         h2d_1copy_count{0};
    std::atomic<uint64_t>         h2d_3copy_count{0};
    std::atomic<uint64_t>         h2d_direct_pinned_count{0};
    cudaStream_t                  h2d_stream = nullptr;
    std::atomic<cudaEvent_t>      h2d_event{nullptr};
    std::atomic<uint64_t>         pending_h2d_gen{0};
    int32_t *                     h_scratch_val_pinned = nullptr;
    int32_t *                     h_scratch_neg1_pinned = nullptr;
    uint8_t *                     h_scratch_stage_pinned = nullptr;
    size_t                        scratch_stage_pinned_bytes = 0;
    cudaEvent_t                   scratch_slot_h2d_events[ATLAS_SCRATCH_SLOTS] = {};
    int                           scratch_owner_layer[ATLAS_SCRATCH_SLOTS];
    int                           scratch_owner_expert[ATLAS_SCRATCH_SLOTS];
    int                           scratch_next_slot = 0;
    int32_t                       scratch_lut_shadow[ATLAS_MAX_LAYERS][ATLAS_MAX_EXPERTS];

    // Phase 2: PILOT-Next Lookahead D2H mailbox
    std::mutex                    pilot_mtx;
    std::atomic<bool>             pilot_resources_ready{false};
    std::atomic<int32_t *>        h_pilot_mailbox_pinned{nullptr};
    std::atomic<int32_t *>        d_pilot_topk{nullptr};
    cudaStream_t                  d2h_stream = nullptr;
    cudaEvent_t                   pilot_compute_event = nullptr;
    AtlasPilotLayerMailbox        pilot_mailbox[ATLAS_MAX_LAYERS];

    // Stage A Track A1: CUDA Graph dynamic step parameters & via_graph PILOT sync
    static constexpr int          kStepParamsRingSlots = 4;
    std::mutex                    step_params_mtx;
    std::atomic<AtlasStepDynamicParams *> d_step_params{nullptr};
    AtlasStepDynamicParams *      h_step_params_pinned = nullptr;
    cudaEvent_t                   step_params_h2d_events[kStepParamsRingSlots] = {};
    uint64_t                      step_params_seq = 0;
    std::atomic<bool>             pilot_via_graph_armed{false};
    std::atomic<cudaEvent_t>      pilot_graph_done_evt{nullptr};
    std::atomic<uint64_t>         pilot_graph_seq{0};

    AtlasCudaMoeState() {
        std::fill(&lut_shadow[0][0], &lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
        std::fill(&scratch_lut_shadow[0][0], &scratch_lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
        std::fill(scratch_owner_layer, scratch_owner_layer + ATLAS_SCRATCH_SLOTS, -1);
        std::fill(scratch_owner_expert, scratch_owner_expert + ATLAS_SCRATCH_SLOTS, -1);
    }
};

static AtlasCudaMoeState g_state;

static bool atlas_read_layer_meta_lockless(int layer, ggml_atlas_moe_layer_meta_cuh & out_meta) {
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS) {
        return false;
    }
    const AtlasLayerMetaSlot & slot = g_state.layer_meta_slots[layer];
    for (int retry = 0; retry < 1024; ++retry) {
        const uint64_t s0 = slot.seq.load(std::memory_order_acquire);
        if (s0 & 1ULL) {
            continue;
        }
        const int32_t has = slot.has_meta;
        const ggml_atlas_moe_layer_meta_cuh m = slot.meta;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if (s0 == s1) {
            if (has) {
                out_meta = m;
            }
            return has != 0;
        }
    }
    return false;
}

static void atlas_write_layer_meta_locked(int layer, int32_t has_meta, const ggml_atlas_moe_layer_meta_cuh * m) {
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS) {
        return;
    }
    AtlasLayerMetaSlot & slot = g_state.layer_meta_slots[layer];
    slot.seq.fetch_add(1, std::memory_order_acq_rel);
    slot.has_meta = has_meta;
    if (m) {
        slot.meta = *m;
    } else {
        slot.meta = {};
    }
    slot.seq.fetch_add(1, std::memory_order_release);
}

static bool atlas_ensure_sync_resources_locked() {
    if (!g_state.sync_stream) {
        if (cudaStreamCreateWithFlags(&g_state.sync_stream, cudaStreamNonBlocking) != cudaSuccess) {
            g_state.sync_stream = nullptr;
            return false;
        }
    }
    if (!g_state.sync_event.load(std::memory_order_relaxed)) {
        cudaEvent_t evt = nullptr;
        if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) != cudaSuccess) {
            return false;
        }
        g_state.sync_event.store(evt, std::memory_order_release);
    }
    for (int p = 0; p < 2; ++p) {
        if (!g_state.sync_meta_done_evt[p]) {
            cudaEvent_t evt = nullptr;
            if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) == cudaSuccess) {
                g_state.sync_meta_done_evt[p] = evt;
            }
        }
    }
    if (!g_state.sync_lut_done_evt) {
        cudaEvent_t evt = nullptr;
        if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) == cudaSuccess) {
            g_state.sync_lut_done_evt = evt;
        }
    }
    return true;
}

static void atlas_wait_all_compute_done(cudaStream_t dst_stream) {
    if (!dst_stream) {
        return;
    }
    for (int i = 0; i < ATLAS_MAX_TRACKED_STREAMS; ++i) {
        AtlasStreamSyncSlot & slot = g_state.stream_slots[i];
        if (slot.stream_key.load(std::memory_order_acquire) != 0 &&
            slot.has_compute_evt.load(std::memory_order_acquire) &&
            slot.compute_done_evt) {
            cudaStreamWaitEvent(dst_stream, slot.compute_done_evt, 0);
        }
    }
}

static int atlas_get_stream_slot(cudaStream_t stream) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(stream) + 1ULL;
    for (int i = 0; i < ATLAS_MAX_TRACKED_STREAMS; ++i) {
        if (g_state.stream_slots[i].stream_key.load(std::memory_order_acquire) == key) {
            return i;
        }
    }
    std::lock_guard<std::mutex> lk(g_state.mtx);
    for (int i = 0; i < ATLAS_MAX_TRACKED_STREAMS; ++i) {
        if (g_state.stream_slots[i].stream_key.load(std::memory_order_relaxed) == key) {
            return i;
        }
    }
    for (int i = 0; i < ATLAS_MAX_TRACKED_STREAMS; ++i) {
        AtlasStreamSyncSlot & slot = g_state.stream_slots[i];
        if (slot.stream_key.load(std::memory_order_relaxed) == 0) {
            if (!slot.compute_done_evt) {
                cudaEvent_t evt = nullptr;
                if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) == cudaSuccess) {
                    slot.compute_done_evt = evt;
                }
            }
            slot.waited_sync_gen.store(0, std::memory_order_relaxed);
            slot.waited_h2d_gen.store(0, std::memory_order_relaxed);
            slot.has_compute_evt.store(false, std::memory_order_relaxed);
            slot.stream_key.store(key, std::memory_order_release);
            return i;
        }
    }
    return -1;
}

static void atlas_sync_stream_prepare_h2d_locked() {
    if (g_state.sync_stream) {
        // Wait for any previous H2D from pinned staging to complete before mutating pinned memory.
        cudaStreamSynchronize(g_state.sync_stream);
        atlas_wait_all_compute_done(g_state.sync_stream);
    }
}

static void atlas_sync_stream_finish_h2d_locked() {
    cudaEvent_t sevt = g_state.sync_event.load(std::memory_order_relaxed);
    if (g_state.sync_stream && sevt) {
        cudaEventRecord(sevt, g_state.sync_stream);
        g_state.pending_sync_gen.fetch_add(1, std::memory_order_release);
    }
}

static bool atlas_ensure_flags_locked() {
    if (!atlas_ensure_sync_resources_locked()) {
        return false;
    }
    bool need_sync = false;
    if (!g_state.d_flags.load(std::memory_order_relaxed)) {
        int32_t * df = nullptr;
        if (cudaMalloc(&df, sizeof(int32_t) * 3) != cudaSuccess) {
            return false;
        }
        g_state.d_flags.store(df, std::memory_order_release);
        need_sync = true;
    }
    if (!g_state.h_flags_pinned) {
        if (cudaHostAlloc(&g_state.h_flags_pinned, sizeof(int32_t) * 3, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_flags_pinned = nullptr;
            return false;
        }
        need_sync = true;
    }
    if (need_sync) {
        const int pilot = ggml_atlas_get_pilot_lookahead() ? 1 : 0;
        atlas_sync_stream_prepare_h2d_locked();
        g_state.h_flags_pinned[0] = g_state.active.load(std::memory_order_acquire);
        g_state.h_flags_pinned[1] = g_state.is_decode.load(std::memory_order_acquire);
        g_state.h_flags_pinned[2] = pilot;
        g_state.last_pilot_flag_synced.store(pilot, std::memory_order_release);
        cudaMemcpyAsync(g_state.d_flags.load(std::memory_order_relaxed), g_state.h_flags_pinned,
                        sizeof(int32_t) * 3, cudaMemcpyHostToDevice, g_state.sync_stream);
        atlas_sync_stream_finish_h2d_locked();
    }
    return true;
}

static void atlas_stream_wait_sync_event(cudaStream_t stream) {
    if (atlas_stream_is_capturing(stream)) {
        return;
    }
    const uint64_t pgen = g_state.pending_sync_gen.load(std::memory_order_acquire);
    cudaEvent_t sevt = g_state.sync_event.load(std::memory_order_acquire);
    if (!sevt) {
        return;
    }
    const int idx = atlas_get_stream_slot(stream);
    if (idx < 0) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, sevt, 0));
        return;
    }
    const uint64_t wgen = g_state.stream_slots[idx].waited_sync_gen.load(std::memory_order_acquire);
    if (pgen != wgen) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, sevt, 0));
        g_state.stream_slots[idx].waited_sync_gen.store(pgen, std::memory_order_release);
    }
}

static void atlas_stream_wait_h2d_event(cudaStream_t stream) {
    if (atlas_stream_is_capturing(stream)) {
        return;
    }
    const uint64_t pgen = g_state.pending_h2d_gen.load(std::memory_order_acquire);
    cudaEvent_t hevt = g_state.h2d_event.load(std::memory_order_acquire);
    if (!hevt) {
        return;
    }
    const int idx = atlas_get_stream_slot(stream);
    if (idx < 0) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, hevt, 0));
        return;
    }
    const uint64_t wgen = g_state.stream_slots[idx].waited_h2d_gen.load(std::memory_order_acquire);
    if (pgen != wgen) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, hevt, 0));
        g_state.stream_slots[idx].waited_h2d_gen.store(pgen, std::memory_order_release);
    }
}

static void atlas_stream_record_compute_done(cudaStream_t stream) {
    if (atlas_stream_is_capturing(stream)) {
        return;
    }
    const int idx = atlas_get_stream_slot(stream);
    if (idx >= 0 && g_state.stream_slots[idx].compute_done_evt) {
        CUDA_CHECK(cudaEventRecord(g_state.stream_slots[idx].compute_done_evt, stream));
        g_state.stream_slots[idx].has_compute_evt.store(true, std::memory_order_release);
    }
}

static bool atlas_ensure_pilot_resources_locked() {
    if (!g_state.h_pilot_mailbox_pinned.load(std::memory_order_relaxed)) {
        int32_t * hp = nullptr;
        const size_t bytes = (size_t) ATLAS_MAX_LAYERS * ATLAS_PILOT_RING_SLOTS * ATLAS_PILOT_MAX_K * sizeof(int32_t);
        if (cudaHostAlloc(&hp, bytes, cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }
        std::memset(hp, 0xFF, bytes);
        g_state.h_pilot_mailbox_pinned.store(hp, std::memory_order_release);
    }
    if (!g_state.d_pilot_topk.load(std::memory_order_relaxed)) {
        int32_t * dp = nullptr;
        const size_t bytes = (size_t) ATLAS_MAX_LAYERS * ATLAS_PILOT_RING_SLOTS * ATLAS_PILOT_MAX_K * sizeof(int32_t);
        if (cudaMalloc(&dp, bytes) != cudaSuccess) {
            return false;
        }
        cudaMemset(dp, 0xFF, bytes);
        g_state.d_pilot_topk.store(dp, std::memory_order_release);
    }
    if (!g_state.d2h_stream) {
        if (cudaStreamCreateWithFlags(&g_state.d2h_stream, cudaStreamNonBlocking) != cudaSuccess) {
            g_state.d2h_stream = nullptr;
            return false;
        }
    }
    if (!g_state.pilot_compute_event) {
        if (cudaEventCreateWithFlags(&g_state.pilot_compute_event, cudaEventDisableTiming) != cudaSuccess) {
            g_state.pilot_compute_event = nullptr;
            return false;
        }
    }
    if (!g_state.pilot_graph_done_evt.load(std::memory_order_relaxed)) {
        cudaEvent_t gevt = nullptr;
        if (cudaEventCreateWithFlags(&gevt, cudaEventDisableTiming) != cudaSuccess) {
            return false;
        }
        g_state.pilot_graph_done_evt.store(gevt, std::memory_order_release);
    }
    g_state.pilot_resources_ready.store(true, std::memory_order_release);
    return true;
}

static bool atlas_ensure_step_params_locked() {
    if (!g_state.d_step_params.load(std::memory_order_relaxed)) {
        AtlasStepDynamicParams * dp = nullptr;
        if (cudaMalloc(&dp, sizeof(AtlasStepDynamicParams)) != cudaSuccess) {
            return false;
        }
        cudaMemset(dp, 0, sizeof(AtlasStepDynamicParams));
        g_state.d_step_params.store(dp, std::memory_order_release);
    }
    if (!g_state.h_step_params_pinned) {
        AtlasStepDynamicParams * hp = nullptr;
        if (cudaHostAlloc(&hp, sizeof(AtlasStepDynamicParams) * AtlasCudaMoeState::kStepParamsRingSlots, cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }
        std::memset(hp, 0, sizeof(AtlasStepDynamicParams) * AtlasCudaMoeState::kStepParamsRingSlots);
        g_state.h_step_params_pinned = hp;
    }
    for (int i = 0; i < AtlasCudaMoeState::kStepParamsRingSlots; ++i) {
        if (!g_state.step_params_h2d_events[i]) {
            if (cudaEventCreateWithFlags(&g_state.step_params_h2d_events[i], cudaEventDisableTiming) != cudaSuccess) {
                g_state.step_params_h2d_events[i] = nullptr;
                return false;
            }
        }
    }
    return true;
}

static AtlasStepDynamicParams * atlas_get_or_alloc_step_params(bool allow_alloc) {
    AtlasStepDynamicParams * dp = g_state.d_step_params.load(std::memory_order_acquire);
    if (!dp && allow_alloc) {
        std::lock_guard<std::mutex> lk(g_state.step_params_mtx);
        if (atlas_ensure_step_params_locked()) {
            dp = g_state.d_step_params.load(std::memory_order_acquire);
        }
    }
    return dp;
}

static bool atlas_ensure_slot_meta_locked(int pool_id, int n_slots) {
    if (pool_id < 0 || pool_id >= 2) {
        return false;
    }
    if (n_slots <= 0) {
        return true;
    }
    if (g_state.slot_meta_cap[pool_id] >= n_slots &&
        g_state.d_slot_meta[pool_id].load(std::memory_order_relaxed) != nullptr &&
        g_state.h_slot_meta_pinned[pool_id] != nullptr) {
        return true;
    }
    if (g_state.sync_stream) {
        atlas_wait_all_compute_done(g_state.sync_stream);
        cudaStreamSynchronize(g_state.sync_stream);
    }
    if (AtlasVramSlotMeta * old_d = g_state.d_slot_meta[pool_id].exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(old_d);
    }
    if (g_state.h_slot_meta_pinned[pool_id]) {
        cudaFreeHost(g_state.h_slot_meta_pinned[pool_id]);
        g_state.h_slot_meta_pinned[pool_id] = nullptr;
    }
    g_state.slot_meta_cap[pool_id] = 0;

    const size_t bytes = size_t(n_slots) * sizeof(AtlasVramSlotMeta);
    AtlasVramSlotMeta * d_meta = nullptr;
    if (cudaMalloc(&d_meta, bytes) != cudaSuccess || !d_meta) {
        return false;
    }
    AtlasVramSlotMeta * h_meta = nullptr;
    if (cudaHostAlloc(&h_meta, bytes, cudaHostAllocDefault) != cudaSuccess || !h_meta) {
        cudaFree(d_meta);
        return false;
    }
    const AtlasVramSlotMeta empty_sm{0u, 0u, 0u, -1, -1, -1, 0u};
    for (int i = 0; i < n_slots; ++i) {
        h_meta[i] = empty_sm;
    }
    g_state.slot_meta_shadow[pool_id].assign(size_t(n_slots), empty_sm);
    if (g_state.sync_stream) {
        atlas_sync_stream_prepare_h2d_locked();
        cudaMemcpyAsync(d_meta, h_meta, bytes, cudaMemcpyHostToDevice, g_state.sync_stream);
        if (g_state.sync_meta_done_evt[pool_id]) {
            cudaEventRecord(g_state.sync_meta_done_evt[pool_id], g_state.sync_stream);
        }
        atlas_sync_stream_finish_h2d_locked();
    } else {
        cudaMemcpy(d_meta, h_meta, bytes, cudaMemcpyHostToDevice);
    }
    g_state.h_slot_meta_pinned[pool_id] = h_meta;
    g_state.slot_meta_cap[pool_id]      = n_slots;
    g_state.d_slot_meta[pool_id].store(d_meta, std::memory_order_release);
    return true;
}

static bool atlas_ensure_scratch_resources_locked(size_t slot_stride) {
    if (slot_stride == 0) {
        return false;
    }
    if (!g_state.h2d_stream) {
        if (cudaStreamCreateWithFlags(&g_state.h2d_stream, cudaStreamNonBlocking) != cudaSuccess) {
            g_state.h2d_stream = nullptr;
            return false;
        }
    }
    if (!g_state.h2d_event.load(std::memory_order_relaxed)) {
        cudaEvent_t evt = nullptr;
        if (cudaEventCreateWithFlags(&evt, cudaEventDisableTiming) != cudaSuccess) {
            return false;
        }
        g_state.h2d_event.store(evt, std::memory_order_release);
    }
    if (!g_state.h_scratch_val_pinned) {
        if (cudaHostAlloc(&g_state.h_scratch_val_pinned, sizeof(int32_t) * ATLAS_SCRATCH_SLOTS, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_scratch_val_pinned = nullptr;
            return false;
        }
        for (int s = 0; s < ATLAS_SCRATCH_SLOTS; ++s) {
            g_state.h_scratch_val_pinned[s] = s;
        }
    }
    if (!g_state.h_scratch_neg1_pinned) {
        if (cudaHostAlloc(&g_state.h_scratch_neg1_pinned, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_scratch_neg1_pinned = nullptr;
            return false;
        }
        *g_state.h_scratch_neg1_pinned = -1;
    }
    if (!g_state.h_scratch_meta_pinned) {
        if (cudaHostAlloc(&g_state.h_scratch_meta_pinned, sizeof(AtlasVramSlotMeta) * ATLAS_SCRATCH_SLOTS, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_scratch_meta_pinned = nullptr;
            return false;
        }
        const AtlasVramSlotMeta empty_sm{0u, 0u, 0u, -1, -1, -1, 0u};
        for (int s = 0; s < ATLAS_SCRATCH_SLOTS; ++s) {
            g_state.h_scratch_meta_pinned[s] = empty_sm;
        }
    }
    if (!g_state.d_scratch_meta.load(std::memory_order_relaxed)) {
        AtlasVramSlotMeta * dmeta = nullptr;
        const size_t meta_bytes = sizeof(AtlasVramSlotMeta) * ATLAS_SCRATCH_SLOTS;
        if (cudaMalloc(&dmeta, meta_bytes) != cudaSuccess) {
            return false;
        }
        cudaMemcpyAsync(dmeta, g_state.h_scratch_meta_pinned, meta_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
        g_state.d_scratch_meta.store(dmeta, std::memory_order_release);
    }
    if (!g_state.d_scratch_lut.load(std::memory_order_relaxed)) {
        int32_t * dlut = nullptr;
        const size_t lut_bytes = sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS;
        if (cudaMalloc(&dlut, lut_bytes) != cudaSuccess) {
            return false;
        }
        cudaMemsetAsync(dlut, 0xFF, lut_bytes, g_state.h2d_stream);
        g_state.d_scratch_lut.store(dlut, std::memory_order_release);
    }
    const char * cur_base = g_state.d_scratch_base.load(std::memory_order_relaxed);
    const size_t cur_stride = g_state.scratch_slot_stride.load(std::memory_order_relaxed);
    if (!cur_base || cur_stride != slot_stride) {
        if (cur_base) {
            cudaStreamSynchronize(g_state.h2d_stream);
            cudaFree((void *) cur_base);
            g_state.d_scratch_base.store(nullptr, std::memory_order_release);
        }
        if (g_state.h_scratch_stage_pinned) {
            cudaFreeHost(g_state.h_scratch_stage_pinned);
            g_state.h_scratch_stage_pinned = nullptr;
            g_state.scratch_stage_pinned_bytes = 0;
        }
        void * new_base = nullptr;
        if (cudaMalloc(&new_base, slot_stride * ATLAS_SCRATCH_SLOTS) != cudaSuccess) {
            g_state.scratch_slot_stride.store(0, std::memory_order_release);
            return false;
        }
        g_state.scratch_slot_stride.store(slot_stride, std::memory_order_release);
        g_state.d_scratch_base.store((const char *) new_base, std::memory_order_release);
    }
    if (!g_state.h_scratch_stage_pinned) {
        const size_t stage_bytes = slot_stride * ATLAS_SCRATCH_SLOTS;
        uint8_t * h_stage = nullptr;
        if (cudaHostAlloc(&h_stage, stage_bytes, cudaHostAllocDefault) == cudaSuccess && h_stage) {
            g_state.h_scratch_stage_pinned = h_stage;
            g_state.scratch_stage_pinned_bytes = stage_bytes;
        } else {
            g_state.h_scratch_stage_pinned = nullptr;
            g_state.scratch_stage_pinned_bytes = 0;
        }
    }
    for (int s = 0; s < ATLAS_SCRATCH_SLOTS; ++s) {
        if (!g_state.scratch_slot_h2d_events[s]) {
            if (cudaEventCreateWithFlags(&g_state.scratch_slot_h2d_events[s], cudaEventDisableTiming) != cudaSuccess) {
                g_state.scratch_slot_h2d_events[s] = nullptr;
            }
        }
    }
    return true;
}
} // namespace

template <ggml_type type>
static __device__ __noinline__ float atlas_warp_dot_single_t(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ y,
        const int row,
        const int ncols) {
    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);
    const int blocks_per_row  = ncols / qk;
    const int kbx_offset      = row * blocks_per_row;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    float acc = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        acc += vec_dot(vx, &y[kby], kbx_offset + kbx, kqs);
    }
    return warp_reduce_sum<warp_size>(acc);
}

template <ggml_type type>
static __device__ __noinline__ float2 atlas_warp_dot_pair_t(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const block_q8_1 * __restrict__ y,
        const int row,
        const int ncols) {
    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);
    const int blocks_per_row  = ncols / qk;
    const int kbx_offset      = row * blocks_per_row;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    float acc_gate = 0.0f;
    float acc_up   = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        acc_gate += vec_dot(vx_gate, &y[kby], kbx_offset + kbx, kqs);
        acc_up   += vec_dot(vx_up,   &y[kby], kbx_offset + kbx, kqs);
    }
    return make_float2(warp_reduce_sum<warp_size>(acc_gate), warp_reduce_sum<warp_size>(acc_up));
}

static __device__ __forceinline__ float atlas_warp_dot_dispatch(
        const int16_t type_id,
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ y,
        const int row,
        const int ncols) {
    switch ((ggml_type) type_id) {
        case GGML_TYPE_Q2_0:    return atlas_warp_dot_single_t<GGML_TYPE_Q2_0>(vx, y, row, ncols);
        case GGML_TYPE_Q4_0:    return atlas_warp_dot_single_t<GGML_TYPE_Q4_0>(vx, y, row, ncols);
        case GGML_TYPE_MXFP4:   return atlas_warp_dot_single_t<GGML_TYPE_MXFP4>(vx, y, row, ncols);
        case GGML_TYPE_Q4_K:    return atlas_warp_dot_single_t<GGML_TYPE_Q4_K>(vx, y, row, ncols);
        case GGML_TYPE_Q5_K:    return atlas_warp_dot_single_t<GGML_TYPE_Q5_K>(vx, y, row, ncols);
        case GGML_TYPE_Q6_K:    return atlas_warp_dot_single_t<GGML_TYPE_Q6_K>(vx, y, row, ncols);
        case GGML_TYPE_IQ2_XXS: return atlas_warp_dot_single_t<GGML_TYPE_IQ2_XXS>(vx, y, row, ncols);
        case GGML_TYPE_IQ2_XS:  return atlas_warp_dot_single_t<GGML_TYPE_IQ2_XS>(vx, y, row, ncols);
        case GGML_TYPE_IQ2_S:   return atlas_warp_dot_single_t<GGML_TYPE_IQ2_S>(vx, y, row, ncols);
        case GGML_TYPE_IQ3_XXS: return atlas_warp_dot_single_t<GGML_TYPE_IQ3_XXS>(vx, y, row, ncols);
        case GGML_TYPE_IQ3_S:   return atlas_warp_dot_single_t<GGML_TYPE_IQ3_S>(vx, y, row, ncols);
        case GGML_TYPE_IQ4_NL:  return atlas_warp_dot_single_t<GGML_TYPE_IQ4_NL>(vx, y, row, ncols);
        case GGML_TYPE_IQ4_XS:  return atlas_warp_dot_single_t<GGML_TYPE_IQ4_XS>(vx, y, row, ncols);
        default:                return 0.0f;
    }
}

static __device__ __forceinline__ float2 atlas_warp_dot_pair_dispatch(
        const int16_t type_id,
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const block_q8_1 * __restrict__ y,
        const int row,
        const int ncols) {
    switch ((ggml_type) type_id) {
        case GGML_TYPE_Q2_0:    return atlas_warp_dot_pair_t<GGML_TYPE_Q2_0>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_Q4_0:    return atlas_warp_dot_pair_t<GGML_TYPE_Q4_0>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_MXFP4:   return atlas_warp_dot_pair_t<GGML_TYPE_MXFP4>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_Q4_K:    return atlas_warp_dot_pair_t<GGML_TYPE_Q4_K>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_Q5_K:    return atlas_warp_dot_pair_t<GGML_TYPE_Q5_K>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_Q6_K:    return atlas_warp_dot_pair_t<GGML_TYPE_Q6_K>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ2_XXS: return atlas_warp_dot_pair_t<GGML_TYPE_IQ2_XXS>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ2_XS:  return atlas_warp_dot_pair_t<GGML_TYPE_IQ2_XS>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ2_S:   return atlas_warp_dot_pair_t<GGML_TYPE_IQ2_S>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ3_XXS: return atlas_warp_dot_pair_t<GGML_TYPE_IQ3_XXS>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ3_S:   return atlas_warp_dot_pair_t<GGML_TYPE_IQ3_S>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ4_NL:  return atlas_warp_dot_pair_t<GGML_TYPE_IQ4_NL>(vx_gate, vx_up, y, row, ncols);
        case GGML_TYPE_IQ4_XS:  return atlas_warp_dot_pair_t<GGML_TYPE_IQ4_XS>(vx_gate, vx_up, y, row, ncols);
        default:                return make_float2(0.0f, 0.0f);
    }
}

static __device__ __forceinline__ const char * atlas_resolve_vram_slot_dev(
        const int32_t expert_id,
        const int32_t * __restrict__ d_lut_layer,
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const AtlasVramSlotMeta * __restrict__ d_slot_meta0,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const AtlasVramSlotMeta * __restrict__ d_slot_meta1,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer,
        const AtlasVramSlotMeta * __restrict__ d_scratch_meta,
        const AtlasVramSlotMeta & fallback_meta,
        AtlasVramSlotMeta & out_meta) {
    out_meta = fallback_meta;
    if (expert_id < 0 || expert_id >= ATLAS_MAX_EXPERTS) {
        return nullptr;
    }
    const int32_t packed = d_lut_layer ? d_lut_layer[expert_id] : -1;
    if (packed >= 0) {
        const int pool_id  = (packed >> 24) & 1;
        const int slot_idx = packed & 0x00FFFFFF;
        const char * pbase = (pool_id == 0) ? vram_base0 : vram_base1;
        const size_t pstr  = (pool_id == 0) ? slot_stride0 : slot_stride1;
        const int    pcnt  = (pool_id == 0) ? pool0_slots : pool1_slots;
        if (pbase && pstr > 0 && (pcnt <= 0 || slot_idx < pcnt)) {
            const AtlasVramSlotMeta * pmeta = (pool_id == 0) ? d_slot_meta0 : d_slot_meta1;
            if (pmeta && (pcnt <= 0 || slot_idx < pcnt)) {
                const AtlasVramSlotMeta loaded = pmeta[slot_idx];
                if (loaded.gate_type >= 0 && loaded.up_type >= 0 && loaded.down_type >= 0) {
                    out_meta = loaded;
                }
            }
            return pbase + (size_t) slot_idx * pstr;
        }
    } else if (scratch_base && scratch_stride > 0 && d_scratch_lut_layer) {
        const int32_t sc_slot = d_scratch_lut_layer[expert_id];
        if (sc_slot >= 0 && sc_slot < ATLAS_SCRATCH_SLOTS) {
            if (d_scratch_meta) {
                const AtlasVramSlotMeta loaded = d_scratch_meta[sc_slot];
                if (loaded.gate_type >= 0 && loaded.up_type >= 0 && loaded.down_type >= 0) {
                    out_meta = loaded;
                }
            }
            return scratch_base + (size_t) sc_slot * scratch_stride;
        }
    }
    return nullptr;
}

__launch_bounds__(128, 1)
static __global__ void atlas_moe_cached_gate_up_kernel(
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const AtlasVramSlotMeta * __restrict__ d_slot_meta0,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const AtlasVramSlotMeta * __restrict__ d_slot_meta1,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer,
        const AtlasVramSlotMeta * __restrict__ d_scratch_meta,
        const AtlasVramSlotMeta fallback_meta,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const AtlasStepDynamicParams * __restrict__ d_step_params,
        const block_q8_1 * __restrict__ cur_q8_1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int K,
        const int ids_stride,
        const int cur_tok_blocks_stride,
        const int tok_offset,
        const int layer,
        const int64_t n_as,
        const int is_122b,
        const int n_tokens_total) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int k_idx = blockIdx.y;
    const int tok   = tok_offset + blockIdx.z;

    const size_t out_idx = ((size_t) tok * K + k_idx) * nrows + row;
    if (!d_flags || !d_flags[0] || !d_flags[1] ||
        (d_step_params && (!d_step_params->active || !d_step_params->is_decode))) {
        if (threadIdx.x == 0) {
            dst[out_idx] = 0.0f;
        }
        return;
    }
    if (d_step_params && n_as > 0) {
        const int live_eff_K = atlas_device_get_moe_keep_k(
            d_step_params, layer, K, n_as, is_122b, n_tokens_total);
        if (k_idx >= live_eff_K) {
            if (threadIdx.x == 0) {
                dst[out_idx] = 0.0f;
            }
            return;
        }
    }

    const int32_t expert_id = ids[k_idx + tok * ids_stride];
    AtlasVramSlotMeta sm{};
    const char * slot_base = atlas_resolve_vram_slot_dev(
        expert_id, d_lut_layer,
        vram_base0, slot_stride0, pool0_slots, d_slot_meta0,
        vram_base1, slot_stride1, pool1_slots, d_slot_meta1,
        scratch_base, scratch_stride, d_scratch_lut_layer, d_scratch_meta,
        fallback_meta, sm);
    if (!slot_base || sm.gate_type < 0 || sm.up_type < 0) {
        if (threadIdx.x == 0) {
            dst[out_idx] = 0.0f;
        }
        return;
    }

    const void * vx_gate = slot_base + sm.gate_off;
    const void * vx_up   = slot_base + sm.up_off;
    const block_q8_1 * y = cur_q8_1 + (size_t) tok * cur_tok_blocks_stride;

    float acc_gate = 0.0f;
    float acc_up   = 0.0f;
    if (sm.gate_type == sm.up_type) {
        const float2 p = atlas_warp_dot_pair_dispatch(sm.gate_type, vx_gate, vx_up, y, row, ncols);
        acc_gate = p.x;
        acc_up   = p.y;
    } else {
        acc_gate = atlas_warp_dot_dispatch(sm.gate_type, vx_gate, y, row, ncols);
        acc_up   = atlas_warp_dot_dispatch(sm.up_type,   vx_up,   y, row, ncols);
    }

    if (threadIdx.x == 0) {
        dst[out_idx] = ggml_cuda_op_silu_single(acc_gate) * acc_up;
    }
}

__launch_bounds__(128, 1)
static __global__ void atlas_moe_cached_down_reduce_kernel(
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const AtlasVramSlotMeta * __restrict__ d_slot_meta0,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const AtlasVramSlotMeta * __restrict__ d_slot_meta1,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer,
        const AtlasVramSlotMeta * __restrict__ d_scratch_meta,
        const AtlasVramSlotMeta fallback_meta,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const AtlasStepDynamicParams * __restrict__ d_step_params,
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
        const int tok_offset,
        const int layer,
        const int64_t n_as,
        const int is_122b,
        const int n_tokens_total) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int tok = tok_offset + blockIdx.y;
    const size_t dst_idx = (size_t) tok * dst_s1 + row;
    if (!d_flags || !d_flags[0] || !d_flags[1] ||
        (d_step_params && (!d_step_params->active || !d_step_params->is_decode))) {
        if (threadIdx.x == 0) {
            dst[dst_idx] = 0.0f;
        }
        return;
    }

    int live_eff_K = K;
    if (d_step_params && n_as > 0) {
        const int kk = atlas_device_get_moe_keep_k(
            d_step_params, layer, K, n_as, is_122b, n_tokens_total);
        live_eff_K = (kk < 0) ? 0 : ((kk > K) ? K : kk);
    }

    float total = 0.0f;
    for (int k_idx = 0; k_idx < live_eff_K; ++k_idx) {
        const int32_t expert_id = ids[k_idx + tok * ids_stride];
        AtlasVramSlotMeta sm{};
        const char * slot_base = atlas_resolve_vram_slot_dev(
            expert_id, d_lut_layer,
            vram_base0, slot_stride0, pool0_slots, d_slot_meta0,
            vram_base1, slot_stride1, pool1_slots, d_slot_meta1,
            scratch_base, scratch_stride, d_scratch_lut_layer, d_scratch_meta,
            fallback_meta, sm);
        if (!slot_base || sm.down_type < 0) {
            continue;
        }

        const void * vx_down = slot_base + sm.down_off;
        const block_q8_1 * y = interm_q8_1 + ((size_t) tok * K + k_idx) * interm_tok_k_blocks_stride;
        const float acc = atlas_warp_dot_dispatch(sm.down_type, vx_down, y, row, ncols);
        if (threadIdx.x == 0) {
            const float w = weights[k_idx * w_s1 + tok * w_s2];
            total += acc * w;
        }
    }

    if (threadIdx.x == 0) {
        dst[dst_idx] = total;
    }
}

static __device__ __forceinline__ const char * atlas_resolve_vram_slot_homog_dev(
        const int32_t expert_id,
        const int32_t * __restrict__ d_lut_layer,
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer) {
    if (expert_id < 0 || expert_id >= ATLAS_MAX_EXPERTS) {
        return nullptr;
    }
    const int32_t packed = d_lut_layer ? d_lut_layer[expert_id] : -1;
    if (packed >= 0) {
        const int pool_id  = (packed >> 24) & 1;
        const int slot_idx = packed & 0x00FFFFFF;
        const char * pbase = (pool_id == 0) ? vram_base0 : vram_base1;
        const size_t pstr  = (pool_id == 0) ? slot_stride0 : slot_stride1;
        const int    pcnt  = (pool_id == 0) ? pool0_slots : pool1_slots;
        if (pbase && pstr > 0 && (pcnt <= 0 || slot_idx < pcnt)) {
            return pbase + (size_t) slot_idx * pstr;
        }
    } else if (scratch_base && scratch_stride > 0 && d_scratch_lut_layer) {
        const int32_t sc_slot = d_scratch_lut_layer[expert_id];
        if (sc_slot >= 0 && sc_slot < ATLAS_SCRATCH_SLOTS) {
            return scratch_base + (size_t) sc_slot * scratch_stride;
        }
    }
    return nullptr;
}

template <ggml_type type>
static __device__ __forceinline__ float atlas_warp_dot_homog_inline(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ y,
        const int kbx_offset,
        const int blocks_per_row) {
    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    float acc = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        acc += vec_dot(vx, &y[kby], kbx_offset + kbx, kqs);
    }
    return warp_reduce_sum<warp_size>(acc);
}

static constexpr int ATLAS_GROUP_MAX_E = 64;
static constexpr int ATLAS_GROUP_MAX_T = 4;

struct alignas(16) AtlasGroupedExpertEntry {
    const char * slot_base;
    uint32_t     packed_k;
    uint8_t      tok_mask;
    uint8_t      pad[3];
    float        tok_w[ATLAS_GROUP_MAX_T];
};

struct AtlasGroupedExpertPlan {
    int32_t                 n_unique;
    int32_t                 active_ok;
    int32_t                 live_eff_K;
    int32_t                 pad;
    AtlasGroupedExpertEntry entries[ATLAS_GROUP_MAX_E];
};

__launch_bounds__(32, 1)
static __global__ void atlas_moe_group_experts_kernel(
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const AtlasStepDynamicParams * __restrict__ d_step_params,
        const int32_t * __restrict__ ids,
        const float * __restrict__ weights,
        AtlasGroupedExpertPlan * __restrict__ plan,
        const int K,
        const int n_tokens,
        const int ids_stride,
        const int w_s1,
        const int w_s2,
        const int layer,
        const int64_t n_as,
        const int is_122b) {
    const bool active_ok =
        d_flags && d_flags[0] && d_flags[1] &&
        (!d_step_params || (d_step_params->active && d_step_params->is_decode));
    if (!active_ok) {
        if (threadIdx.x == 0) {
            plan->n_unique   = 0;
            plan->active_ok  = 0;
            plan->live_eff_K = 0;
        }
        return;
    }

    int live_eff_K = K;
    if (d_step_params && n_as > 0) {
        const int kk = atlas_device_get_moe_keep_k(
            d_step_params, layer, K, n_as, is_122b, n_tokens);
        live_eff_K = (kk < 0) ? 0 : ((kk > K) ? K : kk);
    }

    __shared__ const char * s_bases[ATLAS_GROUP_MAX_E];
    __shared__ AtlasGroupedExpertEntry s_entries[ATLAS_GROUP_MAX_E];
    __shared__ int s_n_uniq;

    const int total_pairs = (live_eff_K > 0) ? (n_tokens * live_eff_K) : 0;
    for (int idx = threadIdx.x; idx < total_pairs; idx += 32) {
        const int tok   = idx / live_eff_K;
        const int k_idx = idx % live_eff_K;
        const int32_t expert_id = ids[k_idx + tok * ids_stride];
        s_bases[idx] = atlas_resolve_vram_slot_homog_dev(
            expert_id, d_lut_layer,
            vram_base0, slot_stride0, pool0_slots,
            vram_base1, slot_stride1, pool1_slots,
            scratch_base, scratch_stride, d_scratch_lut_layer);
    }
    __syncwarp();

    if (threadIdx.x == 0) {
        int n_uniq = 0;
        for (int tok = 0; tok < n_tokens; ++tok) {
            const uint8_t tbit = (uint8_t) (1u << tok);
            for (int k_idx = 0; k_idx < live_eff_K; ++k_idx) {
                const char * sb = s_bases[tok * live_eff_K + k_idx];
                if (!sb) {
                    continue;
                }
                const float wval = weights[k_idx * w_s1 + tok * w_s2];
                int found = -1;
                for (int u = 0; u < n_uniq; ++u) {
                    if (s_entries[u].slot_base == sb && (s_entries[u].tok_mask & tbit) == 0) {
                        found = u;
                        break;
                    }
                }
                if (found >= 0) {
                    s_entries[found].tok_mask |= tbit;
                    s_entries[found].packed_k |= ((uint32_t) (k_idx & 0xFF) << (tok * 8));
                    s_entries[found].tok_w[tok] = wval;
                } else if (n_uniq < ATLAS_GROUP_MAX_E) {
                    AtlasGroupedExpertEntry & ent = s_entries[n_uniq++];
                    ent.slot_base = sb;
                    ent.packed_k  = ((uint32_t) (k_idx & 0xFF) << (tok * 8));
                    ent.tok_mask  = tbit;
                    ent.pad[0] = ent.pad[1] = ent.pad[2] = 0;
                    ent.tok_w[0] = ent.tok_w[1] = ent.tok_w[2] = ent.tok_w[3] = 0.0f;
                    ent.tok_w[tok] = wval;
                }
            }
        }
        s_n_uniq = n_uniq;
        plan->n_unique   = n_uniq;
        plan->active_ok  = 1;
        plan->live_eff_K = live_eff_K;
    }
    __syncwarp();

    const int n_uniq = s_n_uniq;
    for (int u = threadIdx.x; u < n_uniq; u += 32) {
        plan->entries[u] = s_entries[u];
    }
}

template <ggml_type type>
__launch_bounds__(128, 10)
static __global__ void atlas_moe_cached_gate_up_f32_kernel_homog(
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer,
        const uint32_t gate_offset,
        const uint32_t up_offset,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const AtlasStepDynamicParams * __restrict__ d_step_params,
        const block_q8_1 * __restrict__ cur_q8_1,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int K,
        const int ids_stride,
        const int cur_tok_blocks_stride,
        const int tok_offset,
        const int layer,
        const int64_t n_as,
        const int is_122b,
        const int n_tokens_total) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int k_idx = blockIdx.y;
    const int tok   = tok_offset + blockIdx.z;

    const size_t out_idx = ((size_t) tok * K + k_idx) * nrows + row;
    if (!d_flags || !d_flags[0] || !d_flags[1] ||
        (d_step_params && (!d_step_params->active || !d_step_params->is_decode))) {
        if (threadIdx.x == 0) {
            dst[out_idx] = 0.0f;
        }
        return;
    }
    if (d_step_params && n_as > 0) {
        const int live_eff_K = atlas_device_get_moe_keep_k(
            d_step_params, layer, K, n_as, is_122b, n_tokens_total);
        if (k_idx >= live_eff_K) {
            if (threadIdx.x == 0) {
                dst[out_idx] = 0.0f;
            }
            return;
        }
    }

    const int32_t expert_id = ids[k_idx + tok * ids_stride];
    const char * slot_base  = atlas_resolve_vram_slot_homog_dev(
        expert_id, d_lut_layer,
        vram_base0, slot_stride0, pool0_slots,
        vram_base1, slot_stride1, pool1_slots,
        scratch_base, scratch_stride, d_scratch_lut_layer);
    if (!slot_base) {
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

    const void * vx_gate = slot_base + gate_offset;
    const void * vx_up   = slot_base + up_offset;
    const block_q8_1 * y = cur_q8_1 + (size_t) tok * cur_tok_blocks_stride;

    const int blocks_per_row = ncols / qk;
    const int kbx_offset     = row * blocks_per_row;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    float acc_up   = 0.0f;
    float acc_gate = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        acc_gate += vec_dot(vx_gate, &y[kby], kbx_offset + kbx, kqs);
        acc_up   += vec_dot(vx_up,   &y[kby], kbx_offset + kbx, kqs);
    }

    acc_up   = warp_reduce_sum<warp_size>(acc_up);
    acc_gate = warp_reduce_sum<warp_size>(acc_gate);
    if (threadIdx.x == 0) {
        dst[out_idx] = ggml_cuda_op_silu_single(acc_gate) * acc_up;
    }
}

template <ggml_type type>
__launch_bounds__(256, 5)
static __global__ void atlas_moe_cached_gate_up_grouped_kernel_homog(
        const AtlasGroupedExpertPlan * __restrict__ plan,
        const uint32_t gate_offset,
        const uint32_t up_offset,
        const block_q8_1 * __restrict__ cur_q8_1,
        block_q8_1 * __restrict__ dst_q8_1,
        const int ncols,
        const int K,
        const int cur_tok_blocks_stride,
        const int out_blocks_stride) {
    const int u = blockIdx.y;
    if (!plan->active_ok || u >= plan->n_unique) {
        return;
    }

    const AtlasGroupedExpertEntry * pe = &plan->entries[u];
    const char * slot_base = pe->slot_base;
    const int active_mask  = (int) pe->tok_mask;
    const uint32_t packed_k = pe->packed_k;
    if (!slot_base || active_mask == 0) {
        return;
    }

    __shared__ float smem_val[ATLAS_GROUP_MAX_T][QK8_1];

    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int blk_x          = blockIdx.x;
    const int row_base       = blk_x * QK8_1;
    const int blocks_per_row = ncols / qk;
    const void * vx_gate     = slot_base + gate_offset;
    const void * vx_up       = slot_base + up_offset;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int local_row  = r * 8 + threadIdx.y;
        const int kbx_offset = (row_base + local_row) * blocks_per_row;
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const void * vx = (pass == 0) ? vx_gate : vx_up;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (threadIdx.x % (qi / vdr));
                int m = active_mask;
                while (m) {
                    const int t = __ffs(m) - 1;
                    m &= (m - 1);
                    const block_q8_1 * yt = cur_q8_1 + (size_t) t * cur_tok_blocks_stride;
                    const float dv = vec_dot(vx, &yt[kby], kbx_offset + kbx, kqs);
                    if (t == 0)      a0 += dv;
                    else if (t == 1) a1 += dv;
                    else if (t == 2) a2 += dv;
                    else             a3 += dv;
                }
            }
            if (active_mask & 1) {
                const float s = warp_reduce_sum<warp_size>(a0);
                if (threadIdx.x == 0) {
                    if (pass == 0) smem_val[0][local_row] = ggml_cuda_op_silu_single(s);
                    else           smem_val[0][local_row] *= s;
                }
            }
            if (active_mask & 2) {
                const float s = warp_reduce_sum<warp_size>(a1);
                if (threadIdx.x == 0) {
                    if (pass == 0) smem_val[1][local_row] = ggml_cuda_op_silu_single(s);
                    else           smem_val[1][local_row] *= s;
                }
            }
            if (active_mask & 4) {
                const float s = warp_reduce_sum<warp_size>(a2);
                if (threadIdx.x == 0) {
                    if (pass == 0) smem_val[2][local_row] = ggml_cuda_op_silu_single(s);
                    else           smem_val[2][local_row] *= s;
                }
            }
            if (active_mask & 8) {
                const float s = warp_reduce_sum<warp_size>(a3);
                if (threadIdx.x == 0) {
                    if (pass == 0) smem_val[3][local_row] = ggml_cuda_op_silu_single(s);
                    else           smem_val[3][local_row] *= s;
                }
            }
        }
    }

    __syncthreads();
    const int qt = threadIdx.y;
    if (qt < ATLAS_GROUP_MAX_T && (active_mask & (1 << qt))) {
        const float xi = smem_val[qt][threadIdx.x];
        float amax = fabsf(xi);
        float sum  = xi;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
        const int k_idx = (int) ((packed_k >> (qt * 8)) & 0xFFu);
        block_q8_1 * out_blk = dst_q8_1 + ((size_t) qt * K + k_idx) * out_blocks_stride + blk_x;
        out_blk->qs[threadIdx.x] = q;
        if (threadIdx.x == 0) {
            out_blk->ds = make_half2(d, sum);
        }
    }
}

template <ggml_type type>
__launch_bounds__(128, 10)
static __global__ void atlas_moe_cached_down_reduce_kernel_homog(
        const char * __restrict__ vram_base0,
        const size_t slot_stride0,
        const int pool0_slots,
        const char * __restrict__ vram_base1,
        const size_t slot_stride1,
        const int pool1_slots,
        const char * __restrict__ scratch_base,
        const size_t scratch_stride,
        const int32_t * __restrict__ d_scratch_lut_layer,
        const uint32_t down_offset,
        const int32_t * __restrict__ d_lut_layer,
        const int32_t * __restrict__ d_flags,
        const AtlasStepDynamicParams * __restrict__ d_step_params,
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
        const int tok_offset,
        const int layer,
        const int64_t n_as,
        const int is_122b,
        const int n_tokens_total) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int tok = tok_offset + blockIdx.y;
    const size_t dst_idx = (size_t) tok * dst_s1 + row;
    if (!d_flags || !d_flags[0] || !d_flags[1] ||
        (d_step_params && (!d_step_params->active || !d_step_params->is_decode))) {
        if (threadIdx.x == 0) {
            dst[dst_idx] = 0.0f;
        }
        return;
    }

    int live_eff_K = K;
    if (d_step_params && n_as > 0) {
        const int kk = atlas_device_get_moe_keep_k(
            d_step_params, layer, K, n_as, is_122b, n_tokens_total);
        live_eff_K = (kk < 0) ? 0 : ((kk > K) ? K : kk);
    }

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_row = ncols / qk;
    const int kbx_offset     = row * blocks_per_row;

    float total = 0.0f;
    for (int k_idx = 0; k_idx < live_eff_K; ++k_idx) {
        const int32_t expert_id = ids[k_idx + tok * ids_stride];
        const char * slot_base  = atlas_resolve_vram_slot_homog_dev(
            expert_id, d_lut_layer,
            vram_base0, slot_stride0, pool0_slots,
            vram_base1, slot_stride1, pool1_slots,
            scratch_base, scratch_stride, d_scratch_lut_layer);
        if (!slot_base) {
            continue;
        }
        const void * vx_down = slot_base + down_offset;
        const block_q8_1 * y = interm_q8_1 + ((size_t) tok * K + k_idx) * interm_tok_k_blocks_stride;
        const float acc = atlas_warp_dot_homog_inline<type>(vx_down, y, kbx_offset, blocks_per_row);
        if (threadIdx.x == 0) {
            const float w = weights[k_idx * w_s1 + tok * w_s2];
            total += acc * w;
        }
    }

    if (threadIdx.x == 0) {
        dst[dst_idx] = total;
    }
}

template <ggml_type type>
__launch_bounds__(128, 8)
static __global__ void atlas_moe_cached_down_reduce_grouped_kernel_homog(
        const AtlasGroupedExpertPlan * __restrict__ plan,
        const uint32_t down_offset,
        const block_q8_1 * __restrict__ interm_q8_1,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int K,
        const int n_tokens,
        const int dst_s1,
        const int interm_tok_k_blocks_stride) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int n_unique = plan->n_unique;
    if (!plan->active_ok || n_unique <= 0) {
        if (threadIdx.x == 0) {
            for (int t = 0; t < n_tokens; ++t) {
                dst[(size_t) t * dst_s1 + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ float smem_tot[4][ATLAS_GROUP_MAX_T];
    if (threadIdx.x == 0) {
        smem_tot[threadIdx.y][0] = 0.0f;
        smem_tot[threadIdx.y][1] = 0.0f;
        smem_tot[threadIdx.y][2] = 0.0f;
        smem_tot[threadIdx.y][3] = 0.0f;
    }

    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = atlas_get_vdr(type);
    constexpr atlas_vec_dot_q_cuda_t vec_dot = atlas_get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int blocks_per_row = ncols / qk;
    const int kbx_offset     = row * blocks_per_row;

    for (int u = 0; u < n_unique; ++u) {
        const AtlasGroupedExpertEntry * pe = &plan->entries[u];
        const char * slot_base  = pe->slot_base;
        const int active_mask   = (int) pe->tok_mask;
        const uint32_t packed_k = pe->packed_k;
        if (!slot_base || active_mask == 0) {
            continue;
        }
        const void * vx_down = slot_base + down_offset;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi / vdr));
            int m = active_mask;
            while (m) {
                const int t = __ffs(m) - 1;
                m &= (m - 1);
                const int k_idx = (int) ((packed_k >> (t * 8)) & 0xFFu);
                const block_q8_1 * yt = interm_q8_1 + ((size_t) t * K + k_idx) * interm_tok_k_blocks_stride;
                const float dv = vec_dot(vx_down, &yt[kby], kbx_offset + kbx, kqs);
                if (t == 0)      a0 += dv;
                else if (t == 1) a1 += dv;
                else if (t == 2) a2 += dv;
                else             a3 += dv;
            }
        }

        if (active_mask & 1) {
            const float s = warp_reduce_sum<warp_size>(a0);
            if (threadIdx.x == 0) smem_tot[threadIdx.y][0] += s * pe->tok_w[0];
        }
        if (active_mask & 2) {
            const float s = warp_reduce_sum<warp_size>(a1);
            if (threadIdx.x == 0) smem_tot[threadIdx.y][1] += s * pe->tok_w[1];
        }
        if (active_mask & 4) {
            const float s = warp_reduce_sum<warp_size>(a2);
            if (threadIdx.x == 0) smem_tot[threadIdx.y][2] += s * pe->tok_w[2];
        }
        if (active_mask & 8) {
            const float s = warp_reduce_sum<warp_size>(a3);
            if (threadIdx.x == 0) smem_tot[threadIdx.y][3] += s * pe->tok_w[3];
        }
    }

    if (threadIdx.x == 0) {
        if (n_tokens > 0) dst[(size_t) 0 * dst_s1 + row] = smem_tot[threadIdx.y][0];
        if (n_tokens > 1) dst[(size_t) 1 * dst_s1 + row] = smem_tot[threadIdx.y][1];
        if (n_tokens > 2) dst[(size_t) 2 * dst_s1 + row] = smem_tot[threadIdx.y][2];
        if (n_tokens > 3) dst[(size_t) 3 * dst_s1 + row] = smem_tot[threadIdx.y][3];
    }
}

static void atlas_dispatch_gate_up_f32_homog(
        const char * vram_base0, size_t slot_stride0, int pool0_slots,
        const char * vram_base1, size_t slot_stride1, int pool1_slots,
        const char * scratch_base, size_t scratch_stride, const int32_t * d_scratch_lut_layer,
        ggml_type type, const ggml_atlas_moe_layer_meta_cuh & meta,
        const int32_t * d_lut_layer, const int32_t * d_flags, const AtlasStepDynamicParams * d_step_params,
        const block_q8_1 * cur_q8_1, const int32_t * ids, float * dst,
        int K, int n_tokens, int ids_stride, int cur_tok_blocks,
        int layer, int64_t n_as, int is_122b, cudaStream_t stream) {
#define ATLAS_CASE_GU_H(T) case T: \
    for (int t0 = 0; t0 < n_tokens; t0 += 32768) { \
        const int nt = std::min(n_tokens - t0, 32768); \
        const dim3 grid((unsigned int) ((meta.n_ff + 3) / 4), (unsigned int) K, (unsigned int) nt); \
        const dim3 block(32, 4, 1); \
        atlas_moe_cached_gate_up_f32_kernel_homog<T><<<grid, block, 0, stream>>>( \
            vram_base0, slot_stride0, pool0_slots, \
            vram_base1, slot_stride1, pool1_slots, \
            scratch_base, scratch_stride, d_scratch_lut_layer, \
            (uint32_t) meta.gate_offset, (uint32_t) meta.up_offset, \
            d_lut_layer, d_flags, d_step_params, cur_q8_1, ids, dst, \
            (int) meta.n_embd, (int) meta.n_ff, K, ids_stride, cur_tok_blocks, t0, \
            layer, n_as, is_122b, n_tokens); \
    } break
    switch (type) {
        ATLAS_CASE_GU_H(GGML_TYPE_Q1_0);
        ATLAS_CASE_GU_H(GGML_TYPE_Q2_0);
        ATLAS_CASE_GU_H(GGML_TYPE_Q4_0);
        ATLAS_CASE_GU_H(GGML_TYPE_Q4_1);
        ATLAS_CASE_GU_H(GGML_TYPE_Q5_0);
        ATLAS_CASE_GU_H(GGML_TYPE_Q5_1);
        ATLAS_CASE_GU_H(GGML_TYPE_Q8_0);
        ATLAS_CASE_GU_H(GGML_TYPE_MXFP4);
        ATLAS_CASE_GU_H(GGML_TYPE_Q2_K);
        ATLAS_CASE_GU_H(GGML_TYPE_Q3_K);
        ATLAS_CASE_GU_H(GGML_TYPE_Q4_K);
        ATLAS_CASE_GU_H(GGML_TYPE_Q5_K);
        ATLAS_CASE_GU_H(GGML_TYPE_Q6_K);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ2_XXS);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ2_XS);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ2_S);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ3_XXS);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ1_S);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ1_M);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ4_NL);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ4_XS);
        ATLAS_CASE_GU_H(GGML_TYPE_IQ3_S);
        default: GGML_ABORT("atlas_dispatch_gate_up_f32_homog unsupported type");
    }
#undef ATLAS_CASE_GU_H
}

static void atlas_dispatch_gate_up_grouped_homog(
        const AtlasGroupedExpertPlan * d_plan,
        ggml_type type, const ggml_atlas_moe_layer_meta_cuh & meta,
        const block_q8_1 * cur_q8_1, block_q8_1 * dst_q8_1,
        int K, int n_tokens, int cur_tok_blocks, int out_blocks_stride,
        cudaStream_t stream) {
    const int max_unique_grid = std::min(ATLAS_GROUP_MAX_E, n_tokens * K);
    const dim3 grid((unsigned int) (meta.n_ff / QK8_1), (unsigned int) max_unique_grid, 1);
    const dim3 block(32, 8, 1);
#define ATLAS_CASE_GU_G(T) case T: \
    atlas_moe_cached_gate_up_grouped_kernel_homog<T><<<grid, block, 0, stream>>>( \
        d_plan, (uint32_t) meta.gate_offset, (uint32_t) meta.up_offset, \
        cur_q8_1, dst_q8_1, (int) meta.n_embd, K, cur_tok_blocks, out_blocks_stride); \
    break
    switch (type) {
        ATLAS_CASE_GU_G(GGML_TYPE_Q2_0);
        ATLAS_CASE_GU_G(GGML_TYPE_Q4_0);
        ATLAS_CASE_GU_G(GGML_TYPE_Q8_0);
        ATLAS_CASE_GU_G(GGML_TYPE_MXFP4);
        ATLAS_CASE_GU_G(GGML_TYPE_Q2_K);
        ATLAS_CASE_GU_G(GGML_TYPE_Q3_K);
        ATLAS_CASE_GU_G(GGML_TYPE_Q4_K);
        ATLAS_CASE_GU_G(GGML_TYPE_Q5_K);
        ATLAS_CASE_GU_G(GGML_TYPE_Q6_K);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ2_XXS);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ2_XS);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ2_S);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ3_XXS);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ3_S);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ4_NL);
        ATLAS_CASE_GU_G(GGML_TYPE_IQ4_XS);
        default: GGML_ABORT("atlas_dispatch_gate_up_grouped_homog unsupported type");
    }
#undef ATLAS_CASE_GU_G
}

static void atlas_dispatch_down_homog(
        const char * vram_base0, size_t slot_stride0, int pool0_slots,
        const char * vram_base1, size_t slot_stride1, int pool1_slots,
        const char * scratch_base, size_t scratch_stride, const int32_t * d_scratch_lut_layer,
        ggml_type type, const ggml_atlas_moe_layer_meta_cuh & meta,
        const int32_t * d_lut_layer, const int32_t * d_flags, const AtlasStepDynamicParams * d_step_params,
        const block_q8_1 * interm_q8_1, const int32_t * ids, const float * weights, float * dst,
        int K, int n_tokens, int ids_stride, int w_s1, int w_s2, int dst_s1, int interm_tok_k_blocks,
        int layer, int64_t n_as, int is_122b, cudaStream_t stream) {
#define ATLAS_CASE_DN_H(T) case T: \
    for (int t0 = 0; t0 < n_tokens; t0 += 32768) { \
        const int nt = std::min(n_tokens - t0, 32768); \
        const dim3 grid((unsigned int) ((meta.n_embd + 3) / 4), (unsigned int) nt, 1); \
        const dim3 block(32, 4, 1); \
        atlas_moe_cached_down_reduce_kernel_homog<T><<<grid, block, 0, stream>>>( \
            vram_base0, slot_stride0, pool0_slots, \
            vram_base1, slot_stride1, pool1_slots, \
            scratch_base, scratch_stride, d_scratch_lut_layer, \
            (uint32_t) meta.down_offset, d_lut_layer, d_flags, d_step_params, \
            interm_q8_1, ids, weights, dst, \
            (int) meta.n_ff, (int) meta.n_embd, K, ids_stride, w_s1, w_s2, dst_s1, \
            interm_tok_k_blocks, t0, layer, n_as, is_122b, n_tokens); \
    } break
    switch (type) {
        ATLAS_CASE_DN_H(GGML_TYPE_Q1_0);
        ATLAS_CASE_DN_H(GGML_TYPE_Q2_0);
        ATLAS_CASE_DN_H(GGML_TYPE_Q4_0);
        ATLAS_CASE_DN_H(GGML_TYPE_Q4_1);
        ATLAS_CASE_DN_H(GGML_TYPE_Q5_0);
        ATLAS_CASE_DN_H(GGML_TYPE_Q5_1);
        ATLAS_CASE_DN_H(GGML_TYPE_Q8_0);
        ATLAS_CASE_DN_H(GGML_TYPE_MXFP4);
        ATLAS_CASE_DN_H(GGML_TYPE_Q2_K);
        ATLAS_CASE_DN_H(GGML_TYPE_Q3_K);
        ATLAS_CASE_DN_H(GGML_TYPE_Q4_K);
        ATLAS_CASE_DN_H(GGML_TYPE_Q5_K);
        ATLAS_CASE_DN_H(GGML_TYPE_Q6_K);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ2_XXS);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ2_XS);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ2_S);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ3_XXS);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ1_S);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ1_M);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ4_NL);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ4_XS);
        ATLAS_CASE_DN_H(GGML_TYPE_IQ3_S);
        default: GGML_ABORT("atlas_dispatch_down_homog unsupported type");
    }
#undef ATLAS_CASE_DN_H
}

static void atlas_dispatch_down_grouped_homog(
        const AtlasGroupedExpertPlan * d_plan,
        ggml_type type, const ggml_atlas_moe_layer_meta_cuh & meta,
        const block_q8_1 * interm_q8_1, float * dst,
        int K, int n_tokens, int dst_s1, int interm_tok_k_blocks,
        cudaStream_t stream) {
    const dim3 grid((unsigned int) ((meta.n_embd + 3) / 4), 1, 1);
    const dim3 block(32, 4, 1);
#define ATLAS_CASE_DN_G(T) case T: \
    atlas_moe_cached_down_reduce_grouped_kernel_homog<T><<<grid, block, 0, stream>>>( \
        d_plan, (uint32_t) meta.down_offset, interm_q8_1, dst, \
        (int) meta.n_ff, (int) meta.n_embd, K, n_tokens, dst_s1, interm_tok_k_blocks); \
    break
    switch (type) {
        ATLAS_CASE_DN_G(GGML_TYPE_Q2_0);
        ATLAS_CASE_DN_G(GGML_TYPE_Q4_0);
        ATLAS_CASE_DN_G(GGML_TYPE_Q8_0);
        ATLAS_CASE_DN_G(GGML_TYPE_MXFP4);
        ATLAS_CASE_DN_G(GGML_TYPE_Q2_K);
        ATLAS_CASE_DN_G(GGML_TYPE_Q3_K);
        ATLAS_CASE_DN_G(GGML_TYPE_Q4_K);
        ATLAS_CASE_DN_G(GGML_TYPE_Q5_K);
        ATLAS_CASE_DN_G(GGML_TYPE_Q6_K);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ2_XXS);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ2_XS);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ2_S);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ3_XXS);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ3_S);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ4_NL);
        ATLAS_CASE_DN_G(GGML_TYPE_IQ4_XS);
        default: GGML_ABORT("atlas_dispatch_down_grouped_homog unsupported type");
    }
#undef ATLAS_CASE_DN_G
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
    const bool is_capturing = atlas_stream_is_capturing(stream);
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
    const AtlasStepDynamicParams * d_step_params_all = atlas_get_or_alloc_step_params(!is_capturing);
    const AtlasStepDynamicParams * d_step_params = is_capturing ? d_step_params_all : nullptr;
    const int64_t launch_K = (is_capturing && d_step_params != nullptr) ? K : eff_K;

    constexpr int64_t ATLAS_GPU_MOE_MAX_DECODE_TOKENS = 8;
    const int is_active = g_state.active.load(std::memory_order_acquire);
    const int is_decode = g_state.is_decode.load(std::memory_order_acquire);
    const uint64_t layer_mask_lo = g_state.active_layer_mask.load(std::memory_order_acquire);
    const uint64_t layer_mask_hi = g_state.active_layer_mask_hi.load(std::memory_order_acquire);

    const char * vram_base0 = g_state.vram_dev_base[0].load(std::memory_order_acquire);
    const char * vram_base1 = g_state.vram_dev_base[1].load(std::memory_order_acquire);
    const size_t slot_stride0 = g_state.slot_stride_bytes[0].load(std::memory_order_acquire);
    const size_t slot_stride1 = g_state.slot_stride_bytes[1].load(std::memory_order_acquire);
    const int pool0_slots = g_state.vram_pool_slots[0].load(std::memory_order_acquire);
    const int pool1_slots = g_state.vram_pool_slots[1].load(std::memory_order_acquire);
    const AtlasVramSlotMeta * d_slot_meta0 = g_state.d_slot_meta[0].load(std::memory_order_acquire);
    const AtlasVramSlotMeta * d_slot_meta1 = g_state.d_slot_meta[1].load(std::memory_order_acquire);
    int32_t * d_vram_lut       = g_state.d_vram_lut.load(std::memory_order_acquire);
    int32_t * d_flags          = g_state.d_flags.load(std::memory_order_acquire);
    const char * scratch_base  = g_state.d_scratch_base.load(std::memory_order_acquire);
    const size_t scratch_stride = g_state.scratch_slot_stride.load(std::memory_order_acquire);
    int32_t * d_scratch_lut    = g_state.d_scratch_lut.load(std::memory_order_acquire);
    const AtlasVramSlotMeta * d_scratch_meta = g_state.d_scratch_meta.load(std::memory_order_acquire);

    int cached_count  = 0;
    int scratch_count = 0;
    ggml_atlas_moe_layer_meta_cuh meta = {};
    bool has_meta = false;
    if (layer >= 0 && layer < ATLAS_MAX_LAYERS) {
        cached_count  = g_state.layer_cached_count[layer].load(std::memory_order_acquire);
        scratch_count = g_state.layer_scratch_count[layer].load(std::memory_order_acquire);
        has_meta      = atlas_read_layer_meta_lockless(layer, meta);
    }

    const bool has_any_storage = (vram_base0 && slot_stride0 > 0) ||
                                 (vram_base1 && slot_stride1 > 0) ||
                                 (scratch_base && scratch_stride > 0);
    const bool host_skip = !is_active || !is_decode || (!is_capturing && cached_count == 0 && scratch_count == 0);
    if (host_skip || !has_any_storage || !d_flags ||
        (!d_vram_lut && !d_scratch_lut) ||
        !atlas_layer_mask_enabled(layer_mask_lo, layer_mask_hi, layer) ||
        !has_meta ||
        n_embd <= 0 || n_tokens < 1 || n_tokens > ATLAS_GPU_MOE_MAX_DECODE_TOKENS ||
        K <= 0 || launch_K <= 0 || sel->ne[1] < n_tokens ||
        cur->ne[0] != n_embd || (cur->ne[1] < n_tokens && cur->ne[2] < n_tokens)) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }

    atlas_stream_wait_sync_event(stream);
    atlas_stream_wait_h2d_event(stream);

    const bool has_per_slot_meta =
        (d_slot_meta0 != nullptr || d_slot_meta1 != nullptr ||
         g_state.scratch_has_mixed_meta.load(std::memory_order_acquire));
    const bool layer_types_ok =
        (atlas_is_supported_quant_type(meta.gate_type) &&
         atlas_is_supported_quant_type(meta.up_type) &&
         atlas_is_supported_quant_type(meta.down_type)) ||
        (has_per_slot_meta && meta.gate_type < 0 && meta.up_type < 0 && meta.down_type < 0);
    if (meta.n_embd != n_embd || meta.n_ff <= 0 || !layer_types_ok) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }

    AtlasVramSlotMeta fallback_meta{};
    fallback_meta.gate_off  = (uint32_t) meta.gate_offset;
    fallback_meta.up_off    = (uint32_t) meta.up_offset;
    fallback_meta.down_off  = (uint32_t) meta.down_offset;
    fallback_meta.gate_type = (int16_t)  meta.gate_type;
    fallback_meta.up_type   = (int16_t)  meta.up_type;
    fallback_meta.down_type = (int16_t)  meta.down_type;
    fallback_meta.pad       = 0u;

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

    const int32_t * d_lut_layer         = d_vram_lut ? (d_vram_lut + (size_t) layer * ATLAS_MAX_EXPERTS) : nullptr;
    const int32_t * d_scratch_lut_layer = d_scratch_lut ? (d_scratch_lut + (size_t) layer * ATLAS_MAX_EXPERTS) : nullptr;
    const int32_t * ids_d               = (const int32_t *) sel->data;
    const int ids_stride                = (int) (sel->nb[1] / sizeof(int32_t));
    const int cur_tok_blocks            = (int) (n_embd_padded / QK8_1);
    const bool w_is_3d                  = (w->ne[0] == 1 && w->ne[1] == K && (n_tokens == 1 || w->ne[2] == n_tokens));
    const int w_s1                      = w_is_3d ? (int)(w->nb[1] / sizeof(float)) : (int)(w->nb[0] / sizeof(float));
    const int w_s2                      = w_is_3d ? (int)(w->nb[2] / sizeof(float)) : (int)(w->nb[1] / sizeof(float));
    const int dst_s1                    = (int)(dst->nb[1] / sizeof(float));

    const bool layer_is_mixed = (meta.gate_type < 0 || meta.up_type < 0 || meta.down_type < 0);
    if (!layer_is_mixed) {
        const bool same_gate_up_type = (meta.gate_type == meta.up_type);
        const bool use_grouped_multi_tok =
            same_gate_up_type &&
            ((meta.n_ff % QK8_1) == 0) &&
            (meta.n_ff <= 4096 || !atlas_is_active_atlas_quant_type(meta.gate_type)) &&
            (n_tokens >= 2 && n_tokens <= ATLAS_GROUP_MAX_T) &&
            (launch_K <= 16) &&
            atlas_is_grouped_gate_up_quant_type(meta.gate_type) &&
            atlas_is_grouped_homog_quant_type(meta.down_type);

        if (use_grouped_multi_tok) {
            const int interm_tok_k_blocks = (int) (meta.n_ff / QK8_1);
            ggml_cuda_pool_alloc<block_q8_1> interm_q8_1(
                ctx.pool(), (size_t) n_tokens * launch_K * interm_tok_k_blocks);
            ggml_cuda_pool_alloc<AtlasGroupedExpertPlan> d_plan(ctx.pool(), 1);
            atlas_moe_group_experts_kernel<<<1, 32, 0, stream>>>(
                vram_base0, slot_stride0, pool0_slots,
                vram_base1, slot_stride1, pool1_slots,
                scratch_base, scratch_stride, d_scratch_lut_layer,
                d_lut_layer, d_flags, d_step_params, ids_d, (const float *) w->data,
                d_plan.get(), (int) launch_K, (int) n_tokens, ids_stride, w_s1, w_s2,
                layer, n_as_gpu, is_122b_gpu);
            atlas_dispatch_gate_up_grouped_homog(
                d_plan.get(), (ggml_type) meta.gate_type, meta,
                cur_q8_1.get(), interm_q8_1.get(),
                (int) launch_K, (int) n_tokens, cur_tok_blocks, interm_tok_k_blocks, stream);
            atlas_dispatch_down_grouped_homog(
                d_plan.get(), (ggml_type) meta.down_type, meta,
                interm_q8_1.get(), (float *) dst->data,
                (int) launch_K, (int) n_tokens, dst_s1, interm_tok_k_blocks, stream);
        } else {
            ggml_cuda_pool_alloc<float> interm_f32(ctx.pool(), (size_t) n_tokens * launch_K * meta.n_ff);
            if (same_gate_up_type) {
                atlas_dispatch_gate_up_f32_homog(
                    vram_base0, slot_stride0, pool0_slots,
                    vram_base1, slot_stride1, pool1_slots,
                    scratch_base, scratch_stride, d_scratch_lut_layer,
                    (ggml_type) meta.gate_type, meta, d_lut_layer, d_flags, d_step_params,
                    cur_q8_1.get(), ids_d, interm_f32.get(),
                    (int) launch_K, (int) n_tokens, ids_stride, cur_tok_blocks,
                    layer, n_as_gpu, is_122b_gpu, stream);
            } else {
                for (int t0 = 0; t0 < (int) n_tokens; t0 += 32768) {
                    const int nt = std::min((int) n_tokens - t0, 32768);
                    const dim3 grid((meta.n_ff + 3) / 4, (unsigned int) launch_K, (unsigned int) nt);
                    const dim3 block(32, 4, 1);
                    atlas_moe_cached_gate_up_kernel<<<grid, block, 0, stream>>>(
                        vram_base0, slot_stride0, pool0_slots, nullptr,
                        vram_base1, slot_stride1, pool1_slots, nullptr,
                        scratch_base, scratch_stride, d_scratch_lut_layer, nullptr,
                        fallback_meta, d_lut_layer, d_flags, d_step_params, cur_q8_1.get(), ids_d,
                        interm_f32.get(), (int) meta.n_embd, (int) meta.n_ff, (int) launch_K,
                        ids_stride, cur_tok_blocks, t0, layer, n_as_gpu, is_122b_gpu, (int) n_tokens);
                }
            }
            ggml_cuda_pool_alloc<block_q8_1> interm_q8_1(ctx.pool(), (size_t) n_tokens * launch_K * (n_ff_padded / QK8_1));
            quantize_row_q8_1_cuda(
                interm_f32.get(), nullptr, interm_q8_1.get(), GGML_TYPE_Q4_0,
                meta.n_ff, meta.n_ff, meta.n_ff * launch_K, meta.n_ff * launch_K * n_tokens,
                n_ff_padded, launch_K, n_tokens, 1, stream);
            const int interm_tok_k_blocks = (int) (n_ff_padded / QK8_1);
            atlas_dispatch_down_homog(
                vram_base0, slot_stride0, pool0_slots,
                vram_base1, slot_stride1, pool1_slots,
                scratch_base, scratch_stride, d_scratch_lut_layer,
                (ggml_type) meta.down_type, meta, d_lut_layer, d_flags, d_step_params,
                interm_q8_1.get(), ids_d, (const float *) w->data, (float *) dst->data,
                (int) launch_K, (int) n_tokens, ids_stride, w_s1, w_s2, dst_s1, interm_tok_k_blocks,
                layer, n_as_gpu, is_122b_gpu, stream);
        }
    } else {
        ggml_cuda_pool_alloc<float> interm_f32(ctx.pool(), (size_t) n_tokens * launch_K * meta.n_ff);
        for (int t0 = 0; t0 < (int) n_tokens; t0 += 32768) {
            const int nt = std::min((int) n_tokens - t0, 32768);
            const dim3 grid((meta.n_ff + 3) / 4, (unsigned int) launch_K, (unsigned int) nt);
            const dim3 block(32, 4, 1);
            atlas_moe_cached_gate_up_kernel<<<grid, block, 0, stream>>>(
                vram_base0, slot_stride0, pool0_slots, d_slot_meta0,
                vram_base1, slot_stride1, pool1_slots, d_slot_meta1,
                scratch_base, scratch_stride, d_scratch_lut_layer, d_scratch_meta,
                fallback_meta, d_lut_layer, d_flags, d_step_params, cur_q8_1.get(), ids_d,
                interm_f32.get(), (int) meta.n_embd, (int) meta.n_ff, (int) launch_K,
                ids_stride, cur_tok_blocks, t0, layer, n_as_gpu, is_122b_gpu, (int) n_tokens);
        }

        ggml_cuda_pool_alloc<block_q8_1> interm_q8_1(ctx.pool(), (size_t) n_tokens * launch_K * (n_ff_padded / QK8_1));
        quantize_row_q8_1_cuda(
            interm_f32.get(), nullptr, interm_q8_1.get(), GGML_TYPE_Q4_0,
            meta.n_ff, meta.n_ff, meta.n_ff * launch_K, meta.n_ff * launch_K * n_tokens,
            n_ff_padded, launch_K, n_tokens, 1, stream);

        const int interm_tok_k_blocks = (int) (n_ff_padded / QK8_1);
        for (int t0 = 0; t0 < (int) n_tokens; t0 += 32768) {
            const int nt = std::min((int) n_tokens - t0, 32768);
            const dim3 grid((meta.n_embd + 3) / 4, (unsigned int) nt, 1);
            const dim3 block(32, 4, 1);
            atlas_moe_cached_down_reduce_kernel<<<grid, block, 0, stream>>>(
                vram_base0, slot_stride0, pool0_slots, d_slot_meta0,
                vram_base1, slot_stride1, pool1_slots, d_slot_meta1,
                scratch_base, scratch_stride, d_scratch_lut_layer, d_scratch_meta,
                fallback_meta, d_lut_layer, d_flags, d_step_params, interm_q8_1.get(), ids_d,
                (const float *) w->data, (float *) dst->data,
                (int) meta.n_ff, (int) meta.n_embd, (int) launch_K,
                ids_stride, w_s1, w_s2, dst_s1, interm_tok_k_blocks, t0,
                layer, n_as_gpu, is_122b_gpu, (int) n_tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    atlas_stream_record_compute_done(stream);
}

template <ggml_type w_type>
__launch_bounds__(256, 1)
static __global__ void atlas_router_lookahead_dot_kernel(
        const float * __restrict__ cur,
        const char * __restrict__ gate_inp,
        float * __restrict__ scores,
        const int32_t * __restrict__ d_flags,
        const int n_embd,
        const int n_expert,
        const int n_tok,
        const int cur_s12,
        const size_t gate_nb1) {
    const int e = blockIdx.x * blockDim.y + threadIdx.y;
    if (e >= n_expert) {
        return;
    }
    if (d_flags && (!d_flags[0] || !d_flags[1] || !d_flags[2])) {
        if (threadIdx.x == 0) {
            scores[e] = -1e38f;
        }
        return;
    }
    const int lane = threadIdx.x;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (w_type == GGML_TYPE_F32) {
        const float * w = (const float *) (gate_inp + (size_t) e * gate_nb1);
        for (int i = lane; i < n_embd; i += 32) {
            const float wv = w[i];
            for (int t = 0; t < n_tok; ++t) {
                acc[t] += cur[(size_t) t * cur_s12 + i] * wv;
            }
        }
    } else if constexpr (w_type == GGML_TYPE_F16) {
        const half * w = (const half *) (gate_inp + (size_t) e * gate_nb1);
        for (int i = lane; i < n_embd; i += 32) {
            const float wv = __half2float(w[i]);
            for (int t = 0; t < n_tok; ++t) {
                acc[t] += cur[(size_t) t * cur_s12 + i] * wv;
            }
        }
    } else if constexpr (w_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * w = (const block_q8_0 *) (gate_inp + (size_t) e * gate_nb1);
        const int nb = n_embd / QK8_0;
        for (int b = 0; b < nb; ++b) {
            const float d  = __half2float(*(const half *) &w[b].d);
            const float wv = d * (float) w[b].qs[lane];
            const int i    = b * QK8_0 + lane;
            for (int t = 0; t < n_tok; ++t) {
                acc[t] += cur[(size_t) t * cur_s12 + i] * wv;
            }
        }
    }

    float best = -1e38f;
    for (int t = 0; t < n_tok; ++t) {
        const float s = warp_reduce_sum<32>(acc[t]);
        if (lane == 0 && s > best) {
            best = s;
        }
    }
    if (lane == 0) {
        scores[e] = best;
    }
}

__launch_bounds__(256, 1)
static __global__ void atlas_router_lookahead_topk_kernel(
        const float * __restrict__ scores,
        int32_t * __restrict__ dst,
        int32_t * __restrict__ d_persistent_out,
        const int32_t * __restrict__ d_flags,
        const int n_expert,
        const int top_k_pf,
        const int dst_ne0,
        const int dst_ne1,
        const int dst_s1) {
    __shared__ int32_t s_selected[ATLAS_PILOT_MAX_K];
    __shared__ float   s_warp_val[8];
    __shared__ int32_t s_warp_idx[8];

    const bool enabled = (!d_flags || (d_flags[0] && d_flags[1] && d_flags[2]));
    if (!enabled) {
        if (threadIdx.x < dst_ne0) {
            for (int r = 0; r < dst_ne1; ++r) {
                dst[(size_t) r * dst_s1 + threadIdx.x] = -1;
            }
        }
        if (d_persistent_out && threadIdx.x < top_k_pf) {
            d_persistent_out[threadIdx.x] = -1;
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    for (int k = 0; k < top_k_pf; ++k) {
        float best_v = -1e38f;
        int32_t best_i = -1;
        for (int e = threadIdx.x; e < n_expert; e += 256) {
            bool already = false;
            for (int p = 0; p < k; ++p) {
                if (s_selected[p] == e) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                const float v = scores[e];
                if (v > best_v) {
                    best_v = v;
                    best_i = e;
                }
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   other_v = __shfl_down_sync(0xFFFFFFFF, best_v, offset);
            const int32_t other_i = __shfl_down_sync(0xFFFFFFFF, best_i, offset);
            if (other_v > best_v || (other_v == best_v && other_i >= 0 && (best_i < 0 || other_i < best_i))) {
                best_v = other_v;
                best_i = other_i;
            }
        }
        if (lane == 0) {
            s_warp_val[warp_id] = best_v;
            s_warp_idx[warp_id] = best_i;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float   gb_v = -1e38f;
            int32_t gb_i = -1;
            for (int w = 0; w < 8; ++w) {
                const float   wv = s_warp_val[w];
                const int32_t wi = s_warp_idx[w];
                if (wi >= 0 && (wv > gb_v || (wv == gb_v && (gb_i < 0 || wi < gb_i)))) {
                    gb_v = wv;
                    gb_i = wi;
                }
            }
            s_selected[k] = gb_i;
        }
        __syncthreads();
    }

    if (threadIdx.x < dst_ne0) {
        const int32_t val = (threadIdx.x < top_k_pf) ? s_selected[threadIdx.x] : -1;
        for (int r = 0; r < dst_ne1; ++r) {
            dst[(size_t) r * dst_s1 + threadIdx.x] = val;
        }
    }
    if (d_persistent_out && threadIdx.x < top_k_pf) {
        d_persistent_out[threadIdx.x] = s_selected[threadIdx.x];
    }
}

bool ggml_cuda_atlas_router_lookahead_supports_op(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    if ((uint32_t) op->op_params[6] != ATLAS_CUDA_CUSTOM_MAGIC_LO ||
        (uint32_t) op->op_params[7] != ATLAS_CUDA_OP_ROUTER_LOOKAHEAD) {
        return false;
    }
    if (!op->src[0] || !op->src[1]) {
        return false;
    }
    if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) {
        return false;
    }
    const ggml_type w_type = op->src[1]->type;
    if (w_type != GGML_TYPE_F32 && w_type != GGML_TYPE_F16 && w_type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (op->src[0]->ne[0] != op->src[1]->ne[0] || op->src[0]->ne[0] <= 0 || op->src[1]->ne[1] <= 0) {
        return false;
    }
    if (w_type == GGML_TYPE_Q8_0 && (op->src[0]->ne[0] % QK8_0) != 0) {
        return false;
    }
    if (op->src[0]->nb[0] != sizeof(float) || op->src[1]->nb[0] != ggml_type_size(w_type)) {
        return false;
    }
    return op->ne[0] >= 1 && op->ne[0] <= ATLAS_PILOT_MAX_K &&
           op->ne[1] >= 1 && op->ne[1] <= 4 &&
           op->ne[2] == 1 && op->ne[3] == 1;
}

void ggml_cuda_op_atlas_router_lookahead(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const bool is_capturing = atlas_stream_is_capturing(stream);
    const ggml_tensor * cur      = dst->src[0];
    const ggml_tensor * gate_inp = dst->src[1];
    const int target_layer       = dst->op_params[8];
    const int req_top_k          = dst->op_params[9];
    const int top_k_pf           = std::max(1, std::min<int>(ATLAS_PILOT_MAX_K, std::min<int>(req_top_k > 0 ? req_top_k : (int) dst->ne[0], (int) dst->ne[0])));
    const int n_embd             = (int) cur->ne[0];
    const int n_expert           = (int) gate_inp->ne[1];
    const int n_tok              = (int) std::max<int64_t>(1, (cur->ne[2] > 1 && cur->ne[1] == 1) ? cur->ne[2] : cur->ne[1]);

    const int is_active       = g_state.active.load(std::memory_order_acquire);
    const int is_decode       = g_state.is_decode.load(std::memory_order_acquire);
    const int pilot_lookahead = ggml_atlas_get_pilot_lookahead() ? 1 : 0;

    if (target_layer < 0 || target_layer >= ATLAS_MAX_LAYERS || n_embd <= 0 || n_expert <= 0 || n_tok < 1 || n_tok > 4) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0xFF, ggml_nbytes(dst), stream));
        return;
    }

    if (!is_capturing) {
        if (!is_active || !is_decode || !pilot_lookahead) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0xFF, ggml_nbytes(dst), stream));
            return;
        }
        if (!g_state.d_flags.load(std::memory_order_acquire) ||
            g_state.last_pilot_flag_synced.load(std::memory_order_acquire) != pilot_lookahead) {
            std::lock_guard<std::mutex> lk(g_state.mtx);
            if (atlas_ensure_flags_locked() &&
                g_state.last_pilot_flag_synced.load(std::memory_order_relaxed) != pilot_lookahead) {
                atlas_sync_stream_prepare_h2d_locked();
                g_state.h_flags_pinned[2] = pilot_lookahead;
                g_state.last_pilot_flag_synced.store(pilot_lookahead, std::memory_order_release);
                cudaMemcpyAsync(g_state.d_flags.load(std::memory_order_relaxed) + 2, &g_state.h_flags_pinned[2],
                                sizeof(int32_t), cudaMemcpyHostToDevice, g_state.sync_stream);
                atlas_sync_stream_finish_h2d_locked();
            }
        }
        if (!g_state.pilot_resources_ready.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
            atlas_ensure_pilot_resources_locked();
        }
        atlas_stream_wait_sync_event(stream);
    }

    int32_t * d_flags = g_state.d_flags.load(std::memory_order_acquire);
    ggml_cuda_pool_alloc<float> d_scores(ctx.pool(), (size_t) n_expert);
    const int cur_s12 = (int) ((cur->ne[2] >= n_tok && cur->ne[1] == 1) ? (cur->nb[2] / sizeof(float)) : (cur->nb[1] / sizeof(float)));
    const size_t gate_nb1 = gate_inp->nb[1];
    const dim3 dot_grid((n_expert + 7) / 8, 1, 1);
    const dim3 dot_block(32, 8, 1);

    switch (gate_inp->type) {
        case GGML_TYPE_F32:
            atlas_router_lookahead_dot_kernel<GGML_TYPE_F32><<<dot_grid, dot_block, 0, stream>>>(
                (const float *) cur->data, (const char *) gate_inp->data, d_scores.get(),
                d_flags, n_embd, n_expert, n_tok, cur_s12, gate_nb1);
            break;
        case GGML_TYPE_F16:
            atlas_router_lookahead_dot_kernel<GGML_TYPE_F16><<<dot_grid, dot_block, 0, stream>>>(
                (const float *) cur->data, (const char *) gate_inp->data, d_scores.get(),
                d_flags, n_embd, n_expert, n_tok, cur_s12, gate_nb1);
            break;
        case GGML_TYPE_Q8_0:
            atlas_router_lookahead_dot_kernel<GGML_TYPE_Q8_0><<<dot_grid, dot_block, 0, stream>>>(
                (const float *) cur->data, (const char *) gate_inp->data, d_scores.get(),
                d_flags, n_embd, n_expert, n_tok, cur_s12, gate_nb1);
            break;
        default:
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0xFF, ggml_nbytes(dst), stream));
            return;
    }

    AtlasPilotLayerMailbox & mb = g_state.pilot_mailbox[target_layer];
    uint64_t next_seq = 0;
    int slot_idx = 0;
    if (!is_capturing) {
        std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
        next_seq = mb.write_seq.load(std::memory_order_relaxed) + 1;
        slot_idx = (int) ((next_seq - 1) % ATLAS_PILOT_RING_SLOTS);
        if (mb.done_events[slot_idx]) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, mb.done_events[slot_idx], 0));
        }
    }
    int32_t * d_pilot_base = g_state.d_pilot_topk.load(std::memory_order_acquire);
    int32_t * d_persistent_slot = d_pilot_base
        ? (d_pilot_base + ((size_t) target_layer * ATLAS_PILOT_RING_SLOTS + slot_idx) * ATLAS_PILOT_MAX_K)
        : nullptr;

    const int dst_s1 = (int) (dst->nb[1] / sizeof(int32_t));
    atlas_router_lookahead_topk_kernel<<<1, 256, 0, stream>>>(
        d_scores.get(), (int32_t *) dst->data, d_persistent_slot, d_flags, n_expert, top_k_pf,
        (int) dst->ne[0], (int) dst->ne[1], dst_s1);
    CUDA_CHECK(cudaGetLastError());

    int32_t * hp_base = g_state.h_pilot_mailbox_pinned.load(std::memory_order_acquire);
    if (!hp_base || !d_persistent_slot) {
        return;
    }
    const size_t copy_bytes = (size_t) top_k_pf * sizeof(int32_t);

    if (is_capturing) {
        int32_t * dst_host = hp_base + (size_t) target_layer * ATLAS_PILOT_RING_SLOTS * ATLAS_PILOT_MAX_K;
        mb.graph_n_ids.store(top_k_pf, std::memory_order_release);
        mb.via_graph.store(true, std::memory_order_release);
        g_state.pilot_via_graph_armed.store(true, std::memory_order_release);
        CUDA_CHECK(cudaMemcpyAsync(dst_host, d_persistent_slot, copy_bytes, cudaMemcpyDeviceToHost, stream));
    } else {
        std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
        mb.via_graph.store(false, std::memory_order_release);
        if (g_state.d2h_stream && g_state.pilot_compute_event) {
            if (!mb.done_events[slot_idx]) {
                if (cudaEventCreateWithFlags(&mb.done_events[slot_idx], cudaEventDisableTiming) != cudaSuccess) {
                    mb.done_events[slot_idx] = nullptr;
                    return;
                }
            }
            int32_t * dst_host = hp_base + ((size_t) target_layer * ATLAS_PILOT_RING_SLOTS + slot_idx) * ATLAS_PILOT_MAX_K;
            CUDA_CHECK(cudaEventRecord(g_state.pilot_compute_event, stream));
            CUDA_CHECK(cudaStreamWaitEvent(g_state.d2h_stream, g_state.pilot_compute_event, 0));
            CUDA_CHECK(cudaMemcpyAsync(dst_host, d_persistent_slot, copy_bytes, cudaMemcpyDeviceToHost, g_state.d2h_stream));
            CUDA_CHECK(cudaEventRecord(mb.done_events[slot_idx], g_state.d2h_stream));
            mb.slot_seqs[slot_idx]  = next_seq;
            mb.slot_n_ids[slot_idx] = top_k_pf;
            mb.write_seq.store(next_seq, std::memory_order_release);
        }
    }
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
        const AtlasStepDynamicParams * __restrict__ d_step_params,
        const int layer,
        const int64_t n_as,
        const int is_122b,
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
    int live_keep_k         = keep_k;
    int live_car_enabled    = car_enabled;
    int live_coldcap_active = coldcap_active;
    int live_ek1_active     = entropy_k1_active;
    float live_car_ratio    = car_ratio;
    if (d_step_params) {
        live_keep_k = atlas_device_get_moe_keep_k(d_step_params, layer, K, n_as, is_122b, n_tokens);
        const int max_opt_layer = (d_step_params->n_layers > 4) ? (d_step_params->n_layers - 2) : 46;
        const int live_in_window = (d_step_params->is_decode && d_step_params->decode_step > 4 && layer >= 2 && layer < max_opt_layer) ? 1 : 0;
        live_car_enabled    = (live_in_window && d_step_params->car_enabled) ? 1 : 0;
        live_coldcap_active = (live_in_window && d_step_params->coldcap_enabled && !d_step_params->syntax_guard) ? 1 : 0;
        live_ek1_active     = (live_in_window && !is_512e && d_step_params->ek1_enabled && !d_step_params->syntax_guard) ? 1 : 0;
        live_car_ratio      = d_step_params->car_ratio;
    }
    constexpr int MAX_K = 16;
    int8_t * state_row = (d_car_state && tok < kCarMaxTokens) ? (d_car_state + tok * kCarStateStride) : nullptr;
    if ((!live_car_enabled && !live_coldcap_active && !live_ek1_active) ||
        n_tokens < 1 || n_tokens > kCarMaxTokens || live_keep_k < 2 || live_keep_k >= K || K > MAX_K || src_w == nullptr) {
        for (int k = 0; k < K; ++k) {
            dst_ids[(size_t) k * dst_s0 + (size_t) tok * dst_s1] =
                src_ids[(size_t) k * ids_s0 + (size_t) tok * ids_s1];
            if (state_row && k < MAX_K) {
                state_row[2 + k] = (int8_t) k;
            }
        }
        if (state_row) {
            state_row[0] = 0;
            state_row[1] = (int8_t) live_keep_k;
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
    if (atlas_can_entropy_k1_dev(w_loc, K, live_keep_k, live_ek1_active && !is_512e)) {
        dst_ids[0 * dst_s0 + (size_t) tok * dst_s1] = ids_loc[0];
        for (int k = 1; k < K; ++k) {
            dst_ids[(size_t) k * dst_s0 + (size_t) tok * dst_s1] = -1;
        }
        if (state_row) {
            state_row[0] = 1;
            state_row[1] = (int8_t) live_keep_k;
            for (int k = 0; k < K; ++k) state_row[2 + k] = (int8_t) k;
        }
        return;
    }
    int swapped = 0;
    if (live_car_enabled || live_coldcap_active) {
        swapped = atlas_car_rank1_anchor_swap_dev<MAX_K>(
            ids_loc, w_loc, perm_loc, K, live_keep_k, n_tokens, is_512e, live_car_enabled, live_coldcap_active, live_car_ratio, d_lut_layer, d_ram_bits_layer);
    }
    for (int k = 0; k < K; ++k) {
        dst_ids[(size_t) k * dst_s0 + (size_t) tok * dst_s1] = ids_loc[k];
        if (state_row) {
            state_row[2 + k] = perm_loc[k];
        }
    }
    if (state_row) {
        state_row[0] = (swapped > 0) ? 2 : 0;
        state_row[1] = (int8_t) live_keep_k;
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
        const AtlasStepDynamicParams * __restrict__ d_step_params,
        const int layer,
        const int64_t n_as,
        const int is_122b,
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
    int live_keep_k         = keep_k;
    int live_car_enabled    = car_enabled;
    int live_coldcap_active = coldcap_active;
    int live_ek1_active     = entropy_k1_active;
    float live_car_ratio    = car_ratio;
    if (d_step_params) {
        live_keep_k = atlas_device_get_moe_keep_k(d_step_params, layer, K, n_as, is_122b, n_tokens);
        const int max_opt_layer = (d_step_params->n_layers > 4) ? (d_step_params->n_layers - 2) : 46;
        const int live_in_window = (d_step_params->is_decode && d_step_params->decode_step > 4 && layer >= 2 && layer < max_opt_layer) ? 1 : 0;
        live_car_enabled    = (live_in_window && d_step_params->car_enabled) ? 1 : 0;
        live_coldcap_active = (live_in_window && d_step_params->coldcap_enabled && !d_step_params->syntax_guard) ? 1 : 0;
        live_ek1_active     = (live_in_window && !is_512e && d_step_params->ek1_enabled && !d_step_params->syntax_guard) ? 1 : 0;
        live_car_ratio      = d_step_params->car_ratio;
    }
    if (live_keep_k <= 1 || live_keep_k >= K) {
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
            if (k < live_keep_k) {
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
                for (int k = 0; k < live_keep_k; ++k) {
                    new_kept_sum += w_loc[k];
                }
                float scale = (new_kept_sum > 1e-8f) ? (orig_kept_sum / new_kept_sum) : 1.0f;
                if (!isfinite(scale) || scale < 1.0f) scale = 1.0f;
                if (scale > 1.25f) scale = 1.25f;
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < live_keep_k) ? (w_loc[k] * scale) : 0.0f;
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = w_orig[k];
                }
            }
            return;
        }
        float sum_kept = 0.0f;
        for (int k = 0; k < live_keep_k; ++k) {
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
            dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < live_keep_k) ? (w_loc[k] * scale) : 0.0f;
        }
        return;
    }
    if ((live_car_enabled || live_coldcap_active || live_ek1_active) &&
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
            if (k < live_keep_k) {
                orig_kept_sum += v;
            }
        }
        if (atlas_can_entropy_k1_dev(w_loc, K, live_keep_k, live_ek1_active && !is_512e)) {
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
        if (live_car_enabled || live_coldcap_active) {
            swapped = atlas_car_rank1_anchor_swap_dev<MAX_K>(
                ids_loc, w_loc, nullptr, K, live_keep_k, n_tokens, is_512e, live_car_enabled, live_coldcap_active, live_car_ratio, d_lut_layer, d_ram_bits_layer);
        }
        if (!is_512e) {
            if (swapped > 0) {
                float new_kept_sum = 0.0f;
                for (int k = 0; k < live_keep_k; ++k) {
                    new_kept_sum += w_loc[k];
                }
                float scale = (new_kept_sum > 1e-8f) ? (orig_kept_sum / new_kept_sum) : 1.0f;
                if (!isfinite(scale) || scale < 1.0f) scale = 1.0f;
                if (scale > 1.25f) scale = 1.25f;
                for (int k = 0; k < K; ++k) {
                    dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < live_keep_k) ? (w_loc[k] * scale) : 0.0f;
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
        for (int k = 0; k < live_keep_k; ++k) {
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
            dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < live_keep_k) ? (w_loc[k] * scale) : 0.0f;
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
        if (k < live_keep_k) {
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
        dst[(size_t) k * dst_s1 + (size_t) tok * dst_s2] = (k < live_keep_k)
            ? (src[(size_t) k * src_s1 + (size_t) tok * src_s2] * scale)
            : 0.0f;
    }
}

void ggml_cuda_op_atlas_moe_car_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const bool is_capturing = atlas_stream_is_capturing(stream);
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

    const int32_t * d_vram_lut_ptr = g_state.d_vram_lut.load(std::memory_order_acquire);
    const uint64_t * d_ram_ptr     = g_state.d_ram_resident_bits.load(std::memory_order_acquire);
    const int32_t * d_lut_layer = (d_vram_lut_ptr && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (d_vram_lut_ptr + (size_t) layer * ATLAS_MAX_EXPERTS) : nullptr;
    const uint64_t * d_ram_layer = (d_ram_ptr && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (d_ram_ptr + (size_t) layer * 8) : nullptr;

    const int is_512e = (n_as >= 512) ? 1 : 0;
    const int n_layers_opt = ggml_atlas_get_n_layers();
    const int max_opt_layer = (n_layers_opt > 4) ? (n_layers_opt - 2) : 46;
    const int in_window = (ggml_atlas_get_is_decode() && ggml_atlas_get_decode_step() > 4 && layer >= 2 && layer < max_opt_layer) ? 1 : 0;
    const int car_active = (in_window && ggml_atlas_get_car_enabled()) ? 1 : 0;
    const int coldcap_active = (in_window && ggml_atlas_get_coldcap() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;
    const int ek1_active = (in_window && !is_512e && ggml_atlas_get_entropy_k1() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;

    int8_t * d_car_state_ptr = g_state.d_car_state.load(std::memory_order_acquire);
    if (!d_car_state_ptr && !is_capturing) {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        d_car_state_ptr = g_state.d_car_state.load(std::memory_order_relaxed);
        if (!d_car_state_ptr) {
            if (cudaMalloc(&d_car_state_ptr, (size_t) kCarMaxTokens * kCarStateStride) == cudaSuccess) {
                g_state.d_car_state.store(d_car_state_ptr, std::memory_order_release);
            } else {
                d_car_state_ptr = nullptr;
            }
        }
    }

    atlas_stream_wait_sync_event(stream);
    const AtlasStepDynamicParams * d_step_params_all = atlas_get_or_alloc_step_params(!is_capturing);
    const AtlasStepDynamicParams * d_step_params = is_capturing ? d_step_params_all : nullptr;
    const int blocks = (n_tokens + 127) / 128;
    atlas_moe_car_select_kernel<<<blocks, 128, 0, stream>>>(
        (const int32_t *) sel->data,
        w ? (const float *) w->data : nullptr,
        (int32_t *) dst->data,
        d_lut_layer,
        d_ram_layer,
        d_car_state_ptr,
        d_step_params,
        layer,
        n_as,
        is_122b,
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
        g_state.last_car_valid   = (d_car_state_ptr != nullptr && n_tokens >= 1 && n_tokens <= kCarMaxTokens && K <= 16);
        g_state.last_car_layer   = layer;
        g_state.last_car_K       = K;
        g_state.last_car_ntok    = n_tokens;
        g_state.last_car_keep_k  = keep_k;
        g_state.last_car_sel_ptr = sel->data;
        g_state.last_car_w_ptr   = w ? w->data : nullptr;
    }
    atlas_stream_record_compute_done(stream);
}

void ggml_cuda_op_atlas_moe_renorm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const bool is_capturing = atlas_stream_is_capturing(stream);
    const ggml_tensor * src = dst->src[0];
    const ggml_tensor * sel = (dst->src[1] && dst->src[1]->type == GGML_TYPE_I32) ? dst->src[1] : nullptr;
    const int layer         = dst->op_params[8];
    const int64_t n_as      = dst->op_params[9];
    const int is_122b       = dst->op_params[10];
    const int K             = (int) dst->ne[1];
    const int n_tokens      = (int) dst->ne[2];

    int8_t * d_car_state_ptr = g_state.d_car_state.load(std::memory_order_acquire);
    int use_car_state = 0;
    int keep_k = 0;
    {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        if (g_state.last_car_valid &&
            d_car_state_ptr != nullptr &&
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

    const int32_t * d_vram_lut_ptr = g_state.d_vram_lut.load(std::memory_order_acquire);
    const uint64_t * d_ram_ptr     = g_state.d_ram_resident_bits.load(std::memory_order_acquire);
    const int32_t * d_lut_layer = (d_vram_lut_ptr && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (d_vram_lut_ptr + (size_t) layer * ATLAS_MAX_EXPERTS) : nullptr;
    const uint64_t * d_ram_layer = (d_ram_ptr && layer >= 0 && layer < ATLAS_MAX_LAYERS)
        ? (d_ram_ptr + (size_t) layer * 8) : nullptr;

    const int is_512e = (n_as >= 512) ? 1 : 0;
    const int n_layers_opt = ggml_atlas_get_n_layers();
    const int max_opt_layer = (n_layers_opt > 4) ? (n_layers_opt - 2) : 46;
    const int in_window = (ggml_atlas_get_is_decode() && ggml_atlas_get_decode_step() > 4 && layer >= 2 && layer < max_opt_layer) ? 1 : 0;
    const int car_active = (in_window && ggml_atlas_get_car_enabled()) ? 1 : 0;
    const int coldcap_active = (in_window && ggml_atlas_get_coldcap() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;
    const int ek1_active = (in_window && !is_512e && ggml_atlas_get_entropy_k1() && !ggml_atlas_get_syntax_guard()) ? 1 : 0;

    if (!use_car_state) {
        atlas_stream_wait_sync_event(stream);
    }
    const AtlasStepDynamicParams * d_step_params_all = atlas_get_or_alloc_step_params(!is_capturing);
    const AtlasStepDynamicParams * d_step_params = is_capturing ? d_step_params_all : nullptr;
    const int blocks = (n_tokens + 127) / 128;
    atlas_moe_renorm_weights_kernel<<<blocks, 128, 0, stream>>>(
        (const float *) src->data,
        sel ? (const int32_t *) sel->data : nullptr,
        (float *) dst->data,
        d_lut_layer,
        d_ram_layer,
        d_car_state_ptr,
        d_step_params,
        layer,
        n_as,
        is_122b,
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
    atlas_stream_record_compute_done(stream);
}

extern "C" {

static bool atlas_moe_set_arena_dual_impl(
        uint64_t pool0_base, size_t pool0_stride, int pool0_slots,
        uint64_t pool1_base, size_t pool1_stride, int pool1_slots,
        int n_layers) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    const bool valid_p0 = (pool0_base != 0 && pool0_stride > 0);
    const bool valid_p1 = (pool1_base != 0 && pool1_stride > 0 && pool1_slots > 0);
    if (!valid_p0 || n_layers <= 0) {
        g_state.vram_dev_base[0].store(nullptr, std::memory_order_release);
        g_state.vram_dev_base[1].store(nullptr, std::memory_order_release);
        g_state.slot_stride_bytes[0].store(0, std::memory_order_release);
        g_state.slot_stride_bytes[1].store(0, std::memory_order_release);
        g_state.vram_pool_slots[0].store(0, std::memory_order_release);
        g_state.vram_pool_slots[1].store(0, std::memory_order_release);
        g_state.n_layers.store(0, std::memory_order_release);
        g_state.last_car_valid    = false;
        g_state.pilot_via_graph_armed.store(false, std::memory_order_release);
        g_state.pilot_graph_seq.store(0, std::memory_order_release);
        ggml_atlas_clear_vram_resident();
        for (int l = 0; l < ATLAS_MAX_LAYERS; ++l) {
            atlas_write_layer_meta_locked(l, 0, nullptr);
            g_state.layer_cached_count[l].store(0, std::memory_order_release);
        }
        std::fill(&g_state.lut_shadow[0][0], &g_state.lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
        int32_t * d_vlut = g_state.d_vram_lut.load(std::memory_order_relaxed);
        if (d_vlut) {
            if (atlas_ensure_sync_resources_locked()) {
                atlas_sync_stream_prepare_h2d_locked();
                cudaMemsetAsync(d_vlut, 0xFF, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, g_state.sync_stream);
                atlas_sync_stream_finish_h2d_locked();
            } else {
                cudaMemset(d_vlut, 0xFF, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS);
            }
        }
        return true;
    }
    if (!atlas_ensure_sync_resources_locked()) {
        return false;
    }
    if (!g_state.d_vram_lut.load(std::memory_order_relaxed)) {
        int32_t * dlut = nullptr;
        if (cudaMalloc(&dlut, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS) != cudaSuccess) {
            return false;
        }
        g_state.d_vram_lut.store(dlut, std::memory_order_release);
    }
    if (!g_state.h_lut_pinned) {
        if (cudaHostAlloc(&g_state.h_lut_pinned, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_lut_pinned = nullptr;
            return false;
        }
    }
    if (!atlas_ensure_flags_locked()) {
        return false;
    }
    if (pool0_slots > 0) {
        if (!atlas_ensure_slot_meta_locked(0, pool0_slots)) {
            return false;
        }
    }
    if (valid_p1) {
        if (!atlas_ensure_slot_meta_locked(1, pool1_slots)) {
            return false;
        }
    }
    if (!g_state.d_car_state.load(std::memory_order_relaxed)) {
        int8_t * dcar = nullptr;
        if (cudaMalloc(&dcar, (size_t) kCarMaxTokens * kCarStateStride) == cudaSuccess) {
            g_state.d_car_state.store(dcar, std::memory_order_release);
        }
    }
    {
        std::lock_guard<std::mutex> splk(g_state.step_params_mtx);
        atlas_ensure_step_params_locked();
    }
    {
        std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
        atlas_ensure_pilot_resources_locked();
    }
    const size_t max_stride = valid_p1 ? std::max(pool0_stride, pool1_stride) : pool0_stride;
    if (ggml_atlas_get_coexec_overlap() != 0) {
        std::lock_guard<std::mutex> slk(g_state.scratch_mtx);
        atlas_ensure_scratch_resources_locked(max_stride);
    }
    const int pilot = ggml_atlas_get_pilot_lookahead() ? 1 : 0;
    atlas_sync_stream_prepare_h2d_locked();
    g_state.h_flags_pinned[0] = g_state.active.load(std::memory_order_acquire);
    g_state.h_flags_pinned[1] = g_state.is_decode.load(std::memory_order_acquire);
    g_state.h_flags_pinned[2] = pilot;
    g_state.last_pilot_flag_synced.store(pilot, std::memory_order_release);
    cudaMemcpyAsync(g_state.d_flags.load(std::memory_order_relaxed), g_state.h_flags_pinned, sizeof(int32_t) * 3, cudaMemcpyHostToDevice, g_state.sync_stream);
    cudaMemsetAsync(g_state.d_vram_lut.load(std::memory_order_relaxed), 0xFF, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, g_state.sync_stream);
    // Reset existing slot_meta device arrays to sentinel (-1 types) so stale metadata never leaks across re-init
    const AtlasVramSlotMeta empty_sm{0u, 0u, 0u, -1, -1, -1, 0u};
    for (int p = 0; p < 2; ++p) {
        const int cap = g_state.slot_meta_cap[p];
        AtlasVramSlotMeta * dm = g_state.d_slot_meta[p].load(std::memory_order_relaxed);
        AtlasVramSlotMeta * hm = g_state.h_slot_meta_pinned[p];
        if (cap > 0 && dm && hm) {
            for (int i = 0; i < cap; ++i) hm[i] = empty_sm;
            g_state.slot_meta_shadow[p].assign(size_t(cap), empty_sm);
            cudaMemcpyAsync(dm, hm, size_t(cap) * sizeof(AtlasVramSlotMeta), cudaMemcpyHostToDevice, g_state.sync_stream);
        }
    }
    atlas_sync_stream_finish_h2d_locked();

    std::fill(&g_state.lut_shadow[0][0], &g_state.lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
    for (int l = 0; l < ATLAS_MAX_LAYERS; ++l) {
        atlas_write_layer_meta_locked(l, 0, nullptr);
        g_state.layer_cached_count[l].store(0, std::memory_order_release);
    }
    g_state.vram_dev_base[0].store((const char *) (uintptr_t) pool0_base, std::memory_order_release);
    g_state.slot_stride_bytes[0].store(pool0_stride, std::memory_order_release);
    g_state.vram_pool_slots[0].store(std::max(0, pool0_slots), std::memory_order_release);
    if (valid_p1) {
        g_state.vram_dev_base[1].store((const char *) (uintptr_t) pool1_base, std::memory_order_release);
        g_state.slot_stride_bytes[1].store(pool1_stride, std::memory_order_release);
        g_state.vram_pool_slots[1].store(pool1_slots, std::memory_order_release);
    } else {
        g_state.vram_dev_base[1].store(nullptr, std::memory_order_release);
        g_state.slot_stride_bytes[1].store(0, std::memory_order_release);
        g_state.vram_pool_slots[1].store(0, std::memory_order_release);
    }
    g_state.n_layers.store(std::min(n_layers, ATLAS_MAX_LAYERS), std::memory_order_release);
    return true;
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_arena(
        uint64_t vram_dev_base, size_t slot_stride_bytes, int n_layers) {
    return atlas_moe_set_arena_dual_impl(vram_dev_base, slot_stride_bytes, 0, 0ULL, 0, 0, n_layers);
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_arena_dual(
        uint64_t pool0_base, size_t pool0_stride, int pool0_slots,
        uint64_t pool1_base, size_t pool1_stride, int pool1_slots,
        int n_layers) {
    return atlas_moe_set_arena_dual_impl(
        pool0_base, pool0_stride, pool0_slots,
        pool1_base, pool1_stride, pool1_slots,
        n_layers);
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_sync_lut_and_meta(
        const int32_t * lut_flat, int n_layers, int max_experts,
        const AtlasVramSlotMeta * pool0_meta, int pool0_n_slots,
        const AtlasVramSlotMeta * pool1_meta, int pool1_n_slots) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    const bool want_p0  = (pool0_meta != nullptr && pool0_n_slots > 0);
    const bool want_p1  = (pool1_meta != nullptr && pool1_n_slots > 0);
    int32_t * d_vlut    = g_state.d_vram_lut.load(std::memory_order_relaxed);
    const bool want_lut = (lut_flat != nullptr && d_vlut != nullptr && n_layers > 0 && max_experts > 0);
    if (!want_p0 && !want_p1 && !want_lut) {
        return;
    }
    if (!atlas_ensure_sync_resources_locked()) {
        return;
    }

    const AtlasVramSlotMeta * pool_src[2] = { pool0_meta, pool1_meta };
    const int pool_nslots[2]              = { pool0_n_slots, pool1_n_slots };
    bool dirty_pool[2]                    = { false, false };
    size_t pool_bytes[2]                  = { 0, 0 };

    for (int p = 0; p < 2; ++p) {
        if (!pool_src[p] || pool_nslots[p] <= 0) {
            continue;
        }
        if (!atlas_ensure_slot_meta_locked(p, pool_nslots[p])) {
            continue;
        }
        AtlasVramSlotMeta * d_meta = g_state.d_slot_meta[p].load(std::memory_order_relaxed);
        AtlasVramSlotMeta * h_meta = g_state.h_slot_meta_pinned[p];
        if (!d_meta || !h_meta) {
            continue;
        }
        if ((int) g_state.slot_meta_shadow[p].size() < pool_nslots[p]) {
            g_state.slot_meta_shadow[p].resize(
                size_t(pool_nslots[p]), AtlasVramSlotMeta{0u, 0u, 0u, -1, -1, -1, 0u});
        }
        const size_t bytes = size_t(pool_nslots[p]) * sizeof(AtlasVramSlotMeta);
        if (std::memcmp(g_state.slot_meta_shadow[p].data(), pool_src[p], bytes) != 0) {
            dirty_pool[p] = true;
            pool_bytes[p] = bytes;
        }
    }

    bool dirty_lut_rows[ATLAS_MAX_LAYERS] = {};
    bool any_dirty_lut = false;
    int nl = 0;
    int ne = 0;
    if (want_lut) {
        if (!g_state.h_lut_pinned) {
            if (cudaHostAlloc(&g_state.h_lut_pinned, sizeof(int32_t) * ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, cudaHostAllocDefault) != cudaSuccess) {
                g_state.h_lut_pinned = nullptr;
            }
        }
        if (g_state.h_lut_pinned) {
            nl = std::min(n_layers, ATLAS_MAX_LAYERS);
            ne = std::min(max_experts, ATLAS_MAX_EXPERTS);
            for (int l = 0; l < nl; ++l) {
                const int32_t * row = lut_flat + (size_t) l * max_experts;
                if (std::memcmp(g_state.lut_shadow[l], row, size_t(ne) * sizeof(int32_t)) != 0) {
                    dirty_lut_rows[l] = true;
                    any_dirty_lut = true;
                }
            }
        }
    }

    if (!dirty_pool[0] && !dirty_pool[1] && !any_dirty_lut) {
        return;
    }

    // Wait ONLY for prior H2D completion of the specific pinned staging buffers we are about to mutate.
    bool fell_back_stream_sync = false;
    auto wait_buf_evt = [&](cudaEvent_t evt) {
        if (evt) {
            if (cudaEventQuery(evt) == cudaErrorNotReady) {
                cudaEventSynchronize(evt);
            }
        } else if (!fell_back_stream_sync && g_state.sync_stream) {
            cudaStreamSynchronize(g_state.sync_stream);
            fell_back_stream_sync = true;
        }
    };
    if (dirty_pool[0]) {
        wait_buf_evt(g_state.sync_meta_done_evt[0]);
    }
    if (dirty_pool[1]) {
        wait_buf_evt(g_state.sync_meta_done_evt[1]);
    }
    if (any_dirty_lut) {
        wait_buf_evt(g_state.sync_lut_done_evt);
    }

    // Single GPU-side compute barrier for the entire combined H2D batch (non-blocking on host).
    atlas_wait_all_compute_done(g_state.sync_stream);

    for (int p = 0; p < 2; ++p) {
        if (!dirty_pool[p]) {
            continue;
        }
        AtlasVramSlotMeta * d_meta = g_state.d_slot_meta[p].load(std::memory_order_relaxed);
        AtlasVramSlotMeta * h_meta = g_state.h_slot_meta_pinned[p];
        std::memcpy(g_state.slot_meta_shadow[p].data(), pool_src[p], pool_bytes[p]);
        std::memcpy(h_meta, pool_src[p], pool_bytes[p]);
        cudaMemcpyAsync(d_meta, h_meta, pool_bytes[p], cudaMemcpyHostToDevice, g_state.sync_stream);
        if (g_state.sync_meta_done_evt[p]) {
            cudaEventRecord(g_state.sync_meta_done_evt[p], g_state.sync_stream);
        }
        if (g_state.vram_pool_slots[p].load(std::memory_order_relaxed) < pool_nslots[p]) {
            g_state.vram_pool_slots[p].store(pool_nslots[p], std::memory_order_release);
        }
    }

    if (any_dirty_lut) {
        for (int l = 0; l < nl; ++l) {
            if (!dirty_lut_rows[l]) {
                continue;
            }
            const int32_t * row = lut_flat + (size_t) l * max_experts;
            int cnt = 0;
            int32_t * pinned_row = g_state.h_lut_pinned + (size_t) l * ATLAS_MAX_EXPERTS;
            for (int e = 0; e < ne; ++e) {
                g_state.lut_shadow[l][e] = row[e];
                pinned_row[e] = row[e];
                if (row[e] >= 0) {
                    ++cnt;
                }
            }
            g_state.layer_cached_count[l].store(cnt, std::memory_order_release);
            cudaMemcpyAsync(
                d_vlut + (size_t) l * ATLAS_MAX_EXPERTS,
                pinned_row,
                size_t(ne) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                g_state.sync_stream);
        }
        if (g_state.sync_lut_done_evt) {
            cudaEventRecord(g_state.sync_lut_done_evt, g_state.sync_stream);
        }
    }

    // ONE event record + generation bump for the entire combined batch!
    atlas_sync_stream_finish_h2d_locked();
    if (any_dirty_lut) {
        ggml_atlas_sync_vram_lut_i32(lut_flat, nl, max_experts);
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_sync_slot_meta(
        int pool_id, const AtlasVramSlotMeta * meta_arr, int n_slots) {
    if (pool_id == 0) {
        ggml_backend_cuda_atlas_moe_sync_lut_and_meta(nullptr, 0, 0, meta_arr, n_slots, nullptr, 0);
    } else if (pool_id == 1) {
        ggml_backend_cuda_atlas_moe_sync_lut_and_meta(nullptr, 0, 0, nullptr, 0, meta_arr, n_slots);
    }
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_set_layer_meta(
        int layer, int32_t gate_type, int32_t up_type, int32_t down_type,
        int64_t n_embd, int64_t n_ff,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS || n_embd <= 0 || n_ff <= 0) {
        return false;
    }
    const bool all_mixed_sentinel = (gate_type < 0 && up_type < 0 && down_type < 0);
    if (!all_mixed_sentinel) {
        if (!atlas_is_supported_quant_type(gate_type) ||
            !atlas_is_supported_quant_type(up_type) ||
            !atlas_is_supported_quant_type(down_type)) {
            atlas_write_layer_meta_locked(layer, 0, nullptr);
            return false;
        }
        if (n_embd % ggml_blck_size((ggml_type) gate_type) != 0 ||
            n_embd % ggml_blck_size((ggml_type) up_type)   != 0 ||
            n_ff   % ggml_blck_size((ggml_type) down_type) != 0) {
            atlas_write_layer_meta_locked(layer, 0, nullptr);
            return false;
        }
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
    atlas_write_layer_meta_locked(layer, 1, &m);
    return true;
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_sync_lut(
        const int32_t * lut_flat, int n_layers, int max_experts) {
    ggml_backend_cuda_atlas_moe_sync_lut_and_meta(lut_flat, n_layers, max_experts, nullptr, 0, nullptr, 0);
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_active(int active) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    const int v = active ? 1 : 0;
    g_state.active.store(v, std::memory_order_release);
    if (v) {
        std::lock_guard<std::mutex> splk(g_state.step_params_mtx);
        atlas_ensure_step_params_locked();
    }
    int32_t * df = g_state.d_flags.load(std::memory_order_relaxed);
    if (df && atlas_ensure_flags_locked()) {
        atlas_sync_stream_prepare_h2d_locked();
        g_state.h_flags_pinned[0] = v;
        cudaMemcpyAsync(df, &g_state.h_flags_pinned[0], sizeof(int32_t), cudaMemcpyHostToDevice, g_state.sync_stream);
        atlas_sync_stream_finish_h2d_locked();
    }
}

GGML_BACKEND_API int ggml_backend_cuda_atlas_moe_is_active(void) {
    return (g_state.active.load(std::memory_order_acquire) != 0 &&
            (g_state.vram_dev_base[0].load(std::memory_order_acquire) != nullptr ||
             g_state.vram_dev_base[1].load(std::memory_order_acquire) != nullptr ||
             g_state.d_scratch_base.load(std::memory_order_acquire) != nullptr) &&
            (g_state.d_vram_lut.load(std::memory_order_acquire) != nullptr ||
             g_state.d_scratch_lut.load(std::memory_order_acquire) != nullptr)) ? 1 : 0;
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_set_decode(int is_decode) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    const int v = is_decode ? 1 : 0;
    g_state.is_decode.store(v, std::memory_order_release);
    int32_t * df = g_state.d_flags.load(std::memory_order_relaxed);
    if (df && atlas_ensure_flags_locked()) {
        atlas_sync_stream_prepare_h2d_locked();
        g_state.h_flags_pinned[1] = v;
        cudaMemcpyAsync(df + 1, &g_state.h_flags_pinned[1], sizeof(int32_t), cudaMemcpyHostToDevice, g_state.sync_stream);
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
    uint64_t * d_ram = g_state.d_ram_resident_bits.load(std::memory_order_relaxed);
    if (!bits_layers_x8) {
        if (d_ram && atlas_ensure_sync_resources_locked()) {
            atlas_sync_stream_prepare_h2d_locked();
            cudaMemsetAsync(d_ram, 0, sizeof(g_state.ram_bitmap_shadow), g_state.sync_stream);
            atlas_sync_stream_finish_h2d_locked();
        }
        std::memset(g_state.ram_bitmap_shadow, 0, sizeof(g_state.ram_bitmap_shadow));
        return;
    }
    if (!atlas_ensure_sync_resources_locked()) {
        return;
    }
    if (!d_ram) {
        if (cudaMalloc(&d_ram, sizeof(g_state.ram_bitmap_shadow)) != cudaSuccess) {
            return;
        }
        g_state.d_ram_resident_bits.store(d_ram, std::memory_order_release);
        std::memset(g_state.ram_bitmap_shadow, 0xFF, sizeof(g_state.ram_bitmap_shadow));
    }
    if (!g_state.h_ram_bitmap_pinned) {
        if (cudaHostAlloc(&g_state.h_ram_bitmap_pinned, sizeof(g_state.ram_bitmap_shadow), cudaHostAllocDefault) != cudaSuccess) {
            g_state.h_ram_bitmap_pinned = nullptr;
            return;
        }
    }
    const int n_l_cur = g_state.n_layers.load(std::memory_order_relaxed);
    const int cfg_layers = (n_l_cur > 0) ? n_l_cur : ggml_atlas_get_n_layers();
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
            d_ram,
            g_state.h_ram_bitmap_pinned,
            sizeof(g_state.ram_bitmap_shadow),
            cudaMemcpyHostToDevice,
            g_state.sync_stream);
        atlas_sync_stream_finish_h2d_locked();
    }
}

GGML_BACKEND_API int ggml_backend_cuda_atlas_poll_pilot_mailbox(
        int target_layer, int32_t * out_ids, int max_ids) {
    if (target_layer < 0 || target_layer >= ATLAS_MAX_LAYERS || !out_ids || max_ids <= 0) {
        return 0;
    }
    int32_t * hp_base = g_state.h_pilot_mailbox_pinned.load(std::memory_order_acquire);
    if (!hp_base) {
        return 0;
    }
    AtlasPilotLayerMailbox & mb = g_state.pilot_mailbox[target_layer];
    if (mb.via_graph.load(std::memory_order_acquire)) {
        const uint64_t gseq = g_state.pilot_graph_seq.load(std::memory_order_acquire);
        cudaEvent_t pevt = g_state.pilot_graph_done_evt.load(std::memory_order_acquire);
        if (gseq == 0 || !pevt || cudaEventQuery(pevt) != cudaSuccess) {
            return 0;
        }
        const int n = std::min(max_ids, std::min(ATLAS_PILOT_MAX_K, mb.graph_n_ids.load(std::memory_order_acquire)));
        if (n <= 0) {
            return 0;
        }
        const int32_t * src = hp_base + (size_t) target_layer * ATLAS_PILOT_RING_SLOTS * ATLAS_PILOT_MAX_K;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t id = src[i];
            if (id < 0) {
                break;
            }
            out_ids[count++] = id;
        }
        return count;
    }
    std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
    const uint64_t wseq = mb.write_seq.load(std::memory_order_acquire);
    const uint64_t pseq = mb.polled_seq.load(std::memory_order_relaxed);
    if (wseq == 0 || wseq == pseq) {
        return 0;
    }
    for (uint64_t s = wseq; s > pseq && (wseq - s) < (uint64_t) ATLAS_PILOT_RING_SLOTS; --s) {
        const int slot_idx = (int) ((s - 1) % ATLAS_PILOT_RING_SLOTS);
        if (mb.slot_seqs[slot_idx] == s && mb.done_events[slot_idx]) {
            if (cudaEventQuery(mb.done_events[slot_idx]) == cudaSuccess) {
                const int n = std::min(max_ids, std::min(ATLAS_PILOT_MAX_K, mb.slot_n_ids[slot_idx]));
                const int32_t * src = hp_base + ((size_t) target_layer * ATLAS_PILOT_RING_SLOTS + slot_idx) * ATLAS_PILOT_MAX_K;
                int count = 0;
                for (int i = 0; i < n; ++i) {
                    if (src[i] < 0) {
                        break;
                    }
                    out_ids[count++] = src[i];
                }
                mb.polled_seq.store(s, std::memory_order_release);
                return count;
            }
        }
    }
    return 0;
}

static inline size_t atlas_align256_cu(size_t x) {
    return (x + 255ULL) & ~size_t(255ULL);
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_stage_miss_async_ex(
        int layer, int expert,
        const void * gate_ptr, size_t gate_bytes, int32_t gate_type,
        const void * up_ptr,   size_t up_bytes,   int32_t up_type,
        const void * down_ptr, size_t down_bytes, int32_t down_type,
        int is_aligned_256, size_t total_256_bytes, int is_host_pinned) {
    if (ggml_atlas_get_coexec_overlap() == 0) {
        return false;
    }
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS || expert < 0 || expert >= ATLAS_MAX_EXPERTS ||
        !gate_ptr || gate_bytes == 0 || !up_ptr || up_bytes == 0 || !down_ptr || down_bytes == 0) {
        return false;
    }
    ggml_atlas_moe_layer_meta_cuh meta = {};
    if (!atlas_read_layer_meta_lockless(layer, meta)) {
        return false;
    }
    const int32_t eff_gt = (gate_type >= 0) ? gate_type : meta.gate_type;
    const int32_t eff_ut = (up_type   >= 0) ? up_type   : meta.up_type;
    const int32_t eff_dt = (down_type >= 0) ? down_type : meta.down_type;
    if (!atlas_is_supported_quant_type(eff_gt) ||
        !atlas_is_supported_quant_type(eff_ut) ||
        !atlas_is_supported_quant_type(eff_dt)) {
        return false;
    }
    if (meta.n_embd <= 0 || meta.n_ff <= 0 ||
        meta.n_embd % ggml_blck_size((ggml_type) eff_gt) != 0 ||
        meta.n_embd % ggml_blck_size((ggml_type) eff_ut) != 0 ||
        meta.n_ff   % ggml_blck_size((ggml_type) eff_dt) != 0) {
        return false;
    }
    const size_t exp_gate = ggml_row_size((ggml_type) eff_gt, meta.n_embd) * (size_t) meta.n_ff;
    const size_t exp_up   = ggml_row_size((ggml_type) eff_ut, meta.n_embd) * (size_t) meta.n_ff;
    const size_t exp_down = ggml_row_size((ggml_type) eff_dt, meta.n_ff)   * (size_t) meta.n_embd;
    if (gate_bytes != exp_gate || up_bytes != exp_up || down_bytes != exp_down) {
        return false;
    }
    const size_t s0 = g_state.slot_stride_bytes[0].load(std::memory_order_acquire);
    const size_t s1 = g_state.slot_stride_bytes[1].load(std::memory_order_acquire);
    const size_t slot_stride = std::max(s0, s1);
    const size_t up_off   = atlas_align256_cu(gate_bytes);
    const size_t down_off = up_off + atlas_align256_cu(up_bytes);
    const size_t calc_256 = down_off + atlas_align256_cu(down_bytes);
    if (slot_stride == 0 || calc_256 > slot_stride) {
        return false;
    }
    if (!g_state.d_flags.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_state.mtx);
        if (!atlas_ensure_flags_locked()) {
            return false;
        }
    }
    std::lock_guard<std::mutex> slk(g_state.scratch_mtx);
    if (!atlas_ensure_scratch_resources_locked(slot_stride)) {
        return false;
    }
    if (g_state.scratch_lut_shadow[layer][expert] >= 0) {
        return true;
    }
    int slot = -1;
    for (int s = 0; s < ATLAS_SCRATCH_SLOTS; ++s) {
        if (g_state.scratch_owner_layer[s] < 0) {
            slot = s;
            break;
        }
    }
    if (slot < 0) {
        slot = g_state.scratch_next_slot;
        g_state.scratch_next_slot = (g_state.scratch_next_slot + 1) % ATLAS_SCRATCH_SLOTS;
    }
    const int old_l = g_state.scratch_owner_layer[slot];
    const int old_e = g_state.scratch_owner_expert[slot];
    int32_t * dlut = g_state.d_scratch_lut.load(std::memory_order_relaxed);
    if (old_l >= 0 && old_e >= 0) {
        atlas_wait_all_compute_done(g_state.h2d_stream);
        g_state.scratch_lut_shadow[old_l][old_e] = -1;
        g_state.layer_scratch_count[old_l].fetch_sub(1, std::memory_order_release);
        ggml_atlas_set_scratch_expert(old_l, old_e, 0);
        if (dlut && g_state.h_scratch_neg1_pinned) {
            cudaMemcpyAsync(
                dlut + (size_t) old_l * ATLAS_MAX_EXPERTS + old_e,
                g_state.h_scratch_neg1_pinned,
                sizeof(int32_t),
                cudaMemcpyHostToDevice,
                g_state.h2d_stream);
        }
    }
    g_state.scratch_owner_layer[slot]  = layer;
    g_state.scratch_owner_expert[slot] = expert;
    g_state.scratch_lut_shadow[layer][expert] = slot;
    g_state.layer_scratch_count[layer].fetch_add(1, std::memory_order_release);
    ggml_atlas_set_scratch_expert(layer, expert, 1);

    const bool can_1copy =
        (is_aligned_256 != 0) &&
        ((const uint8_t *) up_ptr   == (const uint8_t *) gate_ptr + up_off) &&
        ((const uint8_t *) down_ptr == (const uint8_t *) gate_ptr + down_off) &&
        (total_256_bytes == 0 || total_256_bytes == calc_256) &&
        calc_256 <= slot_stride;

    char * slot_dst = (char *) g_state.d_scratch_base.load(std::memory_order_relaxed) + (size_t) slot * slot_stride;
    cudaEvent_t slot_evt = g_state.scratch_slot_h2d_events[slot];
    if (is_host_pinned != 0) {
        // Zero CPU memcpy bounce: DMA straight from CUDA-pinned host RAM range!
        if (can_1copy) {
            cudaMemcpyAsync(slot_dst, gate_ptr, calc_256, cudaMemcpyHostToDevice, g_state.h2d_stream);
            g_state.h2d_1copy_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            cudaMemcpyAsync(slot_dst,            gate_ptr, gate_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
            cudaMemcpyAsync(slot_dst + up_off,   up_ptr,   up_bytes,   cudaMemcpyHostToDevice, g_state.h2d_stream);
            cudaMemcpyAsync(slot_dst + down_off, down_ptr, down_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
            g_state.h2d_3copy_count.fetch_add(1, std::memory_order_relaxed);
        }
        g_state.h2d_direct_pinned_count.fetch_add(1, std::memory_order_relaxed);
        if (slot_evt) {
            cudaEventRecord(slot_evt, g_state.h2d_stream);
        }
    } else if (g_state.h_scratch_stage_pinned && g_state.scratch_stage_pinned_bytes >= (size_t) (slot + 1) * slot_stride) {
        if (slot_evt && cudaEventQuery(slot_evt) == cudaErrorNotReady) {
            cudaEventSynchronize(slot_evt);
        }
        uint8_t * stage_slot = g_state.h_scratch_stage_pinned + (size_t) slot * slot_stride;
        if (can_1copy) {
            std::memcpy(stage_slot, gate_ptr, calc_256);
            cudaMemcpyAsync(slot_dst, stage_slot, calc_256, cudaMemcpyHostToDevice, g_state.h2d_stream);
            g_state.h2d_1copy_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            std::memcpy(stage_slot,            gate_ptr, gate_bytes);
            std::memcpy(stage_slot + up_off,   up_ptr,   up_bytes);
            std::memcpy(stage_slot + down_off, down_ptr, down_bytes);
            cudaMemcpyAsync(slot_dst,            stage_slot,            gate_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
            cudaMemcpyAsync(slot_dst + up_off,   stage_slot + up_off,   up_bytes,   cudaMemcpyHostToDevice, g_state.h2d_stream);
            cudaMemcpyAsync(slot_dst + down_off, stage_slot + down_off, down_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
            g_state.h2d_3copy_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (slot_evt) {
            cudaEventRecord(slot_evt, g_state.h2d_stream);
        }
    } else {
        if (can_1copy) {
            cudaMemcpyAsync(slot_dst, gate_ptr, calc_256, cudaMemcpyHostToDevice, g_state.h2d_stream);
            g_state.h2d_1copy_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            cudaMemcpyAsync(slot_dst,            gate_ptr, gate_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
            cudaMemcpyAsync(slot_dst + up_off,   up_ptr,   up_bytes,   cudaMemcpyHostToDevice, g_state.h2d_stream);
            cudaMemcpyAsync(slot_dst + down_off, down_ptr, down_bytes, cudaMemcpyHostToDevice, g_state.h2d_stream);
            g_state.h2d_3copy_count.fetch_add(1, std::memory_order_relaxed);
        }
        cudaStreamSynchronize(g_state.h2d_stream);
    }

    // Upload per-slot mixed-precision metadata ONLY when intra-layer mixed types or non-meta offsets exist
    const bool scratch_needs_meta =
        g_state.d_slot_meta[0].load(std::memory_order_relaxed) != nullptr ||
        g_state.d_slot_meta[1].load(std::memory_order_relaxed) != nullptr ||
        eff_gt != meta.gate_type || eff_ut != meta.up_type || eff_dt != meta.down_type ||
        up_off != meta.up_offset || down_off != meta.down_offset ||
        meta.gate_type < 0;
    AtlasVramSlotMeta * d_smeta = g_state.d_scratch_meta.load(std::memory_order_relaxed);
    if (scratch_needs_meta && d_smeta && g_state.h_scratch_meta_pinned) {
        g_state.scratch_has_mixed_meta.store(true, std::memory_order_release);
        AtlasVramSlotMeta sm{};
        sm.gate_off  = 0u;
        sm.up_off    = (uint32_t) up_off;
        sm.down_off  = (uint32_t) down_off;
        sm.gate_type = (int16_t) eff_gt;
        sm.up_type   = (int16_t) eff_ut;
        sm.down_type = (int16_t) eff_dt;
        sm.pad       = 0u;
        g_state.h_scratch_meta_pinned[slot] = sm;
        cudaMemcpyAsync(
            d_smeta + slot,
            &g_state.h_scratch_meta_pinned[slot],
            sizeof(AtlasVramSlotMeta),
            cudaMemcpyHostToDevice,
            g_state.h2d_stream);
    }
    cudaMemcpyAsync(
        dlut + (size_t) layer * ATLAS_MAX_EXPERTS + expert,
        &g_state.h_scratch_val_pinned[slot],
        sizeof(int32_t),
        cudaMemcpyHostToDevice,
        g_state.h2d_stream);
    cudaEvent_t hevt = g_state.h2d_event.load(std::memory_order_relaxed);
    if (hevt) {
        cudaEventRecord(hevt, g_state.h2d_stream);
        g_state.pending_h2d_gen.fetch_add(1, std::memory_order_release);
    }
    return true;
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_moe_stage_miss_async(
        int layer, int expert,
        const void * gate_ptr, size_t gate_bytes,
        const void * up_ptr, size_t up_bytes,
        const void * down_ptr, size_t down_bytes) {
    return ggml_backend_cuda_atlas_moe_stage_miss_async_ex(
        layer, expert,
        gate_ptr, gate_bytes, -1,
        up_ptr,   up_bytes,   -1,
        down_ptr, down_bytes, -1,
        0, 0, 0);
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_get_h2d_stats(
        uint64_t * out_1copy, uint64_t * out_3copy, uint64_t * out_direct_pinned) {
    if (out_1copy)         *out_1copy         = g_state.h2d_1copy_count.load(std::memory_order_relaxed);
    if (out_3copy)         *out_3copy         = g_state.h2d_3copy_count.load(std::memory_order_relaxed);
    if (out_direct_pinned) *out_direct_pinned = g_state.h2d_direct_pinned_count.load(std::memory_order_relaxed);
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_reset_h2d_stats(void) {
    g_state.h2d_1copy_count.store(0, std::memory_order_relaxed);
    g_state.h2d_3copy_count.store(0, std::memory_order_relaxed);
    g_state.h2d_direct_pinned_count.store(0, std::memory_order_relaxed);
}

GGML_BACKEND_API bool ggml_backend_cuda_atlas_host_register(void * ptr, size_t size) {
    if (!ptr || size == 0) {
        return false;
    }
    cudaError_t err = cudaHostRegister(ptr, size, cudaHostRegisterPortable);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        err = cudaHostRegister(ptr, size, cudaHostRegisterDefault);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_host_unregister(void * ptr) {
    if (!ptr) {
        return;
    }
    cudaError_t err = cudaHostUnregister(ptr);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_clear_scratch_layer(int layer) {
    if (layer < 0 || layer >= ATLAS_MAX_LAYERS) {
        return;
    }
    if (g_state.layer_scratch_count[layer].load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> slk(g_state.scratch_mtx);
    if (g_state.h2d_stream) {
        atlas_wait_all_compute_done(g_state.h2d_stream);
    }
    for (int s = 0; s < ATLAS_SCRATCH_SLOTS; ++s) {
        if (g_state.scratch_owner_layer[s] == layer) {
            cudaEvent_t sevt = g_state.scratch_slot_h2d_events[s];
            if (sevt && cudaEventQuery(sevt) == cudaErrorNotReady) {
                cudaEventSynchronize(sevt);
            }
            const int e = g_state.scratch_owner_expert[s];
            if (e >= 0 && e < ATLAS_MAX_EXPERTS) {
                g_state.scratch_lut_shadow[layer][e] = -1;
            }
            g_state.scratch_owner_layer[s]  = -1;
            g_state.scratch_owner_expert[s] = -1;
        }
    }
    g_state.layer_scratch_count[layer].store(0, std::memory_order_release);
    ggml_atlas_clear_scratch_layer_experts(layer);
    int32_t * dlut = g_state.d_scratch_lut.load(std::memory_order_relaxed);
    if (dlut && g_state.h2d_stream) {
        cudaMemsetAsync(dlut + (size_t) layer * ATLAS_MAX_EXPERTS, 0xFF, sizeof(int32_t) * ATLAS_MAX_EXPERTS, g_state.h2d_stream);
        cudaEvent_t hevt = g_state.h2d_event.load(std::memory_order_relaxed);
        if (hevt) {
            cudaEventRecord(hevt, g_state.h2d_stream);
            g_state.pending_h2d_gen.fetch_add(1, std::memory_order_release);
        }
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_graph_pre_launch(void * cuda_stream, int n_tokens) {
    (void) n_tokens;
    if (!g_state.active.load(std::memory_order_acquire) &&
        !g_state.d_step_params.load(std::memory_order_acquire)) {
        return;
    }
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    atlas_stream_wait_sync_event(stream);
    atlas_stream_wait_h2d_event(stream);

    std::lock_guard<std::mutex> splk(g_state.step_params_mtx);
    if (!atlas_ensure_step_params_locked()) {
        return;
    }
    AtlasStepDynamicParams * d_sp = g_state.d_step_params.load(std::memory_order_acquire);
    if (!d_sp || !g_state.h_step_params_pinned) {
        return;
    }

    const int slot = (int) (g_state.step_params_seq % (uint64_t) AtlasCudaMoeState::kStepParamsRingSlots);
    if (g_state.step_params_seq >= (uint64_t) AtlasCudaMoeState::kStepParamsRingSlots &&
        g_state.step_params_h2d_events[slot]) {
        CUDA_CHECK(cudaEventSynchronize(g_state.step_params_h2d_events[slot]));
    }

    const int dyn_k = atlas_parse_env_int_host("ATLAS_CPU_DYNAMIC_K", 0, 0, 9);
    AtlasStepDynamicParams & sp = g_state.h_step_params_pinned[slot];
    sp.active          = g_state.active.load(std::memory_order_acquire);
    sp.is_decode       = ggml_atlas_get_is_decode() ? 1 : 0;
    sp.decode_step     = ggml_atlas_get_decode_step();
    sp.is_speculative  = ggml_atlas_get_is_speculative() ? 1 : 0;
    sp.syntax_guard    = ggml_atlas_get_syntax_guard() ? 1 : 0;
    sp.car_enabled     = ggml_atlas_get_car_enabled() ? 1 : 0;
    sp.coldcap_enabled = ggml_atlas_get_coldcap() ? 1 : 0;
    sp.ek1_enabled     = ggml_atlas_get_entropy_k1() ? 1 : 0;
    sp.n_layers        = ggml_atlas_get_n_layers();
    sp.boost_level     = dyn_k;
    sp.dyn_k_level     = dyn_k;
    sp.mtp_k           = atlas_parse_env_int_host("ATLAS_MTP_K", 0, 0, 64);
    sp.spec_k          = atlas_parse_env_int_host("ATLAS_CPU_SPEC_K", 0, 0, 64);
    sp.pf_k_cap        = atlas_parse_env_int_host("ATLAS_PREFILL_TOP_K", 0, 0, 64);
    sp.reasoning_k     = atlas_parse_env_int_host("ATLAS_REASONING_K", 4, 1, 64);
    sp.car_ratio       = ggml_atlas_get_car_ratio();

    CUDA_CHECK(cudaMemcpyAsync(d_sp, &sp, sizeof(AtlasStepDynamicParams), cudaMemcpyHostToDevice, stream));
    if (g_state.step_params_h2d_events[slot]) {
        CUDA_CHECK(cudaEventRecord(g_state.step_params_h2d_events[slot], stream));
    }
    ++g_state.step_params_seq;
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_graph_post_launch(void * cuda_stream) {
    if (!g_state.active.load(std::memory_order_acquire) &&
        !g_state.pilot_via_graph_armed.load(std::memory_order_acquire)) {
        return;
    }
    cudaStream_t stream = (cudaStream_t) cuda_stream;
    if (g_state.active.load(std::memory_order_acquire)) {
        atlas_stream_record_compute_done(stream);
    }
    if (g_state.pilot_via_graph_armed.load(std::memory_order_acquire)) {
        cudaEvent_t pevt = g_state.pilot_graph_done_evt.load(std::memory_order_acquire);
        if (!pevt) {
            std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
            pevt = g_state.pilot_graph_done_evt.load(std::memory_order_relaxed);
            if (!pevt && cudaEventCreateWithFlags(&pevt, cudaEventDisableTiming) == cudaSuccess) {
                g_state.pilot_graph_done_evt.store(pevt, std::memory_order_release);
            }
        }
        if (pevt) {
            CUDA_CHECK(cudaEventRecord(pevt, stream));
            g_state.pilot_graph_seq.fetch_add(1, std::memory_order_release);
        }
    }
}

GGML_BACKEND_API void ggml_backend_cuda_atlas_moe_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_state.mtx);
    std::lock_guard<std::mutex> slk(g_state.scratch_mtx);
    std::lock_guard<std::mutex> plk(g_state.pilot_mtx);
    g_state.active.store(0, std::memory_order_release);
    g_state.is_decode.store(0, std::memory_order_release);
    g_state.vram_dev_base[0].store(nullptr, std::memory_order_release);
    g_state.vram_dev_base[1].store(nullptr, std::memory_order_release);
    g_state.slot_stride_bytes[0].store(0, std::memory_order_release);
    g_state.slot_stride_bytes[1].store(0, std::memory_order_release);
    g_state.vram_pool_slots[0].store(0, std::memory_order_release);
    g_state.vram_pool_slots[1].store(0, std::memory_order_release);
    g_state.n_layers.store(0, std::memory_order_release);

    if (g_state.sync_stream) {
        atlas_wait_all_compute_done(g_state.sync_stream);
        cudaStreamSynchronize(g_state.sync_stream);
    }
    if (g_state.h2d_stream) {
        atlas_wait_all_compute_done(g_state.h2d_stream);
        cudaStreamSynchronize(g_state.h2d_stream);
    }
    if (g_state.d2h_stream) {
        cudaStreamSynchronize(g_state.d2h_stream);
    }

    for (int p = 0; p < 2; ++p) {
        if (AtlasVramSlotMeta * dm = g_state.d_slot_meta[p].exchange(nullptr, std::memory_order_acq_rel)) {
            cudaFree(dm);
        }
        if (g_state.h_slot_meta_pinned[p]) {
            cudaFreeHost(g_state.h_slot_meta_pinned[p]);
            g_state.h_slot_meta_pinned[p] = nullptr;
        }
        g_state.slot_meta_cap[p] = 0;
        g_state.slot_meta_shadow[p].clear();
    }
    if (int32_t * p = g_state.d_vram_lut.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    if (int32_t * p = g_state.d_flags.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    if (uint64_t * p = g_state.d_ram_resident_bits.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    if (int8_t * p = g_state.d_car_state.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    if (const char * p = g_state.d_scratch_base.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree((void *) p);
    }
    if (int32_t * p = g_state.d_scratch_lut.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    if (AtlasVramSlotMeta * p = g_state.d_scratch_meta.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    g_state.scratch_has_mixed_meta.store(false, std::memory_order_release);
    if (g_state.h_scratch_meta_pinned) {
        cudaFreeHost(g_state.h_scratch_meta_pinned);
        g_state.h_scratch_meta_pinned = nullptr;
    }
    g_state.scratch_slot_stride.store(0, std::memory_order_release);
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
    if (g_state.h_scratch_val_pinned) {
        cudaFreeHost(g_state.h_scratch_val_pinned);
        g_state.h_scratch_val_pinned = nullptr;
    }
    if (g_state.h_scratch_neg1_pinned) {
        cudaFreeHost(g_state.h_scratch_neg1_pinned);
        g_state.h_scratch_neg1_pinned = nullptr;
    }
    if (g_state.h_scratch_stage_pinned) {
        cudaFreeHost(g_state.h_scratch_stage_pinned);
        g_state.h_scratch_stage_pinned = nullptr;
        g_state.scratch_stage_pinned_bytes = 0;
    }
    for (int s = 0; s < ATLAS_SCRATCH_SLOTS; ++s) {
        if (g_state.scratch_slot_h2d_events[s]) {
            cudaEventDestroy(g_state.scratch_slot_h2d_events[s]);
            g_state.scratch_slot_h2d_events[s] = nullptr;
        }
    }
    if (int32_t * p = g_state.h_pilot_mailbox_pinned.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFreeHost(p);
    }
    if (int32_t * p = g_state.d_pilot_topk.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaFree(p);
    }
    if (cudaEvent_t e = g_state.sync_event.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaEventDestroy(e);
    }
    for (int p = 0; p < 2; ++p) {
        if (g_state.sync_meta_done_evt[p]) {
            cudaEventDestroy(g_state.sync_meta_done_evt[p]);
            g_state.sync_meta_done_evt[p] = nullptr;
        }
    }
    if (g_state.sync_lut_done_evt) {
        cudaEventDestroy(g_state.sync_lut_done_evt);
        g_state.sync_lut_done_evt = nullptr;
    }
    for (int i = 0; i < ATLAS_MAX_TRACKED_STREAMS; ++i) {
        AtlasStreamSyncSlot & slot = g_state.stream_slots[i];
        if (slot.compute_done_evt) {
            cudaEventDestroy(slot.compute_done_evt);
            slot.compute_done_evt = nullptr;
        }
        slot.stream_key.store(0, std::memory_order_release);
        slot.waited_sync_gen.store(0, std::memory_order_release);
        slot.waited_h2d_gen.store(0, std::memory_order_release);
        slot.has_compute_evt.store(false, std::memory_order_release);
    }
    if (cudaEvent_t e = g_state.h2d_event.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaEventDestroy(e);
    }
    if (g_state.pilot_compute_event) {
        cudaEventDestroy(g_state.pilot_compute_event);
        g_state.pilot_compute_event = nullptr;
    }
    if (cudaEvent_t pe = g_state.pilot_graph_done_evt.exchange(nullptr, std::memory_order_acq_rel)) {
        cudaEventDestroy(pe);
    }
    g_state.pilot_via_graph_armed.store(false, std::memory_order_release);
    g_state.pilot_graph_seq.store(0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> splk(g_state.step_params_mtx);
        if (AtlasStepDynamicParams * dp = g_state.d_step_params.exchange(nullptr, std::memory_order_acq_rel)) {
            cudaFree(dp);
        }
        if (g_state.h_step_params_pinned) {
            cudaFreeHost(g_state.h_step_params_pinned);
            g_state.h_step_params_pinned = nullptr;
        }
        for (int i = 0; i < AtlasCudaMoeState::kStepParamsRingSlots; ++i) {
            if (g_state.step_params_h2d_events[i]) {
                cudaEventDestroy(g_state.step_params_h2d_events[i]);
                g_state.step_params_h2d_events[i] = nullptr;
            }
        }
        g_state.step_params_seq = 0;
    }
    for (int l = 0; l < ATLAS_MAX_LAYERS; ++l) {
        AtlasPilotLayerMailbox & mb = g_state.pilot_mailbox[l];
        for (int s = 0; s < ATLAS_PILOT_RING_SLOTS; ++s) {
            if (mb.done_events[s]) {
                cudaEventDestroy(mb.done_events[s]);
                mb.done_events[s] = nullptr;
            }
            mb.slot_seqs[s]  = 0;
            mb.slot_n_ids[s] = 0;
        }
        mb.write_seq.store(0, std::memory_order_release);
        mb.polled_seq.store(0, std::memory_order_release);
        mb.via_graph.store(false, std::memory_order_release);
        mb.graph_n_ids.store(0, std::memory_order_release);
    }
    if (g_state.sync_stream) {
        cudaStreamDestroy(g_state.sync_stream);
        g_state.sync_stream = nullptr;
    }
    if (g_state.h2d_stream) {
        cudaStreamDestroy(g_state.h2d_stream);
        g_state.h2d_stream = nullptr;
    }
    if (g_state.d2h_stream) {
        cudaStreamDestroy(g_state.d2h_stream);
        g_state.d2h_stream = nullptr;
    }
    g_state.pending_sync_gen.store(0, std::memory_order_release);
    g_state.pending_h2d_gen.store(0, std::memory_order_release);
    g_state.last_pilot_flag_synced.store(-1, std::memory_order_release);
    g_state.pilot_resources_ready.store(false, std::memory_order_release);
    for (int l = 0; l < ATLAS_MAX_LAYERS; ++l) {
        atlas_write_layer_meta_locked(l, 0, nullptr);
        g_state.layer_cached_count[l].store(0, std::memory_order_release);
        g_state.layer_scratch_count[l].store(0, std::memory_order_release);
        ggml_atlas_clear_scratch_layer_experts(l);
    }
    std::memset(g_state.ram_bitmap_shadow, 0, sizeof(g_state.ram_bitmap_shadow));
    std::fill(&g_state.lut_shadow[0][0], &g_state.lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
    std::fill(&g_state.scratch_lut_shadow[0][0], &g_state.scratch_lut_shadow[0][0] + ATLAS_MAX_LAYERS * ATLAS_MAX_EXPERTS, -1);
    std::fill(g_state.scratch_owner_layer, g_state.scratch_owner_layer + ATLAS_SCRATCH_SLOTS, -1);
    std::fill(g_state.scratch_owner_expert, g_state.scratch_owner_expert + ATLAS_SCRATCH_SLOTS, -1);
    g_state.scratch_next_slot = 0;
}

} // extern "C"
