#include "atlas-hc.cuh"

#include <algorithm>
#include <cstdint>

namespace {

static __device__ __forceinline__ float atlas_hc_sigmoid_f32(const float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <bool apply_sigmoid, bool vectorized>
static __global__ void atlas_hc_mix_collapse_kernel(
        const float * xn,
        const float * gate_pre_sig,
        float       * dst,
        const int     n_embd,
        const int     hc,
        const int     nt) {
    const int width = vectorized ? (n_embd / 4) : n_embd;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= width) {
        return;
    }

    const float inv_hc = 1.0f / static_cast<float>(hc);

    for (int t = blockIdx.y; t < nt; t += gridDim.y) {
        const int64_t dst_offset  = int64_t(t) * width + e;
        const int64_t stream_base = int64_t(t) * hc * width;

        if constexpr (vectorized) {
            const float4 * xn4   = reinterpret_cast<const float4 *>(xn);
            const float4 * gate4 = reinterpret_cast<const float4 *>(gate_pre_sig);
            float4       * dst4  = reinterpret_cast<float4 *>(dst);

            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int c = 0; c < hc; ++c) {
                const int64_t idx = stream_base + int64_t(c) * width + e;
                const float4 xv = xn4[idx];
                float4 gv = gate4[idx];
                if constexpr (apply_sigmoid) {
                    gv.x = atlas_hc_sigmoid_f32(gv.x);
                    gv.y = atlas_hc_sigmoid_f32(gv.y);
                    gv.z = atlas_hc_sigmoid_f32(gv.z);
                    gv.w = atlas_hc_sigmoid_f32(gv.w);
                }
                acc.x = fmaf(xv.x, gv.x, acc.x);
                acc.y = fmaf(xv.y, gv.y, acc.y);
                acc.z = fmaf(xv.z, gv.z, acc.z);
                acc.w = fmaf(xv.w, gv.w, acc.w);
            }
            dst4[dst_offset] = make_float4(acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc);
        } else {
            float acc = 0.0f;
            for (int c = 0; c < hc; ++c) {
                const int64_t idx = stream_base + int64_t(c) * width + e;
                const float xv = xn[idx];
                float gv = gate_pre_sig[idx];
                if constexpr (apply_sigmoid) {
                    gv = atlas_hc_sigmoid_f32(gv);
                }
                acc = fmaf(xv, gv, acc);
            }
            dst[dst_offset] = acc * inv_hc;
        }
    }
}

template <bool vectorized, bool use_shmem>
static __global__ void atlas_hc_combine_kernel(
        const float * residual,
        const float * block_out,
        const float * inject,
        float       * dst,
        const int     n_embd,
        const int     hc,
        const int     nt) {
    const int width = vectorized ? (n_embd / 4) : n_embd;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    extern __shared__ float s_weights[];

    for (int t = blockIdx.y; t < nt; t += gridDim.y) {
        const float * inject_t = inject + int64_t(t) * hc;
        if constexpr (use_shmem) {
            for (int c = threadIdx.x; c < hc; c += blockDim.x) {
                s_weights[c] = 2.0f * atlas_hc_sigmoid_f32(inject_t[c] * inv_hc);
            }
            __syncthreads();
        }

        if (e < width) {
            const int64_t block_idx   = int64_t(t) * width + e;
            const int64_t stream_base = int64_t(t) * hc * width;

            if constexpr (vectorized) {
                const float4 * res4 = reinterpret_cast<const float4 *>(residual);
                const float4 * blk4 = reinterpret_cast<const float4 *>(block_out);
                float4       * dst4 = reinterpret_cast<float4 *>(dst);

                const float4 bv = blk4[block_idx];
                for (int c = 0; c < hc; ++c) {
                    const float w = use_shmem
                        ? s_weights[c]
                        : (2.0f * atlas_hc_sigmoid_f32(inject_t[c] * inv_hc));
                    const int64_t idx = stream_base + int64_t(c) * width + e;
                    const float4 rv = res4[idx];
                    dst4[idx] = make_float4(
                        fmaf(bv.x, w, rv.x),
                        fmaf(bv.y, w, rv.y),
                        fmaf(bv.z, w, rv.z),
                        fmaf(bv.w, w, rv.w));
                }
            } else {
                const float bv = block_out[block_idx];
                for (int c = 0; c < hc; ++c) {
                    const float w = use_shmem
                        ? s_weights[c]
                        : (2.0f * atlas_hc_sigmoid_f32(inject_t[c] * inv_hc));
                    const int64_t idx = stream_base + int64_t(c) * width + e;
                    dst[idx] = fmaf(bv, w, residual[idx]);
                }
            }
        }

        if constexpr (use_shmem) {
            if (t + gridDim.y < nt) {
                __syncthreads();
            }
        }
    }
}

static inline bool atlas_hc_is_float4_aligned(const void * ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) % sizeof(float4)) == 0;
}

template <bool apply_sigmoid>
static void launch_atlas_hc_mix_collapse(
        const float * xn,
        const float * gate_pre_sig,
        float       * dst,
        const int     n_embd,
        const int     hc,
        const int     nt,
        cudaStream_t  stream) {
    const bool use_vec = (n_embd % 4 == 0)
        && atlas_hc_is_float4_aligned(xn)
        && atlas_hc_is_float4_aligned(gate_pre_sig)
        && atlas_hc_is_float4_aligned(dst);

    const int block_x = (nt <= 1) ? 64 : 256;
    const int width = use_vec ? (n_embd / 4) : n_embd;
    const dim3 block_dims(block_x, 1, 1);
    const dim3 grid_dims((width + block_x - 1) / block_x, std::min(nt, 65535), 1);

    if (use_vec) {
        atlas_hc_mix_collapse_kernel<apply_sigmoid, true><<<grid_dims, block_dims, 0, stream>>>(
            xn, gate_pre_sig, dst, n_embd, hc, nt);
    } else {
        atlas_hc_mix_collapse_kernel<apply_sigmoid, false><<<grid_dims, block_dims, 0, stream>>>(
            xn, gate_pre_sig, dst, n_embd, hc, nt);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool vectorized>
static void launch_atlas_hc_combine(
        const float * residual,
        const float * block_out,
        const float * inject,
        float       * dst,
        const int     n_embd,
        const int     hc,
        const int     nt,
        cudaStream_t  stream) {
    const int block_x = (nt <= 1) ? 64 : 256;
    const int width = vectorized ? (n_embd / 4) : n_embd;
    const dim3 block_dims(block_x, 1, 1);
    const dim3 grid_dims((width + block_x - 1) / block_x, std::min(nt, 65535), 1);

    const int device = ggml_cuda_get_device();
    const size_t max_shmem = ggml_cuda_info().devices[device].smpb;
    const size_t nbytes_shared = static_cast<size_t>(hc) * sizeof(float);
    const bool use_shmem = (max_shmem > 0) && (nbytes_shared <= max_shmem);

    if (use_shmem) {
        atlas_hc_combine_kernel<vectorized, true><<<grid_dims, block_dims, nbytes_shared, stream>>>(
            residual, block_out, inject, dst, n_embd, hc, nt);
    } else {
        atlas_hc_combine_kernel<vectorized, false><<<grid_dims, block_dims, 0, stream>>>(
            residual, block_out, inject, dst, n_embd, hc, nt);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void atlas_cuda_hc_mix_collapse_f32(
        const float * xn,
        const float * gate_pre_sig,
        float       * dst,
        const int     n_embd,
        const int     hc,
        const int     nt,
        const bool    apply_sigmoid,
        cudaStream_t  stream) {
    if (n_embd <= 0 || hc <= 0 || nt <= 0) {
        return;
    }
    GGML_ASSERT(xn != nullptr);
    GGML_ASSERT(gate_pre_sig != nullptr);
    GGML_ASSERT(dst != nullptr);

    if (apply_sigmoid) {
        launch_atlas_hc_mix_collapse<true>(xn, gate_pre_sig, dst, n_embd, hc, nt, stream);
    } else {
        launch_atlas_hc_mix_collapse<false>(xn, gate_pre_sig, dst, n_embd, hc, nt, stream);
    }
}

void atlas_cuda_hc_combine_f32(
        const float * residual,
        const float * block_out,
        const float * inject,
        float       * dst,
        const int     n_embd,
        const int     hc,
        const int     nt,
        cudaStream_t  stream) {
    if (n_embd <= 0 || hc <= 0 || nt <= 0) {
        return;
    }
    GGML_ASSERT(residual != nullptr);
    GGML_ASSERT(block_out != nullptr);
    GGML_ASSERT(inject != nullptr);
    GGML_ASSERT(dst != nullptr);

    const bool use_vec = (n_embd % 4 == 0)
        && atlas_hc_is_float4_aligned(residual)
        && atlas_hc_is_float4_aligned(block_out)
        && atlas_hc_is_float4_aligned(dst);

    if (use_vec) {
        launch_atlas_hc_combine<true>(residual, block_out, inject, dst, n_embd, hc, nt, stream);
    } else {
        launch_atlas_hc_combine<false>(residual, block_out, inject, dst, n_embd, hc, nt, stream);
    }
}
