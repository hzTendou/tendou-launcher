#pragma once

#include "common.cuh"

#ifdef __cplusplus
extern "C" {
#endif

// Fused Qwen4exp Hyper-Connection mix-and-collapse across hc streams:
//   dst[e, t] = (1.0f / hc) * sum_{c=0..hc-1} (xn[e, c, t] * (apply_sigmoid ? sigmoid(gate_pre_sig[e, c, t]) : gate_pre_sig[e, c, t]))
// Shapes (ggml column-major contiguous):
//   xn, gate_pre_sig : [hc * n_embd, nt] (F32)
//   dst              : [n_embd, nt]      (F32)
void atlas_cuda_hc_mix_collapse_f32(
    const float * xn,
    const float * gate_pre_sig,
    float       * dst,
    int           n_embd,
    int           hc,
    int           nt,
    bool          apply_sigmoid,
    cudaStream_t  stream);

// Fused Qwen4exp Hyper-Connection combine across hc streams:
//   dst[e, c, t] = residual[e, c, t] + block_out[e, t] * (2.0f * sigmoid(inject[c, t] / hc))
// Shapes (ggml column-major contiguous):
//   residual, dst : [n_embd, hc, nt] (F32; supports dst == residual in-place)
//   block_out     : [n_embd, nt]     (F32)
//   inject        : [hc, nt]         (F32)
void atlas_cuda_hc_combine_f32(
    const float * residual,
    const float * block_out,
    const float * inject,
    float       * dst,
    int           n_embd,
    int           hc,
    int           nt,
    cudaStream_t  stream);

#ifdef __cplusplus
}
#endif
