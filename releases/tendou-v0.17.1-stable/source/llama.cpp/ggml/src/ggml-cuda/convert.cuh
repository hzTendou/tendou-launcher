#pragma once
#include "common.cuh"

#define CUDA_DEQUANTIZE_BLOCK_SIZE 256

template<typename T>
using to_t_cuda_t = void (*)(const void * x, T * y, int64_t k, cudaStream_t stream);

typedef to_t_cuda_t<float> to_fp32_cuda_t;
typedef to_t_cuda_t<half> to_fp16_cuda_t;
typedef to_t_cuda_t<nv_bfloat16> to_bf16_cuda_t;

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type);

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type);

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type);

// TODO more general support for non-contiguous inputs

template<typename T>
using to_t_nc_cuda_t = void (*)(const void * x, T * y,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

typedef to_t_nc_cuda_t<float> to_fp32_nc_cuda_t;
typedef to_t_nc_cuda_t<half> to_fp16_nc_cuda_t;
typedef to_t_nc_cuda_t<nv_bfloat16> to_bf16_nc_cuda_t;

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type);
to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type);
to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type);

#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
typedef __nv_fp8_e4m3   ggml_cuda_fp8_e4m3_t;
typedef __nv_fp8x2_e4m3 ggml_cuda_fp8x2_e4m3_t;
typedef __nv_fp8x4_e4m3 ggml_cuda_fp8x4_e4m3_t;
#else
struct ggml_cuda_fp8_e4m3_t {
    uint8_t __x;
};
struct __align__(2) ggml_cuda_fp8x2_e4m3_t {
    uint16_t __x;
};
struct __align__(4) ggml_cuda_fp8x4_e4m3_t {
    uint32_t __x;
};

static __host__ __device__ inline float ggml_cuda_fp8_e4m3_bits_to_fp32(uint8_t x) {
    const uint32_t sign = ((uint32_t) (x & 0x80u)) << 24;
    const uint32_t ax   = (uint32_t) (x & 0x7Fu);
    uint32_t bits;

    if (ax == 0x7Fu) {
        bits = sign | 0x7FC00000u;
    } else if (ax == 0u) {
        bits = sign;
    } else {
        uint32_t exp = ax >> 3;
        uint32_t man = ax & 0x7u;
        if (exp == 0u) {
            uint32_t fp32_exp = 121u;
            while ((man & 0x8u) == 0u) {
                man <<= 1;
                fp32_exp--;
            }
            man &= 0x7u;
            bits = sign | (fp32_exp << 23) | (man << 20);
        } else {
            uint32_t fp32_exp = exp + 120u;
            bits = sign | (fp32_exp << 23) | (man << 20);
        }
    }

    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static __host__ __device__ inline uint8_t ggml_cuda_fp32_to_fp8_e4m3_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));

    const uint8_t  sign = (uint8_t) ((bits >> 24) & 0x80u);
    const uint32_t absx = bits & 0x7FFFFFFFu;

    if (absx > 0x7F800000u) {
        return (uint8_t) (sign | 0x7Fu);
    }
    if (absx <= 0x3A800000u) {
        return sign;
    }
    if (absx >= 0x43E00000u) {
        return (uint8_t) (sign | 0x7Eu);
    }
    if (absx >= 0x3C800000u) {
        const uint32_t fp8_exp   = ((absx >> 23) & 0xFFu) - 120u;
        const uint32_t fp8_man   = (absx >> 20) & 0x7u;
        const uint32_t round_rem = absx & 0xFFFFFu;
        uint32_t res = (fp8_exp << 3) | fp8_man;
        if (round_rem > 0x80000u || (round_rem == 0x80000u && (fp8_man & 1u))) {
            res += 1u;
        }
        return (uint8_t) (sign | (uint8_t) res);
    }

    const uint32_t fp32_exp  = (absx >> 23) & 0xFFu;
    const uint32_t shift     = 121u - fp32_exp;
    const uint32_t sig       = (absx & 0x7FFFFFu) | 0x800000u;
    const uint32_t man_shift = 20u + shift;
    uint32_t       res       = sig >> man_shift;
    const uint32_t half_ulp  = 1u << (man_shift - 1u);
    const uint32_t round_rem = sig & ((1u << man_shift) - 1u);
    if (round_rem > half_ulp || (round_rem == half_ulp && (res & 1u))) {
        res += 1u;
    }
    return (uint8_t) (sign | (uint8_t) res);
}
#endif

template<typename dst_t, typename src_t>
 __host__ __device__ inline dst_t ggml_cuda_cast(src_t x) {
    if constexpr (std::is_same_v<dst_t, src_t>) {
        return x;
    } else if constexpr(std::is_same_v<dst_t, ggml_cuda_fp8_e4m3_t>) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
        if constexpr (std::is_same_v<src_t, float> || std::is_same_v<src_t, half> || std::is_same_v<src_t, nv_bfloat16>) {
            return __nv_fp8_e4m3(x);
        } else {
            return __nv_fp8_e4m3(float(x));
        }
#else
        return ggml_cuda_fp8_e4m3_t{ ggml_cuda_fp32_to_fp8_e4m3_bits(ggml_cuda_cast<float>(x)) };
#endif
    } else if constexpr(std::is_same_v<src_t, ggml_cuda_fp8_e4m3_t>) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
        if constexpr (std::is_same_v<dst_t, half>) {
            return static_cast<half>(x);
        } else if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
            return static_cast<nv_bfloat16>(x);
        } else if constexpr (std::is_same_v<dst_t, int32_t>) {
            return int32_t(float(x));
        } else {
            return static_cast<float>(x);
        }
#else
        const float f = ggml_cuda_fp8_e4m3_bits_to_fp32(x.__x);
        if constexpr (std::is_same_v<dst_t, half>) {
            return __float2half(f);
        } else if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
            return __float2bfloat16(f);
        } else if constexpr (std::is_same_v<dst_t, int32_t>) {
            return int32_t(f);
        } else {
            return f;
        }
#endif
    } else if constexpr(std::is_same_v<src_t, ggml_cuda_fp8x2_e4m3_t> && std::is_same_v<dst_t, half2>) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
        return static_cast<half2>(x);
#else
        return make_half2(
            ggml_cuda_fp8_e4m3_bits_to_fp32((uint8_t) (x.__x & 0xFFu)),
            ggml_cuda_fp8_e4m3_bits_to_fp32((uint8_t) (x.__x >> 8)));
#endif
    } else if constexpr(std::is_same_v<src_t, ggml_cuda_fp8x2_e4m3_t> && std::is_same_v<dst_t, float2>) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
        return static_cast<float2>(x);
#else
        return make_float2(
            ggml_cuda_fp8_e4m3_bits_to_fp32((uint8_t) (x.__x & 0xFFu)),
            ggml_cuda_fp8_e4m3_bits_to_fp32((uint8_t) (x.__x >> 8)));
#endif
    } else if constexpr(std::is_same_v<dst_t, nv_bfloat16>) {
        return __float2bfloat16(float(x));
    } else if constexpr(std::is_same_v<src_t, nv_bfloat16>) {
        return __bfloat162float(x);
    } else if constexpr(std::is_same_v<src_t, float2> && std::is_same_v<dst_t, half2>) {
        return __float22half2_rn(x);
    } else if constexpr(std::is_same_v<src_t, nv_bfloat162> && std::is_same_v<dst_t, float2>) {
#ifdef GGML_USE_HIP
        return make_float2(__bfloat162float(__low2bfloat16(x)), __bfloat162float(__high2bfloat16(x)));
#else
#if __CUDA_ARCH__ >= 800
        return __bfloat1622float2(x);
#else
        return make_float2(__bfloat162float(x.x), __bfloat162float(x.y));
#endif // __CUDA_ARCH__ >= 800
#endif // GGML_USE_HIP
    } else if constexpr(std::is_same_v<src_t, float2> && std::is_same_v<dst_t, nv_bfloat162>) {
        // bypass compile error on cuda 12.0.1
#ifdef GGML_USE_HIP
        return __float22bfloat162_rn(x);
#else
        return {x.x, x.y};
#endif // GGML_USE_HIP
    } else if constexpr(std::is_same_v<dst_t, int32_t>) {
        return int32_t(x);
    } else {
        return float(x);
    }
}
