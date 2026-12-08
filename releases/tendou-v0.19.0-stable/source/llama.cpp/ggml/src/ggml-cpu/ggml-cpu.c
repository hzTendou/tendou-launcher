#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "iqp.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#include "ggml-atlas.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#else
#ifndef _MM_HINT_T0
#define _MM_HINT_T0 3
#endif
#ifndef _MM_HINT_T1
#define _MM_HINT_T1 2
#endif
static inline void atlas_mm_prefetch_fallback(const char * p, int hint) {
    (void) hint;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, hint == _MM_HINT_T0 ? 3 : 2);
#else
    (void) p;
#endif
}
#ifndef _mm_prefetch
#define _mm_prefetch(p, h) atlas_mm_prefetch_fallback((const char *)(p), (h))
#endif
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(GGML_CPU_GENERIC)
#define ATLAS_HAS_X86_KERNELS 1
#else
#define ATLAS_HAS_X86_KERNELS 0
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__) || defined(__linux__)
#include <syscall.h>
#include <sys/mman.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if ATLAS_HAS_X86_KERNELS
#define ATLAS_DISPATCH_X4_SINGLE(TYPE_ENUM, FN_X4, FN_1, ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    } else if (eff_type == (TYPE_ENUM)) { \
        int64_t row = (ROW0); \
        for (; row + 3 < (ROW1); row += 4) { \
            FN_X4(ne00, &(DST_PTR)[row], sizeof(float), (SRC0_PTR) + (size_t) row * (NB01_SZ), (NB01_SZ), (SRC1_PTR), 0, 4); \
        } \
        for (; row < (ROW1); ++row) { \
            FN_1(ne00, &(DST_PTR)[row], 0, (SRC0_PTR) + (size_t) row * (NB01_SZ), 0, (SRC1_PTR), 0, 1); \
        }
#else
#define ATLAS_DISPATCH_X4_SINGLE(TYPE_ENUM, FN_X4, FN_1, ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    } else if (eff_type == (TYPE_ENUM)) { \
        for (int64_t row = (ROW0); row < (ROW1); ++row) { \
            FN_1(ne00, &(DST_PTR)[row], 0, (SRC0_PTR) + (size_t) row * (NB01_SZ), 0, (SRC1_PTR), 0, 1); \
        }
#endif

#define ATLAS_DISPATCH_ALL5_X4_SINGLE(ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_Q2_0,    ggml_vec_dot_q2_0_q8_0_x4,    ggml_vec_dot_q2_0_q8_0,    ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_IQ4_NL,  ggml_vec_dot_iq4_nl_q8_0_x4,  ggml_vec_dot_iq4_nl_q8_0,  ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_IQ2_XXS, ggml_vec_dot_iq2_xxs_q8_K_x4, ggml_vec_dot_iq2_xxs_q8_K, ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_IQ2_XS,  ggml_vec_dot_iq2_xs_q8_K_x4,  ggml_vec_dot_iq2_xs_q8_K,  ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR) \
    ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_IQ2_S,   ggml_vec_dot_iq2_s_q8_K_x4,   ggml_vec_dot_iq2_s_q8_K,   ROW0, ROW1, DST_PTR, SRC0_PTR, NB01_SZ, SRC1_PTR)

#if ATLAS_HAS_X86_KERNELS
#define ATLAS_DISPATCH_X4_MULTI_ARR(TYPE_ENUM, FN_X4, FN_1, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    } else if (eff_type == (TYPE_ENUM)) { \
        int64_t row = (ROW0); \
        if ((N_COL) == 1) { \
            for (; row + 3 < (ROW1); row += 4) { \
                FN_X4(ne00, &(DST_ARR)[0][row], sizeof(float), (SRC0_PTR) + (size_t) row * (NB01_SZ), (NB01_SZ), (SRC1_ARR)[0], 0, 4); \
            } \
            for (; row < (ROW1); ++row) { \
                FN_1(ne00, &(DST_ARR)[0][row], 0, (SRC0_PTR) + (size_t) row * (NB01_SZ), 0, (SRC1_ARR)[0], 0, 1); \
            } \
        } else { \
            for (; row + 3 < (ROW1); row += 4) { \
                for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                    float s4[4]; \
                    FN_X4(ne00, s4, sizeof(float), (SRC0_PTR) + (size_t) row * (NB01_SZ), (NB01_SZ), (SRC1_ARR)[t_idx], 0, 4); \
                    (DST_ARR)[t_idx][row + 0] = s4[0]; \
                    (DST_ARR)[t_idx][row + 1] = s4[1]; \
                    (DST_ARR)[t_idx][row + 2] = s4[2]; \
                    (DST_ARR)[t_idx][row + 3] = s4[3]; \
                } \
            } \
            for (; row < (ROW1); ++row) { \
                const char * w_row = (SRC0_PTR) + (size_t) row * (NB01_SZ); \
                for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                    FN_1(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
                } \
            } \
        }
#define ATLAS_DISPATCH_X4_NTOK_MULTI_ARR(TYPE_ENUM, FN_NTOK, FN_X4, FN_1, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    } else if (eff_type == (TYPE_ENUM)) { \
        int64_t row = (ROW0); \
        if ((N_COL) == 1) { \
            for (; row + 3 < (ROW1); row += 4) { \
                FN_X4(ne00, &(DST_ARR)[0][row], sizeof(float), (SRC0_PTR) + (size_t) row * (NB01_SZ), (NB01_SZ), (SRC1_ARR)[0], 0, 4); \
            } \
            for (; row < (ROW1); ++row) { \
                FN_1(ne00, &(DST_ARR)[0][row], 0, (SRC0_PTR) + (size_t) row * (NB01_SZ), 0, (SRC1_ARR)[0], 0, 1); \
            } \
        } else { \
            for (; row + 3 < (ROW1); row += 4) { \
                const char * w_tile = (SRC0_PTR) + (size_t) row * (NB01_SZ); \
                int64_t t_idx = 0; \
                for (; t_idx + 1 < (N_COL); ) { \
                    const int nt = (int)(((N_COL) - t_idx >= 4) ? 4 : ((N_COL) - t_idx)); \
                    const void * vy_ptrs[4]; \
                    for (int ti = 0; ti < nt; ++ti) { \
                        vy_ptrs[ti] = (const void *)(SRC1_ARR)[t_idx + ti]; \
                    } \
                    float s_nt[16]; \
                    FN_NTOK(ne00, s_nt, w_tile, (NB01_SZ), vy_ptrs, nt); \
                    for (int ti = 0; ti < nt; ++ti) { \
                        (DST_ARR)[t_idx + ti][row + 0] = s_nt[ti * 4 + 0]; \
                        (DST_ARR)[t_idx + ti][row + 1] = s_nt[ti * 4 + 1]; \
                        (DST_ARR)[t_idx + ti][row + 2] = s_nt[ti * 4 + 2]; \
                        (DST_ARR)[t_idx + ti][row + 3] = s_nt[ti * 4 + 3]; \
                    } \
                    t_idx += nt; \
                } \
                if (t_idx < (N_COL)) { \
                    float s4[4]; \
                    FN_X4(ne00, s4, sizeof(float), w_tile, (NB01_SZ), (SRC1_ARR)[t_idx], 0, 4); \
                    (DST_ARR)[t_idx][row + 0] = s4[0]; \
                    (DST_ARR)[t_idx][row + 1] = s4[1]; \
                    (DST_ARR)[t_idx][row + 2] = s4[2]; \
                    (DST_ARR)[t_idx][row + 3] = s4[3]; \
                } \
            } \
            for (; row < (ROW1); ++row) { \
                const char * w_row = (SRC0_PTR) + (size_t) row * (NB01_SZ); \
                for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                    FN_1(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
                } \
            } \
        }
#else
#define ATLAS_DISPATCH_X4_MULTI_ARR(TYPE_ENUM, FN_X4, FN_1, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    } else if (eff_type == (TYPE_ENUM)) { \
        for (int64_t row = (ROW0); row < (ROW1); ++row) { \
            const char * w_row = (SRC0_PTR) + (size_t) row * (NB01_SZ); \
            for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                FN_1(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
            } \
        }
#define ATLAS_DISPATCH_X4_NTOK_MULTI_ARR(TYPE_ENUM, FN_NTOK, FN_X4, FN_1, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    ATLAS_DISPATCH_X4_MULTI_ARR(TYPE_ENUM, FN_X4, FN_1, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR)
#endif

#define ATLAS_DISPATCH_ALL5_X4_MULTI(ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    ATLAS_DISPATCH_X4_MULTI_ARR(GGML_TYPE_Q2_0,         ggml_vec_dot_q2_0_q8_0_x4,          ggml_vec_dot_q2_0_q8_0,    ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    ATLAS_DISPATCH_X4_MULTI_ARR(GGML_TYPE_IQ4_NL,       ggml_vec_dot_iq4_nl_q8_0_x4,        ggml_vec_dot_iq4_nl_q8_0,  ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    ATLAS_DISPATCH_X4_NTOK_MULTI_ARR(GGML_TYPE_IQ2_XXS, ggml_vec_dot_iq2_xxs_q8_K_x4_ntok,  ggml_vec_dot_iq2_xxs_q8_K_x4, ggml_vec_dot_iq2_xxs_q8_K, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    ATLAS_DISPATCH_X4_NTOK_MULTI_ARR(GGML_TYPE_IQ2_XS,  ggml_vec_dot_iq2_xs_q8_K_x4_ntok,   ggml_vec_dot_iq2_xs_q8_K_x4,  ggml_vec_dot_iq2_xs_q8_K,  ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR) \
    ATLAS_DISPATCH_X4_NTOK_MULTI_ARR(GGML_TYPE_IQ2_S,   ggml_vec_dot_iq2_s_q8_K_x4_ntok,    ggml_vec_dot_iq2_s_q8_K_x4,   ggml_vec_dot_iq2_s_q8_K,   ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, NB01_SZ, SRC1_ARR)

#if ATLAS_HAS_X86_KERNELS
#define ATLAS_DISPATCH_Q2_0_EFF_SINGLE(VEC_DOT_T, ROW0, ROW1, DST_PTR, SRC0_PTR, EFF_NB01, SRC1_PTR) \
    do { \
        int64_t row = (ROW0); \
        if ((VEC_DOT_T) == GGML_TYPE_Q8_K) { \
            for (; row + 3 < (ROW1); row += 4) { \
                ggml_vec_dot_q2_0_q8_K_x4(ne00, &(DST_PTR)[row], sizeof(float), (SRC0_PTR) + (size_t) row * (EFF_NB01), (EFF_NB01), (SRC1_PTR), 0, 4); \
            } \
            for (; row < (ROW1); ++row) { \
                ggml_vec_dot_q2_0_q8_K(ne00, &(DST_PTR)[row], 0, (SRC0_PTR) + (size_t) row * (EFF_NB01), 0, (SRC1_PTR), 0, 1); \
            } \
        } else { \
            for (; row + 3 < (ROW1); row += 4) { \
                ggml_vec_dot_q2_0_q8_0_x4(ne00, &(DST_PTR)[row], sizeof(float), (SRC0_PTR) + (size_t) row * (EFF_NB01), (EFF_NB01), (SRC1_PTR), 0, 4); \
            } \
            for (; row < (ROW1); ++row) { \
                ggml_vec_dot_q2_0_q8_0(ne00, &(DST_PTR)[row], 0, (SRC0_PTR) + (size_t) row * (EFF_NB01), 0, (SRC1_PTR), 0, 1); \
            } \
        } \
    } while (0)

#define ATLAS_DISPATCH_Q2_0_EFF_MULTI(VEC_DOT_T, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, EFF_NB01, SRC1_ARR) \
    do { \
        int64_t row = (ROW0); \
        if ((VEC_DOT_T) == GGML_TYPE_Q8_K) { \
            if ((N_COL) == 1) { \
                for (; row + 3 < (ROW1); row += 4) { \
                    ggml_vec_dot_q2_0_q8_K_x4(ne00, &(DST_ARR)[0][row], sizeof(float), (SRC0_PTR) + (size_t) row * (EFF_NB01), (EFF_NB01), (SRC1_ARR)[0], 0, 4); \
                } \
                for (; row < (ROW1); ++row) { \
                    ggml_vec_dot_q2_0_q8_K(ne00, &(DST_ARR)[0][row], 0, (SRC0_PTR) + (size_t) row * (EFF_NB01), 0, (SRC1_ARR)[0], 0, 1); \
                } \
            } else { \
                for (; row + 3 < (ROW1); row += 4) { \
                    const char * w_tile = (SRC0_PTR) + (size_t) row * (EFF_NB01); \
                    int64_t t_idx = 0; \
                    for (; t_idx + 1 < (N_COL); ) { \
                        const int nt = (int)(((N_COL) - t_idx >= 4) ? 4 : ((N_COL) - t_idx)); \
                        const void * vy_ptrs[4]; \
                        for (int ti = 0; ti < nt; ++ti) { \
                            vy_ptrs[ti] = (const void *)(SRC1_ARR)[t_idx + ti]; \
                        } \
                        float s_nt[16]; \
                        ggml_vec_dot_q2_0_q8_K_x4_ntok(ne00, s_nt, w_tile, (EFF_NB01), vy_ptrs, nt); \
                        for (int ti = 0; ti < nt; ++ti) { \
                            (DST_ARR)[t_idx + ti][row + 0] = s_nt[ti * 4 + 0]; \
                            (DST_ARR)[t_idx + ti][row + 1] = s_nt[ti * 4 + 1]; \
                            (DST_ARR)[t_idx + ti][row + 2] = s_nt[ti * 4 + 2]; \
                            (DST_ARR)[t_idx + ti][row + 3] = s_nt[ti * 4 + 3]; \
                        } \
                        t_idx += nt; \
                    } \
                    if (t_idx < (N_COL)) { \
                        float s4[4]; \
                        ggml_vec_dot_q2_0_q8_K_x4(ne00, s4, sizeof(float), w_tile, (EFF_NB01), (SRC1_ARR)[t_idx], 0, 4); \
                        (DST_ARR)[t_idx][row + 0] = s4[0]; \
                        (DST_ARR)[t_idx][row + 1] = s4[1]; \
                        (DST_ARR)[t_idx][row + 2] = s4[2]; \
                        (DST_ARR)[t_idx][row + 3] = s4[3]; \
                    } \
                } \
                for (; row < (ROW1); ++row) { \
                    const char * w_row = (SRC0_PTR) + (size_t) row * (EFF_NB01); \
                    for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                        ggml_vec_dot_q2_0_q8_K(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
                    } \
                } \
            } \
        } else { \
            if ((N_COL) == 1) { \
                for (; row + 3 < (ROW1); row += 4) { \
                    ggml_vec_dot_q2_0_q8_0_x4(ne00, &(DST_ARR)[0][row], sizeof(float), (SRC0_PTR) + (size_t) row * (EFF_NB01), (EFF_NB01), (SRC1_ARR)[0], 0, 4); \
                } \
                for (; row < (ROW1); ++row) { \
                    ggml_vec_dot_q2_0_q8_0(ne00, &(DST_ARR)[0][row], 0, (SRC0_PTR) + (size_t) row * (EFF_NB01), 0, (SRC1_ARR)[0], 0, 1); \
                } \
            } else { \
                for (; row + 3 < (ROW1); row += 4) { \
                    for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                        float s4[4]; \
                        ggml_vec_dot_q2_0_q8_0_x4(ne00, s4, sizeof(float), (SRC0_PTR) + (size_t) row * (EFF_NB01), (EFF_NB01), (SRC1_ARR)[t_idx], 0, 4); \
                        (DST_ARR)[t_idx][row + 0] = s4[0]; \
                        (DST_ARR)[t_idx][row + 1] = s4[1]; \
                        (DST_ARR)[t_idx][row + 2] = s4[2]; \
                        (DST_ARR)[t_idx][row + 3] = s4[3]; \
                    } \
                } \
                for (; row < (ROW1); ++row) { \
                    const char * w_row = (SRC0_PTR) + (size_t) row * (EFF_NB01); \
                    for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                        ggml_vec_dot_q2_0_q8_0(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
                    } \
                } \
            } \
        } \
    } while (0)
#else
#define ATLAS_DISPATCH_Q2_0_EFF_SINGLE(VEC_DOT_T, ROW0, ROW1, DST_PTR, SRC0_PTR, EFF_NB01, SRC1_PTR) \
    do { \
        if ((VEC_DOT_T) == GGML_TYPE_Q8_K) { \
            for (int64_t row = (ROW0); row < (ROW1); ++row) { \
                ggml_vec_dot_q2_0_q8_K(ne00, &(DST_PTR)[row], 0, (SRC0_PTR) + (size_t) row * (EFF_NB01), 0, (SRC1_PTR), 0, 1); \
            } \
        } else { \
            for (int64_t row = (ROW0); row < (ROW1); ++row) { \
                ggml_vec_dot_q2_0_q8_0(ne00, &(DST_PTR)[row], 0, (SRC0_PTR) + (size_t) row * (EFF_NB01), 0, (SRC1_PTR), 0, 1); \
            } \
        } \
    } while (0)

#define ATLAS_DISPATCH_Q2_0_EFF_MULTI(VEC_DOT_T, ROW0, ROW1, N_COL, DST_ARR, SRC0_PTR, EFF_NB01, SRC1_ARR) \
    do { \
        if ((VEC_DOT_T) == GGML_TYPE_Q8_K) { \
            for (int64_t row = (ROW0); row < (ROW1); ++row) { \
                const char * w_row = (SRC0_PTR) + (size_t) row * (EFF_NB01); \
                for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                    ggml_vec_dot_q2_0_q8_K(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
                } \
            } \
        } else { \
            for (int64_t row = (ROW0); row < (ROW1); ++row) { \
                const char * w_row = (SRC0_PTR) + (size_t) row * (EFF_NB01); \
                for (int64_t t_idx = 0; t_idx < (N_COL); ++t_idx) { \
                    ggml_vec_dot_q2_0_q8_0(ne00, &(DST_ARR)[t_idx][row], 0, w_row, 0, (SRC1_ARR)[t_idx], 0, 1); \
                } \
            } \
        } \
    } while (0)
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_WIN32)
typedef struct _GGML_WIN32_MEMORY_RANGE_ENTRY {
    PVOID  VirtualAddress;
    SIZE_T NumberOfBytes;
} GGML_WIN32_MEMORY_RANGE_ENTRY;
typedef BOOL (WINAPI *pfn_PrefetchVirtualMemory)(HANDLE, ULONG_PTR, const GGML_WIN32_MEMORY_RANGE_ENTRY *, ULONG);
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = (ggml_from_float_t) ggml_fp32_to_fp8_e4m3_row,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                for (int cn = 0; cn < num_rows_per_vec_dot; ++cn) {
                    memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + (cn * 16), (MIN(iir0 + blck_0, ir0_end) - iir0) * sizeof(float));
                }
            }
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

    // IQ panel gemm (see iqp.h) - must come after the barrier above, it consumes the q8_K rows
    // of src1 from the work buffer
    if (ggml_cpu_iqp_supports_mul_mat(dst) && !params->use_ref) {
        ggml_compute_forward_mul_mat_iqp(params, dst);
        return;
    }

#if GGML_USE_LLAMAFILE
    if (src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }
}

// ggml_compute_forward_mul_mat_id

static inline void atlas_partition_rows_cl64(int64_t total_rows, int ith, int nth, int64_t * out_begin, int64_t * out_end) {
    const int64_t cl_rows = 16; // 16 floats = 64B cache line to eliminate false sharing across threads
    const int64_t n_blocks = (total_rows + cl_rows - 1) / cl_rows;
    const int64_t b0 = (int64_t) ith * n_blocks / nth;
    const int64_t b1 = (int64_t) (ith + 1) * n_blocks / nth;
    const int64_t begin = b0 * cl_rows;
    const int64_t end   = b1 * cl_rows;
    *out_begin = (begin < total_rows) ? begin : total_rows;
    *out_end   = (end   < total_rows) ? end   : total_rows;
}

static void atlas_iq3_xxs_mul_mat_multi(
        int64_t ne00,
        int64_t ir0_start,
        int64_t ir0_end,
        int64_t max_t,
        float ** dst_ptrs,
        const char * src0_cur,
        size_t nb01,
        const char ** src1_ptrs,
        size_t row_size) {
    // Pack up to 48 KiB of quantized Q8_K activation vectors contiguously so nrc == 4
    // AVX-512 VNNI weight-sharing runs even when MoE token indices are non-contiguous.
    const size_t pack_buf_bytes = 49152;
    const int64_t pack_cap = (row_size > 0 && row_size <= pack_buf_bytes / 4)
        ? (((int64_t) (pack_buf_bytes / row_size)) & ~(int64_t) 3)
        : 0;

    if (max_t >= 4 && pack_cap >= 4) {
#if defined(_MSC_VER)
        __declspec(align(64)) char q8_pack[49152];
#else
        char q8_pack[49152] __attribute__((aligned(64)));
#endif
        for (int64_t t_base = 0; t_base < max_t; t_base += pack_cap) {
            const int64_t nt = MIN(max_t - t_base, pack_cap);
            for (int64_t t = 0; t < nt; ++t) {
                memcpy(q8_pack + (size_t) t * row_size, src1_ptrs[t_base + t], row_size);
            }
            int64_t row = ir0_start;
            for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                if (row + 15 < ir0_end) {
                    const char * p_ahead = src0_cur + (size_t) (row + 8) * nb01;
                    const size_t pf_len = MIN((size_t) (2 * nb01), (size_t) (ir0_end - row - 8) * nb01);
                    for (size_t po = 0; po < pf_len; po += 64) {
                        _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                    }
                }
#endif
                for (int r = 0; r < 8; ++r) {
                    const char * w_row = src0_cur + (size_t) (row + r) * nb01;
                    int64_t t = 0;
                    for (; t + 3 < nt; t += 4) {
                        float s4[4];
                        ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s4, sizeof(float), w_row, 0, q8_pack + (size_t) t * row_size, row_size, 4);
                        dst_ptrs[t_base + t + 0][row + r] = s4[0];
                        dst_ptrs[t_base + t + 1][row + r] = s4[1];
                        dst_ptrs[t_base + t + 2][row + r] = s4[2];
                        dst_ptrs[t_base + t + 3][row + r] = s4[3];
                    }
                    for (; t + 1 < nt; t += 2) {
                        float s2[2];
                        ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s2, sizeof(float), w_row, 0, q8_pack + (size_t) t * row_size, row_size, 2);
                        dst_ptrs[t_base + t + 0][row + r] = s2[0];
                        dst_ptrs[t_base + t + 1][row + r] = s2[1];
                    }
                    for (; t < nt; ++t) {
                        ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, &dst_ptrs[t_base + t][row + r], 0, w_row, 0, q8_pack + (size_t) t * row_size, 0, 1);
                    }
                }
            }
            for (; row < ir0_end; ++row) {
                const char * w_row = src0_cur + (size_t) row * nb01;
                int64_t t = 0;
                for (; t + 3 < nt; t += 4) {
                    float s4[4];
                    ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s4, sizeof(float), w_row, 0, q8_pack + (size_t) t * row_size, row_size, 4);
                    dst_ptrs[t_base + t + 0][row] = s4[0];
                    dst_ptrs[t_base + t + 1][row] = s4[1];
                    dst_ptrs[t_base + t + 2][row] = s4[2];
                    dst_ptrs[t_base + t + 3][row] = s4[3];
                }
                for (; t + 1 < nt; t += 2) {
                    float s2[2];
                    ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s2, sizeof(float), w_row, 0, q8_pack + (size_t) t * row_size, row_size, 2);
                    dst_ptrs[t_base + t + 0][row] = s2[0];
                    dst_ptrs[t_base + t + 1][row] = s2[1];
                }
                for (; t < nt; ++t) {
                    ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, &dst_ptrs[t_base + t][row], 0, w_row, 0, q8_pack + (size_t) t * row_size, 0, 1);
                }
            }
        }
        return;
    }

    int64_t row = ir0_start;
    for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
        if (row + 15 < ir0_end) {
            const char * p_ahead = src0_cur + (size_t) (row + 8) * nb01;
            const size_t pf_len = MIN((size_t) (2 * nb01), (size_t) (ir0_end - row - 8) * nb01);
            for (size_t po = 0; po < pf_len; po += 64) {
                _mm_prefetch(p_ahead + po, _MM_HINT_T1);
            }
        }
#endif
        for (int r = 0; r < 8; ++r) {
            const char * w_row = src0_cur + (size_t) (row + r) * nb01;
            int64_t t = 0;
            while (t + 3 < max_t) {
                const ptrdiff_t d1 = src1_ptrs[t + 1] - src1_ptrs[t];
                const ptrdiff_t d2 = src1_ptrs[t + 2] - src1_ptrs[t + 1];
                const ptrdiff_t d3 = src1_ptrs[t + 3] - src1_ptrs[t + 2];
                if (d1 > 0 && d2 == d1 && d3 == d1) {
                    float s4[4];
                    ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s4, sizeof(float), w_row, 0, src1_ptrs[t], (size_t) d1, 4);
                    dst_ptrs[t + 0][row + r] = s4[0];
                    dst_ptrs[t + 1][row + r] = s4[1];
                    dst_ptrs[t + 2][row + r] = s4[2];
                    dst_ptrs[t + 3][row + r] = s4[3];
                    t += 4;
                } else {
                    break;
                }
            }
            for (; t + 1 < max_t; t += 2) {
                const ptrdiff_t d1 = src1_ptrs[t + 1] - src1_ptrs[t];
                if (d1 != 0) {
                    float s2[2];
                    ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s2, sizeof(float), w_row, 0, src1_ptrs[t], (size_t) d1, 2);
                    dst_ptrs[t + 0][row + r] = s2[0];
                    dst_ptrs[t + 1][row + r] = s2[1];
                } else {
                    ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, &dst_ptrs[t + 0][row + r], 0, w_row, 0, src1_ptrs[t + 0], 0, 1);
                    dst_ptrs[t + 1][row + r] = dst_ptrs[t + 0][row + r];
                }
            }
            for (; t < max_t; ++t) {
                ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, &dst_ptrs[t][row + r], 0, w_row, 0, src1_ptrs[t], 0, 1);
            }
        }
    }
    for (; row < ir0_end; ++row) {
        const char * w_row = src0_cur + (size_t) row * nb01;
        int64_t t = 0;
        while (t + 3 < max_t) {
            const ptrdiff_t d1 = src1_ptrs[t + 1] - src1_ptrs[t];
            const ptrdiff_t d2 = src1_ptrs[t + 2] - src1_ptrs[t + 1];
            const ptrdiff_t d3 = src1_ptrs[t + 3] - src1_ptrs[t + 2];
            if (d1 > 0 && d2 == d1 && d3 == d1) {
                float s4[4];
                ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s4, sizeof(float), w_row, 0, src1_ptrs[t], (size_t) d1, 4);
                dst_ptrs[t + 0][row] = s4[0];
                dst_ptrs[t + 1][row] = s4[1];
                dst_ptrs[t + 2][row] = s4[2];
                dst_ptrs[t + 3][row] = s4[3];
                t += 4;
            } else {
                break;
            }
        }
        for (; t + 1 < max_t; t += 2) {
            const ptrdiff_t d1 = src1_ptrs[t + 1] - src1_ptrs[t];
            if (d1 != 0) {
                float s2[2];
                ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, s2, sizeof(float), w_row, 0, src1_ptrs[t], (size_t) d1, 2);
                dst_ptrs[t + 0][row] = s2[0];
                dst_ptrs[t + 1][row] = s2[1];
            } else {
                ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, &dst_ptrs[t + 0][row], 0, w_row, 0, src1_ptrs[t + 0], 0, 1);
                dst_ptrs[t + 1][row] = dst_ptrs[t + 0][row];
            }
        }
        for (; t < max_t; ++t) {
            ggml_vec_dot_iq3_xxs_q8_K_vnni((int) ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
        }
    }
}

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata,
    const enum ggml_type eff_type,
    const size_t eff_nb01) {

    GGML_UNUSED(ids);
    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t    const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t n_tokens = ir1_end - ir1_start;
    if (n_tokens <= 1) {
        for (int64_t ir1 = ir1_start; ir1 < ir1_end; ++ir1) {
            struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);
            const int id       = row_mapping.i1;
            const int64_t i12  = row_mapping.i2;
            const int64_t i11  = id % ne11;

            const char * src1_col = (const char *) wdata +
                (src1_cont || src1->type != vec_dot_type
                ? (i11      + i12*ne11)*row_size
                : (i11*nb11 + i12*nb12));

            float * dst_col = (float *) ((char *) dst->data + (id*nb1 + i12*nb2));

#if defined(__x86_64__) || defined(_M_X64)
            for (size_t po = 0; po < row_size; po += 64) {
                _mm_prefetch((const char *)src1_col + po, _MM_HINT_T0);
            }
#endif

            if (eff_type == GGML_TYPE_Q2_0 && (vec_dot_type == GGML_TYPE_Q8_K || vec_dot_type == GGML_TYPE_Q8_0)) {
                ATLAS_DISPATCH_Q2_0_EFF_SINGLE(vec_dot_type, ir0_start, ir0_end, dst_col, src0_cur, eff_nb01, src1_col);
            } else if (eff_type == GGML_TYPE_Q5_K) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 4], 0, src0_cur + (size_t) (row + 4) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 5], 0, src0_cur + (size_t) (row + 5) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 6], 0, src0_cur + (size_t) (row + 6) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 7], 0, src0_cur + (size_t) (row + 7) * eff_nb01, 0, src1_col, 0, 1);
                }
                for (; row + 3 < ir0_end; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 7 < ir0_end) {
                        const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 4) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p4 + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                }
                for (; row < ir0_end; ++row) {
                    ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                }
            } else if (eff_type == GGML_TYPE_Q5_1) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 4], 0, src0_cur + (size_t) (row + 4) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 5], 0, src0_cur + (size_t) (row + 5) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 6], 0, src0_cur + (size_t) (row + 6) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 7], 0, src0_cur + (size_t) (row + 7) * eff_nb01, 0, src1_col, 0, 1);
                }
                for (; row + 3 < ir0_end; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 7 < ir0_end) {
                        const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 4) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p4 + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                }
                for (; row < ir0_end; ++row) {
                    ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                }
            } else if (eff_type == GGML_TYPE_Q8_0) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 4], 0, src0_cur + (size_t) (row + 4) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 5], 0, src0_cur + (size_t) (row + 5) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 6], 0, src0_cur + (size_t) (row + 6) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 7], 0, src0_cur + (size_t) (row + 7) * eff_nb01, 0, src1_col, 0, 1);
                }
                for (; row + 3 < ir0_end; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 7 < ir0_end) {
                        const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 4) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p4 + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                }
                for (; row < ir0_end; ++row) {
                    ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                }
            } else if (eff_type == GGML_TYPE_IQ3_XXS) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_col, 0, 4);
                    ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_col, 0, 4);
                }
                for (; row + 3 < ir0_end; row += 4) {
                    ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                }
                for (; row < ir0_end; ++row) {
                    ggml_vec_dot_iq3_xxs_q8_K_vnni(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                }
            } else if (eff_type == GGML_TYPE_MXFP4) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
#endif
                    ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_col, 0, 4);
                    ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_col, 0, 4);
                }
                for (; row + 3 < ir0_end; row += 4) {
                    ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                }
                for (; row < ir0_end; ++row) {
                    ggml_vec_dot_mxfp4_q8_0(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                }
                ATLAS_DISPATCH_ALL5_X4_SINGLE(ir0_start, ir0_end, dst_col, src0_cur, eff_nb01, src1_col)
                ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_IQ4_XS, ggml_vec_dot_iq4_xs_q8_K_x4, ggml_vec_dot_iq4_xs_q8_K, ir0_start, ir0_end, dst_col, src0_cur, eff_nb01, src1_col)
                ATLAS_DISPATCH_X4_SINGLE(GGML_TYPE_IQ3_S,  ggml_vec_dot_iq3_s_q8_K_x4,  ggml_vec_dot_iq3_s_q8_K,  ir0_start, ir0_end, dst_col, src0_cur, eff_nb01, src1_col)
            } else if (eff_type == GGML_TYPE_F32) {
                for (int64_t row = ir0_start; row < ir0_end; ++row) {
                    ggml_vec_dot_f32(ne00, &dst_col[row], 0, (const float *)(src0_cur + (size_t) row * eff_nb01), 0, (const float *)src1_col, 0, 1);
                }
            } else {
                ggml_vec_dot_t const eff_vec_dot = (eff_type == type) ? vec_dot : type_traits_cpu[eff_type].vec_dot;
                for (int64_t row = ir0_start; row < ir0_end; ++row) {
                    eff_vec_dot(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                }
            }
        }
    } else {
        // Multi-token path: invert loops so that each row of expert weights is loaded once
        // and immediately evaluated against all tokens sharing this expert.
        for (int64_t t_chunk = 0; t_chunk < n_tokens; t_chunk += 64) {
            const char * src1_ptrs[64];
            float * dst_ptrs[64];
            const int64_t max_t = MIN(n_tokens - t_chunk, (int64_t)64);
            for (int64_t t = 0; t < max_t; ++t) {
                struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, ir1_start + t_chunk + t);
                const int id_t       = rm.i1;
                const int64_t i12_t  = rm.i2;
                const int64_t i11_t  = id_t % ne11;
                src1_ptrs[t] = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11_t + i12_t*ne11)*row_size
                    : (i11_t*nb11 + i12_t*nb12));
                dst_ptrs[t] = (float *) ((char *) dst->data + (id_t*nb1 + i12_t*nb2));
    #if defined(__x86_64__) || defined(_M_X64)
                for (size_t po = 0; po < row_size; po += 64) {
                    _mm_prefetch(src1_ptrs[t] + po, _MM_HINT_T0);
                }
    #endif
            }
    
            if (eff_type == GGML_TYPE_Q2_0 && (vec_dot_type == GGML_TYPE_Q8_K || vec_dot_type == GGML_TYPE_Q8_0)) {
                ATLAS_DISPATCH_Q2_0_EFF_MULTI(vec_dot_type, ir0_start, ir0_end, max_t, dst_ptrs, src0_cur, eff_nb01, src1_ptrs);
            } else if (eff_type == GGML_TYPE_Q5_K) {
                int64_t row = ir0_start;
    #if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
    #endif
                for (; row + 7 < ir0_end; row += 8) {
    #if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
    #endif
                    for (int r = 0; r < 8; ++r) {
                        const char * w_row = src0_cur + (size_t) (row + r) * eff_nb01;
                        for (int64_t t = 0; t < max_t; ++t) {
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_ptrs[t][row + r], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
                for (; row < ir0_end; ++row) {
                    const char * w_row = src0_cur + (size_t) row * eff_nb01;
                    for (int64_t t = 0; t < max_t; ++t) {
                        ggml_vec_dot_q5_K_q8_K(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                    }
                }
            } else if (eff_type == GGML_TYPE_Q5_1) {
                int64_t row = ir0_start;
    #if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
    #endif
                for (; row + 7 < ir0_end; row += 8) {
    #if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
    #endif
                    for (int r = 0; r < 8; ++r) {
                        const char * w_row = src0_cur + (size_t) (row + r) * eff_nb01;
                        for (int64_t t = 0; t < max_t; ++t) {
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_ptrs[t][row + r], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
                for (; row < ir0_end; ++row) {
                    const char * w_row = src0_cur + (size_t) row * eff_nb01;
                    for (int64_t t = 0; t < max_t; ++t) {
                        ggml_vec_dot_q5_1_q8_1(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                    }
                }
            } else if (eff_type == GGML_TYPE_Q8_0) {
                int64_t row = ir0_start;
    #if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
    #endif
                for (; row + 7 < ir0_end; row += 8) {
    #if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
    #endif
                    for (int r = 0; r < 8; ++r) {
                        const char * w_row = src0_cur + (size_t) (row + r) * eff_nb01;
                        for (int64_t t = 0; t < max_t; ++t) {
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_ptrs[t][row + r], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
                for (; row < ir0_end; ++row) {
                    const char * w_row = src0_cur + (size_t) row * eff_nb01;
                    for (int64_t t = 0; t < max_t; ++t) {
                        ggml_vec_dot_q8_0_q8_0(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                    }
                }
            } else if (eff_type == GGML_TYPE_IQ3_XXS) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                if (max_t == 1) {
                    for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 15 < ir0_end) {
                            const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                            }
                        }
#endif
                        ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_ptrs[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                        ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_ptrs[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                    }
                    for (; row + 3 < ir0_end; row += 4) {
                        ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_ptrs[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                    }
                    for (; row < ir0_end; ++row) {
                        ggml_vec_dot_iq3_xxs_q8_K_vnni(ne00, &dst_ptrs[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_ptrs[0], 0, 1);
                    }
                } else {
                    atlas_iq3_xxs_mul_mat_multi(ne00, ir0_start, ir0_end, max_t, dst_ptrs, src0_cur, eff_nb01, src1_ptrs, row_size);
                }
            } else if (eff_type == GGML_TYPE_IQ4_XS) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                if (max_t == 1) {
                    for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 15 < ir0_end) {
                            const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                            }
                        }
#endif
                        ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_ptrs[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                        ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_ptrs[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                    }
                    for (; row + 3 < ir0_end; row += 4) {
                        ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_ptrs[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                    }
                    for (; row < ir0_end; ++row) {
                        ggml_vec_dot_iq4_xs_q8_K(ne00, &dst_ptrs[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_ptrs[0], 0, 1);
                    }
                } else {
                    for (; row + 3 < ir0_end; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 7 < ir0_end) {
                            const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 4) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p4 + po, _MM_HINT_T1);
                            }
                        }
#endif
                        for (int64_t t = 0; t < max_t; ++t) {
                            float s4[4];
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, s4, sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_ptrs[t], 0, 4);
                            dst_ptrs[t][row + 0] = s4[0];
                            dst_ptrs[t][row + 1] = s4[1];
                            dst_ptrs[t][row + 2] = s4[2];
                            dst_ptrs[t][row + 3] = s4[3];
                        }
                    }
                    for (; row < ir0_end; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int64_t t = 0; t < max_t; ++t) {
                            ggml_vec_dot_iq4_xs_q8_K(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
            } else if (eff_type == GGML_TYPE_IQ3_S) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                if (max_t == 1) {
                    for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 15 < ir0_end) {
                            const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                            }
                        }
#endif
                        ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_ptrs[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                        ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_ptrs[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                    }
                    for (; row + 3 < ir0_end; row += 4) {
                        ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_ptrs[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_ptrs[0], 0, 4);
                    }
                    for (; row < ir0_end; ++row) {
                        ggml_vec_dot_iq3_s_q8_K(ne00, &dst_ptrs[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_ptrs[0], 0, 1);
                    }
                } else {
                    for (; row + 3 < ir0_end; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 7 < ir0_end) {
                            const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 4) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p4 + po, _MM_HINT_T1);
                            }
                        }
#endif
                        for (int64_t t = 0; t < max_t; ++t) {
                            float s4[4];
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, s4, sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_ptrs[t], 0, 4);
                            dst_ptrs[t][row + 0] = s4[0];
                            dst_ptrs[t][row + 1] = s4[1];
                            dst_ptrs[t][row + 2] = s4[2];
                            dst_ptrs[t][row + 3] = s4[3];
                        }
                    }
                    for (; row < ir0_end; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int64_t t = 0; t < max_t; ++t) {
                            ggml_vec_dot_iq3_s_q8_K(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
            } else if (eff_type == GGML_TYPE_MXFP4) {
                int64_t row = ir0_start;
#if defined(__x86_64__) || defined(_M_X64)
                const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (ir0_end - ir0_start) * eff_nb01);
                const char * init_ptr = src0_cur + (size_t) ir0_start * eff_nb01;
                for (size_t po = 0; po < init_len; po += 64) {
                    _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                }
#endif
                for (; row + 7 < ir0_end; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                    if (row + 15 < ir0_end) {
                        const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                        const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (ir0_end - row - 8) * eff_nb01);
                        for (size_t po = 0; po < pf_len; po += 64) {
                            _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                        }
                    }
#endif
                    for (int r = 0; r < 8; ++r) {
                        const char * w_row = src0_cur + (size_t) (row + r) * eff_nb01;
                        int64_t t = 0;
                        for (; t + 1 < max_t; t += 2) {
                            float s2[2];
                            ggml_vec_dot_mxfp4_q8_0_nrc2(ne00, s2, sizeof(float), w_row, 0, src1_ptrs[t], (const char *)src1_ptrs[t+1] - (const char *)src1_ptrs[t], 2);
                            dst_ptrs[t + 0][row + r] = s2[0];
                            dst_ptrs[t + 1][row + r] = s2[1];
                        }
                        for (; t < max_t; ++t) {
                            ggml_vec_dot_mxfp4_q8_0(ne00, &dst_ptrs[t][row + r], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
                for (; row + 3 < ir0_end; row += 4) {
                    for (int r = 0; r < 4; ++r) {
                        const char * w_row = src0_cur + (size_t) (row + r) * eff_nb01;
                        int64_t t = 0;
                        for (; t + 1 < max_t; t += 2) {
                            float s2[2];
                            ggml_vec_dot_mxfp4_q8_0_nrc2(ne00, s2, sizeof(float), w_row, 0, src1_ptrs[t], (const char *)src1_ptrs[t+1] - (const char *)src1_ptrs[t], 2);
                            dst_ptrs[t + 0][row + r] = s2[0];
                            dst_ptrs[t + 1][row + r] = s2[1];
                        }
                        for (; t < max_t; ++t) {
                            ggml_vec_dot_mxfp4_q8_0(ne00, &dst_ptrs[t][row + r], 0, w_row, 0, src1_ptrs[t], 0, 1);
                        }
                    }
                }
                for (; row < ir0_end; ++row) {
                    const char * w_row = src0_cur + (size_t) row * eff_nb01;
                    int64_t t = 0;
                    for (; t + 1 < max_t; t += 2) {
                        float s2[2];
                        ggml_vec_dot_mxfp4_q8_0_nrc2(ne00, s2, sizeof(float), w_row, 0, src1_ptrs[t], (const char *)src1_ptrs[t+1] - (const char *)src1_ptrs[t], 2);
                        dst_ptrs[t + 0][row] = s2[0];
                        dst_ptrs[t + 1][row] = s2[1];
                    }
                    for (; t < max_t; ++t) {
                        ggml_vec_dot_mxfp4_q8_0(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                    }
                }
                ATLAS_DISPATCH_ALL5_X4_MULTI(ir0_start, ir0_end, max_t, dst_ptrs, src0_cur, eff_nb01, src1_ptrs)
            } else if (eff_type == GGML_TYPE_F32) {
                for (int64_t row = ir0_start; row < ir0_end; ++row) {
                    const float * w_row = (const float *)(src0_cur + (size_t) row * eff_nb01);
                    for (int64_t t = 0; t < max_t; ++t) {
                        ggml_vec_dot_f32(ne00, &dst_ptrs[t][row], 0, w_row, 0, (const float *)src1_ptrs[t], 0, 1);
                    }
                }
            } else {
                ggml_vec_dot_t const eff_vec_dot = (eff_type == type) ? vec_dot : type_traits_cpu[eff_type].vec_dot;
                for (int64_t row = ir0_start; row < ir0_end; ++row) {
                    const char * w_row = src0_cur + (size_t) row * eff_nb01;
                    for (int64_t t = 0; t < max_t; ++t) {
                        eff_vec_dot(ne00, &dst_ptrs[t][row], 0, w_row, 0, src1_ptrs[t], 0, 1);
                    }
                }
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static inline int atlas_parse_moe_layer(const char * name);

static inline int ggml_cpu_get_keep_k(const struct ggml_tensor * src0, int n_ids) {
    const int layer = atlas_parse_moe_layer(src0->name);
    const int is_122b = (src0->ne[0] == 3072 || src0->ne[1] == 3072) ? 1 : 0;
    return ggml_atlas_get_moe_keep_k(layer, n_ids, src0->ne[2], is_122b, 1, ggml_atlas_get_is_speculative());
}

static inline int ggml_cpu_get_keep_k_spec(const struct ggml_tensor * src0, int n_ids) {
    const int layer = atlas_parse_moe_layer(src0->name);
    const int is_122b = (src0->ne[0] == 3072 || src0->ne[1] == 3072) ? 1 : 0;
    return ggml_atlas_get_moe_keep_k(layer, n_ids, src0->ne[2], is_122b, 2, ggml_atlas_get_is_speculative());
}

static inline int ggml_cpu_get_keep_k_prefill(const struct ggml_tensor * src0, int n_ids) {
    const int layer = atlas_parse_moe_layer(src0->name);
    const int is_122b = (src0->ne[0] == 3072 || src0->ne[1] == 3072) ? 1 : 0;
    return ggml_atlas_get_moe_keep_k(layer, n_ids, src0->ne[2], is_122b, 2, 0);
}

int g_atlas_layer_adaptive_k[GGML_ATLAS_MAX_LAYERS] = {0};

static volatile int s_decode_step = 0;

static volatile int g_atlas_is_decode = 0;
static volatile int g_atlas_gpu_cache_active = 0;
static volatile uint64_t g_atlas_gpu_layer_mask = ~0ULL;
static volatile int g_atlas_ram_cache_active = 0;
static volatile int g_atlas_prefer_x4_bench = 1;
volatile int16_t g_atlas_gpu_slot_lut[GGML_ATLAS_MAX_LAYERS][512];
const void * g_atlas_ram_expert_ptrs[3][GGML_ATLAS_MAX_LAYERS][512];
static volatile int g_atlas_gpu_slot_lut_init_state = 0; // 0=uninit, 1=initing, 2=ready
volatile uint64_t g_atlas_gpu_slot_lut_epoch = 2; // even=stable, odd=sync in progress (seqlock)
static volatile int g_atlas_gpu_slot_lut_wlock = 0; // serializes concurrent seqlock writers

static inline void atlas_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield");
#endif
}

static inline void atlas_cpu_lut_wlock_acquire(void) {
#if defined(_MSC_VER)
    while (InterlockedCompareExchange((volatile LONG *) &g_atlas_gpu_slot_lut_wlock, 1, 0) != 0) {
        atlas_cpu_pause();
    }
#else
    int expected = 0;
    while (!__atomic_compare_exchange_n(&g_atlas_gpu_slot_lut_wlock, &expected, 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        expected = 0;
        atlas_cpu_pause();
    }
#endif
}

static inline void atlas_cpu_lut_wlock_release(void) {
#if defined(_MSC_VER)
    InterlockedExchange((volatile LONG *) &g_atlas_gpu_slot_lut_wlock, 0);
#else
    __atomic_store_n(&g_atlas_gpu_slot_lut_wlock, 0, __ATOMIC_RELEASE);
#endif
}

static inline int16_t atlas_cpu_lut_load_raw(int layer, int expert) {
#if defined(_MSC_VER)
    return (int16_t) _InterlockedCompareExchange16((volatile short *) &g_atlas_gpu_slot_lut[layer][expert], 0, 0);
#else
    return __atomic_load_n(&g_atlas_gpu_slot_lut[layer][expert], __ATOMIC_ACQUIRE);
#endif
}

static inline void atlas_cpu_lut_store_raw(int layer, int expert, int16_t val) {
#if defined(_MSC_VER)
    _InterlockedExchange16((volatile short *) &g_atlas_gpu_slot_lut[layer][expert], (short) val);
#else
    __atomic_store_n(&g_atlas_gpu_slot_lut[layer][expert], val, __ATOMIC_RELEASE);
#endif
}

static inline uint64_t atlas_cpu_lut_epoch_load(void) {
#if defined(_MSC_VER)
    return (uint64_t) InterlockedCompareExchange64((volatile LONG64 *) &g_atlas_gpu_slot_lut_epoch, 0, 0);
#else
    return __atomic_load_n(&g_atlas_gpu_slot_lut_epoch, __ATOMIC_ACQUIRE);
#endif
}

static inline uint64_t atlas_cpu_lut_epoch_inc(void) {
#if defined(_MSC_VER)
    return (uint64_t) InterlockedIncrement64((volatile LONG64 *) &g_atlas_gpu_slot_lut_epoch);
#else
    return __atomic_add_fetch(&g_atlas_gpu_slot_lut_epoch, 1ULL, __ATOMIC_ACQ_REL);
#endif
}

static inline int16_t atlas_cpu_lut_get_slot(int layer, int32_t expert) {
    if (layer < 0 || layer >= GGML_ATLAS_MAX_LAYERS || expert < 0 || expert >= 512) {
        return -1;
    }
    for (int retry = 0; retry < 10000; ++retry) {
        const uint64_t e0 = atlas_cpu_lut_epoch_load();
        if (e0 & 1ULL) {
            atlas_cpu_pause();
            continue;
        }
        const int16_t v = atlas_cpu_lut_load_raw(layer, expert);
        const uint64_t e1 = atlas_cpu_lut_epoch_load();
        if (e0 == e1) {
            return v;
        }
        atlas_cpu_pause();
    }
    return atlas_cpu_lut_load_raw(layer, expert);
}

static inline int atlas_cpu_is_gpu_miss_rank(int use_coexec, int layer, int32_t eid, int id, int64_t iid1, uint64_t gpu_miss_mask) {
    if (!use_coexec) {
        return 0;
    }
    if (eid >= 0 && eid < 512 && ggml_atlas_is_scratch_expert(layer, eid)) {
        return 1;
    }
    return (iid1 == 0 && id >= 0 && id < 64 && ((gpu_miss_mask >> id) & 1ULL) != 0ULL) ? 1 : 0;
}

static inline int atlas_parse_moe_kind(const char * name) {
    if (!name) return -1;
    if (strstr(name, "gate_up_exps") != NULL) return -1;
    if (strstr(name, "gate_exps") != NULL) return 0;
    if (strstr(name, "up_exps")   != NULL) return 1;
    if (strstr(name, "down_exps") != NULL) return 2;
    return -1;
}

static inline int atlas_parse_moe_layer(const char * name) {
    if (!name) return -1;
    const char * p = NULL;
    if (name[0] == 'b' && name[1] == 'l' && name[2] == 'k' && name[3] == '.') {
        p = name + 4;
    } else if (name[0] == 'l' && name[1] == 'a' && name[2] == 'y' && name[3] == 'e' && name[4] == 'r' && name[5] == 's' && name[6] == '.') {
        p = name + 7;
    }
    if (p && *p >= '0' && *p <= '9') {
        int l = 0;
        while (*p >= '0' && *p <= '9' && l < 1000) {
            l = l * 10 + (*p++ - '0');
        }
        return l;
    }
    return -1;
}

static inline const char * atlas_resolve_expert_ptr_fast(const struct ggml_tensor * src0, int kind, int layer, int32_t expert_id, size_t nb02) {
    if (g_atlas_ram_cache_active && kind >= 0 && kind < 3 && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS && expert_id >= 0 && expert_id < 512) {
        const void * ram_ptr = g_atlas_ram_expert_ptrs[kind][layer][expert_id];
        if (ram_ptr != NULL) {
            return (const char *) ram_ptr;
        }
    }
    return (const char *) src0->data + (size_t) expert_id * nb02;
}

static inline const char * atlas_resolve_expert_aexp(
        const struct ggml_tensor * src0,
        int kind,
        int layer,
        int32_t expert_id,
        size_t nb02,
        size_t nb01,
        enum ggml_type * out_type,
        size_t * out_nb01) {
    if (ggml_atlas_aexp_is_active() && kind >= 0 && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS && expert_id >= 0 && expert_id < 512) {
        const void * aexp_ptr = NULL;
        int32_t aexp_type = (int32_t) src0->type;
        size_t aexp_slice_bytes = 0;
        if (ggml_atlas_aexp_acquire_expert(kind, layer, expert_id, 0, &aexp_ptr, &aexp_type, &aexp_slice_bytes) && aexp_ptr != NULL) {
            if (aexp_type >= 0 && aexp_type < GGML_TYPE_COUNT) {
                const enum ggml_type t = (enum ggml_type) aexp_type;
                const enum ggml_type src_vt = type_traits_cpu[src0->type].vec_dot_type;
                const enum ggml_type t_vt   = type_traits_cpu[t].vec_dot_type;
                const int type_compat = (t == src0->type) ||
                    (t_vt == src_vt && type_traits_cpu[t].vec_dot != NULL) ||
                    (t == GGML_TYPE_Q2_0 && (src_vt == GGML_TYPE_Q8_K || src_vt == GGML_TYPE_Q8_0));
                const int64_t blck = ggml_blck_size(t);
                if (type_compat && blck > 0 && src0->ne[0] > 0 && (src0->ne[0] % blck) == 0 &&
                    (((uintptr_t) aexp_ptr) & 15u) == 0u) {
                    const size_t row_bytes = (t == src0->type) ? nb01 : ggml_row_size(t, src0->ne[0]);
                    if (row_bytes > 0 && src0->ne[1] > 0 && (size_t) src0->ne[1] <= aexp_slice_bytes / row_bytes) {
                        *out_type = t;
                        *out_nb01 = row_bytes;
                        return (const char *) aexp_ptr;
                    }
                }
            }
        }
    }
    *out_type = src0->type;
    *out_nb01 = nb01;
    return atlas_resolve_expert_ptr_fast(src0, kind, layer, expert_id, nb02);
}

static inline const char * atlas_resolve_expert_ptr(const struct ggml_tensor * src0, int layer, int32_t expert_id, size_t nb02) {
    const int kind = g_atlas_ram_cache_active ? atlas_parse_moe_kind(src0->name) : -1;
    return atlas_resolve_expert_ptr_fast(src0, kind, layer, expert_id, nb02);
}

static void atlas_init_gpu_slot_lut(void) {
#if defined(_MSC_VER)
    if (InterlockedCompareExchange((volatile LONG *) &g_atlas_gpu_slot_lut_init_state, 0, 0) == 2) return;
    if (InterlockedCompareExchange((volatile LONG *) &g_atlas_gpu_slot_lut_init_state, 1, 0) == 0) {
        atlas_cpu_lut_epoch_inc();
        for (int l = 0; l < GGML_ATLAS_MAX_LAYERS; ++l) {
            for (int e = 0; e < 512; ++e) {
                atlas_cpu_lut_store_raw(l, e, -1);
            }
        }
        atlas_cpu_lut_epoch_inc();
        InterlockedExchange((volatile LONG *) &g_atlas_gpu_slot_lut_init_state, 2);
    } else {
        while (InterlockedCompareExchange((volatile LONG *) &g_atlas_gpu_slot_lut_init_state, 0, 0) != 2) {}
    }
#else
    if (__atomic_load_n(&g_atlas_gpu_slot_lut_init_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_atlas_gpu_slot_lut_init_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        atlas_cpu_lut_epoch_inc();
        for (int l = 0; l < GGML_ATLAS_MAX_LAYERS; ++l) {
            for (int e = 0; e < 512; ++e) {
                atlas_cpu_lut_store_raw(l, e, -1);
            }
        }
        atlas_cpu_lut_epoch_inc();
        __atomic_store_n(&g_atlas_gpu_slot_lut_init_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_atlas_gpu_slot_lut_init_state, __ATOMIC_ACQUIRE) != 2) {}
    }
#endif
}

static inline int atlas_gpu_layer_enabled(int layer) {
    if (layer < 0 || layer >= GGML_ATLAS_MAX_LAYERS) {
        return 0;
    }
    return (layer >= 64 || (((g_atlas_gpu_layer_mask >> layer) & 1ULL) != 0ULL)) ? 1 : 0;
}

static inline int atlas_get_mtp_union_cap(void) {
    static volatile int s_union_cap = -1;
#if defined(_MSC_VER)
    int union_cap = (int) InterlockedCompareExchange((volatile LONG *) &s_union_cap, 0, 0);
    if (union_cap < 0) {
        const char * env_cap = getenv("ATLAS_MTP_UNION_CAP");
        const int parsed = (env_cap && atoi(env_cap) > 0) ? atoi(env_cap) : 0;
        InterlockedExchange((volatile LONG *) &s_union_cap, parsed);
        union_cap = parsed;
    }
    return union_cap;
#else
    int union_cap = __atomic_load_n(&s_union_cap, __ATOMIC_ACQUIRE);
    if (union_cap < 0) {
        const char * env_cap = getenv("ATLAS_MTP_UNION_CAP");
        const int parsed = (env_cap && atoi(env_cap) > 0) ? atoi(env_cap) : 0;
        __atomic_store_n(&s_union_cap, parsed, __ATOMIC_RELEASE);
        union_cap = parsed;
    }
    return union_cap;
#endif
}

static inline int atlas_get_spec_force_all(void) {
    static volatile int s_spec_force_all = -1;
#if defined(_MSC_VER)
    int force_all = (int) InterlockedCompareExchange((volatile LONG *) &s_spec_force_all, 0, 0);
    if (force_all < 0) {
        const int parsed = (getenv("ATLAS_SPEC_FORCE_ALL") != NULL) ? 1 : 0;
        InterlockedExchange((volatile LONG *) &s_spec_force_all, parsed);
        force_all = parsed;
    }
    return force_all;
#else
    int force_all = __atomic_load_n(&s_spec_force_all, __ATOMIC_ACQUIRE);
    if (force_all < 0) {
        const int parsed = (getenv("ATLAS_SPEC_FORCE_ALL") != NULL) ? 1 : 0;
        __atomic_store_n(&s_spec_force_all, parsed, __ATOMIC_RELEASE);
        force_all = parsed;
    }
    return force_all;
#endif
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    extern void (*g_atlas_record_cpu_moe_us)(int layer, int64_t start_us, int64_t duration_us, uint64_t logical_bytes);
    extern void (*g_atlas_record_moe_experts)(int layer, int n_ids, const int32_t * ids, int is_decode);
    extern void (*g_atlas_signal_lookahead_preduction)(int layer, const void * cur_hidden);

    if (ith == 0) {
        if (g_atlas_is_decode && g_atlas_signal_lookahead_preduction && src1 && src1->data && strstr(src0->name, "gate") != NULL) {
            int cur_l = atlas_parse_moe_layer(src0->name);
            if (cur_l >= 0 && cur_l < 46) {
                g_atlas_signal_lookahead_preduction(cur_l, src1->data);
            }
        }
        if (!g_atlas_is_decode) {
            // Preserve caller-configured adaptive-K (e.g., entropy-guided prefill K) across prefill ubatches;
            // request boundaries clear g_atlas_layer_adaptive_k via atlas_reset_decode_step().
            s_decode_step = 0;
        } else if (g_atlas_is_decode && ids && ids->ne[1] >= 1) {
            bool is_gate = (strstr(src0->name, "gate") != NULL);
            if (is_gate) {
                int layer = atlas_parse_moe_layer(src0->name);
                if (layer == 2) {
                    s_decode_step++;
                    ggml_atlas_set_moe_decode_state(g_atlas_is_decode, s_decode_step);
                }
            }
        }
    }

    if (ith == 0 && g_atlas_record_moe_experts && ids && ids->data) {
        static int s_last_record_layer = -1;
        int layer = atlas_parse_moe_layer(src0->name);
        if (layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS) {
            bool is_first_moe_tensor = (strstr(src0->name, "up") != NULL && strstr(src0->name, "gate") == NULL) ||
                                      (strstr(src0->name, "gate_up") != NULL) ||
                                      (strstr(src0->name, "gate") != NULL && strstr(src0->name, "up") == NULL);
            if (is_first_moe_tensor || layer != s_last_record_layer) {
                s_last_record_layer = layer;
                if (g_atlas_is_decode && ids->ne[1] == 1) {
                    const int keep_k = ggml_cpu_get_keep_k(src0, (int)ids->ne[0]);
                    g_atlas_record_moe_experts(layer, keep_k, (const int32_t *)ids->data, 1);
                } else {
                    const int keep_k_prefill = ggml_cpu_get_keep_k_prefill(src0, (int)ids->ne[0]);
                    for (int64_t t = 0; t < ids->ne[1]; ++t) {
                        const int32_t * tok_ids = (const int32_t *)((const char *)ids->data + t * ids->nb[1]);
                        g_atlas_record_moe_experts(layer, keep_k_prefill, tok_ids, 0);
                    }
                }
            }
        }
    }

    int64_t t_entry_us = 0;
    static int g_atlas_deep_telem = -1;
    if (g_atlas_deep_telem < 0) {
        const char * env = getenv("ATLAS_DEEP_TELEMETRY");
        g_atlas_deep_telem = (env && env[0] == '1') ? 1 : 0;
    }
    if (g_atlas_deep_telem && ith == 0) {
        t_entry_us = ggml_time_us();
    }

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;
    ggml_vec_dot_t    const vec_dot         = type_traits_cpu[type].vec_dot;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    int32_t * active_experts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as * sizeof(int32_t), sizeof(int32_t));

    int32_t * n_active_ptr = // [1]
        incr_ptr_aligned(&wdata_cur, sizeof(int64_t), sizeof(int64_t));

    // IQ panel gemm (see iqp.h); per expert eligibility is decided below, but the work buffer is
    // reserved for the whole node (ggml_graph_plan sizes it without params, use_ref only skips the dispatch)
    const bool iqp = ggml_cpu_iqp_supports_mul_mat_id(dst) && !params->use_ref;

    char * iqp_panels = NULL;

    if (iqp) {
        iqp_panels = incr_ptr_aligned(&wdata_cur, nth * ggml_cpu_iqp_scratch_size(dst), 64);
    }

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));


    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        if (ne11 <= 2 && ne12 == 1 && ne13 == 1) {
            if (ith == 0) {
                // Step 4.2: Tendou Shared Gate+Up Activation Quantization Cache (thread-local, threadpool-scoped, full-buffer FNV-1a)
                // During single-token decode (ne11 == 1), ffn_gate_exps and ffn_up_exps share the exact same
                // src1 activation vector and write to the same wdata scratch buffer without modifying wdata.
#if defined(_MSC_VER)
                static __declspec(thread) const void * tls_qcache_pool = NULL;
                static __declspec(thread) const void * tls_last_src1_ptr = NULL;
                static __declspec(thread) const void * tls_last_wdata_ptr = NULL;
                static __declspec(thread) int          tls_last_vec_dot_type = -1;
                static __declspec(thread) int64_t      tls_last_ne10 = 0;
                static __declspec(thread) size_t       tls_last_nbw1 = 0;
                static __declspec(thread) uint64_t     tls_last_src1_fp = 0;
                static __declspec(thread) uint64_t     tls_last_wdata_fp = 0;
#else
                static _Thread_local const void * tls_qcache_pool = NULL;
                static _Thread_local const void * tls_last_src1_ptr = NULL;
                static _Thread_local const void * tls_last_wdata_ptr = NULL;
                static _Thread_local int          tls_last_vec_dot_type = -1;
                static _Thread_local int64_t      tls_last_ne10 = 0;
                static _Thread_local size_t       tls_last_nbw1 = 0;
                static _Thread_local uint64_t     tls_last_src1_fp = 0;
                static _Thread_local uint64_t     tls_last_wdata_fp = 0;
#endif

                int quant_cached = 0;
                uint64_t cur_src1_fp = 1469598103934665603ULL;
                const int can_cache = (ne11 == 1 && ne10 >= 64 && ne10 <= 16384 && nbw1 >= 64 && nbw1 <= 65536) ? 1 : 0;
                if (can_cache) {
                    const uint64_t * s64 = (const uint64_t *) src1->data;
                    const size_t n_bytes = (size_t) ne10 * sizeof(float);
                    const size_t n_u64 = n_bytes / sizeof(uint64_t);
                    for (size_t k = 0; k < n_u64; ++k) {
                        cur_src1_fp = (cur_src1_fp ^ s64[k]) * 1099511628211ULL;
                    }
                    const uint8_t * s_tail = (const uint8_t *) src1->data + n_u64 * sizeof(uint64_t);
                    for (size_t b = n_u64 * sizeof(uint64_t); b < n_bytes; ++b) {
                        cur_src1_fp = (cur_src1_fp ^ (uint64_t) s_tail[b - n_u64 * sizeof(uint64_t)]) * 1099511628211ULL;
                    }

                    if (tls_qcache_pool == (const void *) params->threadpool &&
                        tls_last_src1_ptr == src1->data &&
                        tls_last_wdata_ptr == wdata &&
                        tls_last_vec_dot_type == (int) vec_dot_type &&
                        tls_last_ne10 == ne10 &&
                        tls_last_nbw1 == nbw1 &&
                        tls_last_src1_fp == cur_src1_fp) {
                        uint64_t cur_wdata_fp = 1469598103934665603ULL;
                        const uint64_t * w64 = (const uint64_t *) wdata;
                        const size_t nw_u64 = nbw1 / sizeof(uint64_t);
                        for (size_t k = 0; k < nw_u64; ++k) {
                            cur_wdata_fp = (cur_wdata_fp ^ w64[k]) * 1099511628211ULL;
                        }
                        const uint8_t * w_tail = (const uint8_t *) wdata + nw_u64 * sizeof(uint64_t);
                        for (size_t b = nw_u64 * sizeof(uint64_t); b < nbw1; ++b) {
                            cur_wdata_fp = (cur_wdata_fp ^ (uint64_t) w_tail[b - nw_u64 * sizeof(uint64_t)]) * 1099511628211ULL;
                        }
                        if (tls_last_wdata_fp == cur_wdata_fp) {
                            quant_cached = 1;
                        }
                    }
                }

                if (!quant_cached) {
                    for (int64_t i11 = 0; i11 < ne11; ++i11) {
                        from_float((float *)((char *) src1->data + i11*nb11),
                                   (void *)               (wdata + i11*nbw1),
                                    ne10);
                    }
                    if (can_cache) {
                        uint64_t new_wdata_fp = 1469598103934665603ULL;
                        const uint64_t * w64 = (const uint64_t *) wdata;
                        const size_t nw_u64 = nbw1 / sizeof(uint64_t);
                        for (size_t k = 0; k < nw_u64; ++k) {
                            new_wdata_fp = (new_wdata_fp ^ w64[k]) * 1099511628211ULL;
                        }
                        const uint8_t * w_tail = (const uint8_t *) wdata + nw_u64 * sizeof(uint64_t);
                        for (size_t b = nw_u64 * sizeof(uint64_t); b < nbw1; ++b) {
                            new_wdata_fp = (new_wdata_fp ^ (uint64_t) w_tail[b - nw_u64 * sizeof(uint64_t)]) * 1099511628211ULL;
                        }
                        tls_qcache_pool = (const void *) params->threadpool;
                        tls_last_src1_ptr = src1->data;
                        tls_last_wdata_ptr = wdata;
                        tls_last_vec_dot_type = (int) vec_dot_type;
                        tls_last_ne10 = ne10;
                        tls_last_nbw1 = nbw1;
                        tls_last_src1_fp = cur_src1_fp;
                        tls_last_wdata_fp = new_wdata_fp;
                    }
                }
            }
            // Note: no barrier here; every downstream path executes a single barrier before reading wdata.
        } else {
            const int64_t total_rows = ne11 * ne12 * ne13;
            const int64_t r_begin = (int64_t) ith * total_rows / nth;
            const int64_t r_end   = (int64_t) (ith + 1) * total_rows / nth;
            for (int64_t r = r_begin; r < r_end; ++r) {
                int64_t rem = r;
                int64_t i11 = rem % ne11; rem /= ne11;
                int64_t i12 = rem % ne12; rem /= ne12;
                int64_t i13 = rem;
                from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                           (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                           ne10);
            }
            // Note: deferred to each downstream path's single barrier before wdata is consumed (saves 48-96 barriers/tok).
        }
    }


    // Fast path: single-token decode (ids->ne[1] == 1) without IQP
    if (ids->ne[1] == 1 && !(iqp && ggml_cpu_iqp_mul_mat_id_min_batch(1))) {
        const int64_t nr0 = ne01;

        if (n_ids <= 64) {
            int active_slots[64];
            int n_active = 0;
            int skipped_slots[64];
            int n_skipped = 0;

            const int keep_k = g_atlas_is_decode ? ggml_cpu_get_keep_k(src0, (int) n_ids) : ggml_cpu_get_keep_k_prefill(src0, (int) n_ids);
            const int layer = atlas_parse_moe_layer(src0->name);
            const int layer_gpu_enabled = atlas_gpu_layer_enabled(layer);
            const int coexec_active = (ggml_atlas_get_coexec_overlap() && g_atlas_is_decode && layer_gpu_enabled && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;
            const int bypass_gpu = (!(g_atlas_gpu_cache_active || coexec_active) || !g_atlas_is_decode || !layer_gpu_enabled) ? 1 : 0;
            const uint64_t gpu_miss_mask = coexec_active ? ggml_atlas_get_layer_gpu_miss_mask(layer) : 0ULL;
            const int moe_kind = (g_atlas_ram_cache_active || ggml_atlas_aexp_is_active()) ? atlas_parse_moe_kind(src0->name) : -1;
            const int aexp_active = (ggml_atlas_aexp_is_active() && moe_kind >= 0 && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;

            atlas_init_gpu_slot_lut();

            // Snapshot GPU LUT hits once on ith==0 before the barrier so every worker builds
            // an identical active_slots/skipped_slots partition even under concurrent LUT sync.
            if (ith == 0) {
                uint64_t hit_mask = 0ULL;
                int32_t active_eids[64];
                uint8_t active_is_res[64];
                int n_eids = 0;
                int n_exec_tok = 0;
                for (int id = 0; id < (int) n_ids; ++id) {
                    const int32_t eid = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
                    if (id < keep_k && eid >= 0 && eid < n_as) {
                        n_exec_tok++;
                        const int16_t slot = (g_atlas_gpu_cache_active && !bypass_gpu && eid < 512) ? atlas_cpu_lut_get_slot(layer, eid) : -1;
                        const int miss_gpu = atlas_cpu_is_gpu_miss_rank(coexec_active, layer, eid, id, 0, gpu_miss_mask);
                        if (!bypass_gpu && (slot >= 0 || miss_gpu)) {
                            hit_mask |= (1ULL << id);
                        } else if (aexp_active && n_eids < 64) {
                            active_eids[n_eids] = eid;
                            active_is_res[n_eids] = ggml_atlas_aexp_is_resident(layer, eid) ? 1u : 0u;
                            n_eids++;
                        }
                    }
                }
                *(uint64_t *) n_active_ptr = hit_mask;
                if (atlas_parse_moe_kind(src0->name) == 0) {
                    ggml_atlas_record_executed_experts(n_exec_tok, 1);
                }
                // Prefetch all active experts (protecting active_batch_bits_), then acquire ONLY missing
                // experts on ith==0 before barrier so all compute threads enter lock-free state==2 (zero 8-on-4 stall).
                if (aexp_active && n_eids > 0) {
                    ggml_atlas_aexp_prefetch_batch(layer, active_eids, n_eids);
                    for (int s = 0; s < n_eids; ++s) {
                        if (!active_is_res[s]) {
                            const void * p_tmp = NULL;
                            int32_t t_tmp = 0;
                            size_t b_tmp = 0;
                            ggml_atlas_aexp_acquire_expert(moe_kind, layer, active_eids[s], 0, &p_tmp, &t_tmp, &b_tmp);
                        }
                    }
                }
            }

            if (src1->type != vec_dot_type || aexp_active || !bypass_gpu) {
                ggml_barrier(params->threadpool);
            }

            const uint64_t gpu_hit_mask = bypass_gpu ? 0ULL : *(const uint64_t *) n_active_ptr;

            // Step 4.3: Thread-Local Monotonic Slot Sorting Cache across gate_exps, up_exps, and down_exps
#if defined(_MSC_VER)
            static __declspec(thread) const void * tls_ids_ptr = NULL;
            static __declspec(thread) int64_t      tls_n_ids = 0;
            static __declspec(thread) int64_t      tls_n_as = 0;
            static __declspec(thread) int          tls_layer = -2;
            static __declspec(thread) int          tls_keep_k = -1;
            static __declspec(thread) int          tls_is_decode = -1;
            static __declspec(thread) int          tls_bypass_gpu = -1;
            static __declspec(thread) uint64_t     tls_gpu_hit_mask = 0;
            static __declspec(thread) uint64_t     tls_ids_fp = 0;
            static __declspec(thread) int          tls_n_active = 0;
            static __declspec(thread) int          tls_n_skipped = 0;
            static __declspec(thread) int          tls_active_slots[64];
            static __declspec(thread) int          tls_skipped_slots[64];
#else
            static __thread const void * tls_ids_ptr = NULL;
            static __thread int64_t      tls_n_ids = 0;
            static __thread int64_t      tls_n_as = 0;
            static __thread int          tls_layer = -2;
            static __thread int          tls_keep_k = -1;
            static __thread int          tls_is_decode = -1;
            static __thread int          tls_bypass_gpu = -1;
            static __thread uint64_t     tls_gpu_hit_mask = 0;
            static __thread uint64_t     tls_ids_fp = 0;
            static __thread int          tls_n_active = 0;
            static __thread int          tls_n_skipped = 0;
            static __thread int          tls_active_slots[64];
            static __thread int          tls_skipped_slots[64];
#endif
            uint64_t cur_ids_fp = 1469598103934665603ULL;
            for (int id = 0; id < (int)n_ids; ++id) {
                const int32_t eid = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
                cur_ids_fp = (cur_ids_fp ^ (uint64_t)(uint32_t)eid) * 1099511628211ULL;
            }

            if (tls_ids_ptr == ids->data &&
                tls_n_ids == n_ids &&
                tls_n_as == n_as &&
                tls_layer == layer &&
                tls_keep_k == keep_k &&
                tls_is_decode == g_atlas_is_decode &&
                tls_bypass_gpu == bypass_gpu &&
                tls_gpu_hit_mask == gpu_hit_mask &&
                tls_ids_fp == cur_ids_fp) {
                n_active = tls_n_active;
                n_skipped = tls_n_skipped;
                for (int i = 0; i < n_active; ++i) active_slots[i] = tls_active_slots[i];
                for (int i = 0; i < n_skipped; ++i) skipped_slots[i] = tls_skipped_slots[i];
            } else {
                for (int id = 0; id < (int)n_ids; ++id) {
                    const int32_t expert_id = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
                    if (id < keep_k && expert_id >= 0 && expert_id < n_as) {
                        if (bypass_gpu || ((gpu_hit_mask >> id) & 1ULL) == 0ULL) {
                            active_slots[n_active++] = id;
                        } else {
                            // VRAM-resident hot expert dispatched to GPU stream (E_GPU)
                            skipped_slots[n_skipped++] = id;
                        }
                    } else {
                        skipped_slots[n_skipped++] = id;
                    }
                }

                // Sort active_slots ascending by expert_id to maximize DDR5 stream prefetch throughput.
                for (int i = 1; i < n_active; ++i) {
                    int key_slot = active_slots[i];
                    int32_t key_eid = *(const int32_t *) ((const char *) ids->data + key_slot * ids->nb[0]);
                    int j = i - 1;
                    while (j >= 0) {
                        int j_slot = active_slots[j];
                        int32_t j_eid = *(const int32_t *) ((const char *) ids->data + j_slot * ids->nb[0]);
                        if (j_eid <= key_eid) break;
                        active_slots[j + 1] = active_slots[j];
                        j--;
                    }
                    active_slots[j + 1] = key_slot;
                }

                tls_ids_ptr = ids->data;
                tls_n_ids = n_ids;
                tls_n_as = n_as;
                tls_layer = layer;
                tls_keep_k = keep_k;
                tls_is_decode = g_atlas_is_decode;
                tls_bypass_gpu = bypass_gpu;
                tls_gpu_hit_mask = gpu_hit_mask;
                tls_ids_fp = cur_ids_fp;
                tls_n_active = n_active;
                tls_n_skipped = n_skipped;
                for (int i = 0; i < n_active; ++i) tls_active_slots[i] = active_slots[i];
                for (int i = 0; i < n_skipped; ++i) tls_skipped_slots[i] = skipped_slots[i];
            }

            // Zero skipped/pruned slots cooperatively (disjoint columns from active_slots)
            for (int s = ith; s < n_skipped; s += nth) {
                const int id = skipped_slots[s];
                float * dst_col = (float *) ((char *) dst->data + (size_t) id * nb1);
                memset(dst_col, 0, (size_t) nr0 * sizeof(float));
            }

            if (n_active > 0 && !aexp_active) {
#if defined(_WIN32)
                if (ith == 0 && n_active > 0) {
                    static pfn_PrefetchVirtualMemory s_pfnPrefetch_decode = NULL;
                    static int s_pf_decode_inited = 0;
                    if (!s_pf_decode_inited) {
                        HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");
                        if (hKernel32) {
                            s_pfnPrefetch_decode = (pfn_PrefetchVirtualMemory)(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");
                        }
                        s_pf_decode_inited = 1;
                    }
                    if (s_pfnPrefetch_decode) {
                        GGML_WIN32_MEMORY_RANGE_ENTRY entries[64];
                        const size_t exp_size = (size_t) nb02;
                        const int n_pf = MIN(n_active, 64);
                        int n_entries = 0;
                        for (int s = 0; s < n_pf; ++s) {
                            const int sid = active_slots[s];
                            const int32_t eid = *(const int32_t *) ((const char *) ids->data + sid * ids->nb[0]);
                            const char * raw_ptr = (const char *) src0->data + (size_t) eid * nb02;
                            const char * res_ptr = atlas_resolve_expert_ptr_fast(src0, moe_kind, layer, eid, nb02);
                            if (res_ptr != raw_ptr) {
                                continue; // already resident in Tier-1 RAM cache
                            }
                            char * cur_ptr = (char *) res_ptr;
                            if (n_entries > 0) {
                                char * prev_end = (char *) entries[n_entries - 1].VirtualAddress + entries[n_entries - 1].NumberOfBytes;
                                if (cur_ptr == prev_end || (cur_ptr > prev_end && (size_t)(cur_ptr - prev_end) <= 65536)) {
                                    entries[n_entries - 1].NumberOfBytes = (size_t)((cur_ptr + exp_size) - (char *) entries[n_entries - 1].VirtualAddress);
                                    continue;
                                }
                            }
                            if (n_entries < 64) {
                                entries[n_entries].VirtualAddress = (PVOID) cur_ptr;
                                entries[n_entries].NumberOfBytes  = exp_size;
                                n_entries++;
                            }
                        }
                        if (n_entries > 0) {
                            s_pfnPrefetch_decode(GetCurrentProcess(), (ULONG_PTR) n_entries, entries, 0);
                        }
                    }
                }
#elif defined(__linux__)
                if (ith == 0 && n_active > 0 && !g_atlas_is_decode) {
                    struct { char * base; size_t len; } entries[64];
                    const size_t exp_size = (size_t) nb02;
                    const int n_pf = MIN(n_active, 64);
                    int n_entries = 0;
                    for (int s = 0; s < n_pf; ++s) {
                        const int sid = active_slots[s];
                        const int32_t eid = *(const int32_t *) ((const char *) ids->data + sid * ids->nb[0]);
                        const char * raw_ptr = (const char *) src0->data + (size_t) eid * nb02;
                        const char * res_ptr = atlas_resolve_expert_ptr_fast(src0, moe_kind, layer, eid, nb02);
                        if (res_ptr != raw_ptr) {
                            continue; // already resident in Tier-1 RAM cache
                        }
                        char * cur_ptr = (char *) res_ptr;
                        if (n_entries > 0) {
                            char * prev_end = entries[n_entries - 1].base + entries[n_entries - 1].len;
                            if (cur_ptr == prev_end || (cur_ptr > prev_end && (size_t)(cur_ptr - prev_end) <= 65536)) {
                                entries[n_entries - 1].len = (size_t)((cur_ptr + exp_size) - entries[n_entries - 1].base);
                                continue;
                            }
                        }
                        if (n_entries < 64) {
                            entries[n_entries].base = cur_ptr;
                            entries[n_entries].len  = exp_size;
                            n_entries++;
                        }
                    }
                    for (int i = 0; i < n_entries; ++i) {
                        uintptr_t addr = (uintptr_t) entries[i].base;
                        uintptr_t aligned = addr & ~(uintptr_t)4095;
                        size_t len = entries[i].len + (size_t)(addr - aligned);
                        madvise((void *)aligned, len, MADV_WILLNEED);
                    }
                }
#endif
            }

            if (n_active > 0) {
                const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
                const size_t row_size = ggml_row_size(vec_dot_type, ne10);

                // Partition ONLY active output rows across all threads on 64B (16-float) boundaries
                const int64_t total_rows = (int64_t) n_active * nr0;
                int64_t begin = 0, end = 0;
                atlas_partition_rows_cl64(total_rows, ith, nth, &begin, &end);

                for (int64_t cursor = begin; cursor < end;) {
                    const int active_idx = (int) (cursor / nr0);
                    const int id = active_slots[active_idx];
                    const int64_t first_row = cursor % nr0;
                    const int64_t last_row = MIN(nr0, end - (int64_t) active_idx * nr0);
                    const int32_t expert_id = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
                    float * dst_col = (float *) ((char *) dst->data + (size_t) id * nb1);

#if defined(__x86_64__) || defined(_M_X64)
                    if (!aexp_active && active_idx + 1 < n_active) {
                        const int next_id = active_slots[active_idx + 1];
                        const int32_t next_eid = *(const int32_t *) ((const char *) ids->data + next_id * ids->nb[0]);
                        if (next_eid >= 0 && next_eid < n_as) {
                            const char * next_src = atlas_resolve_expert_ptr_fast(src0, moe_kind, layer, next_eid, nb02);
                            _mm_prefetch(next_src, _MM_HINT_T1);
                            _mm_prefetch(next_src + 64, _MM_HINT_T1);
                        }
                    }
#endif

                    enum ggml_type eff_type = type;
                    size_t eff_nb01 = nb01;
                    const char * src0_cur = atlas_resolve_expert_aexp(src0, moe_kind, layer, expert_id, nb02, nb01, &eff_type, &eff_nb01);
                    const int64_t i11 = id % ne11;
                    const void * src1_col = (const char *) wdata +
                        ((src1_cont || src1->type != vec_dot_type) ? (size_t) i11 * row_size : (size_t) i11 * nb11);

                    if (eff_type == GGML_TYPE_Q2_0 && (vec_dot_type == GGML_TYPE_Q8_K || vec_dot_type == GGML_TYPE_Q8_0)) {
                        ATLAS_DISPATCH_Q2_0_EFF_SINGLE(vec_dot_type, first_row, last_row, dst_col, src0_cur, eff_nb01, src1_col);
                    } else if (eff_type == GGML_TYPE_Q5_K) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                        const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                        for (size_t po = 0; po < init_len; po += 64) {
                            _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                        }
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 4], 0, src0_cur + (size_t) (row + 4) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 5], 0, src0_cur + (size_t) (row + 5) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 6], 0, src0_cur + (size_t) (row + 6) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 7], 0, src0_cur + (size_t) (row + 7) * eff_nb01, 0, src1_col, 0, 1);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    } else if (eff_type == GGML_TYPE_Q5_1) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        _mm_prefetch(src0_cur + (size_t) first_row * eff_nb01, _MM_HINT_T1);
                        _mm_prefetch(src0_cur + (size_t) first_row * eff_nb01 + 64, _MM_HINT_T1);
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                _mm_prefetch(p_ahead, _MM_HINT_T1);
                                _mm_prefetch(p_ahead + 64, _MM_HINT_T1);
                            }
#endif
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 4], 0, src0_cur + (size_t) (row + 4) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 5], 0, src0_cur + (size_t) (row + 5) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 6], 0, src0_cur + (size_t) (row + 6) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 7], 0, src0_cur + (size_t) (row + 7) * eff_nb01, 0, src1_col, 0, 1);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                _mm_prefetch(p4, _MM_HINT_T1);
                            }
#endif
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    } else if (eff_type == GGML_TYPE_Q8_0) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        _mm_prefetch(src0_cur + (size_t) first_row * eff_nb01, _MM_HINT_T1);
                        _mm_prefetch(src0_cur + (size_t) first_row * eff_nb01 + 64, _MM_HINT_T1);
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                _mm_prefetch(p_ahead, _MM_HINT_T1);
                                _mm_prefetch(p_ahead + 64, _MM_HINT_T1);
                            }
#endif
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 4], 0, src0_cur + (size_t) (row + 4) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 5], 0, src0_cur + (size_t) (row + 5) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 6], 0, src0_cur + (size_t) (row + 6) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 7], 0, src0_cur + (size_t) (row + 7) * eff_nb01, 0, src1_col, 0, 1);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                _mm_prefetch(p4, _MM_HINT_T1);
                            }
#endif
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 0], 0, src0_cur + (size_t) (row + 0) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 1], 0, src0_cur + (size_t) (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 2], 0, src0_cur + (size_t) (row + 2) * eff_nb01, 0, src1_col, 0, 1);
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 3], 0, src0_cur + (size_t) (row + 3) * eff_nb01, 0, src1_col, 0, 1);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    } else if (eff_type == GGML_TYPE_IQ3_XXS) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                        const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                        for (size_t po = 0; po < init_len; po += 64) {
                            _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                        }
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_col, 0, 4);
                            ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_iq3_xxs_q8_K_vnni(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    } else if (eff_type == GGML_TYPE_MXFP4) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                        const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                        for (size_t po = 0; po < init_len; po += 64) {
                            _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                        }
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_col, 0, 4);
                            ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_mxfp4_q8_0(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    } else if (eff_type == GGML_TYPE_IQ4_XS) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                        const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                        for (size_t po = 0; po < init_len; po += 64) {
                            _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                        }
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_col[row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_col, 0, 4);
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_col[row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_iq4_xs_q8_K(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    } else if (eff_type == GGML_TYPE_IQ3_S) {
                        int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                        const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                        const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                        for (size_t po = 0; po < init_len; po += 64) {
                            _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                        }
#endif
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_col[row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_col, 0, 4);
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_col[row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_iq3_s_q8_K(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                        ATLAS_DISPATCH_ALL5_X4_SINGLE(first_row, last_row, dst_col, src0_cur, eff_nb01, src1_col)
                    } else if (eff_type == GGML_TYPE_F32) {
                        for (int64_t row = first_row; row < last_row; ++row) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 1 < last_row) {
                                _mm_prefetch(src0_cur + (size_t) (row + 1) * eff_nb01, _MM_HINT_T1);
                            }
#endif
                            ggml_vec_dot_f32(ne00, &dst_col[row], 0, (const float *)(src0_cur + (size_t) row * eff_nb01), 0, (const float *)src1_col, 0, 1);
                        }
                    } else {
                        ggml_vec_dot_t const eff_vec_dot = (eff_type == type) ? vec_dot : type_traits_cpu[eff_type].vec_dot;
                        for (int64_t row = first_row; row < last_row; ++row) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 1 < last_row) {
                                _mm_prefetch(src0_cur + (size_t) (row + 1) * eff_nb01, _MM_HINT_T1);
                            }
#endif
                            eff_vec_dot(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                        }
                    }
                    cursor = (int64_t) active_idx * nr0 + last_row;
                }
            }
            if (g_atlas_deep_telem && ith == 0) {
                int64_t dt = ggml_time_us() - t_entry_us;
                int layer = -1;
                if (src0->name[0] == 'b' && src0->name[1] == 'l' && src0->name[2] == 'k' && src0->name[3] == '.') {
                    sscanf(src0->name, "blk.%d", &layer);
                }
                if (layer >= 0 && layer < 48) {
                    if (g_atlas_record_cpu_moe_us) g_atlas_record_cpu_moe_us(layer, t_entry_us, dt, (uint64_t)n_active * nb02);
                }
                static int64_t s_accum_single = 0;
                static int s_count_single = 0;
                s_accum_single += dt;
                s_count_single++;
                if (s_count_single % 96 == 0) {
                    double logical_mb = (double)n_active * nb02 / 1048576.0;
                    fprintf(stderr, "[PROFILE_MMID_SINGLE] 96 calls: %.2f ms (active=%d, %.2f MB/call)\n", s_accum_single / 1000.0, n_active, logical_mb);
                    s_accum_single = 0;
                }
            }
            return;
        }

        // Fallback for n_ids > 64: static slot partitioning
        const int keep_k_a2 = g_atlas_is_decode ? ggml_cpu_get_keep_k(src0, (int) n_ids) : ggml_cpu_get_keep_k_prefill(src0, (int) n_ids);
        const int layer_a2 = atlas_parse_moe_layer(src0->name);
        const int moe_kind_a2 = (g_atlas_ram_cache_active || ggml_atlas_aexp_is_active()) ? atlas_parse_moe_kind(src0->name) : -1;
        const int aexp_active_a2 = (ggml_atlas_aexp_is_active() && moe_kind_a2 >= 0 && layer_a2 >= 0 && layer_a2 < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;
        const int coexec_active_a2 = (ggml_atlas_get_coexec_overlap() && g_atlas_is_decode && atlas_gpu_layer_enabled(layer_a2) && layer_a2 >= 0 && layer_a2 < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;
        const int use_gpu_bypass_a2 = ((g_atlas_gpu_cache_active || coexec_active_a2) && g_atlas_is_decode && atlas_gpu_layer_enabled(layer_a2)) ? 1 : 0;
        const uint64_t gpu_miss_mask_a2 = coexec_active_a2 ? ggml_atlas_get_layer_gpu_miss_mask(layer_a2) : 0ULL;
        if (use_gpu_bypass_a2) {
            atlas_init_gpu_slot_lut();
        }
        if (ith == 0 && atlas_parse_moe_kind(src0->name) == 0) {
            int n_exec_a2 = 0;
            for (int id = 0; id < keep_k_a2 && id < (int) n_ids; ++id) {
                const int32_t eid = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
                if (eid >= 0 && eid < n_as) {
                    n_exec_a2++;
                }
            }
            ggml_atlas_record_executed_experts(n_exec_a2, 1);
        }
        if (ith == 0 && aexp_active_a2) {
            int32_t eids_a2[512];
            int n_eids_a2 = 0;
            for (int id = 0; id < keep_k_a2 && id < (int) n_ids && n_eids_a2 < 512; ++id) {
                const int32_t eid = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
                if (eid >= 0 && eid < n_as) {
                    eids_a2[n_eids_a2++] = eid;
                }
            }
            if (n_eids_a2 > 0) {
                ggml_atlas_aexp_prefetch_batch(layer_a2, eids_a2, n_eids_a2);
            }
        }
        if (src1->type != vec_dot_type || aexp_active_a2) {
            ggml_barrier(params->threadpool);
        }

        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t total_rows = (int64_t) n_ids * nr0;
        int64_t begin = 0, end = 0;
        atlas_partition_rows_cl64(total_rows, ith, nth, &begin, &end);
        for (int64_t cursor = begin; cursor < end;) {
            const int id = (int) (cursor / nr0);
            const int64_t first_row = cursor % nr0;
            const int64_t last_row = MIN(nr0, end - (int64_t) id * nr0);
            const int32_t expert_id = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
            float * dst_col = (float *) ((char *) dst->data + (size_t) id * nb1);
            const int gpu_hit_a2 = (use_gpu_bypass_a2 &&
                ((g_atlas_gpu_cache_active && expert_id >= 0 && expert_id < 512 && atlas_cpu_lut_get_slot(layer_a2, expert_id) >= 0) ||
                 atlas_cpu_is_gpu_miss_rank(coexec_active_a2, layer_a2, expert_id, id, 0, gpu_miss_mask_a2))) ? 1 : 0;
            if (id < keep_k_a2 && expert_id >= 0 && expert_id < n_as && !gpu_hit_a2) {
                enum ggml_type eff_type = type;
                size_t eff_nb01 = nb01;
                const char * src0_cur = atlas_resolve_expert_aexp(src0, moe_kind_a2, layer_a2, expert_id, nb02, nb01, &eff_type, &eff_nb01);
                const int64_t i11 = id % ne11;
                const void * src1_col = (const char *) wdata +
                    ((src1_cont || src1->type != vec_dot_type) ? (size_t) i11 * row_size : (size_t) i11 * nb11);
                if (eff_type == GGML_TYPE_Q2_0 && (vec_dot_type == GGML_TYPE_Q8_K || vec_dot_type == GGML_TYPE_Q8_0)) {
                    ATLAS_DISPATCH_Q2_0_EFF_SINGLE(vec_dot_type, first_row, last_row, dst_col, src0_cur, eff_nb01, src1_col);
                } else if (eff_type == GGML_TYPE_Q5_K) {
                    int64_t row = first_row;
                    for (; row + 1 < last_row; row += 2) {
                        ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row],     0, src0_cur + row * eff_nb01,       0, src1_col, 0, 1);
                        ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row + 1], 0, src0_cur + (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_q5_K_q8_K(ne00, &dst_col[row], 0, src0_cur + row * eff_nb01, 0, src1_col, 0, 1);
                    }
                } else if (eff_type == GGML_TYPE_Q5_1) {
                    int64_t row = first_row;
                    for (; row + 1 < last_row; row += 2) {
                        ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row],     0, src0_cur + row * eff_nb01,       0, src1_col, 0, 1);
                        ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row + 1], 0, src0_cur + (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_q5_1_q8_1(ne00, &dst_col[row], 0, src0_cur + row * eff_nb01, 0, src1_col, 0, 1);
                    }
                } else if (eff_type == GGML_TYPE_Q8_0) {
                    int64_t row = first_row;
                    for (; row + 1 < last_row; row += 2) {
                        ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row],     0, src0_cur + row * eff_nb01,       0, src1_col, 0, 1);
                        ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row + 1], 0, src0_cur + (row + 1) * eff_nb01, 0, src1_col, 0, 1);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_q8_0_q8_0(ne00, &dst_col[row], 0, src0_cur + row * eff_nb01, 0, src1_col, 0, 1);
                    }
                } else if (eff_type == GGML_TYPE_IQ3_XXS) {
                    int64_t row = first_row;
                    for (; row + 3 < last_row; row += 4) {
                        ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_iq3_xxs_q8_K_vnni(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                    }
                } else if (eff_type == GGML_TYPE_MXFP4) {
                    int64_t row = first_row;
                    for (; row + 3 < last_row; row += 4) {
                        ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_mxfp4_q8_0(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                    }
                } else if (eff_type == GGML_TYPE_IQ4_XS) {
                    int64_t row = first_row;
                    for (; row + 3 < last_row; row += 4) {
                        ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_iq4_xs_q8_K(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                    }
                } else if (eff_type == GGML_TYPE_IQ3_S) {
                    int64_t row = first_row;
                    for (; row + 3 < last_row; row += 4) {
                        ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_col[row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_col, 0, 4);
                    }
                    for (; row < last_row; ++row) {
                        ggml_vec_dot_iq3_s_q8_K(ne00, &dst_col[row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_col, 0, 1);
                    }
                    ATLAS_DISPATCH_ALL5_X4_SINGLE(first_row, last_row, dst_col, src0_cur, eff_nb01, src1_col)
                } else if (eff_type == GGML_TYPE_F32) {
                    for (int64_t row = first_row; row < last_row; ++row) {
                        ggml_vec_dot_f32(ne00, &dst_col[row], 0, (const float *)(src0_cur + row * eff_nb01), 0, (const float *)src1_col, 0, 1);
                    }
                } else {
                    ggml_vec_dot_t const eff_vec_dot = (eff_type == type) ? vec_dot : type_traits_cpu[eff_type].vec_dot;
                    for (int64_t row = first_row; row < last_row; ++row) {
                        eff_vec_dot(ne00, &dst_col[row], 0, src0_cur + row * eff_nb01, 0, src1_col, 0, 1);
                    }
                }
            } else {
                memset(&dst_col[first_row], 0, (size_t) (last_row - first_row) * sizeof(float));
            }
            cursor = (int64_t) id * nr0 + last_row;
        }
        return;
    }

    // Fast path: small multi-slot batched decode & speculative verification (1 < ids->ne[1] and total_slots <= 128)
    const int64_t total_slots = (int64_t) n_ids * ids->ne[1];
    if (g_atlas_is_decode && ids->ne[1] > 1 && total_slots <= 128 && !(iqp && ggml_cpu_iqp_mul_mat_id_min_batch(ids->ne[1]))) {
        const int64_t nr0 = ne01;

        struct mmid_fast_slot {
            int32_t expert_id;
            int32_t id;
            int32_t iid1;
        };

        struct mmid_fast_slot active_slots[128];
        int n_active = 0;
        struct mmid_fast_slot skipped_slots[128];
        int n_skipped = 0;

        const int union_cap = atlas_get_mtp_union_cap();
        const int force_all = atlas_get_spec_force_all();

        int32_t unique_experts[128];
        int n_unique = 0;

        const int is_spec_batch = ggml_atlas_get_is_speculative();
        const int keep_k = is_spec_batch ? ggml_cpu_get_keep_k_spec(src0, (int) n_ids) : ggml_cpu_get_keep_k(src0, (int) n_ids);
        const int cap = (union_cap > 0) ? union_cap : (keep_k + 2);
        const int keep_all_slots = (!is_spec_batch || force_all) ? 1 : 0;
        const int layer = atlas_parse_moe_layer(src0->name);
        const int coexec_active_spec = (ggml_atlas_get_coexec_overlap() && g_atlas_is_decode &&
            ids->ne[1] >= 1 && ids->ne[1] <= 8 &&
            atlas_gpu_layer_enabled(layer) && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;
        const int use_gpu_bypass = ((g_atlas_gpu_cache_active || coexec_active_spec) && g_atlas_is_decode &&
            ids->ne[1] >= 1 && ids->ne[1] <= 8 &&
            atlas_gpu_layer_enabled(layer)) ? 1 : 0;
        const uint64_t gpu_miss_mask_spec = coexec_active_spec ? ggml_atlas_get_layer_gpu_miss_mask(layer) : 0ULL;
        if (use_gpu_bypass) {
            atlas_init_gpu_slot_lut();
        }
        const int moe_kind_spec = (g_atlas_ram_cache_active || ggml_atlas_aexp_is_active()) ? atlas_parse_moe_kind(src0->name) : -1;
        const int aexp_active_spec = (ggml_atlas_aexp_is_active() && moe_kind_spec >= 0 && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;

        // Canonical GPU-hit snapshot on ith==0 before barrier (zero worker disagreement).
        // Union-cap filtering is applied BEFORE building aexp_eids[] so skipped MTP experts are NEVER fetched from NVMe.
        uint64_t * shared_hit_bits = (uint64_t *) matrix_row_counts;
        if (ith == 0) {
            uint64_t hit_lo = 0ULL;
            uint64_t hit_hi = 0ULL;
            int32_t aexp_eids[128];
            uint8_t aexp_eids_res[128];
            int n_aexp_eids = 0;
            if (use_gpu_bypass || aexp_active_spec) {
                for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                    for (int id = 0; id < (int) n_ids; ++id) {
                        if (id >= keep_k) {
                            continue;
                        }
                        const int32_t eid = *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                        if (eid < 0 || eid >= n_as) {
                            continue;
                        }
                        const int slot_idx = (int) (iid1 * (int64_t) n_ids + id);
                        int is_gpu_hit = 0;
                        if (use_gpu_bypass &&
                            ((g_atlas_gpu_cache_active && eid < 512 && atlas_cpu_lut_get_slot(layer, eid) >= 0) ||
                             atlas_cpu_is_gpu_miss_rank(coexec_active_spec, layer, eid, id, iid1, gpu_miss_mask_spec))) {
                            is_gpu_hit = 1;
                            if (slot_idx < 64) {
                                hit_lo |= (1ULL << slot_idx);
                            } else if (slot_idx < 128) {
                                hit_hi |= (1ULL << (slot_idx - 64));
                            }
                        }
                        if (aexp_active_spec && !is_gpu_hit) {
                            int found_u = -1;
                            for (int u = 0; u < n_aexp_eids; ++u) {
                                if (aexp_eids[u] == eid) { found_u = u; break; }
                            }
                            if (found_u < 0) {
                                // Token 0 always enters active set; iid1 > 0 enters only if keep_all_slots or under union cap
                                if (iid1 == 0 || keep_all_slots || n_aexp_eids < cap) {
                                    if (n_aexp_eids < 128) {
                                        aexp_eids[n_aexp_eids] = eid;
                                        aexp_eids_res[n_aexp_eids] = ggml_atlas_aexp_is_resident(layer, eid) ? 1u : 0u;
                                        n_aexp_eids++;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            shared_hit_bits[0] = hit_lo;
            shared_hit_bits[1] = hit_hi;
            // Prefetch ONLY union-cap-filtered active experts, then acquire ONLY missing experts on ith==0
            // before barrier so all compute threads enter lock-free state==2 (zero 8-on-4 thundering herd).
            if (aexp_active_spec && n_aexp_eids > 0) {
                ggml_atlas_aexp_prefetch_batch(layer, aexp_eids, n_aexp_eids);
                for (int s = 0; s < n_aexp_eids; ++s) {
                    if (!aexp_eids_res[s]) {
                        const void * p_tmp = NULL;
                        int32_t t_tmp = 0;
                        size_t b_tmp = 0;
                        ggml_atlas_aexp_acquire_expert(moe_kind_spec, layer, aexp_eids[s], 0, &p_tmp, &t_tmp, &b_tmp);
                    }
                }
            }
        }

        if (src1->type != vec_dot_type || aexp_active_spec || use_gpu_bypass) {
            ggml_barrier(params->threadpool);
        }

        const uint64_t gpu_hit_lo = use_gpu_bypass ? shared_hit_bits[0] : 0ULL;
        const uint64_t gpu_hit_hi = use_gpu_bypass ? shared_hit_bits[1] : 0ULL;

        // Token 0 (Primary continuation token / parallel slot 0) gets its top keep_k experts
        int n_gpu_hits_spec = 0;
        for (int id = 0; id < (int) n_ids; ++id) {
            if (id >= keep_k) {
                skipped_slots[n_skipped++] = (struct mmid_fast_slot) { -1, id, 0 };
                continue;
            }
            const int32_t expert_id = *(const int32_t *) ((const char *) ids->data + id * ids->nb[0]);
            if (expert_id >= 0 && expert_id < n_as) {
                const int slot_idx = id;
                const int is_gpu_hit = (use_gpu_bypass && ((slot_idx < 64) ? (((gpu_hit_lo >> slot_idx) & 1ULL) != 0ULL) : (((gpu_hit_hi >> (slot_idx - 64)) & 1ULL) != 0ULL))) ? 1 : 0;
                if (is_gpu_hit) {
                    // VRAM-resident hot expert dispatched to GPU stream (E_GPU)
                    skipped_slots[n_skipped++] = (struct mmid_fast_slot) { expert_id, id, 0 };
                    n_gpu_hits_spec++;
                    continue;
                }
                active_slots[n_active++] = (struct mmid_fast_slot) { expert_id, id, 0 };
                bool seen = false;
                for (int u = 0; u < n_unique; ++u) {
                    if (unique_experts[u] == expert_id) { seen = true; break; }
                }
                if (!seen && n_unique < 128) {
                    unique_experts[n_unique++] = expert_id;
                }
            } else {
                skipped_slots[n_skipped++] = (struct mmid_fast_slot) { expert_id, id, 0 };
            }
        }

        // Remaining tokens (iid1 > 0): keep ALL experts for independent parallel sequences (!is_spec_batch);
        // apply union cap ONLY for speculative draft verification (is_spec_batch && !force_all).
        for (int64_t iid1 = 1; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < (int) n_ids; ++id) {
                if (id >= keep_k) {
                    skipped_slots[n_skipped++] = (struct mmid_fast_slot) { -1, id, (int32_t) iid1 };
                    continue;
                }
                const int32_t expert_id = *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                if (expert_id < 0 || expert_id >= n_as) {
                    skipped_slots[n_skipped++] = (struct mmid_fast_slot) { expert_id, id, (int32_t) iid1 };
                    continue;
                }
                const int slot_idx = (int) (iid1 * (int64_t) n_ids + id);
                const int is_gpu_hit = (use_gpu_bypass && ((slot_idx < 64) ? (((gpu_hit_lo >> slot_idx) & 1ULL) != 0ULL) : (((gpu_hit_hi >> (slot_idx - 64)) & 1ULL) != 0ULL))) ? 1 : 0;
                if (is_gpu_hit) {
                    // VRAM-resident hot expert dispatched to GPU stream (E_GPU)
                    skipped_slots[n_skipped++] = (struct mmid_fast_slot) { expert_id, id, (int32_t) iid1 };
                    n_gpu_hits_spec++;
                    continue;
                }
                if (keep_all_slots) {
                    active_slots[n_active++] = (struct mmid_fast_slot) { expert_id, id, (int32_t) iid1 };
                    continue;
                }
                bool in_unique = false;
                for (int u = 0; u < n_unique; ++u) {
                    if (unique_experts[u] == expert_id) { in_unique = true; break; }
                }
                if (in_unique) {
                    active_slots[n_active++] = (struct mmid_fast_slot) { expert_id, id, (int32_t) iid1 };
                } else if (n_unique < cap && n_unique < 128) {
                    unique_experts[n_unique++] = expert_id;
                    active_slots[n_active++] = (struct mmid_fast_slot) { expert_id, id, (int32_t) iid1 };
                } else {
                    skipped_slots[n_skipped++] = (struct mmid_fast_slot) { expert_id, id, (int32_t) iid1 };
                }
            }
        }

        if (ith == 0 && atlas_parse_moe_kind(src0->name) == 0) {
            ggml_atlas_record_executed_experts(n_active + n_gpu_hits_spec, (int) ids->ne[1]);
        }

        // Sort active slots ascending by expert_id to maximize DDR5 sequential access and group identical experts
        for (int i = 1; i < n_active; ++i) {
            struct mmid_fast_slot key = active_slots[i];
            int j = i - 1;
            while (j >= 0 && active_slots[j].expert_id > key.expert_id) {
                active_slots[j + 1] = active_slots[j];
                j--;
            }
            active_slots[j + 1] = key;
        }

        // Coalesce identical experts into contiguous slices of active_slots[128]
        struct mmid_expert_group {
            int32_t expert_id;
            int first_slot;
            int n_slots;
        };
        struct mmid_expert_group groups[128];
        int n_groups = 0;
        for (int i = 0; i < n_active; ++i) {
            if (n_groups == 0 || groups[n_groups - 1].expert_id != active_slots[i].expert_id) {
                groups[n_groups].expert_id = active_slots[i].expert_id;
                groups[n_groups].first_slot = i;
                groups[n_groups].n_slots = 1;
                n_groups++;
            } else {
                groups[n_groups - 1].n_slots++;
            }
        }

#if defined(_WIN32)
        if (ith == 0 && n_groups > 0 && !aexp_active_spec) {
            static pfn_PrefetchVirtualMemory s_pfnPrefetch = NULL;
            static int s_pf_inited = 0;
            if (!s_pf_inited) {
                HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");
                if (hKernel32) {
                    s_pfnPrefetch = (pfn_PrefetchVirtualMemory)(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");
                }
                s_pf_inited = 1;
            }
            if (s_pfnPrefetch) {
                GGML_WIN32_MEMORY_RANGE_ENTRY entries[128];
                const size_t exp_size = (size_t) nb02;
                const int n_pf = MIN(n_groups, 128);
                int n_entries = 0;
                for (int s = 0; s < n_pf; ++s) {
                    const char * raw_ptr = (const char *) src0->data + (size_t) groups[s].expert_id * nb02;
                    const char * res_ptr = atlas_resolve_expert_ptr_fast(src0, moe_kind_spec, layer, groups[s].expert_id, nb02);
                    if (res_ptr != raw_ptr) {
                        continue; // already resident in Tier-1 RAM cache
                    }
                    entries[n_entries].VirtualAddress = (PVOID) res_ptr;
                    entries[n_entries].NumberOfBytes  = exp_size;
                    n_entries++;
                }
                if (n_entries > 0) {
                    s_pfnPrefetch(GetCurrentProcess(), (ULONG_PTR) n_entries, entries, 0);
                }
            }
        }
#elif defined(__linux__)
        if (ith == 0 && n_groups > 0 && !aexp_active_spec && !g_atlas_is_decode) {
            struct { char * base; size_t len; } entries[128];
            const size_t exp_size = (size_t) nb02;
            const int n_pf = MIN(n_groups, 128);
            int n_entries = 0;
            for (int s = 0; s < n_pf; ++s) {
                const char * raw_ptr = (const char *) src0->data + (size_t) groups[s].expert_id * nb02;
                const char * res_ptr = atlas_resolve_expert_ptr_fast(src0, moe_kind_spec, layer, groups[s].expert_id, nb02);
                if (res_ptr != raw_ptr) {
                    continue; // already resident in Tier-1 RAM cache
                }
                char * cur_ptr = (char *) res_ptr;
                if (n_entries > 0) {
                    char * prev_end = entries[n_entries - 1].base + entries[n_entries - 1].len;
                    if (cur_ptr == prev_end || (cur_ptr > prev_end && (size_t)(cur_ptr - prev_end) <= 65536)) {
                        entries[n_entries - 1].len = (size_t)((cur_ptr + exp_size) - entries[n_entries - 1].base);
                        continue;
                    }
                }
                entries[n_entries].base = cur_ptr;
                entries[n_entries].len  = exp_size;
                n_entries++;
            }
            for (int i = 0; i < n_entries; ++i) {
                uintptr_t addr = (uintptr_t) entries[i].base;
                uintptr_t aligned = addr & ~(uintptr_t)4095;
                size_t len = entries[i].len + (size_t)(addr - aligned);
                madvise((void *)aligned, len, MADV_WILLNEED);
            }
        }
#endif

        // Zero skipped slots cooperatively (disjoint columns from active_slots)
        for (int s = ith; s < n_skipped; s += nth) {
            const int id = skipped_slots[s].id;
            const int64_t iid1 = skipped_slots[s].iid1;
            float * dst_col = (float *) ((char *) dst->data + (size_t) id * nb1 + (size_t) iid1 * nb2);
            memset(dst_col, 0, (size_t) nr0 * sizeof(float));
        }

        if (n_groups > 0) {
            const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
            const size_t row_size = ggml_row_size(vec_dot_type, ne10);

            // Partition unique expert rows across all threads on 64B (16-float) boundaries
            const int64_t total_rows = (int64_t) n_groups * nr0;
            int64_t begin = 0, end = 0;
            atlas_partition_rows_cl64(total_rows, ith, nth, &begin, &end);

            for (int64_t cursor = begin; cursor < end;) {
                const int grp_idx = (int) (cursor / nr0);
                const int64_t first_row = cursor % nr0;
                const int64_t last_row = MIN(nr0, end - (int64_t) grp_idx * nr0);
                const int32_t expert_id = groups[grp_idx].expert_id;
                const int first_slot = groups[grp_idx].first_slot;
                const int n_slots = groups[grp_idx].n_slots;

#if defined(__x86_64__) || defined(_M_X64)
                if (!aexp_active_spec && grp_idx + 1 < n_groups) {
                    const int32_t next_eid = groups[grp_idx + 1].expert_id;
                    if (next_eid >= 0 && next_eid < n_as) {
                        const char * next_src = atlas_resolve_expert_ptr_fast(src0, moe_kind_spec, layer, next_eid, nb02);
                        _mm_prefetch(next_src, _MM_HINT_T1);
                        _mm_prefetch(next_src + 64, _MM_HINT_T1);
                    }
                }
#endif

                float * dst_cols[128];
                const char * src1_cols[128];
                for (int s = 0; s < n_slots; ++s) {
                    const int id = active_slots[first_slot + s].id;
                    const int64_t iid1 = active_slots[first_slot + s].iid1;
                    dst_cols[s] = (float *) ((char *) dst->data + (size_t) id * nb1 + (size_t) iid1 * nb2);
                    const int64_t i11 = id % ne11;
                    src1_cols[s] = (const char *) wdata +
                        ((src1_cont || src1->type != vec_dot_type) ? (size_t) (i11 + iid1 * ne11) * row_size : (size_t) (i11 * nb11 + iid1 * nb12));
#if defined(__x86_64__) || defined(_M_X64)
                    for (size_t po = 0; po < row_size; po += 64) {
                        _mm_prefetch(src1_cols[s] + po, _MM_HINT_T0);
                    }
#endif
                }

                enum ggml_type eff_type = type;
                size_t eff_nb01 = nb01;
                const char * src0_cur = atlas_resolve_expert_aexp(src0, moe_kind_spec, layer, expert_id, nb02, nb01, &eff_type, &eff_nb01);

                if (eff_type == GGML_TYPE_Q2_0 && (vec_dot_type == GGML_TYPE_Q8_K || vec_dot_type == GGML_TYPE_Q8_0)) {
                    ATLAS_DISPATCH_Q2_0_EFF_MULTI(vec_dot_type, first_row, last_row, (int64_t)n_slots, dst_cols, src0_cur, eff_nb01, src1_cols);
                } else if (eff_type == GGML_TYPE_Q5_K) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                    const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                    for (size_t po = 0; po < init_len; po += 64) {
                        _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                    }
#endif
                    for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 15 < last_row) {
                            const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                            }
                        }
#endif
                        for (int k = 0; k < 8; ++k) {
                            const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_q5_K_q8_K(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 7 < last_row) {
                            const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p4 + po, _MM_HINT_T1);
                            }
                        }
#endif
                        for (int k = 0; k < 4; ++k) {
                            const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_q5_K_q8_K(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    for (; row < last_row; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int s = 0; s < n_slots; ++s) {
                            ggml_vec_dot_q5_K_q8_K(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                        }
                    }
                } else if (eff_type == GGML_TYPE_Q5_1) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                    const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                    for (size_t po = 0; po < init_len; po += 64) {
                        _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                    }
#endif
                    for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 15 < last_row) {
                            const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                            }
                        }
#endif
                        for (int k = 0; k < 8; ++k) {
                            const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_q5_1_q8_1(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 7 < last_row) {
                            const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                            const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                            for (size_t po = 0; po < pf_len; po += 64) {
                                _mm_prefetch(p4 + po, _MM_HINT_T1);
                            }
                        }
#endif
                        for (int k = 0; k < 4; ++k) {
                            const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_q5_1_q8_1(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    for (; row < last_row; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int s = 0; s < n_slots; ++s) {
                            ggml_vec_dot_q5_1_q8_1(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                        }
                    }
                } else if (eff_type == GGML_TYPE_Q8_0) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_prefetch(src0_cur + (size_t) first_row * eff_nb01, _MM_HINT_T1);
                    _mm_prefetch(src0_cur + (size_t) first_row * eff_nb01 + 64, _MM_HINT_T1);
#endif
                    for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 15 < last_row) {
                            const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                            _mm_prefetch(p_ahead, _MM_HINT_T1);
                            _mm_prefetch(p_ahead + 64, _MM_HINT_T1);
                        }
#endif
                        for (int k = 0; k < 8; ++k) {
                            const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_q8_0_q8_0(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                        if (row + 7 < last_row) {
                            const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                            _mm_prefetch(p4, _MM_HINT_T1);
                        }
#endif
                        for (int k = 0; k < 4; ++k) {
                            const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_q8_0_q8_0(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    for (; row < last_row; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int s = 0; s < n_slots; ++s) {
                            ggml_vec_dot_q8_0_q8_0(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                        }
                    }
                } else if (eff_type == GGML_TYPE_IQ3_XXS) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                    const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                    for (size_t po = 0; po < init_len; po += 64) {
                        _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                    }
#endif
                    if (n_slots == 1) {
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_cols[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                            ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_cols[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_xxs_q8_K_x4(ne00, &dst_cols[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_iq3_xxs_q8_K_vnni(ne00, &dst_cols[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_cols[0], 0, 1);
                        }
                    } else {
                        atlas_iq3_xxs_mul_mat_multi(ne00, first_row, last_row, n_slots, dst_cols, src0_cur, eff_nb01, src1_cols, row_size);
                    }
                } else if (eff_type == GGML_TYPE_MXFP4) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                    const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                    for (size_t po = 0; po < init_len; po += 64) {
                        _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                    }
#endif
                    if (n_slots == 1) {
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_cols[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                            ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_cols[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_mxfp4_q8_0_x4(ne00, &dst_cols[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_mxfp4_q8_0(ne00, &dst_cols[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_cols[0], 0, 1);
                        }
                    } else {
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            for (int k = 0; k < 8; ++k) {
                                const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                                int s = 0;
                                for (; s + 1 < n_slots; s += 2) {
                                    float s2[2];
                                    ggml_vec_dot_mxfp4_q8_0_nrc2(ne00, s2, sizeof(float), w_row, 0, src1_cols[s], (const char *)src1_cols[s+1] - (const char *)src1_cols[s], 2);
                                    dst_cols[s + 0][row + k] = s2[0];
                                    dst_cols[s + 1][row + k] = s2[1];
                                }
                                for (; s < n_slots; ++s) {
                                    ggml_vec_dot_mxfp4_q8_0(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                                }
                            }
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            for (int k = 0; k < 4; ++k) {
                                const char * w_row = src0_cur + (size_t) (row + k) * eff_nb01;
                                int s = 0;
                                for (; s + 1 < n_slots; s += 2) {
                                    float s2[2];
                                    ggml_vec_dot_mxfp4_q8_0_nrc2(ne00, s2, sizeof(float), w_row, 0, src1_cols[s], (const char *)src1_cols[s+1] - (const char *)src1_cols[s], 2);
                                    dst_cols[s + 0][row + k] = s2[0];
                                    dst_cols[s + 1][row + k] = s2[1];
                                }
                                for (; s < n_slots; ++s) {
                                    ggml_vec_dot_mxfp4_q8_0(ne00, &dst_cols[s][row + k], 0, w_row, 0, src1_cols[s], 0, 1);
                                }
                            }
                        }
                        for (; row < last_row; ++row) {
                            const char * w_row = src0_cur + (size_t) row * eff_nb01;
                            int s = 0;
                            for (; s + 1 < n_slots; s += 2) {
                                float s2[2];
                                ggml_vec_dot_mxfp4_q8_0_nrc2(ne00, s2, sizeof(float), w_row, 0, src1_cols[s], (const char *)src1_cols[s+1] - (const char *)src1_cols[s], 2);
                                dst_cols[s + 0][row] = s2[0];
                                dst_cols[s + 1][row] = s2[1];
                            }
                            for (; s < n_slots; ++s) {
                                ggml_vec_dot_mxfp4_q8_0(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                } else if (eff_type == GGML_TYPE_IQ4_XS) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                    const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                    for (size_t po = 0; po < init_len; po += 64) {
                        _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                    }
#endif
                    if (n_slots == 1) {
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_cols[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_cols[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq4_xs_q8_K_x4(ne00, &dst_cols[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_iq4_xs_q8_K(ne00, &dst_cols[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_cols[0], 0, 1);
                        }
                    } else {
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            for (int s = 0; s < n_slots; ++s) {
                                float s4[4];
                                ggml_vec_dot_iq4_xs_q8_K_x4(ne00, s4, sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_cols[s], 0, 4);
                                dst_cols[s][row + 0] = s4[0];
                                dst_cols[s][row + 1] = s4[1];
                                dst_cols[s][row + 2] = s4[2];
                                dst_cols[s][row + 3] = s4[3];
                            }
                        }
                        for (; row < last_row; ++row) {
                            const char * w_row = src0_cur + (size_t) row * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_iq4_xs_q8_K(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                } else if (eff_type == GGML_TYPE_IQ3_S) {
                    int64_t row = first_row;
#if defined(__x86_64__) || defined(_M_X64)
                    const size_t init_len = MIN((size_t) (4 * eff_nb01), (size_t) (last_row - first_row) * eff_nb01);
                    const char * init_ptr = src0_cur + (size_t) first_row * eff_nb01;
                    for (size_t po = 0; po < init_len; po += 64) {
                        _mm_prefetch(init_ptr + po, _MM_HINT_T1);
                    }
#endif
                    if (n_slots == 1) {
                        for (; row + 7 < last_row; row += 8) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 15 < last_row) {
                                const char * p_ahead = src0_cur + (size_t) (row + 8) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 8) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p_ahead + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_cols[0][row + 0], sizeof(float), src0_cur + (size_t) (row + 0) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_cols[0][row + 4], sizeof(float), src0_cur + (size_t) (row + 4) * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            ggml_vec_dot_iq3_s_q8_K_x4(ne00, &dst_cols[0][row], sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_cols[0], 0, 4);
                        }
                        for (; row < last_row; ++row) {
                            ggml_vec_dot_iq3_s_q8_K(ne00, &dst_cols[0][row], 0, src0_cur + (size_t) row * eff_nb01, 0, src1_cols[0], 0, 1);
                        }
                    } else {
                        for (; row + 3 < last_row; row += 4) {
#if defined(__x86_64__) || defined(_M_X64)
                            if (row + 7 < last_row) {
                                const char * p4 = src0_cur + (size_t) (row + 4) * eff_nb01;
                                const size_t pf_len = MIN((size_t) (2 * eff_nb01), (size_t) (last_row - row - 4) * eff_nb01);
                                for (size_t po = 0; po < pf_len; po += 64) {
                                    _mm_prefetch(p4 + po, _MM_HINT_T1);
                                }
                            }
#endif
                            for (int s = 0; s < n_slots; ++s) {
                                float s4[4];
                                ggml_vec_dot_iq3_s_q8_K_x4(ne00, s4, sizeof(float), src0_cur + (size_t) row * eff_nb01, eff_nb01, src1_cols[s], 0, 4);
                                dst_cols[s][row + 0] = s4[0];
                                dst_cols[s][row + 1] = s4[1];
                                dst_cols[s][row + 2] = s4[2];
                                dst_cols[s][row + 3] = s4[3];
                            }
                        }
                        for (; row < last_row; ++row) {
                            const char * w_row = src0_cur + (size_t) row * eff_nb01;
                            for (int s = 0; s < n_slots; ++s) {
                                ggml_vec_dot_iq3_s_q8_K(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                            }
                        }
                    }
                    ATLAS_DISPATCH_ALL5_X4_MULTI(first_row, last_row, (int64_t)n_slots, dst_cols, src0_cur, eff_nb01, src1_cols)
                } else if (eff_type == GGML_TYPE_F32) {
                    for (int64_t row = first_row; row < last_row; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int s = 0; s < n_slots; ++s) {
                            ggml_vec_dot_f32(ne00, &dst_cols[s][row], 0, (const float *)w_row, 0, (const float *)src1_cols[s], 0, 1);
                        }
                    }
                } else {
                    ggml_vec_dot_t const eff_vec_dot = (eff_type == type) ? vec_dot : type_traits_cpu[eff_type].vec_dot;
                    for (int64_t row = first_row; row < last_row; ++row) {
                        const char * w_row = src0_cur + (size_t) row * eff_nb01;
                        for (int s = 0; s < n_slots; ++s) {
                            eff_vec_dot(ne00, &dst_cols[s][row], 0, w_row, 0, src1_cols[s], 0, 1);
                        }
                    }
                }
                cursor = (int64_t) grp_idx * nr0 + last_row;
            }
        }
        if (g_atlas_deep_telem && ith == 0) {
            int64_t dt = ggml_time_us() - t_entry_us;
            int layer = -1;
            if (src0->name[0] == 'b' && src0->name[1] == 'l' && src0->name[2] == 'k' && src0->name[3] == '.') {
                sscanf(src0->name, "blk.%d", &layer);
            }
            if (layer >= 0 && layer < 48) {
                if (g_atlas_record_cpu_moe_us) g_atlas_record_cpu_moe_us(layer, t_entry_us, dt, (uint64_t)n_active * nb02);
            }
            static int64_t s_accum_fast = 0;
            static int s_count_fast = 0;
            s_accum_fast += dt;
            s_count_fast++;
            if (s_count_fast % 96 == 0) {
                double logical_mb = (double)n_active * nb02 / 1048576.0;
                fprintf(stderr, "[PROFILE_MMID_FAST] 96 calls: %.2f ms (ne[1]=%lld, active=%d, %.2f MB/call)\n", s_accum_fast / 1000.0, (long long)ids->ne[1], n_active, logical_mb);
                s_accum_fast = 0;
            }
        }
        return;
    }

    const int keep_k = g_atlas_is_decode ? ggml_cpu_get_keep_k_spec(src0, (int) n_ids) : ggml_cpu_get_keep_k_prefill(src0, (int) n_ids);
    const bool is_real_122b = (ne00 == 3072 || ne01 == 3072);
    const bool is_122b_pf = (is_real_122b && (ids->ne[1] > 12) && (n_as <= 256));
    const int layer_multi = atlas_parse_moe_layer(src0->name);
    const int coexec_active_multi =
        (!is_122b_pf && ggml_atlas_get_coexec_overlap() && g_atlas_is_decode &&
         ids->ne[1] >= 1 && ids->ne[1] <= 8 &&
         atlas_gpu_layer_enabled(layer_multi) && layer_multi >= 0 && layer_multi < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;
    const int use_gpu_bypass_multi =
        (!is_122b_pf && (g_atlas_gpu_cache_active || coexec_active_multi) && g_atlas_is_decode &&
         ids->ne[1] >= 1 && ids->ne[1] <= 8 &&
         atlas_gpu_layer_enabled(layer_multi)) ? 1 : 0;
    const uint64_t gpu_miss_mask_multi = coexec_active_multi ? ggml_atlas_get_layer_gpu_miss_mask(layer_multi) : 0ULL;
    if (use_gpu_bypass_multi) {
        atlas_init_gpu_slot_lut();
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));
        int32_t n_act = 0;

        if (is_122b_pf) {
            const int layer = atlas_parse_moe_layer(src0->name);
            const int max_pf_experts = is_real_122b
                ? ((layer < 2 || layer >= 46) ? 20 : ((layer >= 18 && layer <= 29) ? 16 : 12))
                : ((layer < 2 || layer >= 44) ? 24 : ((layer >= 15 && layer <= 30) ? 20 : 16));
            const int64_t tail_pin = is_real_122b ? 12 : ((n_as >= 512) ? 32 : 16);
            uint8_t sel_exp[512];
            int16_t exp_freq[512];
            memset(sel_exp, 0, sizeof(sel_exp));
            memset(exp_freq, 0, sizeof(exp_freq));
            int n_sel = 0;

            for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                const bool is_pinned_tok = (iid1 < 4) || (iid1 >= ids->ne[1] - tail_pin);
                for (int id = 0; id < keep_k; ++id) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
                    if (e >= 0 && e < n_as) {
                        exp_freq[e] += (id == 0) ? 3 : 1;
                        if (is_pinned_tok && !sel_exp[e]) {
                            sel_exp[e] = 1;
                            n_sel++;
                        }
                    }
                }
            }

            while (n_sel < max_pf_experts) {
                int best_e = -1;
                int16_t best_f = 0;
                for (int e = 0; e < n_as; ++e) {
                    if (!sel_exp[e] && exp_freq[e] > best_f) {
                        best_f = exp_freq[e];
                        best_e = e;
                    }
                }
                if (best_e < 0) {
                    break;
                }
                sel_exp[best_e] = 1;
                n_sel++;
            }

            for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                const bool is_pinned_tok = (iid1 < 4) || (iid1 >= ids->ne[1] - tail_pin);
                if (is_pinned_tok) {
                    for (int id = 0; id < keep_k; ++id) {
                        const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
                        if (i02 < 0 || i02 >= n_as) continue;
                        if (matrix_row_counts[i02] == 0) {
                            active_experts[n_act++] = i02;
                        }
                        MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, (int32_t) iid1};
                        matrix_row_counts[i02] += 1;
                    }
                } else {
                    int chosen_id = -1;
                    int32_t chosen_e = -1;
                    for (int id = 0; id < (int)n_ids; ++id) {
                        const int32_t e = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
                        if (e >= 0 && e < n_as && sel_exp[e]) {
                            chosen_id = id;
                            chosen_e = e;
                            break;
                        }
                    }
                    if (chosen_id < 0) {
                        const int32_t e0 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1]);
                        if (e0 >= 0 && e0 < n_as) {
                            sel_exp[e0] = 1;
                            chosen_id = 0;
                            chosen_e = e0;
                        }
                    }
                    if (chosen_id >= 0 && chosen_e >= 0 && chosen_e < n_as) {
                        if (matrix_row_counts[chosen_e] == 0) {
                            active_experts[n_act++] = chosen_e;
                        }
                        MMID_MATRIX_ROW(chosen_e, matrix_row_counts[chosen_e]) = (struct mmid_row_mapping) {chosen_id, (int32_t) iid1};
                        matrix_row_counts[chosen_e] += 1;
                    }
                }
            }
        } else {
            // group rows by src0 matrix (pruned experts beyond keep_k and GPU-resident decode slots skipped)
            int n_exec_multi = 0;
            for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int id = 0; id < keep_k; ++id) {
                    const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                    if (i02 < 0 || i02 >= n_as) {
                        continue;
                    }
                    n_exec_multi++;
                    if (use_gpu_bypass_multi &&
                        ((g_atlas_gpu_cache_active && i02 < 512 && atlas_cpu_lut_get_slot(layer_multi, i02) >= 0) ||
                         atlas_cpu_is_gpu_miss_rank(coexec_active_multi, layer_multi, i02, id, iid1, gpu_miss_mask_multi))) {
                        continue;
                    }

                    if (matrix_row_counts[i02] == 0) {
                        active_experts[n_act++] = i02;
                    }
                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, (int32_t) iid1};
                    matrix_row_counts[i02] += 1;
                }
            }
            if (atlas_parse_moe_kind(src0->name) == 0) {
                ggml_atlas_record_executed_experts(n_exec_multi, (int) ids->ne[1]);
            }
        }
        *n_active_ptr = n_act;

        // Sort active experts in ascending order to guarantee monotonic sequential file-mapped address access
        // and maximize hardware prefetcher + NVMe sequential throughput
        for (int32_t a1 = 1; a1 < n_act; ++a1) {
            int32_t key = active_experts[a1];
            int32_t a0 = a1 - 1;
            while (a0 >= 0 && active_experts[a0] > key) {
                active_experts[a0 + 1] = active_experts[a0];
                a0--;
            }
            active_experts[a0 + 1] = key;
        }

        const int aexp_pf_active = (ggml_atlas_aexp_is_active() && atlas_parse_moe_kind(src0->name) >= 0 && layer_multi >= 0 && layer_multi < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;
        if (n_act > 0 && aexp_pf_active) {
            ggml_atlas_aexp_prefetch_batch(layer_multi, active_experts, MIN(n_act, 512));
        }
#if defined(_WIN32)
        if (n_act > 0 && !aexp_pf_active) {
            static pfn_PrefetchVirtualMemory s_pfnPrefetch = NULL;
            static int s_pf_inited = 0;
            if (!s_pf_inited) {
                HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");
                if (hKernel32) {
                    s_pfnPrefetch = (pfn_PrefetchVirtualMemory)(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");
                }
                s_pf_inited = 1;
            }
            if (s_pfnPrefetch) {
                GGML_WIN32_MEMORY_RANGE_ENTRY entries[512];
                const size_t exp_size = (size_t) nb02;
                const int32_t to_prefetch = (n_act < 512) ? n_act : 512;
                const int moe_kind_pf = g_atlas_ram_cache_active ? atlas_parse_moe_kind(src0->name) : -1;
                int n_entries = 0;
                for (int32_t a = 0; a < to_prefetch; ++a) {
                    const int cur_a = active_experts[a];
                    const char * raw_ptr = (const char *) src0->data + (size_t) cur_a * nb02;
                    const char * res_ptr = atlas_resolve_expert_ptr_fast(src0, moe_kind_pf, layer_multi, cur_a, nb02);
                    if (res_ptr != raw_ptr) {
                        continue; // already resident in Tier-1 RAM cache
                    }
                    char * cur_ptr = (char *) res_ptr;
                    if (n_entries > 0) {
                        char * prev_end = (char *) entries[n_entries - 1].VirtualAddress + entries[n_entries - 1].NumberOfBytes;
                        // Coalesce adjacent or near-contiguous experts (<= 64KB page gap) into single large sequential DMA block
                        if (cur_ptr == prev_end || (cur_ptr > prev_end && (size_t)(cur_ptr - prev_end) <= 65536)) {
                            entries[n_entries - 1].NumberOfBytes = (size_t)((cur_ptr + exp_size) - (char *) entries[n_entries - 1].VirtualAddress);
                            continue;
                        }
                    }
                    if (n_entries < 512) {
                        entries[n_entries].VirtualAddress = (PVOID) cur_ptr;
                        entries[n_entries].NumberOfBytes  = exp_size;
                        n_entries++;
                    }
                }
                if (n_entries > 0) {
                    s_pfnPrefetch(GetCurrentProcess(), (ULONG_PTR) n_entries, entries, 0);
                }
            }
        }
#endif
    }

    // Zero skipped/pruned slots in dst cooperatively across all threads
    {
        const int64_t nr0_multi = ne01;
        const int64_t total_slots = ids->ne[1] * (int64_t) n_ids;
        const int64_t slot_begin = (int64_t) ith * total_slots / nth;
        const int64_t slot_end   = (int64_t) (ith + 1) * total_slots / nth;

        for (int64_t s = slot_begin; s < slot_end; ++s) {
            const int64_t iid1 = s / n_ids;
            const int id = (int) (s % n_ids);
            if (is_122b_pf || id >= keep_k) {
                float * dst_col = (float *) ((char *) dst->data + (size_t) id * nb1 + (size_t) iid1 * nb2);
                memset(dst_col, 0, (size_t) nr0_multi * sizeof(float));
            } else {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
                const int gpu_hit_multi = (use_gpu_bypass_multi && i02 >= 0 &&
                    ((g_atlas_gpu_cache_active && i02 < 512 && atlas_cpu_lut_get_slot(layer_multi, i02) >= 0) ||
                     atlas_cpu_is_gpu_miss_rank(coexec_active_multi, layer_multi, i02, id, iid1, gpu_miss_mask_multi))) ? 1 : 0;
                if (i02 < 0 || i02 >= n_as || gpu_hit_multi) {
                    float * dst_col = (float *) ((char *) dst->data + (size_t) id * nb1 + (size_t) iid1 * nb2);
                    memset(dst_col, 0, (size_t) nr0_multi * sizeof(float));
                }
            }
        }
    }

    ggml_barrier(params->threadpool);

    const int32_t n_act = *n_active_ptr;
    const int moe_kind_multi = (g_atlas_ram_cache_active || ggml_atlas_aexp_is_active()) ? atlas_parse_moe_kind(src0->name) : -1;
    const int aexp_active_multi = (ggml_atlas_aexp_is_active() && moe_kind_multi >= 0 && layer_multi >= 0 && layer_multi < GGML_ATLAS_MAX_LAYERS) ? 1 : 0;

    if (n_act >= nth) {
        // Expert-level contiguous partitioning across threads:
        // Each thread processes full experts sequentially. Eliminates false sharing on dst cache lines,
        // cuts per-op function calls by 8x, and transforms I/O into 8 long monotonic sequential streams.
        const int32_t a_start = (int32_t) ith * n_act / nth;
        const int32_t a_end   = (int32_t) (ith + 1) * n_act / nth;

#if defined(__linux__)
        if (a_end > a_start && !aexp_active_multi) {
            struct { char * base; size_t len; } entries[16];
            const size_t exp_size = (size_t) nb02;
            const int32_t max_th_pf = (n_as <= 256) ? 4 : 8;
            const int32_t pf_end = (a_end - a_start > max_th_pf) ? (a_start + max_th_pf) : a_end;
            int n_entries = 0;
            for (int32_t a = a_start; a < pf_end; ++a) {
                const int cur_a = active_experts[a];
                const char * raw_ptr = (const char *) src0->data + (size_t) cur_a * nb02;
                const char * res_ptr = atlas_resolve_expert_ptr_fast(src0, moe_kind_multi, layer_multi, cur_a, nb02);
                if (res_ptr != raw_ptr) {
                    continue; // already resident in Tier-1 RAM cache
                }
                char * cur_ptr = (char *) res_ptr;
                if (n_entries > 0) {
                    char * prev_end = entries[n_entries - 1].base + entries[n_entries - 1].len;
                    if (cur_ptr == prev_end || (cur_ptr > prev_end && (size_t)(cur_ptr - prev_end) <= 65536)) {
                        entries[n_entries - 1].len = (size_t)((cur_ptr + exp_size) - entries[n_entries - 1].base);
                        continue;
                    }
                }
                if (n_entries < 16) {
                    entries[n_entries].base = cur_ptr;
                    entries[n_entries].len  = exp_size;
                    n_entries++;
                }
            }
            for (int i = 0; i < n_entries; ++i) {
                uintptr_t addr = (uintptr_t) entries[i].base;
                uintptr_t aligned = addr & ~(uintptr_t)4095;
                size_t len = entries[i].len + (size_t)(addr - aligned);
                madvise((void *)aligned, len, MADV_WILLNEED);
            }
        }
#endif

        for (int32_t a_idx = a_start; a_idx < a_end; ++a_idx) {
            const int cur_a = active_experts[a_idx];
            const int64_t cne1 = matrix_row_counts[cur_a];

            if (cne1 == 0) continue;

            // Pipeline software prefetch for the next expert assigned to this thread (resolved RAM ptr when cached)
#if defined(__x86_64__) || defined(_M_X64)
            if (!aexp_active_multi && a_idx + 1 < a_end) {
                const int next_a = active_experts[a_idx + 1];
                const char * next_src0 = atlas_resolve_expert_ptr_fast(src0, moe_kind_multi, layer_multi, next_a, nb02);
                _mm_prefetch(next_src0, _MM_HINT_T1);
                _mm_prefetch(next_src0 + 64, _MM_HINT_T1);
                _mm_prefetch(next_src0 + 128, _MM_HINT_T1);
                _mm_prefetch(next_src0 + 192, _MM_HINT_T1);
            }
#endif

            if (iqp && ggml_cpu_iqp_mul_mat_id_min_batch(cne1)) {
                struct ggml_compute_params params_single = *params;
                params_single.ith = 0;
                params_single.nth = 1;
                void * th_panel = (char *) iqp_panels + (size_t) ith * ggml_cpu_iqp_scratch_size(dst);
                ggml_compute_forward_mul_mat_id_iqp(&params_single, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0),
                                                    th_panel);
                continue;
            }

            enum ggml_type eff_type = type;
            size_t eff_nb01 = nb01;
            const char * src0_cur = atlas_resolve_expert_aexp(src0, moe_kind_multi, layer_multi, cur_a, nb02, nb01, &eff_type, &eff_nb01);
            const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
            const size_t row_size = ggml_row_size(vec_dot_type, ne10);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                0, ne01, 0, cne1,
                src0_cur, matrix_rows, row_size, src1_cont, wdata,
                eff_type, eff_nb01
            );
        }
    } else {
        for (int32_t a_idx = 0; a_idx < n_act; ++a_idx) {
            const int cur_a = active_experts[a_idx];
            const int64_t cne1 = matrix_row_counts[cur_a];

            if (cne1 == 0) {
                continue;
            }

#if defined(__x86_64__) || defined(_M_X64)
            if (!aexp_active_multi && a_idx + 1 < n_act) {
                const int next_a = active_experts[a_idx + 1];
                const char * next_src0 = atlas_resolve_expert_ptr_fast(src0, moe_kind_multi, layer_multi, next_a, nb02);
                _mm_prefetch(next_src0, _MM_HINT_T1);
                _mm_prefetch(next_src0 + 64, _MM_HINT_T1);
            }
#endif

            if (iqp && ggml_cpu_iqp_mul_mat_id_min_batch(cne1)) {
                ggml_compute_forward_mul_mat_id_iqp(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0),
                                                    iqp_panels);

                continue;
            }

            enum ggml_type eff_type = type;
            size_t eff_nb01 = nb01;
            const char * src0_cur = atlas_resolve_expert_aexp(src0, moe_kind_multi, layer_multi, cur_a, nb02, nb01, &eff_type, &eff_nb01);
            const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
            const size_t row_size = ggml_row_size(vec_dot_type, ne10);

            const int64_t nr0 = ne01;
            const int64_t nr1 = cne1;

            int64_t ir0_start = 0, ir0_end = 0;
            atlas_partition_rows_cl64(nr0, ith, nth, &ir0_start, &ir0_end);

            if (ir0_start < ir0_end) {
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, cur_a,
                    ir0_start, ir0_end, 0, nr1,
                    src0_cur, matrix_rows, row_size, src1_cont, wdata,
                    eff_type, eff_nb01
                );
            }
        }
    }
    if (g_atlas_deep_telem && ith == 0) {
        int64_t dt = ggml_time_us() - t_entry_us;
        int layer = -1;
        if (src0->name[0] == 'b' && src0->name[1] == 'l' && src0->name[2] == 'k' && src0->name[3] == '.') {
            sscanf(src0->name, "blk.%d", &layer);
        }
        if (layer >= 0 && layer < 48) {
            if (g_atlas_record_cpu_moe_us) g_atlas_record_cpu_moe_us(layer, t_entry_us, dt, 0);
        }
        static int64_t s_accum_fallback = 0;
        static int s_count_fallback = 0;
        s_accum_fallback += dt;
        s_count_fallback++;
        if (s_count_fallback % 96 == 0) {
            fprintf(stderr, "[PROFILE_MMID_FALLBACK] 96 calls: %.2f ms (ne[1]=%lld)\n", s_accum_fallback / 1000.0, (long long)ids->ne[1]);
            s_accum_fallback = 0;
        }
    }
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ADD1:
            {
                ggml_compute_forward_add1(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_INF:
            {
                ggml_compute_forward_diag_mask_inf(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
            {
                ggml_compute_forward_diag_mask_zero(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
        case GGML_OP_SET_ROWS:
            {
                // FIXME: get_rows can use additional threads, but the cost of launching additional threads
                // decreases performance with GPU offloading
                //n_tasks = n_threads;
                n_tasks = 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                case GGML_OP_ADD1:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;

                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }

                        // the IQ panel path needs one scratch panel per thread past the q8_K rows
                        if (ggml_cpu_iqp_supports_mul_mat(node)) {
                            cur = GGML_PAD(cur, 64) + n_tasks * ggml_cpu_iqp_scratch_size(node);
                        }
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // the IQ panel path needs one scratch panel per thread on top of that
                        if (ggml_cpu_iqp_supports_mul_mat_id(node)) {
                            cur += n_tasks * ggml_cpu_iqp_scratch_size(node) + 64;
                        }
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if (node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12 * ne13;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v = node->src[2]->ne[0];
                        const int64_t K   = ggml_get_op_params_i32(node, 0);
                        const int64_t per_thread = S_v + (K > 1 ? S_v * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // Keep OpenMP threads active across sub-millisecond GPU attention transitions
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200");
#else
                setenv("KMP_BLOCKTIME", "200", 0);
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}

void (*g_atlas_record_cpu_moe_us)(int layer, int64_t start_us, int64_t duration_us, uint64_t logical_bytes) = NULL;
void (*g_atlas_record_moe_experts)(int layer, int n_ids, const int32_t * ids, int is_decode) = NULL;
void (*g_atlas_signal_lookahead_preduction)(int layer, const void * cur_hidden) = NULL;

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_cpu_moe_callback(void (*cb)(int, int64_t, int64_t, uint64_t)) {
    g_atlas_record_cpu_moe_us = cb;
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_moe_experts_callback(void (*cb)(int, int, const int32_t *, int)) {
    g_atlas_record_moe_experts = cb;
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_lookahead_preduction_callback(void (*cb)(int, const void *)) {
    g_atlas_signal_lookahead_preduction = cb;
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_entropy_k(int layer, int keep_k) {
    if (layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS) {
        g_atlas_layer_adaptive_k[layer] = keep_k;
        ggml_atlas_set_moe_layer_adaptive_k(layer, keep_k);
    }
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_sync_gpu_slot_lut(const int16_t * lut) {
    if (lut) {
        atlas_init_gpu_slot_lut();
        // Serialized seqlock write: odd epoch while updating, even epoch when stable.
        atlas_cpu_lut_wlock_acquire();
        atlas_cpu_lut_epoch_inc();
        for (int l = 0; l < 48; ++l) {
            for (int e = 0; e < 512; ++e) {
                const int16_t s = lut[(size_t) l * 512u + (size_t) e];
                atlas_cpu_lut_store_raw(l, e, s);
                ggml_atlas_set_vram_resident_bit(l, e, s >= 0 ? 1 : 0);
            }
        }
        for (int l = 48; l < GGML_ATLAS_MAX_LAYERS; ++l) {
            for (int e = 0; e < 512; ++e) {
                atlas_cpu_lut_store_raw(l, e, -1);
                ggml_atlas_set_vram_resident_bit(l, e, 0);
            }
        }
        atlas_cpu_lut_epoch_inc();
        atlas_cpu_lut_wlock_release();
    }
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_expert_gpu_slot(int layer, int expert, int16_t slot) {
    if (layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS && expert >= 0 && expert < 512) {
        atlas_init_gpu_slot_lut();
        atlas_cpu_lut_wlock_acquire();
        atlas_cpu_lut_epoch_inc();
        atlas_cpu_lut_store_raw(layer, expert, slot);
        ggml_atlas_set_vram_resident_bit(layer, expert, slot >= 0 ? 1 : 0);
        atlas_cpu_lut_epoch_inc();
        atlas_cpu_lut_wlock_release();
    }
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_reset_decode_step(void) {
    s_decode_step = 0;
    for (int l = 0; l < GGML_ATLAS_MAX_LAYERS; ++l) {
        g_atlas_layer_adaptive_k[l] = 0;
    }
    ggml_atlas_reset_moe_decode_state();
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_is_decode(int is_decode) {
    g_atlas_is_decode = is_decode;
    ggml_atlas_set_moe_decode_state(is_decode, s_decode_step);
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_gpu_cache_active(int active) {
    g_atlas_gpu_cache_active = active ? 1 : 0;
    atlas_cpu_lut_epoch_inc();
    atlas_cpu_lut_epoch_inc();
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void ggml_cpu_atlas_set_gpu_layer_mask(uint64_t mask) {
    g_atlas_gpu_layer_mask = mask;
    atlas_cpu_lut_epoch_inc();
    atlas_cpu_lut_epoch_inc();
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
uint64_t ggml_cpu_atlas_get_gpu_layer_mask(void) {
    return g_atlas_gpu_layer_mask;
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_gpu_layer_mask(uint64_t mask) {
    ggml_cpu_atlas_set_gpu_layer_mask(mask);
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
uint64_t atlas_get_gpu_layer_mask(void) {
    return ggml_cpu_atlas_get_gpu_layer_mask();
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_ram_cache_active(int active) {
    g_atlas_ram_cache_active = active ? 1 : 0;
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void atlas_set_ram_expert_ptr(int kind, int layer, int expert, const void * ptr) {
    if (kind >= 0 && kind < 3 && layer >= 0 && layer < GGML_ATLAS_MAX_LAYERS && expert >= 0 && expert < 512) {
        g_atlas_ram_expert_ptrs[kind][layer][expert] = ptr;
    }
}

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
double atlas_cpu_bench_quant_kernels(int ggml_type_id, int ncols, int iters) {
    if (ggml_type_id < 0 || ggml_type_id >= GGML_TYPE_COUNT || ncols <= 0) return 0.0;
    const enum ggml_type t = (enum ggml_type) ggml_type_id;
    const enum ggml_type vt = type_traits_cpu[t].vec_dot_type;
    const ggml_vec_dot_t vdot = type_traits_cpu[t].vec_dot;
    if (!vdot || vt == GGML_TYPE_COUNT) return 0.0;

    const int n_rows = 64;
    const size_t row_x_sz = ggml_row_size(t, ncols);
    const size_t row_y_sz = ggml_row_size(vt, ncols);
    if (row_x_sz == 0 || row_y_sz == 0) return 0.0;

    void * bx = calloc((size_t) n_rows, row_x_sz);
    void * by = calloc(1, row_y_sz);
    float * out = (float *) calloc((size_t) n_rows, sizeof(float));
    if (!bx || !by || !out) {
        free(bx); free(by); free(out);
        return 0.0;
    }

    const int n_iters = (iters > 0) ? iters : 64;
#if ATLAS_HAS_X86_KERNELS
    #define ATLAS_BENCH_RUN_ONCE() do { \
        if (t == GGML_TYPE_IQ4_XS) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq4_xs_q8_K_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_IQ3_S) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq3_s_q8_K_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_IQ3_XXS) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq3_xxs_q8_K_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_Q2_0) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_q2_0_q8_0_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_IQ4_NL) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq4_nl_q8_0_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_IQ2_XXS) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq2_xxs_q8_K_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_IQ2_XS) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq2_xs_q8_K_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else if (t == GGML_TYPE_IQ2_S) { \
            for (int r = 0; r + 3 < n_rows; r += 4) ggml_vec_dot_iq2_s_q8_K_x4(ncols, &out[r], sizeof(float), (const char *)bx + (size_t)r * row_x_sz, row_x_sz, by, 0, 4); \
        } else { \
            for (int r = 0; r < n_rows; ++r) vdot(ncols, &out[r], 0, (const char *)bx + (size_t)r * row_x_sz, 0, by, 0, 1); \
        } \
    } while (0)
#else
    #define ATLAS_BENCH_RUN_ONCE() do { \
        for (int r = 0; r < n_rows; ++r) vdot(ncols, &out[r], 0, (const char *)bx + (size_t)r * row_x_sz, 0, by, 0, 1); \
    } while (0)
#endif
    ATLAS_BENCH_RUN_ONCE();
    const int64_t t0 = ggml_time_us();
    for (int it = 0; it < n_iters; ++it) {
        ATLAS_BENCH_RUN_ONCE();
    }
    #undef ATLAS_BENCH_RUN_ONCE
    const int64_t dt_us = ggml_time_us() - t0;
    free(bx);
    free(by);
    free(out);
    if (dt_us <= 0) return 0.0;
    const double bytes_total = (double) n_iters * (double) n_rows * (double) row_x_sz;
    return (bytes_total / (1024.0 * 1024.0 * 1024.0)) / ((double) dt_us * 1e-6);
}


