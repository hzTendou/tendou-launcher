static constexpr __host__ __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config_blackwell(ggml_type type, int J, bool fallback) {
#define BLACKWELL_MMQ_SMALL_AND_LARGE(type_, sram_layout_, k_vram_)                                    \
    CASE((type_), 128, 2,  64,   8, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 128, 2,  64,  16, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 128, 2,  64,  24, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 128, 2,  64,  32, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 128, 2,  64,  48, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 128, 2,  64,  64, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 256, 1, 128, 128, (sram_layout_), (k_vram_), true, true);                            \
    CASE((type_), 128, 2,  64,   8, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 128, 2,  64,  16, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 128, 2,  64,  24, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 128, 2,  64,  32, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 128, 2,  64,  40, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 128, 2,  64,  48, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 128, 2,  64,  64, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 256, 1, 128,  80, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 256, 1, 128,  96, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 256, 1, 128, 112, (sram_layout_), (k_vram_), true, false);                           \
    CASE((type_), 256, 1, 128, 128, (sram_layout_), (k_vram_), true, false)

    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_MXFP4,   GGML_CUDA_MMQ_SRAM_LAYOUT_FP4,  MMQ_ITER_K_FP4);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_NVFP4,   GGML_CUDA_MMQ_SRAM_LAYOUT_FP4,  MMQ_ITER_K_FP4);

    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q1_0,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q2_0,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q4_0,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q4_1,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q5_0,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q5_1,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q8_0,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);

    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q2_K,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q2_K, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q3_K,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q4_K,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q5_K,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_Q6_K,    GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K, MMQ_ITER_K);

    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ1_S,   GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ2_XXS, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ2_XS,  GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ2_S,   GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ3_XXS, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ3_S,   GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ4_XS,  GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);
    BLACKWELL_MMQ_SMALL_AND_LARGE(GGML_TYPE_IQ4_NL,  GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K);

#undef BLACKWELL_MMQ_SMALL_AND_LARGE
    return ggml_cuda_mmq_get_config_ampere(type, J, fallback);
}
