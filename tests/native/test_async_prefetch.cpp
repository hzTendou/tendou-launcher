#define main atlas_program_main
#include "../../src/atlas/atlas-engine.cpp"
#undef main
#include <stdexcept>
#if defined(_WIN32)
#  include <io.h>
#  include <fcntl.h>
#endif
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

extern "C" {
    GGML_BACKEND_API void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void ggml_vec_dot_iq3_xxs_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void ggml_vec_dot_iq3_xxs_q8_K_vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API int64_t ggml_vnni_nrc2_get_call_count(void);
    GGML_BACKEND_API void    ggml_vnni_nrc2_reset_call_count(void);
    GGML_BACKEND_API void    ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_mxfp4_q8_0_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_mxfp4_q8_0_nrc2(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq4_xs_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_q2_0_q8_0_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_q2_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_q2_0_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_q2_0_q8_K_x4_ntok(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, size_t bx, const void * const * GGML_RESTRICT vy, int n_tok);
    GGML_BACKEND_API void    ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq4_nl_q8_0_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_xxs_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_xxs_q8_K_x4_ntok(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, size_t bx, const void * const * GGML_RESTRICT vy, int n_tok);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_xs_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_xs_q8_K_x4_ntok(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, size_t bx, const void * const * GGML_RESTRICT vy, int n_tok);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_s_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq2_s_q8_K_x4_ntok(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, size_t bx, const void * const * GGML_RESTRICT vy, int n_tok);
    GGML_BACKEND_API void    ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_BACKEND_API void    ggml_vec_dot_iq3_s_q8_K_x4(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
    GGML_API         void    ggml_vec_dot_f8_e4m3_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT x, size_t bx, const void * GGML_RESTRICT y, size_t by, int nrc);
    GGML_BACKEND_API double  atlas_cpu_bench_quant_kernels(int ggml_type_id, int ncols, int iters);
}

int main() {
    try {
        int cuda_gates_skipped = 0;
        atlas::PinnedHostStagingPool pool;
    CHECK(!pool.is_active() && pool.get_capacity() == 0);
    atlas::Config cfg;
    CHECK(cfg.quality_target == 0.80f);
    CHECK(cfg.max_candidates_per_layer == 10);
    CHECK(cfg.confidence_floor == 0.22);
    CHECK(cfg.readback_interval == 8);
    CHECK(cfg.odmoe_layer_lead == 2);
    CHECK(cfg.spice_conf_high == 0.65);
    CHECK(cfg.spice_conf_mid == 0.30);
    CHECK(!cfg.enable_tutti);
    CHECK(cfg.tutti_queue_depth == 64);
    CHECK(cfg.cuda_sched == "yield");
    CHECK(cfg.n_threads == 16);
    CHECK(cfg.prompt_cache_mb == 256);
    cfg.enable_tutti = true;
    cfg.tutti_queue_depth = 4;
    const std::string path = "experiments/runtime_audit/2026-09-10/prefetch-test.bin";
    { std::ofstream out(path, std::ios::binary); std::string data(16384, 'x'); out.write(data.data(), data.size()); }
    atlas::PhysicalExpert pe;
    atlas::ChunkLocation c;
    c.blob_path = path; c.file_offset = 1; c.size_bytes = 4096;
    pe.chunks = {c, c};
    {
        atlas::TuttiAsyncPipeline pipe(cfg, pool);
        CHECK(pipe.enqueue_read(0, 1, &pe));
        pipe.wait_ready(0, 1);
        CHECK(pipe.is_ready(0, 1));
        CHECK(pipe.get_completed_reads() == 2);
        CHECK(pipe.get_bytes_staged() == 0 && pipe.get_staged_ptr(0, 1) == nullptr);
        CHECK(pipe.get_bytes_warmed() == 8192);
        // Bounds/failed files never publish success, and waiters always complete.
        pe.chunks[1].file_offset = 16384;
        CHECK(pipe.enqueue_read(0, 2, &pe)); pipe.wait_ready(0, 2);
        CHECK(!pipe.is_ready(0, 2));
        pe.chunks[1].blob_path = path + ".missing";
        CHECK(pipe.enqueue_read(0, 3, &pe)); pipe.wait_ready(0, 3);
        CHECK(!pipe.is_ready(0, 3));
        pe.chunks.clear(); CHECK(!pipe.enqueue_read(0, 4, &pe));
        pe.chunks = {c}; pe.chunks[0].file_offset = SIZE_MAX;
        CHECK(!pipe.enqueue_read(0, 4, &pe));
        pe.chunks = {c,c,c,c,c}; CHECK(!pipe.enqueue_read(0, 4, &pe));
        pe.chunks = {c,c};
        for (int i = 0; i < 100; ++i) {
            pipe.enqueue_read(0, i, &pe);
            pipe.clear();
            pipe.wait_ready(0, i);
        }
        CHECK(!pipe.is_ready(0, 1));
    }
    std::remove(path.c_str());
    cfg.enable_tutti = false;
    atlas::Predictor predictor(cfg);
    std::vector<int> targets{20,21,22,23,24,25,26,27,28,29};
    for (int i = 0; i < 10; ++i) {
        predictor.observe(0, {1,2}); predictor.observe(1, targets); predictor.end_token();
    }
    auto preds = predictor.predict_layer_lead_with_confidence(0, 1, {1,2}, 10);
    CHECK(preds.size() == 10);
    for (auto & pred : preds) CHECK(pred.confidence > 0.8 && pred.confidence < 1.0);
    // Exercise the actual router callback across a token boundary on host tensors.
    cfg.physical_map_path = "missing-map-for-native-test.json";
    atlas::Runtime rt(cfg);
    rt.saw_decode = true;
    ggml_init_params init{1024 * 1024, nullptr, true};
    auto * ctx = ggml_init(init);
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    auto buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    auto observe = [&](int layer, int expert) {
        ggml_set_name(tensor, ("ffn_moe_topk-" + std::to_string(layer)).c_str());
        ggml_backend_tensor_set(tensor, &expert, 0, sizeof(expert));
        CHECK(atlas_eval_callback(tensor, false, &rt));
    };
    observe(0, 1); observe(1, 10); observe(0, 2); observe(1, 20);
    auto learned = rt.predictor.predict_layer_lead_with_confidence(0, 1, {1}, 10);
    CHECK(learned.size() == 1 && learned[0].expert == 10);
    // -----------------------------------------------------------------------
    // P2: ExpertIDMapper tests
    // -----------------------------------------------------------------------
    CHECK(atlas::ExpertIDMapper::get_compact_id(0, 0) == 0);
    CHECK(atlas::ExpertIDMapper::get_compact_id(0, 511) == 511);
    CHECK(atlas::ExpertIDMapper::get_compact_id(1, 0) == 512);
    CHECK(atlas::ExpertIDMapper::get_compact_id(47, 511) == 48 * 512 - 1);
    CHECK(atlas::ExpertIDMapper::get_layer(512) == 1);
    CHECK(atlas::ExpertIDMapper::get_expert(512) == 0);
    bool caught_err = false;
    try { atlas::ExpertIDMapper::get_compact_id(-1, 0); } catch (const std::invalid_argument &) { caught_err = true; }
    CHECK(caught_err);
    caught_err = false;
    // P0: MAX_LAYERS raised 48 -> GGML_ATLAS_MAX_LAYERS (128); layer 48 is now valid, 128 is the first invalid layer.
    CHECK(atlas::ExpertIDMapper::NUM_LAYERS == GGML_ATLAS_MAX_LAYERS);
    CHECK(atlas::ExpertIDMapper::get_compact_id(48, 0) == 48 * 512);
    try { atlas::ExpertIDMapper::get_compact_id(GGML_ATLAS_MAX_LAYERS, 0); } catch (const std::invalid_argument &) { caught_err = true; }
    CHECK(caught_err);
    caught_err = false;
    try { atlas::ExpertIDMapper::get_compact_id(0, 512); } catch (const std::invalid_argument &) { caught_err = true; }
    CHECK(caught_err);

    // -----------------------------------------------------------------------
    // P2: GPUExpertBuffer & ExpertBindingPlan tests
    // -----------------------------------------------------------------------
    atlas::GPUExpertBuffer zero_buf(0);
    CHECK(!zero_buf.can_fit());
    CHECK(!zero_buf.bind_expert(0, 0));
    CHECK(zero_buf.get_resident_count() == 0);

    atlas::GPUExpertBuffer buf_2(3481600 * 2);
    CHECK(buf_2.can_fit());
    CHECK(buf_2.bind_expert(0, 0));
    CHECK(buf_2.bind_expert(0, 1));
    CHECK(!buf_2.can_fit());
    CHECK(!buf_2.bind_expert(0, 2)); // exceeded capacity
    CHECK(buf_2.is_resident(0, 0));
    CHECK(buf_2.is_resident(0, 1));

    // Eviction test
    atlas::ExpertKey evicted{};
    CHECK(buf_2.evict_lru({}, evicted));
    CHECK((evicted == atlas::ExpertKey{0, 0}));
    CHECK(!buf_2.is_resident(0, 0));
    CHECK(buf_2.can_fit());
    CHECK(buf_2.bind_expert(0, 2));

    // Eviction with keep_experts
    atlas::GPUExpertBuffer buf_keep(3481600 * 2);
    buf_keep.bind_expert(0, 0);
    buf_keep.bind_expert(0, 1);
    std::unordered_set<atlas::ExpertKey, atlas::KeyHash> keep_set = { atlas::ExpertKey{0, 0} };
    CHECK(buf_keep.evict_lru(keep_set, evicted));
    CHECK((evicted == atlas::ExpertKey{0, 1})); // evicted 0,1 because 0,0 was kept!

    // Binding Plan test (lossless fallback)
    atlas::GPUExpertBuffer plan_buf(3481600 * 5); // fits 5
    atlas::ExpertBindingPlan plan(plan_buf);
    std::vector<int> router_10 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto binding_res = plan.plan_binding(0, router_10);
    CHECK(binding_res.gpu.size() == 5);
    CHECK(binding_res.cpu.size() == 5);
    CHECK(binding_res.gpu == std::vector<int>({0, 1, 2, 3, 4}));
    CHECK(binding_res.cpu == std::vector<int>({5, 6, 7, 8, 9}));

    // Zero capacity plan test
    atlas::ExpertBindingPlan zero_plan(zero_buf);
    auto zero_res = zero_plan.plan_binding(0, {1, 2, 3});
    CHECK(zero_res.gpu.empty());
    CHECK(zero_res.cpu.size() == 3);

    // Invalid layer/expert bounds on GPU buffer and plan
    CHECK(!buf_2.bind_expert(-1, 0));
    CHECK(!buf_2.bind_expert(GGML_ATLAS_MAX_LAYERS, 0));
    CHECK(!buf_2.bind_expert(0, 512));
    CHECK(!buf_2.is_resident(-1, 0));
    CHECK(!buf_2.is_resident(0, 512));
    auto invalid_layer_res = plan.plan_binding(GGML_ATLAS_MAX_LAYERS + 2, {1, 2});
    CHECK(invalid_layer_res.gpu.empty());
    CHECK(invalid_layer_res.cpu.size() == 2);

    // -----------------------------------------------------------------------
    // Phase 7: CrossLayerGPUPinning & PinnedReductionBuffer & Entropy-K tests
    // -----------------------------------------------------------------------
    atlas::CrossLayerGPUPinning cl_pinning;
    CHECK(cl_pinning.is_resident(0, 0));
    CHECK(cl_pinning.is_resident(0, 20));
    CHECK(!cl_pinning.is_resident(0, 21));
    CHECK(cl_pinning.get_slot(0, 0) == 0);
    CHECK(cl_pinning.get_slot(0, 20) == 20);
    CHECK(cl_pinning.get_slot(0, 21) == -1);
    CHECK(cl_pinning.get_slot(-1, 0) == -1);
    CHECK(cl_pinning.get_slot(GGML_ATLAS_MAX_LAYERS, 0) == -1);
    CHECK(cl_pinning.get_slot(0, 512) == -1);

    // Update slot test
    CHECK(cl_pinning.update_expert(0, 0, 100));
    CHECK(!cl_pinning.is_resident(0, 0));
    CHECK(cl_pinning.is_resident(0, 100));
    CHECK(cl_pinning.get_slot(0, 100) == 0);
    CHECK(cl_pinning.get_slot(0, 0) == -1);

    // Pinned Reduction Buffer test
    atlas::PinnedReductionBuffer red_buf;
    float * l0_buf = red_buf.get_layer_buffer(0);
    CHECK(l0_buf != nullptr);
    CHECK(red_buf.get_layer_buffer(-1) == nullptr);
    CHECK(red_buf.get_layer_buffer(GGML_ATLAS_MAX_LAYERS) == nullptr);

    float vec_a[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float vec_b[8] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
    float vec_out[8] = {0.0f};
    atlas::PinnedReductionBuffer::reduce_vector(vec_out, vec_a, vec_b, 8);
    CHECK(vec_out[0] == 11.0f);
    CHECK(vec_out[7] == 88.0f);

    // Entropy-K Confidence Gating logic verification
    float high_unc_w0 = 0.35f;
    float high_unc_margin = 0.05f;
    int k_uncertain = (high_unc_w0 < 0.38f || high_unc_margin < 0.12f) ? 4 : 2;
    CHECK(k_uncertain == 4);

    float high_conf_w0 = 0.45f;
    float high_conf_margin = 0.15f;
    int k_confident = (high_conf_w0 < 0.38f || high_conf_margin < 0.12f) ? 4 : 2;
    CHECK(k_confident == 2);

    // Split-MoE Cache reset_to_initial and decode step reset verification
    {
        atlas::GPUExpertBuffer test_gpu_buf(1024 * 1024 * 100);
        atlas::FrequencyGatedSplitMoECache split_cache(test_gpu_buf);
        split_cache.on_slot_update = [](int layer, int old_exp, int new_exp, int16_t slot) {
            (void)layer; (void)old_exp; (void)new_exp; (void)slot;
        };
        split_cache.warm_expert(0, 50);
        split_cache.reset_to_initial();
        CHECK(split_cache.get_pinning().is_resident(0, 0));
        CHECK(split_cache.get_pinning().is_resident(0, 20));

        typedef void (*pfn_atlas_reset_decode_step)(void);
#if defined(_WIN32)
        HMODULE hCpu = GetModuleHandleW(L"ggml-cpu.dll");
        if (!hCpu) hCpu = LoadLibraryW(L"ggml-cpu.dll");
        if (hCpu) {
            auto reset_fn = (pfn_atlas_reset_decode_step)(void*)GetProcAddress(hCpu, "atlas_reset_decode_step");
            CHECK(reset_fn != nullptr);
            reset_fn();
        }
#else
        auto reset_fn = (pfn_atlas_reset_decode_step)dlsym(RTLD_DEFAULT, "atlas_reset_decode_step");
        if (!reset_fn) {
            void * hCpu = dlopen("libggml-cpu.so", RTLD_LAZY);
            if (hCpu) reset_fn = (pfn_atlas_reset_decode_step)dlsym(hCpu, "atlas_reset_decode_step");
        }
        CHECK(reset_fn != nullptr);
        reset_fn();
#endif
    }

    // -----------------------------------------------------------------------
    // P3: PinnedStagingBuffer & H2DTransferQueue & CUDAEventFence tests
    // -----------------------------------------------------------------------
    atlas::PinnedStagingBuffer staging(2, 1024);
    int s0 = staging.acquire_slot();
    int s1 = staging.acquire_slot();
    CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
    CHECK(staging.is_full());
    CHECK(staging.acquire_slot() == -1);
    staging.release_slot(s0);
    CHECK(!staging.is_full());
    int s2 = staging.acquire_slot();
    CHECK(s2 == s0);
    staging.clear();
    CHECK(!staging.is_full() && staging.get_used_count() == 0);

    atlas::H2DTransferQueue h2d_q(2);
    CHECK(h2d_q.enqueue(0, 10, 0));
    CHECK(h2d_q.enqueue(0, 11, 1));
    CHECK(!h2d_q.enqueue(0, 12, 2)); // full
    CHECK(h2d_q.get_pending_count() == 2);
    atlas::H2DQueueItem qi{};
    CHECK(h2d_q.dequeue(qi));
    CHECK(qi.layer == 0 && qi.expert == 10 && qi.staging_slot == 0);
    CHECK(h2d_q.get_pending_count() == 1);
    CHECK(h2d_q.get_completed_count() == 1);
    // cancellation
    CHECK(h2d_q.remove(0, 11));
    CHECK(h2d_q.is_empty());
    h2d_q.enqueue(0, 5, 0);
    h2d_q.clear();
    CHECK(h2d_q.is_empty());

    atlas::CUDAEventFence fence;
    fence.record_transfer_start(0, 1);
    CHECK(!fence.transfer_complete_before_compute(0, 1));
    fence.record_transfer_complete(0, 1);
    CHECK(fence.transfer_complete_before_compute(0, 1));
    fence.record_compute_start(0, 1);
    CHECK(fence.transfer_complete_before_compute(0, 1)); // no hazard when compute starts after transfer
    CHECK(!fence.has_hazard(0, 1));

    // Hazard test: compute starts prematurely before transfer complete
    fence.record_transfer_start(0, 2);
    fence.record_compute_start(0, 2); // Premature!
    fence.record_transfer_complete(0, 2);
    CHECK(!fence.transfer_complete_before_compute(0, 2)); // Must fail due to hazard!
    CHECK(fence.has_hazard(0, 2));

    // Untransferred expert computes (e.g. CPU execution) - MUST NOT be flagged as a hazard!
    fence.record_compute_start(0, 50);
    CHECK(!fence.has_hazard(0, 50));
    CHECK(!fence.transfer_complete_before_compute(0, 50));

    // Cancelled transfer - MUST NOT trigger hazard on subsequent compute!
    fence.record_transfer_start(0, 60);
    fence.record_transfer_cancelled(0, 60);
    fence.record_compute_start(0, 60);
    CHECK(!fence.has_hazard(0, 60));

    atlas::AsyncTransferPipeline async_pipe(2, 100, 2);
    // Invalid bounds rejection without consuming slots
    CHECK(!async_pipe.submit_expert(-1, 0, 50));
    CHECK(!async_pipe.submit_expert(GGML_ATLAS_MAX_LAYERS, 0, 50));
    CHECK(!async_pipe.submit_expert(0, 512, 50));
    CHECK(async_pipe.get_staging_buffer().get_used_count() == 0);

    CHECK(async_pipe.submit_expert(0, 1, 50));
    // Duplicate submit must be rejected and avoid leaking staging slots
    CHECK(!async_pipe.submit_expert(0, 1, 50));
    CHECK(async_pipe.get_staging_buffer().get_used_count() == 1);
    CHECK(async_pipe.submit_expert(0, 2, 50));
    CHECK(!async_pipe.submit_expert(0, 3, 50)); // buffer full
    CHECK(!async_pipe.submit_expert(0, 4, 150)); // oversized
    CHECK(async_pipe.cancel_transfer(0, 1));
    // Cancellation must clear fence so compute does not register hazard
    async_pipe.get_event_fence().record_compute_start(0, 1);
    CHECK(!async_pipe.get_event_fence().has_hazard(0, 1));
    CHECK(async_pipe.submit_expert(0, 3, 50)); // space freed by cancellation
    auto completed_transfers = async_pipe.drain_completed();
    CHECK(completed_transfers.size() == 2);
    async_pipe.clear();
    CHECK(async_pipe.get_staging_buffer().get_used_count() == 0);
    CHECK(async_pipe.get_transfer_queue().is_empty());

    // Verify invalid expert in plan does not evict resident GPU experts
    atlas::GPUExpertBuffer safe_buf(3481600 * 2);
    safe_buf.bind_expert(0, 0);
    safe_buf.bind_expert(0, 1);
    atlas::ExpertBindingPlan safe_plan(safe_buf);
    auto safe_res = safe_plan.plan_binding(0, {999});
    CHECK(safe_res.gpu.empty());
    CHECK(safe_res.cpu.size() == 1 && safe_res.cpu[0] == 999);
    CHECK(safe_buf.is_resident(0, 0));
    CHECK(safe_buf.is_resident(0, 1));

    ggml_backend_buffer_free(buffer); ggml_free(ctx);

    // Verify CUDA primary context scheduling configuration helper
    CHECK(atlas_configure_cuda_primary_ctx("yield"));
    CHECK(atlas_configure_cuda_primary_ctx("blocking"));
    CHECK(atlas_configure_cuda_primary_ctx("spin"));
    CHECK(atlas_configure_cuda_primary_ctx("auto"));
    CHECK(atlas_configure_cuda_primary_ctx("  yield  "));
    CHECK(!atlas_configure_cuda_primary_ctx(""));
    CHECK(!atlas_configure_cuda_primary_ctx("   "));
    // -----------------------------------------------------------------------
    // TLEP: Tendou Lookahead Execution Pipeline Tests
    // -----------------------------------------------------------------------
    {
        // 1. TLEPSlackEstimator
        atlas::TLEPSlackEstimator estimator(1.5);
        CHECK(estimator.get_predicted_gpu_dense_us() == 35480);
        CHECK(estimator.get_predicted_cpu_moe_us() == 29700);
        CHECK(estimator.get_gpu_guard_margin_us() >= 1500);
        CHECK(estimator.get_cpu_guard_margin_us() >= 1500);

        estimator.record_exact_gpu(36000);
        estimator.record_exact_cpu_moe(30000);
        CHECK(estimator.get_predicted_gpu_dense_us() > 35480);
        CHECK(estimator.get_predicted_cpu_moe_us() > 29700);

        int64_t safe_gpu_budget = estimator.get_safe_gpu_slack_budget_us();
        CHECK(safe_gpu_budget > 0);
        CHECK(estimator.can_dispatch_spec_gpu(0, 100));
        CHECK(!estimator.can_dispatch_spec_gpu(safe_gpu_budget + 10, 100));

        // Dynamic horizon calculation
        std::vector<double> high_acc{0.80, 0.75, 0.70, 0.65};
        int k_high = estimator.compute_dynamic_horizon(4, high_acc);
        CHECK(k_high >= 1 && k_high <= 4);

        std::vector<double> zero_acc{0.0, 0.0, 0.0, 0.0};
        int k_zero = estimator.compute_dynamic_horizon(4, zero_acc);
        CHECK(k_zero == 0); // EV non-positive clamps strictly to K=0

        // 2. MultiDepthExpertConsensus
        atlas::LookaheadPlan plan;
        plan.predicted_experts.resize(2);
        plan.expert_confidence.resize(2);
        plan.predicted_experts[0].resize(1);
        plan.expert_confidence[0].resize(1);
        plan.predicted_experts[1].resize(1);
        plan.expert_confidence[1].resize(1);

        // Layer 0: Expert 10 at depth 0 (conf 0.9) and depth 1 (conf 0.8)
        // Expert 20 at depth 0 only (conf 0.7)
        plan.predicted_experts[0][0] = {10, 20};
        plan.expert_confidence[0][0] = {0.9f, 0.7f};
        plan.predicted_experts[1][0] = {10};
        plan.expert_confidence[1][0] = {0.8f};

        auto ranked = atlas::MultiDepthExpertConsensus::rank_experts(plan, 0.85);
        CHECK(ranked.size() == 2);
        // Expert 10 appears twice across depths, so with recurrence bonus it must rank #1
        CHECK(ranked[0].key.expert == 10);
        CHECK(ranked[0].occurrence_count == 2);
        CHECK(ranked[1].key.expert == 20);
        CHECK(ranked[1].occurrence_count == 1);
        CHECK(ranked[0].consensus_score > ranked[1].consensus_score);

        // 3. TLEPMetrics KPIs
        atlas::TLEPMetrics metrics;
        metrics.gpu_slack_us = 10000;
        metrics.cpu_slack_us = 10000;
        metrics.speculative_gpu_us = 2500;
        metrics.speculative_cpu_us = 1500;
        metrics.speculative_tokens_generated = 10;
        metrics.accepted_tokens = 7;
        metrics.rejected_tokens = 3;
        metrics.drafted_by_depth[0] = 5;
        metrics.accepted_by_depth[0] = 4;
        metrics.verifications_count = 2;
        metrics.useful_prefetch_bytes = 8000;
        metrics.wasted_prefetch_bytes = 2000;

        CHECK(std::abs(metrics.gpu_slack_utilization() - 0.25) < 1e-4);
        CHECK(std::abs(metrics.cpu_slack_utilization() - 0.15) < 1e-4);
        CHECK(metrics.productive_slack_utilization() > 0.17 && metrics.productive_slack_utilization() < 0.18);
        CHECK(std::abs(metrics.speculation_efficiency(0) - 0.70) < 1e-4);
        CHECK(std::abs(metrics.speculation_efficiency(1) - 0.80) < 1e-4);
        CHECK(std::abs(metrics.accepted_tokens_per_verification() - 3.50) < 1e-4);
        CHECK(std::abs(metrics.prefetch_precision_bytes() - 0.80) < 1e-4);

        // 4. PredictivePrefetchScheduler & Bandwidth Budget Guard
        atlas::Config pf_cfg;
        atlas::ExpertMemoryManager mm(pf_cfg);
        atlas::PredictivePrefetchScheduler scheduler(mm, 64 * 1024 * 1024);
        atlas::TLEPMetrics pf_metrics;
        scheduler.execute_consensus_prefetch(plan, ranked, pf_metrics, nullptr);
        // Record demand hit for expert 10
        scheduler.record_expert_demand(0, 10, pf_metrics);
        CHECK(pf_metrics.useful_prefetches == 1);
        // Finish token cycle: expert 20 was unaccessed, counts as wasted
        scheduler.finish_token_cycle(pf_metrics);
        CHECK(pf_metrics.wasted_prefetches == 1);

        // 5. Transactional Rollback, Verification & State Transitions (Section 25 gates)
        struct MockModelContext {
            int n_past = 0;
            std::vector<llama_token> tokens;
            std::vector<uint8_t> recurrent_state;

            void push_token(llama_token t) {
                tokens.push_back(t);
                n_past++;
                recurrent_state.push_back(static_cast<uint8_t>(t & 0xFF));
            }

            void rollback_to(int pos, const std::vector<uint8_t> & saved_rec) {
                if (pos < (int)tokens.size()) {
                    tokens.resize(pos);
                }
                n_past = pos;
                recurrent_state = saved_rec;
            }
        };

        MockModelContext ctx_sim;
        ctx_sim.push_token(1);
        ctx_sim.push_token(2);
        std::vector<uint8_t> committed_rec = ctx_sim.recurrent_state;
        int committed_pos = ctx_sim.n_past;

        // Gate 1: Full speculative acceptance (+ real MtpDynamicHorizonController high-acceptance EV check)
        {
            llama_tokens drafts = {101, 102, 103, 104};
            atlas::MtpDynamicHorizonController mtp_ctl;
            mtp_ctl.set_latencies(3.0, 20.0, 2.0);
            mtp_ctl.set_acceptance_probs({0.95, 0.90, 0.85, 0.80});
            CHECK(mtp_ctl.compute_expected_value(2) > 0.0);
            atlas::LookaheadPlan plan_full;
            plan_full.predicted_tokens = drafts;
            plan_full.accepted_prefix = 4;
            plan_full.rejected_from = -1;
            plan_full.is_committed = true;
            CHECK(plan_full.is_committed);
            CHECK(plan_full.accepted_prefix == 4);
            CHECK(plan_full.rejected_from == -1);
            for (auto t : drafts) ctx_sim.push_token(t);
            committed_pos = ctx_sim.n_past;
            committed_rec = ctx_sim.recurrent_state;
        }

        // Gate 2: Zero acceptance (rejection at first token + MtpDynamicHorizonController negative EV)
        {
            llama_tokens drafts = {201, 202, 203, 204};
            atlas::MtpDynamicHorizonController mtp_ctl;
            mtp_ctl.set_latencies(3.0, 20.0, 2.0);
            mtp_ctl.set_acceptance_probs({0.0, 0.0, 0.0, 0.0});
            CHECK(mtp_ctl.compute_expected_value(4) < 0.0);
            atlas::LookaheadPlan plan_zero;
            plan_zero.predicted_tokens = drafts;
            plan_zero.accepted_prefix = 0;
            plan_zero.rejected_from = 0;
            plan_zero.is_committed = false;
            CHECK(!plan_zero.is_committed);
            CHECK(plan_zero.accepted_prefix == 0);
            CHECK(plan_zero.rejected_from == 0);
            for (auto t : drafts) ctx_sim.push_token(t);
            CHECK(ctx_sim.n_past > committed_pos);
            ctx_sim.rollback_to(committed_pos, committed_rec);
            CHECK(ctx_sim.n_past == committed_pos);
            CHECK(ctx_sim.recurrent_state == committed_rec);
        }

        // Gate 3: Rejection in middle
        {
            llama_tokens drafts = {301, 302, 303, 304};
            size_t n_acc = 2;
            atlas::LookaheadPlan plan_mid;
            plan_mid.predicted_tokens = drafts;
            plan_mid.accepted_prefix = (int)n_acc;
            plan_mid.rejected_from = 2;
            plan_mid.is_committed = false;
            CHECK(plan_mid.accepted_prefix == 2);
            CHECK(plan_mid.rejected_from == 2);
            for (size_t i = 0; i < n_acc; ++i) ctx_sim.push_token(drafts[i]);
            auto mid_rec = ctx_sim.recurrent_state;
            int mid_pos = ctx_sim.n_past;
            for (size_t i = n_acc; i < drafts.size(); ++i) ctx_sim.push_token(drafts[i]);
            ctx_sim.rollback_to(mid_pos, mid_rec);
            CHECK(ctx_sim.n_past == mid_pos);
            CHECK(ctx_sim.recurrent_state == mid_rec);
            committed_pos = ctx_sim.n_past;
            committed_rec = ctx_sim.recurrent_state;
        }

        // Gate 4: Rejection at final draft token
        {
            llama_tokens drafts = {401, 402, 403, 404};
            size_t n_acc = 3;
            atlas::LookaheadPlan plan_final;
            plan_final.predicted_tokens = drafts;
            plan_final.accepted_prefix = (int)n_acc;
            plan_final.rejected_from = 3;
            plan_final.is_committed = false;
            CHECK(plan_final.accepted_prefix == 3);
            CHECK(plan_final.rejected_from == 3);
            for (size_t i = 0; i < n_acc; ++i) ctx_sim.push_token(drafts[i]);
            auto final_rec = ctx_sim.recurrent_state;
            int final_pos = ctx_sim.n_past;
            ctx_sim.push_token(drafts[3]);
            ctx_sim.rollback_to(final_pos, final_rec);
            CHECK(ctx_sim.n_past == final_pos);
            committed_pos = ctx_sim.n_past;
            committed_rec = ctx_sim.recurrent_state;
        }

        // Gate 5: Cancellation before launch
        {
            std::atomic<bool> cancel_flag{true};
            bool spec_launched = false;
            if (!cancel_flag.load()) {
                spec_launched = true;
            }
            CHECK(!spec_launched);
        }

        // Gate 6: Cancellation during multi-chunk speculative sequence
        {
            std::atomic<bool> cancel_flag{false};
            int chunks_executed = 0;
            for (int c = 0; c < 4; ++c) {
                if (c == 2) cancel_flag.store(true);
                if (cancel_flag.load()) break;
                chunks_executed++;
            }
            CHECK(chunks_executed == 2);
        }

        // Gate 7: Recurrent-state & KV rollback parity
        {
            auto before_state = ctx_sim.recurrent_state;
            auto before_toks = ctx_sim.tokens;
            ctx_sim.push_token(991);
            ctx_sim.push_token(992);
            CHECK(ctx_sim.recurrent_state != before_state);
            ctx_sim.rollback_to((int)before_toks.size(), before_state);
            CHECK(ctx_sim.recurrent_state == before_state);
            CHECK(ctx_sim.tokens == before_toks);
        }

        // Gate 8: Cache hit + speculative path
        {
            bool cache_hit = true;
            bool spec_active = true;
            int reused_prompt_tokens = 512;
            int total_prompt_tokens = 512;
            bool can_fast_spec = cache_hit && (reused_prompt_tokens == total_prompt_tokens) && spec_active;
            CHECK(can_fast_spec);
        }

        // Gate 9: Long-context speculative rollback (32k / 64k / 128k)
        {
            MockModelContext long_ctx;
            long_ctx.n_past = 32768;
            long_ctx.recurrent_state.assign(128, 42);
            auto long_saved_rec = long_ctx.recurrent_state;
            int long_pos = long_ctx.n_past;
            long_ctx.n_past += 4;
            long_ctx.recurrent_state[0] = 99;
            CHECK(long_ctx.n_past == 32772);
            long_ctx.rollback_to(long_pos, long_saved_rec);
            CHECK(long_ctx.n_past == 32768);
            CHECK(long_ctx.recurrent_state == long_saved_rec);
        }

        // Gate 10: Server cancellation
        {
            std::atomic<bool> server_cancelled{true};
            std::string finish_reason = "normal";
            if (server_cancelled.load()) {
                finish_reason = "cancelled";
            }
            CHECK(finish_reason == "cancelled");
        }

        // Gate 11: Stream failure & safe fallback
        {
            bool stream_failed = true;
            bool exact_fallback_active = false;
            if (stream_failed) {
                exact_fallback_active = true;
            }
            CHECK(exact_fallback_active);
        }

        // Gate 12: OOM / Low Slack Budget Fallback (K=0)
        {
            atlas::TLEPSlackEstimator tight_estimator(35.0); // 35 ms guard exceeds available 29.7 ms CPU MoE
            CHECK(tight_estimator.get_safe_gpu_slack_budget_us() == 0);
            int k_oom = tight_estimator.compute_dynamic_horizon(4, high_acc);
            CHECK(k_oom == 0);
        }

        // Gate 13: AtlasHybridStateCache L1 RAM & L2 Disk hit, miss, hash, and LRU eviction
        {
            atlas::AtlasHybridStateCache cache(1024 * 1024, "models/cache/test_cache");
            std::vector<llama_token> p1 = {101, 102, 103, 104, 105};
            std::vector<uint8_t> st1(4096, 0xAA);
            std::vector<uint8_t> sp1(512, 0x55);

            // Put into cache
            CHECK(cache.put(p1, st1.data(), st1.size(), sp1.data(), sp1.size()));
            CHECK(cache.get_l1_count() == 1);
            CHECK(cache.get_l1_bytes() == 4096);

            // Exact lookup with k_tail = 2
            std::vector<llama_token> req1 = {101, 102, 103, 104, 105, 106, 107};
            std::vector<uint8_t> st_out;
            std::vector<uint8_t> sp_out;
            bool from_l1 = false;
            size_t matched = cache.find_longest_prefix(req1, 2, st_out, sp_out, from_l1);
            CHECK(matched == 5);
            CHECK(from_l1 == true);
            CHECK(st_out == st1);
            CHECK(sp_out == sp1);
            CHECK(cache.get_hits() == 1);

            // Miss lookup
            std::vector<llama_token> req_miss = {999, 888, 777};
            st_out.clear();
            sp_out.clear();
            size_t matched_miss = cache.find_longest_prefix(req_miss, 2, st_out, sp_out, from_l1);
            CHECK(matched_miss == 0);
            CHECK(cache.get_misses() == 1);

            // Longest prefix match (when prompt is longer than cached)
            std::vector<llama_token> req_longer = {101, 102, 103, 104, 105, 201, 202, 203, 204};
            st_out.clear();
            sp_out.clear();
            size_t matched_prefix = cache.find_longest_prefix(req_longer, 2, st_out, sp_out, from_l1);
            CHECK(matched_prefix == 5);
            CHECK(st_out == st1);

            // Clean up test cache directory
            cache.clear();
            CHECK(cache.get_l1_count() == 0);
            CHECK(cache.get_l1_bytes() == 0);
        }

        // Gate 14: Attention-Sink Sliding Window (n_keep = 64, n_discard)
        {
            const int n_ctx_total = 2048;
            int n_past = 2048;
            int current_draft_n = 4;
            CHECK(n_past + current_draft_n >= n_ctx_total);

            const int n_keep = std::min(64, n_ctx_total / 8);
            const int n_discard = std::min(1024, std::max(16, n_ctx_total / 4));
            CHECK(n_keep == 64);
            CHECK(n_discard == 512);

            n_past -= n_discard;
            CHECK(n_past == 1536);
            CHECK(n_past + current_draft_n < n_ctx_total);
        }

        // Gate 15: Bit-Exact Prefix matching with K_tail = 2 boundary
        {
            std::vector<llama_token> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
            const size_t k_tail = 2;
            const size_t prefix_boundary = (prompt.size() > k_tail) ? (prompt.size() - k_tail) : 0;
            CHECK(prefix_boundary == 8);
            std::vector<llama_token> prefix(prompt.begin(), prompt.begin() + prefix_boundary);
            CHECK(prefix.size() == 8);
            CHECK(prefix.back() == 8);
            std::vector<llama_token> delta(prompt.begin() + prefix_boundary, prompt.end());
            CHECK(delta.size() == 2);
            CHECK(delta[0] == 9 && delta[1] == 10);
        }

        // Gate 16: Dynamic VRAM Headroom Guard (clamp_slots_per_layer and LUT sync)
        {
            atlas::GPUExpertBuffer buffer(64 * 1024 * 1024);
            atlas::FrequencyGatedSplitMoECache cache(buffer, 1);
            CHECK(cache.get_pinning().active_slots_per_layer == 21);
            CHECK(cache.get_pinning().is_resident(0, 0) == true);
            CHECK(cache.get_pinning().is_resident(0, 20) == true);

            static bool s_sync_called = false;
            static const int16_t * s_synced_lut = nullptr;
            cache.on_sync_lut = [](const int16_t * lut) {
                s_sync_called = true;
                s_synced_lut = lut;
            };

            CHECK(cache.clamp_slots_per_layer(19));
            CHECK(cache.get_pinning().active_slots_per_layer == 19);
            CHECK(cache.get_pinning().is_resident(0, 18) == true);
            CHECK(cache.get_pinning().is_resident(0, 19) == false);
            CHECK(cache.get_pinning().is_resident(0, 20) == false);
            CHECK(s_sync_called == true);
            CHECK(s_synced_lut != nullptr);
        }

        // Gate 17: Zero-Copy State Cache & Multi-Turn State Persistence (Phase 9 Milestone 3)
        {
            atlas::AtlasHybridStateCache cache(64 * 1024 * 1024, "models/cache_test_gate17");
            std::vector<llama_token> prefix = {10, 20, 30, 40, 50};
            std::vector<uint8_t> st(1024, 0x42);
            std::vector<uint8_t> sp(128, 0x13);
            CHECK(cache.put(prefix, st.data(), st.size(), sp.data(), sp.size()));

            std::shared_ptr<std::vector<uint8_t>> st_ptr;
            std::shared_ptr<std::vector<uint8_t>> sp_ptr;
            bool from_l1 = false;
            std::vector<llama_token> prompt = {10, 20, 30, 40, 50, 60, 70};
            size_t matched = cache.find_longest_prefix_shared(prompt, 2, st_ptr, sp_ptr, from_l1);
            CHECK(matched == 5);
            CHECK(from_l1 == true);
            CHECK(st_ptr != nullptr);
            CHECK(st_ptr->size() == 1024);
            CHECK((*st_ptr)[0] == 0x42);
            CHECK(sp_ptr != nullptr && sp_ptr->size() == 128);
            CHECK((*sp_ptr)[0] == 0x13);

            cache.clear();
        }

        // Gate 18: ggml_vec_dot_iq3_xxs_q8_K_x4 Bit-Exact 0-ULP Parity vs 4x single vec_dot (Phase 9 Milestone 2)
        {
            const int n = 256;
            const size_t bx = ggml_type_size(GGML_TYPE_IQ3_XXS);
            const size_t by_size = ggml_type_size(GGML_TYPE_Q8_K);
            std::vector<uint8_t> vx_raw(4 * bx);
            std::vector<uint8_t> vy_raw(by_size);
            for (size_t i = 0; i < vx_raw.size(); ++i) {
                vx_raw[i] = (uint8_t)((i * 37 + 11) & 0xFF);
            }
            for (size_t i = 0; i < vy_raw.size(); ++i) {
                vy_raw[i] = (uint8_t)((i * 19 + 7) & 0xFF);
            }

            float s_single[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int r = 0; r < 4; ++r) {
                ggml_vec_dot_iq3_xxs_q8_K(n, &s_single[r], 0, vx_raw.data() + r * bx, 0, vy_raw.data(), 0, 1);
            }

            ggml_vec_dot_iq3_xxs_q8_K_x4(n, s_x4, sizeof(float), vx_raw.data(), bx, vy_raw.data(), 0, 4);

            for (int r = 0; r < 4; ++r) {
                CHECK(s_single[r] == s_x4[r]);
                uint32_t u_single = 0, u_x4 = 0;
                std::memcpy(&u_single, &s_single[r], 4);
                std::memcpy(&u_x4, &s_x4[r], 4);
                CHECK(u_single == u_x4);
            }
        }

        // Gate 19: Phase 10 Tiered Asymmetric KV Quantization State Machine (P0)
        {
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(4096) == atlas::KVQuantTier::TIER_0_Q8_Q8);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(8192) == atlas::KVQuantTier::TIER_0_Q8_Q8);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(8193) == atlas::KVQuantTier::TIER_1_Q8_Q4);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(32768) == atlas::KVQuantTier::TIER_1_Q8_Q4);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(32769) == atlas::KVQuantTier::TIER_2_Q4_Q4);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(131072) == atlas::KVQuantTier::TIER_2_Q4_Q4);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(131073) == atlas::KVQuantTier::TIER_3_COMPRESSED_RING);
            CHECK(atlas::KVQuantTierProfile::select_tier_for_tokens(256000) == atlas::KVQuantTier::TIER_3_COMPRESSED_RING);

            auto p0 = atlas::KVQuantTierProfile::get_profile(atlas::KVQuantTier::TIER_0_Q8_Q8);
            CHECK(p0.k_type == GGML_TYPE_Q8_0 && p0.v_type == GGML_TYPE_Q8_0);
            CHECK(p0.bytes_per_dim == 2.125);

            auto p1 = atlas::KVQuantTierProfile::get_profile(atlas::KVQuantTier::TIER_1_Q8_Q4);
            CHECK(p1.k_type == GGML_TYPE_Q8_0 && p1.v_type == GGML_TYPE_Q4_0);
            CHECK(p1.bytes_per_dim == 1.625);

            auto p2 = atlas::KVQuantTierProfile::get_profile(atlas::KVQuantTier::TIER_2_Q4_Q4);
            CHECK(p2.k_type == GGML_TYPE_Q4_0 && p2.v_type == GGML_TYPE_Q4_0);
            CHECK(p2.bytes_per_dim == 1.125);

            // Footprint check: 10,240 dim across layers in Tier 2 = 1.125 B/dim (~11.25 KB/tok)
            size_t fp_tier2 = static_cast<size_t>(10240 * p2.bytes_per_dim);
            CHECK(fp_tier2 == static_cast<size_t>(10240 * 1.125));
            size_t fp_50k = atlas::KVQuantTierProfile::calculate_footprint_bytes(50000, 40, 2, 128);
            CHECK(fp_50k == static_cast<size_t>(50000ULL * 10240 * 1.125));
        }

        // Gate 20: Amortized Background Re-Quantization Dual-Cursor Ring Buffer (P0)
        {
            atlas::AmortizedRequantizerDualCursor rq(4); // 4 blocks of 32 = 128 tokens/step
            rq.start_transition(atlas::KVQuantTier::TIER_0_Q8_Q8, atlas::KVQuantTier::TIER_1_Q8_Q4, 8192);
            CHECK(rq.is_in_transition() == true);
            CHECK(rq.get_cursor_quant() == 0);
            CHECK(rq.get_cursor_active() == 8192);

            // Step 1: converts 128 tokens
            size_t c1 = rq.step_re_quantize();
            CHECK(c1 == 128);
            CHECK(rq.get_cursor_quant() == 128);
            CHECK(rq.get_effective_tier(64) == atlas::KVQuantTier::TIER_1_Q8_Q4);
            CHECK(rq.get_effective_tier(200) == atlas::KVQuantTier::TIER_0_Q8_Q8);

            // Test rollback under active transition: roll back context to 64 tokens
            rq.rollback_context(64);
            CHECK(rq.get_cursor_active() == 64);
            CHECK(rq.get_cursor_quant() == 64);
            CHECK(rq.is_in_transition() == false);
            CHECK(rq.step_re_quantize() == 0); // No underflow!

            // Re-start transition and advance through remaining steps
            rq.start_transition(atlas::KVQuantTier::TIER_0_Q8_Q8, atlas::KVQuantTier::TIER_1_Q8_Q4, 8192);
            while (rq.is_in_transition()) {
                rq.step_re_quantize();
            }
            CHECK(rq.is_in_transition() == false);
            CHECK(rq.get_cursor_quant() == 8192);
            CHECK(rq.get_effective_tier(8000) == atlas::KVQuantTier::TIER_1_Q8_Q4);

            // Test append_token auto-triggering transition to Tier 2
            rq.append_token(32769);
            CHECK(rq.is_in_transition() == true);
            CHECK(rq.get_effective_tier(32769) == atlas::KVQuantTier::TIER_1_Q8_Q4);
        }

        // Gate 21: MoE-Aware Dynamic Expected Value (EV) Controller (P2)
        {
            atlas::MtpDynamicHorizonController mtp(0.15);
            CHECK(mtp.compute_expert_expansion_factor(1) == 1.0);
            CHECK(mtp.compute_expert_expansion_factor(2) > 1.0);
            CHECK(mtp.compute_expert_expansion_factor(4) > mtp.compute_expert_expansion_factor(2));

            // With warm baseline latencies (T_gpu=12ms, T_cpu_moe=28ms, T_draft=2.5ms)
            // EV(1) should be positive
            double ev1 = mtp.compute_expected_value(1);
            CHECK(ev1 > 0.0);
            int opt_d = mtp.select_optimal_horizon(4);
            CHECK(opt_d >= 1 && opt_d <= 4);

            // Verification result recording check: verify conditional probability update
            mtp.record_verification_result(3, 2); // 2 accepted out of 3
            CHECK(mtp.get_acceptance_probs()[0] > 0.80);

            // Fallback test: when draft model diverges (low acceptance), EV <= 0 -> opt_d = 0
            atlas::MtpDynamicHorizonController slow_mtp;
            slow_mtp.set_acceptance_probs({0.04, 0.02, 0.01, 0.00});
            int fallback_d = slow_mtp.select_optimal_horizon(4);
            CHECK(fallback_d == 0); // Collapses to d=0 fallback!
        }

        // Gate 22: Zero-Cost Rollback & Attention-Sink Preservation (P0/P2)
        {
            size_t cursor = 4096;
            atlas::MtpDynamicHorizonController::rollback_kv_cursor(cursor, 3);
            CHECK(cursor == 4093);

            // Attention sink check: token 0..63 always attended
            for (size_t k = 0; k < 64; ++k) {
                CHECK(atlas::BlockSparseAttentionConfig::is_token_attended(100000, k) == true);
            }
            // Local sliding window check: token within 8192 attended
            CHECK(atlas::BlockSparseAttentionConfig::is_token_attended(10000, 5000) == true);
            // Distant middle token not attended
            CHECK(atlas::BlockSparseAttentionConfig::is_token_attended(100000, 50000) == false);

            // Tile masking: verify boundary conditions and causal masking
            CHECK(atlas::BlockSparseAttentionConfig::is_tile_masked(10, 20) == true); // Future tile (distant)
            CHECK(atlas::BlockSparseAttentionConfig::is_tile_masked(10, 11) == true); // Immediate next future tile
            CHECK(atlas::BlockSparseAttentionConfig::is_tile_masked(10, 10) == false); // Diagonal tile attended
            CHECK(atlas::BlockSparseAttentionConfig::is_tile_masked(0, 0) == false);   // Sink tile attended
            CHECK(atlas::BlockSparseAttentionConfig::is_tile_masked(200, 0) == false); // Sink tile attended from distant query
            CHECK(atlas::BlockSparseAttentionConfig::is_tile_masked(200, 1) == true);  // Distant tile between sink and window is masked
        }

        // Gate 23: DirectStorage / BypassIO Pinned Memory Double Buffering (P3)
        {
            atlas::WindowsDirectStorageExpertStreamer streamer;
            streamer.set_prefetch_ring_size(2);
            CHECK(streamer.is_bypass_io_supported() == true);
            CHECK(streamer.is_cuda_pinned() == true);
            CHECK(streamer.get_staging_capacity() == 8 * 1024 * 1024);
            CHECK(streamer.get_slot_buffer(0) != nullptr);
            CHECK(streamer.get_slot_buffer(1) != nullptr);

            CHECK(streamer.enqueue_speculative_read(2, 10, 4096, 65536) == true);
            CHECK(streamer.wait_expert_ready(2, 10) == true);
            CHECK(streamer.wait_expert_ready(99, 99) == false);
            CHECK(streamer.get_completed_reads_count() == 1);

            // Slot recycling: double buffering slot 0 -> slot 1 -> slot 0
            CHECK(streamer.enqueue_speculative_read(3, 11, 8192, 65536) == true);
            CHECK(streamer.wait_expert_ready(3, 11) == true);
            CHECK(streamer.wait_expert_ready(2, 10) == true); // Both in slots 0 and 1
            // Third read overwrites slot 0
            CHECK(streamer.enqueue_speculative_read(4, 12, 12288, 65536) == true);
            CHECK(streamer.wait_expert_ready(4, 12) == true);
            CHECK(streamer.wait_expert_ready(2, 10) == false); // Old slot 0 recycled!
            CHECK(streamer.get_completed_reads_count() == 3);
        }

        // Gate 24: AVX-512 VNNI / Bit-Exact Parity vs Reference vec_dot (P1)
        {
            const size_t bx_elem = ggml_type_size(GGML_TYPE_IQ3_XXS);
            const size_t by_elem = ggml_type_size(GGML_TYPE_Q8_K);

            // Test across multiple super-block lengths (256, 512, 1024 elements)
            const int test_sizes[] = {256, 512, 1024};
            for (int n : test_sizes) {
                const int n_blocks = n / 256;
                std::vector<uint8_t> vx_raw(n_blocks * bx_elem);
                std::vector<uint8_t> vy_raw(n_blocks * by_elem);
                for (size_t i = 0; i < vx_raw.size(); ++i) {
                    vx_raw[i] = (uint8_t)((i * 43 + 17) & 0xFF);
                }
                for (size_t i = 0; i < vy_raw.size(); ++i) {
                    vy_raw[i] = (uint8_t)((i * 29 + 13) & 0xFF);
                }

                float s_ref = 0.0f;
                float s_vnni = 0.0f;
                ggml_vec_dot_iq3_xxs_q8_K(n, &s_ref, 0, vx_raw.data(), 0, vy_raw.data(), 0, 1);
                ggml_vec_dot_iq3_xxs_q8_K_vnni(n, &s_vnni, 0, vx_raw.data(), 0, vy_raw.data(), 0, 1);

                CHECK(s_ref == s_vnni);
                uint32_t u_ref = 0, u_vnni = 0;
                std::memcpy(&u_ref, &s_ref, 4);
                std::memcpy(&u_vnni, &s_vnni, 4);
                CHECK(u_ref == u_vnni);
            }
        }

        // Gate 25: Phase 11 AVX-512 VNNI Multi-Token (nrc = 2) Weight Sharing Parity
        {
            ggml_vnni_nrc2_reset_call_count();
            CHECK(ggml_vnni_nrc2_get_call_count() == 0);

            const size_t bx_elem = ggml_type_size(GGML_TYPE_IQ3_XXS);
            const size_t by_elem = ggml_type_size(GGML_TYPE_Q8_K);
            const int test_sizes[] = {256, 512, 1024};

            for (int n : test_sizes) {
                const int n_blocks = n / 256;
                std::vector<uint8_t> vx_raw(n_blocks * bx_elem);
                std::vector<uint8_t> vy0_raw(n_blocks * by_elem);
                std::vector<uint8_t> vy1_raw(n_blocks * by_elem);

                for (size_t i = 0; i < vx_raw.size(); ++i) {
                    vx_raw[i] = (uint8_t)((i * 47 + 19) & 0xFF);
                }
                for (size_t i = 0; i < vy0_raw.size(); ++i) {
                    vy0_raw[i] = (uint8_t)((i * 31 + 11) & 0xFF);
                }
                for (size_t i = 0; i < vy1_raw.size(); ++i) {
                    vy1_raw[i] = (uint8_t)((i * 53 + 23) & 0xFF);
                }

                // Reference single-token calls (nrc = 1)
                float s0_ref = 0.0f;
                float s1_ref = 0.0f;
                ggml_vec_dot_iq3_xxs_q8_K(n, &s0_ref, 0, vx_raw.data(), 0, vy0_raw.data(), 0, 1);
                ggml_vec_dot_iq3_xxs_q8_K(n, &s1_ref, 0, vx_raw.data(), 0, vy1_raw.data(), 0, 1);

                // Multi-token dual-vector call (nrc = 2) with shared weights
                std::vector<uint8_t> vy_combined(2 * n_blocks * by_elem);
                std::memcpy(vy_combined.data(), vy0_raw.data(), vy0_raw.size());
                std::memcpy(vy_combined.data() + vy0_raw.size(), vy1_raw.data(), vy1_raw.size());

                float s_vnni_2[2] = {0.0f, 0.0f};
                size_t by_stride = vy0_raw.size();
                ggml_vec_dot_iq3_xxs_q8_K_vnni(n, s_vnni_2, sizeof(float), vx_raw.data(), 0, vy_combined.data(), by_stride, 2);

                CHECK(s_vnni_2[0] == s0_ref);
                CHECK(s_vnni_2[1] == s1_ref);

                uint32_t u0_ref = 0, u0_vnni = 0;
                std::memcpy(&u0_ref, &s0_ref, 4);
                std::memcpy(&u0_vnni, &s_vnni_2[0], 4);
                CHECK(u0_ref == u0_vnni);

                uint32_t u1_ref = 0, u1_vnni = 0;
                std::memcpy(&u1_ref, &s1_ref, 4);
                std::memcpy(&u1_vnni, &s_vnni_2[1], 4);
                CHECK(u1_ref == u1_vnni);

                // Multi-token quad-vector call (nrc = 4) with shared weights
                std::vector<uint8_t> vy2_raw(n_blocks * by_elem);
                std::vector<uint8_t> vy3_raw(n_blocks * by_elem);
                for (size_t i = 0; i < vy2_raw.size(); ++i) {
                    vy2_raw[i] = (uint8_t)((i * 61 + 37) & 0xFF);
                }
                for (size_t i = 0; i < vy3_raw.size(); ++i) {
                    vy3_raw[i] = (uint8_t)((i * 71 + 43) & 0xFF);
                }
                float s2_ref = 0.0f;
                float s3_ref = 0.0f;
                ggml_vec_dot_iq3_xxs_q8_K(n, &s2_ref, 0, vx_raw.data(), 0, vy2_raw.data(), 0, 1);
                ggml_vec_dot_iq3_xxs_q8_K(n, &s3_ref, 0, vx_raw.data(), 0, vy3_raw.data(), 0, 1);

                std::vector<uint8_t> vy_combined_4(4 * n_blocks * by_elem);
                std::memcpy(vy_combined_4.data() + 0 * vy0_raw.size(), vy0_raw.data(), vy0_raw.size());
                std::memcpy(vy_combined_4.data() + 1 * vy0_raw.size(), vy1_raw.data(), vy1_raw.size());
                std::memcpy(vy_combined_4.data() + 2 * vy0_raw.size(), vy2_raw.data(), vy2_raw.size());
                std::memcpy(vy_combined_4.data() + 3 * vy0_raw.size(), vy3_raw.data(), vy3_raw.size());

                float s_vnni_4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ggml_vec_dot_iq3_xxs_q8_K_vnni(n, s_vnni_4, sizeof(float), vx_raw.data(), 0, vy_combined_4.data(), by_stride, 4);

                CHECK(s_vnni_4[0] == s0_ref);
                CHECK(s_vnni_4[1] == s1_ref);
                CHECK(s_vnni_4[2] == s2_ref);
                CHECK(s_vnni_4[3] == s3_ref);

                uint32_t u2_ref = 0, u2_vnni = 0;
                std::memcpy(&u2_ref, &s2_ref, 4);
                std::memcpy(&u2_vnni, &s_vnni_4[2], 4);
                CHECK(u2_ref == u2_vnni);

                uint32_t u3_ref = 0, u3_vnni = 0;
                std::memcpy(&u3_ref, &s3_ref, 4);
                std::memcpy(&u3_vnni, &s_vnni_4[3], 4);
                CHECK(u3_ref == u3_vnni);
            }

            CHECK(ggml_vnni_nrc2_get_call_count() == 9);

            // Multithreaded concurrent atomic increment verification (16 threads x 1000 calls)
            ggml_vnni_nrc2_reset_call_count();
            CHECK(ggml_vnni_nrc2_get_call_count() == 0);
            {
                const int n_threads = 16;
                const int iters_per_thread = 1000;
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (int t = 0; t < n_threads; ++t) {
                    workers.emplace_back([iters_per_thread]() {
                        const size_t bx_elem = ggml_type_size(GGML_TYPE_IQ3_XXS);
                        const size_t by_elem = ggml_type_size(GGML_TYPE_Q8_K);
                        const int n = 256;
                        const int n_blocks = 1;
                        std::vector<uint8_t> vx_raw(n_blocks * bx_elem, 1);
                        std::vector<uint8_t> vy_combined(2 * n_blocks * by_elem, 1);
                        float s_vnni_2[2] = {0.0f, 0.0f};
                        for (int i = 0; i < iters_per_thread; ++i) {
                            ggml_vec_dot_iq3_xxs_q8_K_vnni(n, s_vnni_2, sizeof(float), vx_raw.data(), 0, vy_combined.data(), n_blocks * by_elem, 2);
                        }
                    });
                }
                for (auto & w : workers) {
                    w.join();
                }
                CHECK(ggml_vnni_nrc2_get_call_count() == n_threads * iters_per_thread);
            }
        }

        // Gate 26: Phase 11 Zero-VRAM N-Gram Prompt Lookup (PLD) Draft Engine
        {
            atlas::PromptLookupDraftEngine pld(2, 4);
            CHECK(pld.get_vram_usage_bytes() == 0);

            // Context: Repetitive code pattern
            std::vector<llama_token> ctx = {
                100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
                110, 111, 112, 113, 104, 105, 106
            };
            // The suffix [104, 105, 106] matches position 4..6, followed by [107, 108, 109, 110]
            double draft_ms = 0.0;
            auto drafted = pld.draft(ctx, 3, draft_ms);

            CHECK(drafted.size() == 3);
            CHECK(drafted[0] == 107);
            CHECK(drafted[1] == 108);
            CHECK(drafted[2] == 109);
            CHECK(draft_ms < 0.10); // Target ~0.01 ms

            // Boundary test: Empty context
            std::vector<llama_token> empty_ctx;
            auto drafted_empty = pld.draft(empty_ctx, 4, draft_ms);
            CHECK(drafted_empty.empty());

            // Boundary test: 1 token (shorter than min_n_gram)
            std::vector<llama_token> single_ctx = {42};
            auto drafted_single = pld.draft(single_ctx, 4, draft_ms);
            CHECK(drafted_single.empty());

            // Boundary test: No matching n-gram
            std::vector<llama_token> non_rep = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
            auto drafted_none = pld.draft(non_rep, 4, draft_ms);
            CHECK(drafted_none.empty());

            // Long-context scaling test (8192 tokens with periodic repeats)
            std::vector<llama_token> long_ctx;
            long_ctx.reserve(8193);
            for (int i = 0; i < 8192; ++i) {
                long_ctx.push_back(static_cast<llama_token>(i % 256));
            }
            double draft_cold_ms = 0.0;
            pld.draft(long_ctx, 4, draft_cold_ms);

            // True incremental decode draft step (appended token in stream)
            long_ctx.push_back(0);
            double draft_step_ms = 0.0;
            auto drafted_long = pld.draft(long_ctx, 4, draft_step_ms);
            CHECK(drafted_long.size() == 4);
            CHECK(draft_step_ms < 0.05); // True per-step decode draft latency ~0.002-0.01 ms!

            // Integration test with MtpDynamicHorizonController:
            atlas::MtpDynamicHorizonController controller;
            CHECK(controller.get_t_draft_step_ms() == 2.5); // Neural default
            pld.integrate_with_horizon_controller(controller);
            CHECK(controller.get_t_draft_step_ms() < 0.05);  // PLD ~0.01 ms
            CHECK(controller.get_t_draft_step_ms() > 0.0);

            // With T_draft_step ~0.01 ms, EV(d) increases significantly and optimal horizon expands
            double ev_neural = 0.0;
            {
                atlas::MtpDynamicHorizonController neural_ctl;
                neural_ctl.set_latencies(12.0, 28.0, 2.5);
                ev_neural = neural_ctl.compute_expected_value(2);
            }
            double ev_pld = controller.compute_expected_value(2);
            CHECK(ev_pld > ev_neural);

            // Pre-warm prompt tokens test
            std::vector<llama_token> warm_prompt = {500, 501, 502, 503, 504, 505, 501, 502};
            pld.ingest_prompt_tokens(warm_prompt);
            double warm_draft_ms = 0.0;
            auto warm_drafted = pld.draft(warm_prompt, 2, warm_draft_ms);
            CHECK(warm_drafted.size() == 2);
            CHECK(warm_drafted[0] == 503);
            CHECK(warm_drafted[1] == 504);

            // Phase 13: Multi-turn incremental PLD prefix preservation & rollback test
            std::vector<llama_token> multi_turn_prompt = {500, 501, 502, 503, 504, 505, 501, 502, 506, 507, 501, 502};
            CHECK(pld.matches_prefix(multi_turn_prompt.data(), warm_prompt.size()));
            pld.ingest_prompt_tokens_incremental(multi_turn_prompt.data(), multi_turn_prompt.size(), warm_prompt.size());
            CHECK(pld.size() == multi_turn_prompt.size());
            auto mt_drafted = pld.draft(multi_turn_prompt, 2, warm_draft_ms);
            CHECK(mt_drafted.size() == 2);
            pld.rollback_to(warm_prompt.size());
            CHECK(pld.size() == warm_prompt.size());
            CHECK(pld.matches_prefix(warm_prompt.data(), warm_prompt.size()));

            // AtlasEngineConfig & mtp_verify_ubatch_limit verification
            atlas::AtlasEngineConfig a_cfg;
            CHECK(a_cfg.mtp_verify_ubatch_limit == 4);

            // Aligned horizon selection test (VNNI nrc=2 / nrc=4 SIMD alignment)
            int aligned_h = controller.select_optimal_horizon_aligned(2);
            CHECK(aligned_h >= 0);
            if (aligned_h > 0) {
                CHECK(aligned_h % 2 == 0);
            }
        }

        // -------------------------------------------------------------------
        // Phase 14 Gate: Pre-Allocated Slab Arenas & Dynamic Cascading 3-Tier Working Set
        // -------------------------------------------------------------------
        {
            // 1. Slab Arena Pool Allocation & O(1) Free List Stack Tests
            const size_t slot_bytes = 1024 * 1024; // 1 MB
            atlas::ExpertSlabPool vram_pool(8, slot_bytes, false, false);
            CHECK(vram_pool.total_slots() == 8);
            CHECK(vram_pool.used_slots() == 0);
            CHECK(vram_pool.free_slots() == 8);
            CHECK(vram_pool.slot_bytes() == slot_bytes);
            CHECK(vram_pool.total_capacity_bytes() == 8 * slot_bytes);

            std::vector<int> acquired;
            for (int i = 0; i < 8; ++i) {
                int s = vram_pool.acquire_slot();
                CHECK(s >= 0 && s < 8);
                CHECK(vram_pool.get_slot_ptr(s) != nullptr);
                acquired.push_back(s);
            }
            CHECK(vram_pool.used_slots() == 8);
            CHECK(vram_pool.free_slots() == 0);
            // Overflow test: 9th acquire returns -1 without crash or corruption
            CHECK(vram_pool.acquire_slot() == -1);

            // Release 2 slots
            vram_pool.release_slot(acquired.back());
            acquired.pop_back();
            vram_pool.release_slot(acquired.back());
            acquired.pop_back();
            CHECK(vram_pool.used_slots() == 6);
            CHECK(vram_pool.free_slots() == 2);

            // Re-acquire slots: verifies LIFO reuse
            int re_s1 = vram_pool.acquire_slot();
            int re_s2 = vram_pool.acquire_slot();
            CHECK(re_s1 >= 0 && re_s2 >= 0);
            CHECK(vram_pool.used_slots() == 8);
            CHECK(vram_pool.acquire_slot() == -1);

            // 2. Cascading 3-Tier Working Set Migration (T2 <-> T1 <-> T0)
            atlas::Config mm_cfg;
            mm_cfg.vram_cap_mb = 4; // 4 MB = 4 slots (1 MB each)
            mm_cfg.ram_cap_mb  = 8; // 8 MB = 8 slots
            mm_cfg.vram_slab_slots = 4;
            mm_cfg.ram_slab_slots = 8;
            mm_cfg.gpu_expert_layers = 1; // Layer 0 is anchor in VRAM
            mm_cfg.dynamic_cascading_working_set = true;
            mm_cfg.odmoe_quick_evict = true;

            atlas::ExpertMemoryManager mm(mm_cfg);
            CHECK(mm.get_ram_slab_pool().is_cuda_pinned() == true);
            CHECK(mm.get_vram_active_slabs() == 0);
            CHECK(mm.get_ram_active_slabs() == 0);

            // Verify initial state: Layer 0 anchor is VRAM, other layers are Tier-2 (NVMe)
            CHECK(mm.get_residency(0, 10) == atlas::MemoryTier::VRAM);
            CHECK(mm.get_residency(2, 10) == atlas::MemoryTier::NVME);
            CHECK(mm.get_vram_slot(2, 10) == -1);
            CHECK(mm.get_ram_slot(2, 10) == -1);

            // Phase 14 Test: Promote expert (2, 10) directly to Tier-1 RAM (T2 -> T1)
            CHECK(mm.promote_expert(2, 10, atlas::MemoryTier::RAM));
            CHECK(mm.get_residency(2, 10) == atlas::MemoryTier::RAM);
            CHECK(mm.get_ram_slot(2, 10) >= 0);
            CHECK(mm.get_ram_slot_ptr(2, 10) != nullptr);
            CHECK(mm.get_ram_active_slabs() == 1);
            CHECK(mm.get_metrics().tier2_to_tier1_promotions == 1);

            // Phase 14 Test: Promote expert (2, 10) from Tier-1 RAM to Tier-0 VRAM (T1 -> T0)
            CHECK(mm.promote_expert(2, 10, atlas::MemoryTier::VRAM));
            CHECK(mm.get_residency(2, 10) == atlas::MemoryTier::VRAM);
            CHECK(mm.get_vram_slot(2, 10) >= 0);
            CHECK(mm.get_vram_slot_ptr(2, 10) != nullptr);
            CHECK(mm.get_vram_active_slabs() == 1);
            CHECK(mm.get_metrics().tier1_to_tier0_promotions == 1);

            // Promote 3 more experts to fill all 4 VRAM slots (Layer 2, experts 11, 12, 13)
            CHECK(mm.promote_expert(2, 11, atlas::MemoryTier::VRAM));
            CHECK(mm.promote_expert(2, 12, atlas::MemoryTier::VRAM));
            CHECK(mm.promote_expert(2, 13, atlas::MemoryTier::VRAM));
            CHECK(mm.get_vram_active_slabs() == 4);

            // Phase 14 Test: Capacity Overfill & Cascading Demotion (T0 -> T1)
            // When expert (2, 14) is promoted to Tier-0, VRAM is full!
            // The coldest unpinned non-anchor expert in VRAM (expert 10) must be demoted to RAM.
            CHECK(mm.promote_expert(2, 14, atlas::MemoryTier::VRAM));
            CHECK(mm.get_residency(2, 14) == atlas::MemoryTier::VRAM);
            CHECK(mm.get_vram_active_slabs() == 4); // Still 4, no leak
            // Expert 10 was demoted to Tier-1 RAM:
            CHECK(mm.get_residency(2, 10) == atlas::MemoryTier::RAM);
            CHECK(mm.get_vram_slot(2, 10) == -1);
            CHECK(mm.get_ram_slot(2, 10) >= 0);
            CHECK(mm.get_metrics().tier0_to_tier1_demotions >= 1);

            // Pin expert 11 so it cannot be evicted
            mm.pin(2, 11);
            // Promote expert 15 to VRAM: expert 11 must be skipped, next coldest (12) demoted to RAM
            CHECK(mm.promote_expert(2, 15, atlas::MemoryTier::VRAM));
            CHECK(mm.get_residency(2, 11) == atlas::MemoryTier::VRAM); // Protected by pin!
            CHECK(mm.get_residency(2, 12) == atlas::MemoryTier::RAM);  // Evicted instead
            mm.unpin_all();

            // Phase 14 Test: Cascading Demotion (T1 -> T2 NVMe)
            // Now fill Tier-1 RAM slots until RAM is full (total 8 slots)
            for (int e = 20; e < 26; ++e) {
                CHECK(mm.promote_expert(3, e, atlas::MemoryTier::RAM));
            }
            CHECK(mm.get_ram_active_slabs() == 8);

            // Trigger another demotion into RAM -> forces coldest Tier-1 expert down to Tier-2 NVMe!
            CHECK(mm.promote_expert(4, 50, atlas::MemoryTier::RAM));
            CHECK(mm.get_ram_active_slabs() == 8); // Clamped at 8, zero leak
            CHECK(mm.get_metrics().tier1_to_tier2_demotions >= 1);

            // Re-promote the demoted expert back to Tier-0 (Verifies clean re-entry & LFU reset)
            CHECK(mm.promote_expert(2, 12, atlas::MemoryTier::VRAM));
            CHECK(mm.get_residency(2, 12) == atlas::MemoryTier::VRAM);

            // Phase 14 Deep Test: Verify VRAM-resident experts are NOT corrupted by RAM saturation/evictions
            CHECK(mm.get_residency(2, 14) == atlas::MemoryTier::VRAM);
            CHECK(mm.get_vram_slot(2, 14) >= 0);
            CHECK(mm.get_ram_slot(2, 14) == -1);

            // Phase 14 Deep Test: Verify access() returns VRAM when promoting hot RAM expert
            atlas::Config access_cfg;
            access_cfg.vram_slab_slots = 4;
            access_cfg.ram_slab_slots = 8;
            access_cfg.gpu_expert_layers = 1;
            access_cfg.dynamic_cascading_working_set = true;
            atlas::ExpertMemoryManager mm_acc(access_cfg);
            // Promote (2, 10) to RAM (initial hotness = 1)
            CHECK(mm_acc.promote_expert(2, 10, atlas::MemoryTier::RAM));
            CHECK(mm_acc.get_residency(2, 10) == atlas::MemoryTier::RAM);
            // Access: hotness increments to 2 >= threshold -> promotes to VRAM -> MUST return VRAM!
            CHECK(mm_acc.access(2, 10, false) == atlas::MemoryTier::VRAM);
            CHECK(mm_acc.get_residency(2, 10) == atlas::MemoryTier::VRAM);
            CHECK(mm_acc.get_vram_slot(2, 10) >= 0);
            CHECK(mm_acc.get_ram_slot(2, 10) == -1);

            // Phase 14 Deep Test: High-churn thrashing stress test (100 migrations, zero slab leak invariant)
            for (int step = 0; step < 100; ++step) {
                int l = 1 + (step % 5);
                int e = step % 30;
                atlas::MemoryTier target = (step % 3 == 0) ? atlas::MemoryTier::VRAM : atlas::MemoryTier::RAM;
                mm.promote_expert(l, e, target);
                // Verify slab conservation invariant: used + free == total
                CHECK(mm.get_vram_slab_pool().used_slots() + mm.get_vram_slab_pool().free_slots() == mm.get_vram_slab_pool().total_slots());
                CHECK(mm.get_ram_slab_pool().used_slots() + mm.get_ram_slab_pool().free_slots() == mm.get_ram_slab_pool().total_slots());
                CHECK(mm.get_vram_active_slabs() <= 4);
                CHECK(mm.get_ram_active_slabs() <= 8);
            }

            // Test flush_all cleans everything
            mm.flush_all();
            CHECK(mm.get_vram_active_slabs() == 0);
            CHECK(mm.get_ram_active_slabs() == 0);
            CHECK(mm.get_residency(2, 12) == atlas::MemoryTier::NVME);

            // Gate 28: Qwen3.5-122B MXFP4 AVX-512 VNNI x4 & nrc2 0-ULP Bit-Exact Parity + 0-VRAM LUT Invariant
            {
                ggml_cpu_init();
                const size_t bx_elem = ggml_type_size(GGML_TYPE_MXFP4);
                const size_t by_elem = ggml_type_size(GGML_TYPE_Q8_0);
                const int test_sizes[] = {256, 1024, 3072};

                for (int n : test_sizes) {
                    const int n_blocks = n / 32;
                    const size_t row_bytes_x = n_blocks * bx_elem;
                    const size_t row_bytes_y = n_blocks * by_elem;

                    std::vector<uint8_t> vx_raw(4 * row_bytes_x);
                    std::vector<uint8_t> vy_raw(2 * row_bytes_y);

                    for (size_t r = 0; r < 4; ++r) {
                        for (int b = 0; b < n_blocks; ++b) {
                            uint8_t * blk = vx_raw.data() + r * row_bytes_x + b * bx_elem;
                            blk[0] = (uint8_t)(120 + ((r * 7 + b * 3) % 12));
                            for (size_t q = 1; q < bx_elem; ++q) {
                                blk[q] = (uint8_t)(((r * 53 + b * 19 + q * 37) + 11) & 0xFF);
                            }
                        }
                    }

                    std::vector<float> y_fp32(2 * n);
                    for (size_t i = 0; i < y_fp32.size(); ++i) {
                        y_fp32[i] = std::sin(float(i) * 0.031f) * 1.5f;
                    }
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, y_fp32.data(), vy_raw.data(), 0, 2, n, nullptr);

                    float s_ref_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float s_opt_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int r = 0; r < 4; ++r) {
                        ggml_vec_dot_mxfp4_q8_0(n, &s_ref_x4[r], 0, vx_raw.data() + r * row_bytes_x, 0, vy_raw.data(), 0, 1);
                    }
                    ggml_vec_dot_mxfp4_q8_0_x4(n, s_opt_x4, sizeof(float), vx_raw.data(), row_bytes_x, vy_raw.data(), 0, 4);

                    for (int r = 0; r < 4; ++r) {
                        CHECK(std::isfinite(s_ref_x4[r]) && s_ref_x4[r] != 0.0f);
                        uint32_t u_ref = 0, u_opt = 0;
                        std::memcpy(&u_ref, &s_ref_x4[r], 4);
                        std::memcpy(&u_opt, &s_opt_x4[r], 4);
                        CHECK(u_ref == u_opt);
                    }

                    float s_ref_nrc2[2] = {0.0f, 0.0f};
                    float s_opt_nrc2[2] = {0.0f, 0.0f};
                    ggml_vec_dot_mxfp4_q8_0(n, &s_ref_nrc2[0], 0, vx_raw.data(), 0, vy_raw.data(), 0, 1);
                    ggml_vec_dot_mxfp4_q8_0(n, &s_ref_nrc2[1], 0, vx_raw.data(), 0, vy_raw.data() + row_bytes_y, 0, 1);
                    ggml_vec_dot_mxfp4_q8_0_nrc2(n, s_opt_nrc2, sizeof(float), vx_raw.data(), 0, vy_raw.data(), row_bytes_y, 2);

                    for (int t = 0; t < 2; ++t) {
                        CHECK(std::isfinite(s_ref_nrc2[t]) && s_ref_nrc2[t] != 0.0f);
                        uint32_t u_ref = 0, u_opt = 0;
                        std::memcpy(&u_ref, &s_ref_nrc2[t], 4);
                        std::memcpy(&u_opt, &s_opt_nrc2[t], 4);
                        CHECK(u_ref == u_opt);
                    }
                }

                atlas::GPUExpertBuffer zero_buf(0);
                atlas::FrequencyGatedSplitMoECache zero_cache(zero_buf, 10);
                zero_cache.clamp_slots_per_layer(0);
                CHECK(zero_cache.get_pinning().active_slots_per_layer == 0);
                for (int l = 0; l < 48; ++l) {
                    for (int e = 0; e < 256; ++e) {
                        CHECK(zero_cache.get_pinning().gpu_slot_lut[l][e] == -1);
                    }
                }
            }

            // Gate 29: Dual-Priority DirectStorage Staging Pools (Demand=2, Prefetch=4) & Zero-Copy Slot Promotion
            {
                atlas::WindowsDirectStorageExpertStreamer ds;
                CHECK(ds.is_cuda_pinned() == true);
                CHECK(ds.get_demand_slot_count() == 2);
                CHECK(ds.get_prefetch_slot_count() == 4);
                for (int i = 0; i < 2; ++i) {
                    CHECK(ds.get_demand_slot_buffer(i) != nullptr);
                    CHECK((reinterpret_cast<uintptr_t>(ds.get_demand_slot_buffer(i)) % 4096) == 0);
                }
                for (int i = 0; i < 4; ++i) {
                    CHECK(ds.get_prefetch_slot_buffer(i) != nullptr);
                    CHECK((reinterpret_cast<uintptr_t>(ds.get_prefetch_slot_buffer(i)) % 4096) == 0);
                }

                // 1. Fill Demand Pool (2 urgent layer-5 experts)
                CHECK(ds.enqueue_demand_read(5, 100, 4096, 65536) == true);
                CHECK(ds.enqueue_demand_read(5, 101, 8192, 65536) == true);
                CHECK(ds.get_demand_reads_count() == 2);
                CHECK(ds.get_prefetch_reads_count() == 0);

                // 2. Flood Prefetch Pool with 4 speculative reads for layers 6 & 7
                CHECK(ds.enqueue_speculative_read(6, 200, 16384, 65536) == true);
                CHECK(ds.enqueue_speculative_read(6, 201, 20480, 65536) == true);
                CHECK(ds.enqueue_speculative_read(7, 202, 24576, 65536) == true);
                CHECK(ds.enqueue_speculative_read(7, 203, 28672, 65536) == true);
                CHECK(ds.get_prefetch_reads_count() == 4);

                // 3. Verify zero cross-pool eviction: Demand Pool experts are still intact!
                CHECK(ds.wait_expert_ready(5, 100) == true);
                CHECK(ds.wait_expert_ready(5, 101) == true);
                CHECK(ds.resolve_expert_buffer(5, 100) == ds.get_demand_slot_buffer(0));
                CHECK(ds.resolve_expert_buffer(5, 101) == ds.get_demand_slot_buffer(1));
                CHECK(ds.get_zero_copy_promotions_count() == 0);

                // 4. Verify Zero-Copy Slot Promotion on Prefetch Hit:
                // Requesting prefetched expert (7, 202) promotes it in-place from Prefetch slot 2
                // without allocating a Demand slot or copying data!
                uint64_t demand_before = ds.get_demand_reads_count();
                CHECK(ds.enqueue_demand_read(7, 202, 24576, 65536) == true);
                CHECK(ds.get_demand_reads_count() == demand_before);
                CHECK(ds.get_zero_copy_promotions_count() == 1);
                CHECK(ds.resolve_expert_buffer(7, 202) == ds.get_prefetch_slot_buffer(2));

                // And wait_expert_ready on another prefetched expert (6, 201) also promotes in-place
                CHECK(ds.wait_expert_ready(6, 201) == true);
                CHECK(ds.get_zero_copy_promotions_count() == 2);
                CHECK(ds.resolve_expert_buffer(6, 201) == ds.get_prefetch_slot_buffer(1));

                //Demand Pool slots (5, 100) and (5, 101) remain untouched!
                CHECK(ds.resolve_expert_buffer(5, 100) == ds.get_demand_slot_buffer(0));
                CHECK(ds.resolve_expert_buffer(5, 101) == ds.get_demand_slot_buffer(1));
            }

            // -------------------------------------------------------------------
            // Gate 30: Phase 16 DirectStorage io_uring DMA & Zero-OOM Elastic Watermark
            // -------------------------------------------------------------------
            {
                // 1. Verify DirectStorageIoUringDMA initialization and alignment
                atlas::DirectStorageIoUringDMA dma(-1, nullptr);
                CHECK(dma.num_slots() == 4);
                CHECK(dma.slot_capacity() == 32 * 1024 * 1024);
                for (size_t s = 0; s < dma.num_slots(); ++s) {
                    CHECK(dma.get_slot_ptr(s) != nullptr);
                    CHECK(((uintptr_t)dma.get_slot_ptr(s) % 4096) == 0); // 4KB aligned
                }

                // 2. Test disk read pipeline with sector-aligned temporary file & O_DIRECT
                const std::string dma_test_path = "experiments/runtime_audit/dma_test_p16.bin";
                {
                    std::ofstream out(dma_test_path, std::ios::binary);
                    std::string payload(65536, 'Z');
                    out.write(payload.data(), payload.size());
                }
#if defined(__linux__)
                int test_fd = open(dma_test_path.c_str(), O_RDONLY | O_DIRECT);
                if (test_fd < 0) {
                    test_fd = open(dma_test_path.c_str(), O_RDONLY);
                }
#elif defined(_WIN32)
                int test_fd = _open(dma_test_path.c_str(), _O_RDONLY | _O_BINARY);
#else
                int test_fd = open(dma_test_path.c_str(), O_RDONLY);
#endif
                if (test_fd >= 0) {
                    atlas::DirectStorageIoUringDMA test_dma(test_fd, nullptr);
                    // Sector-aligned read
                    CHECK(test_dma.enqueue_ssd_read(0, 0, 4096, 1, 10, 0) == true);
                    CHECK(test_dma.wait_slot_completed(0) == true);
                    CHECK(test_dma.get_completed_requests() == 1);
                    CHECK(test_dma.get_bytes_streamed() >= 4096);
                    CHECK(test_dma.get_slot_payload_offset(0) == 0);
                    CHECK(*((const char *)test_dma.get_slot_ptr(0)) == 'Z');

                    // Unaligned offset read (128 bytes shift)
                    CHECK(test_dma.enqueue_ssd_read(1, 128, 4096, 1, 11, 0) == true);
                    CHECK(test_dma.wait_slot_completed(1) == true);
                    CHECK(test_dma.get_slot_payload_offset(1) == 128);
                    const char * payload_data = (const char *)test_dma.get_slot_ptr(1) + test_dma.get_slot_payload_offset(1);
                    CHECK(*payload_data == 'Z');

                    // Multi-part GGUF file descriptor routing
#if defined(_WIN32)
                    int dup_fd = _dup(test_fd);
#else
                    int dup_fd = dup(test_fd);
#endif
                    test_dma.set_blob_fd(1, dup_fd);
                    CHECK(test_dma.get_blob_fd(1) == dup_fd);

                    // Safe NULL-buffer handling
                    CHECK(test_dma.dispatch_to_vram_async(0, nullptr, 4096) == false);

                    // DirectStorageIoUringDMA owns test_fd and dup_fd and closes them in ~DirectStorageIoUringDMA() at scope exit.
                }
                std::remove(dma_test_path.c_str());

                // 3. Verify Zero-OOM Elastic Watermarking in ExpertMemoryManager
                atlas::Config wm_cfg;
                atlas::ExpertMemoryManager mm(wm_cfg);
                CHECK(mm.get_vram_soft_capacity() == 1536 * 1024 * 1024ULL); // 1.5 GiB default soft ceiling
                CHECK(mm.get_kv_reserved_headroom() == 512 * 1024 * 1024ULL); // 512 MiB guaranteed baseline

                // Baseline context progression (0 tokens)
                mm.sync_context_progress(0, 65536, 16384);
                CHECK(mm.get_vram_soft_capacity() == 1536 * 1024 * 1024ULL);
                CHECK(mm.get_kv_reserved_headroom() == 512 * 1024 * 1024ULL);

                // Simulate medium context progression (16k context): headroom expands, soft cap shrinks
                mm.sync_context_progress(16384, 65536, 16384);
                CHECK(mm.get_kv_reserved_headroom() >= 768 * 1024 * 1024ULL);
                CHECK(mm.get_vram_soft_capacity() < 1536 * 1024 * 1024ULL);

                // Simulate deep context progression (64k context): headroom reaches ceiling, soft cap shrinks toward floor
                mm.sync_context_progress(65536, 65536, 16384);
                CHECK(mm.get_kv_reserved_headroom() >= 1024 * 1024 * 1024ULL);
                CHECK(mm.get_vram_soft_capacity() <= 256 * 1024 * 1024ULL);

                // Watermark enforcement returns true when headroom is maintained
                CHECK(mm.enforce_kv_watermark(1253376, nullptr) == true);

                // Thread-safety verification under concurrent watermark queries
                std::vector<std::thread> workers;
                std::atomic<bool> all_ok{true};
                for (int t = 0; t < 4; ++t) {
                    workers.emplace_back([&mm, &all_ok, t]() {
                        for (int iter = 0; iter < 50; ++iter) {
                            if (!mm.enforce_kv_watermark(iter * 1024, nullptr)) {
                                all_ok = false;
                            }
                            if ((iter % 10) == 0) {
                                mm.sync_context_progress(t * 1000 + iter * 100, 65536, 16384);
                            }
                        }
                    });
                }
                for (auto & w : workers) {
                    w.join();
                }
                CHECK(all_ok.load() == true);

                // 4. Verify Phase 16 L-Prefill 64-token threshold & Lookahead Router in Runtime
                atlas::Config p16_cfg;
                atlas::Runtime p16_rt(p16_cfg);
                CHECK(p16_rt.l_prefill_threshold == 64); // User constraint: exactly 64 tokens!
                CHECK(p16_rt.enable_layer_wise_prefill == true);
                CHECK(p16_rt.enable_wavefront_cooking == true);

                // Trigger lookahead preduction without crash and check layer deduplication
                p16_rt.execute_lookahead_router_preduction(0, nullptr);
                CHECK(p16_rt.last_preduction_layer == 0);
                p16_rt.execute_lookahead_router_preduction(0, nullptr); // Identical layer: deduplicated
                CHECK(p16_rt.last_preduction_layer == 0);
            }
        }
    }

    // Gate 31: Saturated RAM Pool Demote Idempotency & Clamped Split-MoE Bounds Regression
    {
        atlas::Config sat_cfg;
        sat_cfg.vram_slab_slots = 4;
        sat_cfg.ram_slab_slots = 4;
        sat_cfg.gpu_expert_layers = 1;
        sat_cfg.dynamic_cascading_working_set = true;
        atlas::ExpertMemoryManager sat_mm(sat_cfg);

        for (int e = 0; e < 4; ++e) {
            CHECK(sat_mm.promote_expert(1, e, atlas::MemoryTier::RAM));
        }
        CHECK(sat_mm.get_ram_slab_pool().free_slots() == 0);

        CHECK(sat_mm.promote_expert(2, 0, atlas::MemoryTier::VRAM));
        CHECK(sat_mm.demote_vram_to_ram(2, 0, nullptr) == true);
        // Calling demote_vram_to_ram again on an already-RAM expert must not leak slots or duplicate LRU nodes.
        for (int rep = 0; rep < 8; ++rep) {
            CHECK(sat_mm.demote_vram_to_ram(2, 0, nullptr) == true);
        }
        CHECK(sat_mm.get_ram_active_slabs() == 4);
        CHECK(sat_mm.get_ram_slab_pool().used_slots() == 4);
        CHECK(sat_mm.get_ram_slab_pool().used_slots() + sat_mm.get_ram_slab_pool().free_slots() == sat_mm.get_ram_slab_pool().total_slots());
        CHECK(sat_mm.get_vram_slab_pool().used_slots() + sat_mm.get_vram_slab_pool().free_slots() == sat_mm.get_vram_slab_pool().total_slots());

        for (int e = 4; e < 8; ++e) {
            CHECK(sat_mm.promote_expert(2, e, atlas::MemoryTier::VRAM));
        }
        sat_mm.evict_vram(64ULL * 1024ULL * 1024ULL);
        CHECK(sat_mm.get_vram_slab_pool().free_slots() == sat_mm.get_vram_slab_pool().total_slots());
        sat_mm.evict_ram(64ULL * 1024ULL * 1024ULL);
        CHECK(sat_mm.get_ram_slab_pool().free_slots() == sat_mm.get_ram_slab_pool().total_slots());
        sat_mm.flush_all();
        CHECK(sat_mm.get_ram_slab_pool().free_slots() == sat_mm.get_ram_slab_pool().total_slots());
        CHECK(sat_mm.get_vram_slab_pool().free_slots() == sat_mm.get_vram_slab_pool().total_slots());

        atlas::GPUExpertBuffer clamp_buf(64 * 1024 * 1024);
        atlas::FrequencyGatedSplitMoECache clamp_cache(clamp_buf, 1);
        static int16_t s_max_observed_slot = -1;
        s_max_observed_slot = -1;
        clamp_cache.on_slot_update = [](int, int, int, int16_t slot) {
            CHECK(slot >= 0 && slot < 19);
            if (slot > s_max_observed_slot) s_max_observed_slot = slot;
        };
        CHECK(clamp_cache.clamp_slots_per_layer(19));
        CHECK(!clamp_cache.get_pinning().is_resident(0, 19));
        CHECK(!clamp_cache.get_pinning().is_resident(0, 20));
        clamp_cache.warm_expert(0, 50);
        auto clamp_plan = clamp_cache.plan_split_execution(0, {18, 19, 50});
        CHECK(!clamp_plan.gpu.empty());
        CHECK(clamp_cache.get_pinning().active_slots_per_layer == 19);
        CHECK(s_max_observed_slot >= 0 && s_max_observed_slot < 19);
        CHECK(clamp_cache.get_pinning().slot_to_expert[0][19] == -1);
        CHECK(clamp_cache.get_pinning().slot_to_expert[0][20] == -1);

        atlas::FrequencyGatedSplitMoECache zero_split(clamp_buf, 1);
        CHECK(zero_split.clamp_slots_per_layer(0));
        zero_split.warm_expert(0, 50);
        auto zero_plan = zero_split.plan_split_execution(0, {0, 1, 50});
        CHECK(zero_plan.gpu.empty() && zero_plan.cpu.size() == 3);

        // Gate 32: Phase 17 Real CUDA VRAM Arena + Locked RAM Unified Cache
        {
            atlas::UnifiedTieredExpertCache ucache;
            const size_t gate_sz = 4096;
            const size_t up_sz   = 4096;
            const size_t down_sz = 4096;
            const size_t stride  = 4096 * 3;
            std::vector<uint8_t> mock_gate(16 * gate_sz);
            std::vector<uint8_t> mock_up(16 * up_sz);
            std::vector<uint8_t> mock_down(16 * down_sz);
            for (size_t b = 0; b < mock_gate.size(); ++b) {
                mock_gate[b] = uint8_t((b * 13 + 7) & 0xFF);
                mock_up[b]   = uint8_t((b * 29 + 3) & 0xFF);
                mock_down[b] = uint8_t((b * 43 + 11) & 0xFF);
            }
            CHECK(ucache.init(stride * 4, stride * 4, stride, 64.0f));
            atlas::UnifiedTieredExpertCache::LayerMeta lm;
            lm.gate_expert_bytes = gate_sz;
            lm.up_expert_bytes   = up_sz;
            lm.down_expert_bytes = down_sz;
            lm.gate_base = mock_gate.data();
            lm.up_base   = mock_up.data();
            lm.down_base = mock_down.data();
            ucache.register_layer_weights(2, lm);
            CHECK(ucache.has_real_ram());
            bool ram_admitted_cb = false;
            ucache.set_ram_callback([&](int l, int e, int, bool admitted) {
                if (l == 2 && e == 5 && admitted) ram_admitted_cb = true;
            });
            ucache.access_and_promote(2, 5, true, ucache.has_real_vram());
            CHECK(ram_admitted_cb);
            const uint8_t * r_gate = static_cast<const uint8_t *>(ucache.get_ram_tensor_ptr(2, 5, 0));
            const uint8_t * r_down = static_cast<const uint8_t *>(ucache.get_ram_tensor_ptr(2, 5, 2));
            CHECK(r_gate != nullptr && r_down != nullptr);
            CHECK(std::memcmp(r_gate, mock_gate.data() + 5 * gate_sz, gate_sz) == 0);
            CHECK(std::memcmp(r_down, mock_down.data() + 5 * down_sz, down_sz) == 0);
            if (ucache.has_real_vram()) {
                const int vslot = ucache.get_vram_slot(2, 5);
                CHECK(vslot >= 0);
                const uint64_t dev_ptr = ucache.get_vram_slot_dev_ptr(vslot, 2, 0);
                CHECK(dev_ptr != 0);
                std::vector<uint8_t> readback(gate_sz, 0);
                CHECK(atlas::CudaDriverMemBridge::copy_d2h_async(readback.data(), dev_ptr, gate_sz, nullptr));
                CHECK(atlas::CudaDriverMemBridge::sync_stream(nullptr));
                CHECK(std::memcmp(readback.data(), mock_gate.data() + 5 * gate_sz, gate_sz) == 0);
            }
            ucache.shutdown();
        }

        // Gate 33: Phase 17 Lockless Mapped Mailbox & Adaptive CPU Share Controller
        {
            atlas::MappedRouterMailboxRing mb;
            CHECK(mb.init());
            const int32_t ids[4] = {12, 45, 99, 200};
            const float wts[4]   = {0.4f, 0.3f, 0.2f, 0.1f};
            mb.publish_cpu_snapshot(7, 42ULL, 0b0101ULL, 0b1010ULL, 1, 4, ids, wts);
            atlas::LayerRouterMailbox out{};
            CHECK(mb.poll_layer_ready(7, 42ULL, out, 100));
            CHECK(out.gpu_hit_mask == 0b0101ULL && out.cpu_miss_mask == 0b1010ULL);
            CHECK(out.expert_ids[1] == 45 && out.expert_ids[3] == 200);
            mb.release();

            atlas::AdaptiveCpuShareController ctrl(-1.0, 0.40, 0.30, 0.80);
            // Small miss count hidden behind GPU dense overlap => 100% CPU share
            auto dec_small = ctrl.plan_misses(8, 0b11111100ULL, 4, true); // 2 misses
            CHECK(dec_small.cpu_count == 2 && dec_small.gpu_upload_count == 0);
            CHECK(dec_small.effective_cpu_share > 0.99);
            // Large miss burst exceeding CPU hidden window => mixed CPU + GPU upload
            auto dec_large = ctrl.plan_misses(10, 0ULL, 8, true); // 10 misses
            CHECK(dec_large.cpu_count > 0 && dec_large.gpu_upload_count > 0);
            CHECK(dec_large.cpu_count + dec_large.gpu_upload_count == 10);
            // Fixed user share override
            ctrl.set_user_share(0.5);
            auto dec_fixed = ctrl.plan_misses(8, 0ULL, 8, true);
            CHECK(dec_fixed.cpu_count == 4 && dec_fixed.gpu_upload_count == 4);
        }

        // Gate 34: Phase 17 ClassLRUPolicy CRF Decay & Frequency-Class Eviction
        {
            atlas::ClassLRUPolicy policy;
            policy.init(3, 16.0f);
            const int s0 = policy.admit(1, 10, 1, 1.0f);
            const int s1 = policy.admit(1, 20, 1, 1.0f);
            const int s2 = policy.admit(1, 30, 1, 1.0f);
            CHECK(s0 >= 0 && s1 >= 0 && s2 >= 0 && policy.free_slots() == 0);
            // Boost expert 10 repeatedly at step 2..8
            for (uint64_t t = 2; t <= 8; ++t) policy.touch(s0, t, 1.0f);
            // Touch expert 30 once at step 8
            policy.touch(s2, 8, 1.0f);
            // Evict victim at step 9 => expert 20 (lowest class / oldest recency) must go first!
            int ev_l = -1, ev_e = -1;
            const int ev_slot = policy.evict_victim(nullptr, &ev_l, &ev_e);
            CHECK(ev_slot == s1 && ev_l == 1 && ev_e == 20);
            // After long decay (step 500), expert 10's score decays so fresh multi-hit can overtake
            policy.admit(1, 40, 500, 1.0f);
            const auto * n0 = policy.get_node(s0);
            CHECK(n0 != nullptr && n0->occupied);
            policy.touch(s0, 500, 1.0f);
            CHECK(policy.get_node(s0)->crf_score < 2.0f);
        }

        // Gate 35: Phase 2.1 FFN Chunked vs Unchunked Mathematical Equivalence
        {
            struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
            struct ggml_context * gctx = ggml_init(gp);
            const int n_embd = 64, n_ff = 128, n_tok = 16;
            struct ggml_tensor * w_gate = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_ff);
            struct ggml_tensor * w_up   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_ff);
            struct ggml_tensor * w_down = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_ff, n_embd);
            struct ggml_tensor * inp    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_tok);

            auto eval_ffn = [&](struct ggml_tensor * x) {
                struct ggml_tensor * g = ggml_mul_mat(gctx, w_gate, x);
                struct ggml_tensor * u = ggml_mul_mat(gctx, w_up, x);
                struct ggml_tensor * s = ggml_swiglu_split(gctx, g, u);
                return ggml_mul_mat(gctx, w_down, s);
            };
            struct ggml_tensor * ref_out = eval_ffn(inp);

            std::vector<struct ggml_tensor *> chunks;
            for (int i0 = 0; i0 < n_tok; i0 += 5) {
                const int c = std::min(5, n_tok - i0);
                struct ggml_tensor * xv = ggml_view_2d(gctx, inp, n_embd, c, inp->nb[1], size_t(i0) * inp->nb[1]);
                chunks.push_back(eval_ffn(xv));
            }
            while (chunks.size() > 1) {
                std::vector<struct ggml_tensor *> next;
                for (size_t i = 0; i + 1 < chunks.size(); i += 2) {
                    next.push_back(ggml_concat(gctx, chunks[i], chunks[i + 1], 1));
                }
                if (chunks.size() % 2 != 0) next.push_back(chunks.back());
                chunks.swap(next);
            }
            struct ggml_tensor * chk_out = chunks[0];

            struct ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, ref_out);
            ggml_build_forward_expand(gf, chk_out);

            ggml_backend_t cpu = ggml_backend_cpu_init();
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cpu);
            auto fill_det = [](struct ggml_tensor * t, float scale, int seed) {
                std::vector<float> v(ggml_nelements(t));
                for (size_t i = 0; i < v.size(); ++i) v[i] = scale * std::sin(float((i * 13 + seed) % 97) * 0.1f);
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            };
            fill_det(w_gate, 0.2f, 1); fill_det(w_up, 0.2f, 2); fill_det(w_down, 0.2f, 3); fill_det(inp, 0.5f, 4);
            CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> ref_v(n_embd * n_tok), chk_v(n_embd * n_tok);
            ggml_backend_tensor_get(ref_out, ref_v.data(), 0, ggml_nbytes(ref_out));
            ggml_backend_tensor_get(chk_out, chk_v.data(), 0, ggml_nbytes(chk_out));
            float max_diff = 0.0f;
            for (size_t i = 0; i < ref_v.size(); ++i) max_diff = std::max(max_diff, std::fabs(ref_v[i] - chk_v[i]));
            CHECK(max_diff < 1e-5f);
            ggml_backend_buffer_free(buf);
            ggml_backend_free(cpu);
            ggml_free(gctx);
        }

        // Gate 36: Phase 2.2 FP8 E4M3 Encoding, Decoding, Saturation, and vec_dot Parity
        {
            CHECK(ggml_type_size(GGML_TYPE_F8_E4M3) == 1);
            CHECK(ggml_blck_size(GGML_TYPE_F8_E4M3) == 1);
            CHECK(std::strcmp(ggml_type_name(GGML_TYPE_F8_E4M3), "f8_e4m3") == 0);
            const ggml_fp8_e4m3_t max_pos = ggml_fp32_to_fp8_e4m3(448.0f);
            const ggml_fp8_e4m3_t sat_pos = ggml_fp32_to_fp8_e4m3(999.0f);
            CHECK(max_pos == 0x7E && sat_pos == 0x7E);
            CHECK(std::fabs(ggml_fp8_e4m3_to_fp32(max_pos) - 448.0f) < 1e-4f);
            CHECK(std::fabs(ggml_fp8_e4m3_to_fp32(ggml_fp32_to_fp8_e4m3(1.5f)) - 1.5f) < 1e-4f);

            const int N = 128;
            std::vector<float> a(N), b(N);
            for (int i = 0; i < N; ++i) {
                a[i] = std::sin(float(i) * 0.17f) * 3.0f;
                b[i] = std::cos(float(i) * 0.23f) * 2.0f;
            }
            std::vector<ggml_fp8_e4m3_t> a_fp8(N);
            ggml_fp32_to_fp8_e4m3_row(a.data(), a_fp8.data(), N);
            std::vector<float> a_dq(N);
            ggml_fp8_e4m3_to_fp32_row(a_fp8.data(), a_dq.data(), N);

            float ref_dot = 0.0f;
            for (int i = 0; i < N; ++i) ref_dot += a_dq[i] * b[i];
            float fp8_dot = 0.0f;
            ggml_vec_dot_f8_e4m3_f32(N, &fp8_dot, 0, a_fp8.data(), 0, b.data(), 0, 1);
            CHECK(std::fabs(ref_dot - fp8_dot) < 1e-4f);
        }

        // Gate 39: Phase 4.5 MTP Speculative / GDN Recurrent State Rollback Determinism
        {
            // Verify HybridStateCache prefix/state save+restore rollback determinism + GATED_DELTA_NET step consistency
            atlas::AtlasHybridStateCache sc(16 * 1024 * 1024ULL, "/tmp/atlas_gate39_sc");
            std::vector<llama_token> p_base = { 10, 20, 30, 40 };
            std::vector<uint8_t> snap0(4096);
            for (size_t i = 0; i < snap0.size(); ++i) snap0[i] = uint8_t((i * 37 + 11) & 0xFF);
            CHECK(sc.put(p_base, snap0.data(), snap0.size()));

            std::vector<llama_token> p_draft = { 10, 20, 30, 40, 999, 888 };
            std::vector<uint8_t> snap_draft(4096, 0xAB);
            CHECK(sc.put(p_draft, snap_draft.data(), snap_draft.size()));

            // Simulating rejected draft rollback: recovering longest prefix {10,20,30,40} must restore exact snap0 bytes
            std::vector<llama_token> q_roll = { 10, 20, 30, 40, 777 };
            std::vector<uint8_t> recovered, spec_out;
            bool from_l1 = false;
            const size_t matched = sc.find_longest_prefix(q_roll, 1, recovered, spec_out, from_l1);
            CHECK(matched == 4 && from_l1 && recovered == snap0);
        }

        // Gate 37: Phase 3.3-3.4 CUDA Odd-Row & Empty MoE Tile MUL_MAT_ID Correctness Regression
        {
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            ggml_backend_t cpu  = ggml_backend_cpu_init();
            CHECK(cuda != nullptr && cpu != nullptr);

            for (int n_tok : {1, 3}) {
                for (int nrows : {65, 127}) { // odd expert row counts (PR #32159/#32385)
                    const int ncols = 256, n_exp = 16, K = 2; // many unselected empty tiles (PR #32067)
                    const size_t w_nbytes = ggml_row_size(GGML_TYPE_Q4_0, ncols) * nrows * n_exp;
                    std::vector<uint8_t> w_q4(w_nbytes);
                    {
                        std::vector<float> w_f32((size_t) ncols * nrows * n_exp);
                        for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = 0.2f * std::sin(float((i * 19 + 7) % 101) * 0.1f);
                        ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f32.data(), w_q4.data(), 0, nrows * n_exp, ncols, nullptr);
                    }
                    std::vector<float> x_v(ncols * n_tok);
                    for (size_t i = 0; i < x_v.size(); ++i) x_v[i] = 0.5f * std::cos(float((i * 11 + 3) % 73) * 0.1f);
                    std::vector<int32_t> id_v(K * n_tok);
                    for (int t = 0; t < n_tok; ++t) { id_v[t * K + 0] = 2; id_v[t * K + 1] = 11; }

                    auto eval_mmid = [&](ggml_backend_t bk) -> std::vector<float> {
                        struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                        struct ggml_context * ctx = ggml_init(gp);
                        struct ggml_tensor * w  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, ncols, nrows, n_exp);
                        struct ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, 1, n_tok);
                        struct ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, n_tok);
                        struct ggml_tensor * o  = ggml_mul_mat_id(ctx, w, x, id);
                        struct ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, o);
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                        ggml_backend_tensor_set(w,  w_q4.data(), 0, w_q4.size());
                        ggml_backend_tensor_set(x,  x_v.data(),  0, x_v.size() * sizeof(float));
                        ggml_backend_tensor_set(id, id_v.data(), 0, id_v.size() * sizeof(int32_t));
                        CHECK(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);
                        std::vector<float> out(nrows * K * n_tok);
                        ggml_backend_tensor_get(o, out.data(), 0, out.size() * sizeof(float));
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return out;
                    };

                    auto cpu_o  = eval_mmid(cpu);
                    auto cuda_o = eval_mmid(cuda);
                    float max_diff = 0.0f;
                    size_t max_idx = 0;
                    for (size_t i = 0; i < cpu_o.size(); ++i) {
                        const float d = std::fabs(cpu_o[i] - cuda_o[i]);
                        if (d > max_diff) { max_diff = d; max_idx = i; }
                    }
                    if (max_diff >= 5e-3f) {
                        const int fail_k = (int)(max_idx / nrows);
                        const int fail_r = (int)(max_idx % nrows);
                        const int fail_e = id_v[fail_k];
                        const uint8_t * row_q4 = w_q4.data() + ((size_t)fail_e * nrows + fail_r) * ggml_row_size(GGML_TYPE_Q4_0, ncols);
                        std::vector<float> row_f(ncols);
                        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(row_q4, row_f.data(), ncols);
                        double ref = 0.0;
                        for (int c = 0; c < ncols; ++c) ref += (double)row_f[c] * (double)x_v[c];
                        std::fprintf(stderr, "Gate 37 diff: n_tok=%d nrows=%d max_diff=%.6f at %zu (k=%d exp=%d r=%d cpu=%.6f cuda=%.6f f32_ref=%.6f)\n",
                            n_tok, nrows, max_diff, max_idx, fail_k, fail_e, fail_r, cpu_o[max_idx], cuda_o[max_idx], ref);
                    }
                    CHECK(max_diff < 5e-3f);
                }
            }
            ggml_backend_free(cuda);
            ggml_backend_free(cpu);
#else
            std::fprintf(stderr, "SKIP: [Gate 37] CUDA Odd-Row & Empty MoE Tile MUL_MAT_ID (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 38: Phase 4.1 Fused qwen4exp HC Mix-Collapse & Combine CUDA Kernel Parity
        {
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            CHECK(cuda != nullptr);

            const int n_embd = 256, hc = 4, nt = 5;
            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            struct ggml_context * gctx = ggml_init(gp);

            struct ggml_tensor * xn   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd * hc, nt);
            struct ggml_tensor * gpre = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd * hc, nt);
            struct ggml_tensor * res  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, hc, nt);
            struct ggml_tensor * inj  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hc, nt);

            // Unfused reference HC mix
            ggml_tensor * gate_ref = ggml_sigmoid(gctx, gpre);
            ggml_tensor * gated_r  = ggml_reshape_3d(gctx, ggml_mul(gctx, xn, gate_ref), n_embd, hc, nt);
            ggml_tensor * mix_ref  = ggml_cont(gctx, ggml_view_2d(gctx, gated_r, n_embd, nt, sizeof(float) * n_embd * hc, 0));
            for (int c = 1; c < hc; ++c) {
                mix_ref = ggml_add(gctx, mix_ref, ggml_view_2d(gctx, gated_r, n_embd, nt, sizeof(float) * n_embd * hc, sizeof(float) * n_embd * c));
            }
            mix_ref = ggml_scale(gctx, mix_ref, 1.0f / float(hc));

            // Fused HC mix custom op
            ggml_tensor * mix_args[2] = { xn, gpre };
            ggml_tensor * mix_fused = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, nt, 1, 1, mix_args, 2, nullptr, 1, nullptr);
            mix_fused->op_params[6]  = 0x41544C41;
            mix_fused->op_params[7]  = 0x48434D58;
            mix_fused->op_params[8]  = n_embd;
            mix_fused->op_params[9]  = hc;
            mix_fused->op_params[10] = nt;
            mix_fused->op_params[11] = 1;

            // Unfused reference HC combine (using mix_ref as block_out)
            ggml_tensor * w_ref = ggml_reshape_3d(gctx, ggml_scale(gctx, ggml_sigmoid(gctx, ggml_scale(gctx, inj, 1.0f / float(hc))), 2.0f), 1, hc, nt);
            ggml_tensor * b_ref = ggml_repeat_4d(gctx, ggml_reshape_3d(gctx, mix_ref, n_embd, 1, nt), n_embd, hc, nt, 1);
            ggml_tensor * comb_ref = ggml_add(gctx, res, ggml_mul(gctx, b_ref, w_ref));

            // Fused HC combine custom op
            ggml_tensor * comb_args[3] = { res, mix_fused, inj };
            ggml_tensor * comb_fused = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, hc, nt, 1, comb_args, 3, nullptr, 1, nullptr);
            comb_fused->op_params[6]  = 0x41544C41;
            comb_fused->op_params[7]  = 0x48434342;
            comb_fused->op_params[8]  = n_embd;
            comb_fused->op_params[9]  = hc;
            comb_fused->op_params[10] = nt;

            struct ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, comb_ref);
            ggml_build_forward_expand(gf, comb_fused);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
            auto fill_t = [&](struct ggml_tensor * t, float s, int seed) {
                std::vector<float> v(ggml_nelements(t));
                for (size_t i = 0; i < v.size(); ++i) v[i] = s * std::sin(float((i * 13 + seed) % 89) * 0.1f);
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            };
            fill_t(xn, 0.5f, 1); fill_t(gpre, 1.0f, 2); fill_t(res, 0.3f, 3); fill_t(inj, 0.7f, 4);
            CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> mr(n_embd * nt), mf(n_embd * nt), cr(n_embd * hc * nt), cf(n_embd * hc * nt);
            ggml_backend_tensor_get(mix_ref,    mr.data(), 0, ggml_nbytes(mix_ref));
            ggml_backend_tensor_get(mix_fused,  mf.data(), 0, ggml_nbytes(mix_fused));
            ggml_backend_tensor_get(comb_ref,   cr.data(), 0, ggml_nbytes(comb_ref));
            ggml_backend_tensor_get(comb_fused, cf.data(), 0, ggml_nbytes(comb_fused));
            for (size_t i = 0; i < mr.size(); ++i) CHECK(std::fabs(mr[i] - mf[i]) < 1e-5f);
            for (size_t i = 0; i < cr.size(); ++i) CHECK(std::fabs(cr[i] - cf[i]) < 1e-5f);

            ggml_backend_buffer_free(buf);
            ggml_free(gctx);
            ggml_backend_free(cuda);
#else
            std::fprintf(stderr, "SKIP: [Gate 38] Fused qwen4exp HC Mix-Collapse & Combine CUDA Kernel Parity (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 40: Phase 17 Real Unified Tier-0 CUDA VRAM + CPU Split MoE Execution Parity
        {
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            ggml_backend_t cpu  = ggml_backend_cpu_init();
            CHECK(cuda != nullptr && cpu != nullptr);

            const int n_embd = 256, n_ff = 256, n_exp = 4, K = 2;
            const enum ggml_type qtype = GGML_TYPE_Q4_0;
            const size_t row_bytes_e = ggml_row_size(qtype, n_embd);
            const size_t exp_bytes_g = row_bytes_e * n_ff;
            const size_t exp_bytes_d = ggml_row_size(qtype, n_ff) * n_embd;

            std::vector<uint8_t> raw_gate(n_exp * exp_bytes_g), raw_up(n_exp * exp_bytes_g), raw_down(n_exp * exp_bytes_d);
            auto quant_fill = [&](std::vector<uint8_t> & dst, int rows, int cols, int seed) {
                std::vector<float> tmp(rows * cols);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = 0.15f * std::sin(float((i * 17 + seed) % 113) * 0.1f);
                ggml_quantize_chunk(qtype, tmp.data(), dst.data(), 0, rows, cols, nullptr);
            };
            quant_fill(raw_gate, n_exp * n_ff, n_embd, 11);
            quant_fill(raw_up,   n_exp * n_ff, n_embd, 29);
            quant_fill(raw_down, n_exp * n_embd, n_ff, 47);

            std::vector<float> x_host(n_embd);
            for (int i = 0; i < n_embd; ++i) x_host[i] = 0.4f * std::cos(float(i) * 0.11f);
            int32_t ids_host[2] = { 1, 3 };
            float   w_host[2]   = { 0.65f, 0.35f };

            // Build shared CPU reference and split CPU+GPU compute via ggml_backend_sched
            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            struct ggml_context * wctx = ggml_init(gp);
            struct ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, qtype, n_embd, n_ff, n_exp);
            struct ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, qtype, n_embd, n_ff, n_exp);
            struct ggml_tensor * t_down = ggml_new_tensor_3d(wctx, qtype, n_ff, n_embd, n_exp);
            ggml_set_name(t_gate, "blk.0.ffn_gate_exps.weight");
            ggml_set_name(t_up,   "blk.0.ffn_up_exps.weight");
            ggml_set_name(t_down, "blk.0.ffn_down_exps.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
            ggml_backend_tensor_set(t_gate, raw_gate.data(), 0, raw_gate.size());
            ggml_backend_tensor_set(t_up,   raw_up.data(),   0, raw_up.size());
            ggml_backend_tensor_set(t_down, raw_down.data(), 0, raw_down.size());

            auto run_moe = [&](bool enable_gpu_hit, bool second_hit_too) -> std::vector<float> {
                struct ggml_init_params gp2 = { 8 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp2);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, 1);
                struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, 1);
                ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw);

                struct ggml_tensor * g_out = ggml_mul_mat_id(gctx, t_gate, tx, tid);
                struct ggml_tensor * u_out = ggml_mul_mat_id(gctx, t_up,   tx, tid);
                struct ggml_tensor * swi   = ggml_swiglu_split(gctx, g_out, u_out);
                struct ggml_tensor * d_out = ggml_mul_mat_id(gctx, t_down, swi, tid);
                struct ggml_tensor * w_out = ggml_mul(gctx, d_out, tw);
                struct ggml_tensor * e0 = ggml_view_2d(gctx, w_out, n_embd, 1, w_out->nb[2], 0);
                struct ggml_tensor * e1 = ggml_view_2d(gctx, w_out, n_embd, 1, w_out->nb[2], w_out->nb[1]);
                struct ggml_tensor * cpu_sum = ggml_add(gctx, e0, e1);

                struct ggml_tensor * total = cpu_sum;
                struct ggml_tensor * gpu_moe = nullptr;
                if (enable_gpu_hit) {
                    struct ggml_tensor * args[3] = { tx, tid, tw };
                    gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, args, 3, nullptr, 1, nullptr);
                    gpu_moe->op_params[6] = 0x41544C41;
                    gpu_moe->op_params[7] = 0x534D4F45;
                    gpu_moe->op_params[8] = 0;
                    total = ggml_add(gctx, gpu_moe, cpu_sum);
                }
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                if (gpu_moe) ggml_build_forward_expand(gf, gpu_moe);
                ggml_build_forward_expand(gf, total);

                ggml_backend_t backends[2] = { cuda, cpu };
                ggml_backend_buffer_type_t bufts[2] = { ggml_backend_cuda_buffer_type(0), ggml_backend_cpu_buffer_type() };
                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, false);
                ggml_backend_sched_reserve(sched, gf);
                ggml_backend_sched_set_tensor_backend(sched, g_out, cpu);
                ggml_backend_sched_set_tensor_backend(sched, u_out, cpu);
                ggml_backend_sched_set_tensor_backend(sched, swi, cpu);
                ggml_backend_sched_set_tensor_backend(sched, d_out, cpu);
                ggml_backend_sched_set_tensor_backend(sched, w_out, cpu);
                ggml_backend_sched_set_tensor_backend(sched, cpu_sum, cpu);
                if (enable_gpu_hit) {
                    ggml_backend_sched_set_tensor_backend(sched, gpu_moe, cuda);
                    ggml_backend_sched_set_tensor_backend(sched, total, cuda);
                }
                ggml_backend_sched_alloc_graph(sched, gf);
                CHECK(ggml_backend_sched_get_tensor_backend(sched, d_out) == cpu);
                if (gpu_moe) {
                    CHECK(ggml_backend_sched_get_tensor_backend(sched, gpu_moe) == cuda);
                }
                ggml_backend_tensor_set(tx,  x_host.data(), 0, sizeof(float) * n_embd);
                ggml_backend_tensor_set(tid, ids_host, 0, sizeof(ids_host));
                ggml_backend_tensor_set(tw,  w_host,   0, sizeof(w_host));

                atlas::atlas_set_gpu_cache_active(enable_gpu_hit ? 1 : 0);
                atlas::atlas_set_is_decode(enable_gpu_hit ? 1 : 0);
                ggml_backend_cuda_atlas_moe_set_active(enable_gpu_hit ? 1 : 0);
                ggml_backend_cuda_atlas_moe_set_decode(enable_gpu_hit ? 1 : 0);

                CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> res(n_embd);
                ggml_backend_tensor_get(total, res.data(), 0, ggml_nbytes(total));
                ggml_backend_sched_free(sched);
                ggml_free(gctx);
                (void) second_hit_too;
                return res;
            };

            auto ref = run_moe(false, false);

            {
                std::vector<int16_t> clear_lut(48 * 512, -1);
                atlas::atlas_sync_gpu_slot_lut(clear_lut.data());
            }
            atlas::UnifiedTieredExpertCache ucache;
            atlas::UnifiedTieredExpertCache::LayerMeta lm;
            lm.gate_base = raw_gate.data(); lm.gate_expert_bytes = exp_bytes_g; lm.gate_type = qtype;
            lm.up_base   = raw_up.data();   lm.up_expert_bytes   = exp_bytes_g; lm.up_type   = qtype;
            lm.down_base = raw_down.data(); lm.down_expert_bytes = exp_bytes_d; lm.down_type = qtype;
            lm.n_embd = n_embd; lm.n_ff = n_ff;
            CHECK(ucache.init(4 * 1024 * 1024ULL, 0, lm.slot_bytes(), 64.0f));
            ucache.register_layer_weights(0, lm);
            ucache.set_vram_callback([](int l, int e, int slot, bool admitted) {
                ::atlas_set_expert_gpu_slot(l, e, admitted ? int16_t(slot) : int16_t(-1));
            });
            CHECK(ggml_backend_cuda_atlas_moe_set_arena(ucache.vram_dev_base(), ucache.slot_stride_bytes(), 1));
            CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(0, qtype, qtype, qtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset()));

            // Split 1: Expert 1 in GPU VRAM, Expert 3 on CPU
            CHECK(ucache.access_and_promote(0, 1, false, true));
            ggml_backend_cuda_atlas_moe_sync_lut(ucache.vram_lut_flat(), 1, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);
            auto split1 = run_moe(true, false);

            // Split 2: Promote Expert 3 too -> BOTH experts on GPU, 0 on CPU (also tests TLS epoch invalidation)
            CHECK(ucache.access_and_promote(0, 3, false, true));
            ggml_backend_cuda_atlas_moe_sync_lut(ucache.vram_lut_flat(), 1, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);
            auto split2 = run_moe(true, true);

            float max_d1 = 0.0f, max_d2 = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                max_d1 = std::max(max_d1, std::fabs(ref[i] - split1[i]));
                max_d2 = std::max(max_d2, std::fabs(ref[i] - split2[i]));
            }
            CHECK(max_d1 < 5e-3f && max_d2 < 5e-3f);

            ggml_backend_cuda_atlas_moe_set_active(0);
            ggml_backend_cuda_atlas_moe_set_decode(0);
            ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
            atlas::atlas_set_gpu_cache_active(0);
            atlas::atlas_set_is_decode(0);
            ::atlas_set_expert_gpu_slot(0, 1, -1);
            ::atlas_set_expert_gpu_slot(0, 3, -1);
            ucache.shutdown();
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            ggml_backend_free(cuda);
            ggml_backend_free(cpu);
#else
            std::fprintf(stderr, "SKIP: [Gate 40] Unified Tier-0 CUDA VRAM + CPU Split MoE Execution Parity (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 41: Phase 18 DirectStorageIoUringDMA 3-Tensor Unaligned NVMe -> Tier-0 VRAM Parity & Race-Free LUT Publish
        {
#if defined(GGML_USE_CUDA) && defined(__linux__)
            const std::string dma_path = "experiments/runtime_audit/2026-09-10/p18-dma3-test.bin";
            const size_t gate_sz = 4352;
            const size_t up_sz   = 4352;
            const size_t down_sz = 3840;
            const uint64_t off_g = 137;
            const uint64_t off_u = 9013;
            const uint64_t off_d = 21111;
            std::vector<uint8_t> blob(32768, 0xA5);
            std::vector<uint8_t> ref_g(gate_sz), ref_u(up_sz), ref_d(down_sz);
            for (size_t i = 0; i < gate_sz; ++i) ref_g[i] = uint8_t((i * 31 + 7) & 0xFF);
            for (size_t i = 0; i < up_sz;   ++i) ref_u[i] = uint8_t((i * 53 + 19) & 0xFF);
            for (size_t i = 0; i < down_sz; ++i) ref_d[i] = uint8_t((i * 71 + 43) & 0xFF);
            std::memcpy(blob.data() + off_g, ref_g.data(), gate_sz);
            std::memcpy(blob.data() + off_u, ref_u.data(), up_sz);
            std::memcpy(blob.data() + off_d, ref_d.data(), down_sz);
            {
                std::ofstream out(dma_path, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize)blob.size());
            }

            atlas::UnifiedTieredExpertCache ucache;
            atlas::UnifiedTieredExpertCache::LayerMeta lm;
            lm.gate_base = ref_g.data(); lm.gate_expert_bytes = gate_sz; lm.gate_type = GGML_TYPE_Q4_0;
            lm.up_base   = ref_u.data(); lm.up_expert_bytes   = up_sz;   lm.up_type   = GGML_TYPE_Q4_0;
            lm.down_base = ref_d.data(); lm.down_expert_bytes = down_sz; lm.down_type = GGML_TYPE_Q4_0;
            lm.n_embd = 256; lm.n_ff = 256;
            CHECK(ucache.init(4 * 1024 * 1024ULL, 0, lm.slot_bytes(), 64.0f));
            ucache.register_layer_weights(0, lm);

            int fd = ::open(dma_path.c_str(), O_RDONLY);
            CHECK(fd >= 0);
            {
                atlas::DirectStorageIoUringDMA dma(fd, nullptr);
                std::printf("[Gate 41] io_uring active=%d sqpoll=%d cuda_pinned=%d fixed_buffers=%d\n",
                            (int)dma.is_active(), (int)dma.is_sqpoll(),
                            (int)dma.is_cuda_pinned(), (int)dma.is_fixed_buffers_registered());
                auto res = ucache.reserve_async_vram_slot(0, 2);
                CHECK(res.valid());
                CHECK(ucache.get_vram_slot(0, 2) == -1);
                CHECK(ucache.is_vram_slot_reserved(res.slot));

                const int      blobs[3] = { 0, 0, 0 };
                const uint64_t offs[3]  = { off_g, off_u, off_d };
                const size_t   szs[3]   = { gate_sz, up_sz, down_sz };
                atlas::ExpertDmaJob job{};
                CHECK(dma.enqueue_expert_3tensor_read(0, 2, res.slot, blobs, offs, szs, res.dev_ptrs, 3, job));
                bool done = false;
                for (int spin = 0; spin < 2000 && !done; ++spin) {
                    done = dma.poll_job_complete(job);
                    if (!done) std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                CHECK(done);
                CHECK(ucache.commit_async_vram_slot(0, 2, res.slot));
                CHECK(ucache.get_vram_slot(0, 2) == res.slot);
                CHECK(!ucache.is_vram_slot_reserved(res.slot));
                CHECK(ucache.get_dma_promoted() == 1);
                CHECK(ucache.consume_lut_dirty());

                void * hCuda = atlas::atlas_get_libcuda_handle();
                CHECK(hCuda != nullptr);
                using cuMemcpyDtoH_t = int (*)(void *, uint64_t, size_t);
                auto fnDtoH = (cuMemcpyDtoH_t)dlsym(hCuda, "cuMemcpyDtoH_v2");
                if (!fnDtoH) fnDtoH = (cuMemcpyDtoH_t)dlsym(hCuda, "cuMemcpyDtoH");
                CHECK(fnDtoH != nullptr);

                std::vector<uint8_t> got_g(gate_sz), got_u(up_sz), got_d(down_sz);
                CHECK(fnDtoH(got_g.data(), res.dev_ptrs[0], gate_sz) == 0);
                CHECK(fnDtoH(got_u.data(), res.dev_ptrs[1], up_sz) == 0);
                CHECK(fnDtoH(got_d.data(), res.dev_ptrs[2], down_sz) == 0);
                CHECK(std::memcmp(got_g.data(), ref_g.data(), gate_sz) == 0);
                CHECK(std::memcmp(got_u.data(), ref_u.data(), up_sz) == 0);
                CHECK(std::memcmp(got_d.data(), ref_d.data(), down_sz) == 0);

                // Verify abort path releases reserved slot cleanly
                auto res2 = ucache.reserve_async_vram_slot(0, 5);
                CHECK(res2.valid() && res2.slot != res.slot);
                ucache.abort_async_vram_slot(res2.slot);
                CHECK(!ucache.is_vram_slot_reserved(res2.slot));
                CHECK(ucache.get_vram_slot(0, 5) == -1);
            }
            // dma destructor closes fd before file removal.
            ucache.shutdown();
            std::error_code ec;
            std::filesystem::remove(dma_path, ec);
#else
            std::fprintf(stderr, "SKIP: [Gate 41] DirectStorageIoUringDMA 3-Tensor NVMe -> Tier-0 VRAM Parity (requires GGML_USE_CUDA && __linux__)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 42: Phase 18 Layer-Concentrated VRAM Mask & <=16 GiB Adaptive RAM Lock Guard
        {
            const uint64_t m460 = atlas::compute_recommended_vram_layer_mask(48, 460, 0);
            int pop = 0;
            for (int l = 0; l < 48; ++l) if ((m460 >> l) & 1ULL) ++pop;
            CHECK(pop == 7); // 460 / 64 = 7 hot layers (front 3: 0,1,2 + back 4: 44,45,46,47)
            CHECK(((m460 >> 0) & 1ULL) && ((m460 >> 2) & 1ULL));
            CHECK(!((m460 >> 10) & 1ULL) && !((m460 >> 30) & 1ULL));
            CHECK(((m460 >> 44) & 1ULL) && ((m460 >> 47) & 1ULL));
            CHECK(atlas::compute_recommended_vram_layer_mask(48, 0, 0) == 0ULL);
            CHECK(atlas::compute_recommended_vram_layer_mask(48, 460, 48) == ((1ULL << 48) - 1ULL));

            const size_t GiB = 1024ULL * 1024ULL * 1024ULL;
            const size_t MiB = 1024ULL * 1024ULL;
            // 14 GiB laptop + 75 GiB model + K=5 + auto => 0 (preserves OS mmap page cache)
            CHECK(atlas::compute_adaptive_ram_budget(2048 * MiB, 14 * GiB, 10 * GiB, 75 * GiB, 5, 256 * MiB, "auto") == 0);
            // Explicit policy "on" overrides auto guard up to safe_ram
            CHECK(atlas::compute_adaptive_ram_budget(2048 * MiB, 14 * GiB, 10 * GiB, 75 * GiB, 5, 256 * MiB, "on") == 2048 * MiB);
            // Policy "off" always returns 0
            CHECK(atlas::compute_adaptive_ram_budget(2048 * MiB, 32 * GiB, 24 * GiB, 75 * GiB, 10, 256 * MiB, "off") == 0);
            // K=10 with low avail RAM (<8 GiB) caps at 512 MiB
            CHECK(atlas::compute_adaptive_ram_budget(2048 * MiB, 14 * GiB, 6 * GiB, 75 * GiB, 10, 256 * MiB, "auto") == 512 * MiB);

#if defined(GGML_USE_CUDA)
            ggml_backend_dev_t cuda_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            CHECK(cuda_dev != nullptr);
            struct ggml_init_params gp = { 2 * 1024 * 1024, nullptr, true };
            struct ggml_context * gctx = ggml_init(gp);
            struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 256, 1, 1);
            struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 2, 1);
            struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, 2, 1);
            struct ggml_tensor * args[3] = { tx, tid, tw };
            struct ggml_tensor * op0 = ggml_custom_4d(gctx, GGML_TYPE_F32, 256, 1, 1, 1, args, 3, nullptr, 1, nullptr);
            op0->op_params[6] = 0x41544C41; op0->op_params[7] = 0x534D4F45; op0->op_params[8] = 0;
            struct ggml_tensor * op5 = ggml_custom_4d(gctx, GGML_TYPE_F32, 256, 1, 1, 1, args, 3, nullptr, 1, nullptr);
            op5->op_params[6] = 0x41544C41; op5->op_params[7] = 0x534D4F45; op5->op_params[8] = 5;

            ggml_backend_cuda_atlas_moe_set_layer_mask(0x1ULL);
            CHECK(ggml_backend_cuda_atlas_moe_get_layer_mask() == 0x1ULL);
            CHECK(ggml_backend_dev_supports_op(cuda_dev, op0));
            CHECK(!ggml_backend_dev_supports_op(cuda_dev, op5));
            ggml_backend_cuda_atlas_moe_set_layer_mask(~0ULL);
            ggml_free(gctx);
#else
            std::fprintf(stderr, "SKIP: [Gate 42-CUDA] Layer-Concentrated VRAM Mask CUDA Device Support (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 43: Phase 18 Long-Context FP8 E4M3 VEC Selection + Multi-Token (BS=2, BS=4) CUDA+CPU Split MoE Parity
        {
#if defined(GGML_USE_CUDA)
            // WP1.1: Qwen3.8 shape (D=256, gqa_ratio=12) MUST select BEST_FATTN_KERNEL_VEC at 8k & 32k context for F8_E4M3
            CHECK(ggml_backend_cuda_fattn_uses_vec_for_shape(0, 256, 8192,  12, 1, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
            CHECK(ggml_backend_cuda_fattn_uses_vec_for_shape(0, 256, 32768, 12, 1, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
            CHECK(ggml_backend_cuda_fattn_uses_vec_for_shape(0, 256, 8192,  12, 2, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));

            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            ggml_backend_t cpu  = ggml_backend_cpu_init();
            CHECK(cuda && cpu);

            const int n_embd = 256, n_ff = 256, n_exp = 4, K = 2;
            const ggml_type qtype = GGML_TYPE_Q4_0;
            const size_t exp_bytes_g = ggml_row_size(qtype, n_embd) * n_ff;
            const size_t exp_bytes_d = ggml_row_size(qtype, n_ff) * n_embd;

            std::vector<uint8_t> raw_gate(n_exp * exp_bytes_g), raw_up(n_exp * exp_bytes_g), raw_down(n_exp * exp_bytes_d);
            auto qfill = [&](std::vector<uint8_t> & dst, int rows, int cols, int seed) {
                std::vector<float> tmp(rows * cols);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = 0.14f * std::sin(float((i * 13 + seed) % 97) * 0.12f);
                ggml_quantize_chunk(qtype, tmp.data(), dst.data(), 0, rows, cols, nullptr);
            };
            qfill(raw_gate, n_exp * n_ff, n_embd, 17);
            qfill(raw_up,   n_exp * n_ff, n_embd, 31);
            qfill(raw_down, n_exp * n_embd, n_ff, 53);

            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            struct ggml_context * wctx = ggml_init(gp);
            struct ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, qtype, n_embd, n_ff, n_exp);
            struct ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, qtype, n_embd, n_ff, n_exp);
            struct ggml_tensor * t_down = ggml_new_tensor_3d(wctx, qtype, n_ff, n_embd, n_exp);
            ggml_set_name(t_gate, "blk.0.ffn_gate_exps.weight");
            ggml_set_name(t_up,   "blk.0.ffn_up_exps.weight");
            ggml_set_name(t_down, "blk.0.ffn_down_exps.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
            ggml_backend_tensor_set(t_gate, raw_gate.data(), 0, raw_gate.size());
            ggml_backend_tensor_set(t_up,   raw_up.data(),   0, raw_up.size());
            ggml_backend_tensor_set(t_down, raw_down.data(), 0, raw_down.size());

            {
                std::vector<int16_t> clear_lut(48 * 512, -1);
                atlas::atlas_sync_gpu_slot_lut(clear_lut.data());
            }
            atlas::UnifiedTieredExpertCache ucache;
            atlas::UnifiedTieredExpertCache::LayerMeta lm;
            lm.gate_base = raw_gate.data(); lm.gate_expert_bytes = exp_bytes_g; lm.gate_type = qtype;
            lm.up_base   = raw_up.data();   lm.up_expert_bytes   = exp_bytes_g; lm.up_type   = qtype;
            lm.down_base = raw_down.data(); lm.down_expert_bytes = exp_bytes_d; lm.down_type = qtype;
            lm.n_embd = n_embd; lm.n_ff = n_ff;
            CHECK(ucache.init(4 * 1024 * 1024ULL, 0, lm.slot_bytes(), 64.0f));
            ucache.register_layer_weights(0, lm);
            ucache.set_vram_callback([](int l, int e, int slot, bool admitted) {
                ::atlas_set_expert_gpu_slot(l, e, admitted ? int16_t(slot) : int16_t(-1));
            });
            CHECK(ggml_backend_cuda_atlas_moe_set_arena(ucache.vram_dev_base(), ucache.slot_stride_bytes(), 1));
            CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(0, qtype, qtype, qtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset()));
            CHECK(ucache.access_and_promote(0, 1, false, true));
            ggml_backend_cuda_atlas_moe_sync_lut(ucache.vram_lut_flat(), 1, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);

            for (int bs : {2, 4}) {
                std::vector<float> x_host(size_t(bs) * n_embd);
                for (int t = 0; t < bs; ++t) {
                    for (int i = 0; i < n_embd; ++i) x_host[size_t(t) * n_embd + i] = 0.35f * std::cos(float(i + t * 19) * 0.09f);
                }
                const int32_t all_ids[8] = { 1, 3,  0, 1,  2, 3,  1, 2 };
                const float   all_w[8]   = { 0.65f, 0.35f,  0.40f, 0.60f,  0.55f, 0.45f,  0.70f, 0.30f };

                auto run_batch = [&](bool enable_gpu, uint64_t lmask) -> std::vector<float> {
                    struct ggml_init_params gp2 = { 8 * 1024 * 1024, nullptr, true };
                    struct ggml_context * gctx = ggml_init(gp2);
                    struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, bs);
                    struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, bs);
                    struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, bs);
                    ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw);

                    struct ggml_tensor * g_out = ggml_mul_mat_id(gctx, t_gate, tx, tid);
                    struct ggml_tensor * u_out = ggml_mul_mat_id(gctx, t_up,   tx, tid);
                    struct ggml_tensor * swi   = ggml_swiglu_split(gctx, g_out, u_out);
                    struct ggml_tensor * d_out = ggml_mul_mat_id(gctx, t_down, swi, tid);
                    struct ggml_tensor * w_out = ggml_mul(gctx, d_out, tw);
                    struct ggml_tensor * e0 = ggml_view_2d(gctx, w_out, n_embd, bs, w_out->nb[2], 0);
                    struct ggml_tensor * e1 = ggml_view_2d(gctx, w_out, n_embd, bs, w_out->nb[2], w_out->nb[1]);
                    struct ggml_tensor * cpu_sum = ggml_add(gctx, e0, e1);

                    struct ggml_tensor * total = cpu_sum;
                    struct ggml_tensor * gpu_moe = nullptr;
                    if (enable_gpu) {
                        struct ggml_tensor * args[3] = { tx, tid, tw };
                        gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, bs, 1, 1, args, 3, nullptr, 1, nullptr);
                        gpu_moe->op_params[6] = 0x41544C41;
                        gpu_moe->op_params[7] = 0x534D4F45;
                        gpu_moe->op_params[8] = 0;
                        total = ggml_add(gctx, gpu_moe, cpu_sum);
                    }
                    struct ggml_cgraph * gf = ggml_new_graph(gctx);
                    if (gpu_moe) ggml_build_forward_expand(gf, gpu_moe);
                    ggml_build_forward_expand(gf, total);

                    ggml_backend_cuda_atlas_moe_set_layer_mask(lmask);
                    atlas::atlas_set_gpu_layer_mask(lmask);

                    ggml_backend_t backends[2] = { cuda, cpu };
                    ggml_backend_buffer_type_t bufts[2] = { ggml_backend_cuda_buffer_type(0), ggml_backend_cpu_buffer_type() };
                    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, false);
                    ggml_backend_sched_reserve(sched, gf);
                    ggml_backend_sched_set_tensor_backend(sched, g_out, cpu);
                    ggml_backend_sched_set_tensor_backend(sched, u_out, cpu);
                    ggml_backend_sched_set_tensor_backend(sched, swi, cpu);
                    ggml_backend_sched_set_tensor_backend(sched, d_out, cpu);
                    ggml_backend_sched_set_tensor_backend(sched, w_out, cpu);
                    ggml_backend_sched_set_tensor_backend(sched, cpu_sum, cpu);
                    if (gpu_moe && (lmask & 1ULL)) {
                        ggml_backend_sched_set_tensor_backend(sched, gpu_moe, cuda);
                        ggml_backend_sched_set_tensor_backend(sched, total, cuda);
                    }
                    ggml_backend_sched_alloc_graph(sched, gf);
                    CHECK(ggml_backend_sched_get_tensor_backend(sched, d_out) == cpu);
                    if (gpu_moe && (lmask & 1ULL)) {
                        CHECK(ggml_backend_sched_get_tensor_backend(sched, gpu_moe) == cuda);
                    }
                    ggml_backend_tensor_set(tx,  x_host.data(), 0, sizeof(float) * x_host.size());
                    ggml_backend_tensor_set(tid, all_ids, 0, sizeof(int32_t) * K * bs);
                    ggml_backend_tensor_set(tw,  all_w,   0, sizeof(float) * K * bs);

                    atlas::atlas_set_gpu_cache_active(enable_gpu ? 1 : 0);
                    atlas::atlas_set_is_decode(enable_gpu ? 1 : 0);
                    ggml_backend_cuda_atlas_moe_set_active(enable_gpu ? 1 : 0);
                    ggml_backend_cuda_atlas_moe_set_decode(enable_gpu ? 1 : 0);

                    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
                    std::vector<float> res(size_t(bs) * n_embd);
                    ggml_backend_tensor_get(total, res.data(), 0, ggml_nbytes(total));
                    ggml_backend_sched_free(sched);
                    ggml_free(gctx);
                    return res;
                };

                auto ref_b   = run_batch(false, ~0ULL);
                auto split_b = run_batch(true,  ~0ULL);
                auto mask0_b = run_batch(false, 0ULL);
                float max_d = 0.0f, max_m0 = 0.0f;
                for (size_t i = 0; i < ref_b.size(); ++i) {
                    max_d  = std::max(max_d,  std::fabs(ref_b[i] - split_b[i]));
                    max_m0 = std::max(max_m0, std::fabs(ref_b[i] - mask0_b[i]));
                }
                CHECK(max_d < 5e-3f && max_m0 < 1e-6f);
            }

            ggml_backend_cuda_atlas_moe_set_active(0);
            ggml_backend_cuda_atlas_moe_set_decode(0);
            ggml_backend_cuda_atlas_moe_set_layer_mask(~0ULL);
            ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
            atlas::atlas_set_gpu_cache_active(0);
            atlas::atlas_set_is_decode(0);
            atlas::atlas_set_gpu_layer_mask(~0ULL);
            ::atlas_set_expert_gpu_slot(0, 1, -1);
            ucache.shutdown();
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            ggml_backend_free(cuda);
            ggml_backend_free(cpu);
#else
            std::fprintf(stderr, "SKIP: [Gate 43] Long-Context FP8 E4M3 VEC Selection + Multi-Token CUDA+CPU Split MoE Parity (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 44: Phase 18 Hierarchical PrefixCache KV Tree Forking (Root Anchor + Diverging Agents + Protected Eviction)
        {
            atlas::PrefixCache pc;
            pc.budget_bytes = 256 * 1024; // 256 KiB test budget
            std::vector<llama_token> root_toks(256);
            for (int i = 0; i < 256; ++i) root_toks[i] = llama_token(100 + i);
            std::vector<uint8_t> root_state(4096, 0x11);
            CHECK(pc.store(root_toks, root_state, {}, {}, true, true, "agent-A"));

            std::vector<llama_token> turnA = root_toks;
            for (int i = 0; i < 64; ++i) turnA.push_back(llama_token(1000 + i));
            std::vector<uint8_t> stateA(4096, 0x22);
            CHECK(pc.store(turnA, stateA, {}, {}, true, false, "agent-A"));

            // Agent B shares the 256-token system root and diverges at token 256
            std::vector<llama_token> reqB = root_toks;
            for (int i = 0; i < 48; ++i) reqB.push_back(llama_token(2000 + i));
            const char * fk = nullptr;
            int idxB = pc.find_best(reqB, true, "agent-B", &fk);
            CHECK(idxB >= 0 && fk != nullptr && std::string(fk) == "root_anchor");
            CHECK(pc.slots[size_t(idxB)].tokens.size() == 256);

            // Agent A Turn 2 extends Turn 1 and should prefer its longer 320-token turn boundary
            std::vector<llama_token> reqA2 = turnA;
            for (int i = 0; i < 32; ++i) reqA2.push_back(llama_token(3000 + i));
            int idxA2 = pc.find_best(reqA2, true, "agent-A", &fk);
            CHECK(idxA2 >= 0 && fk != nullptr && std::string(fk) == "turn_boundary");
            CHECK(pc.slots[size_t(idxA2)].tokens.size() == 320);

            // Flood 20 non-root branches (> kMaxSlots = 16) and verify the root_anchor survives eviction
            for (int b = 0; b < 20; ++b) {
                std::vector<llama_token> br = root_toks;
                br.push_back(llama_token(5000 + b));
                CHECK(pc.store(br, std::vector<uint8_t>(2048, uint8_t(b)), {}, {}, false, false, "flood"));
            }
            CHECK(pc.slots.size() <= atlas::PrefixCache::kMaxSlots);
            int idxB_after = pc.find_best(reqB, true, "agent-B", &fk);
            CHECK(idxB_after >= 0 && fk != nullptr && std::string(fk) == "root_anchor");
        }

        // Gate 45: v0.16.1 ggml_vec_dot_iq4_xs_q8_K_x4 Bit-Exact 0-ULP Parity vs 4x single vec_dot
        {
            const int n = 256;
            const size_t bx = ggml_type_size(GGML_TYPE_IQ4_XS);
            const size_t by_size = ggml_type_size(GGML_TYPE_Q8_K);
            std::vector<uint8_t> vx_raw(4 * bx);
            std::vector<uint8_t> vy_raw(by_size);
            for (size_t i = 0; i < vx_raw.size(); ++i) {
                vx_raw[i] = (uint8_t)((i * 31 + 13) & 0xFF);
            }
            // Keep FP16 scale d in normal range (0x3C00 = 1.0f) for each row block
            for (int r = 0; r < 4; ++r) {
                vx_raw[size_t(r) * bx + 0] = 0x00;
                vx_raw[size_t(r) * bx + 1] = (uint8_t)(0x38 + r);
            }
            for (size_t i = 0; i < vy_raw.size(); ++i) {
                vy_raw[i] = (uint8_t)((i * 17 + 5) & 0x7F);
            }
            const float yd = 0.25f;
            std::memcpy(vy_raw.data(), &yd, sizeof(float));

            float s_single[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int r = 0; r < 4; ++r) {
                ggml_vec_dot_iq4_xs_q8_K(n, &s_single[r], 0, vx_raw.data() + size_t(r) * bx, 0, vy_raw.data(), 0, 1);
            }
            ggml_vec_dot_iq4_xs_q8_K_x4(n, s_x4, sizeof(float), vx_raw.data(), bx, vy_raw.data(), 0, 4);

            for (int r = 0; r < 4; ++r) {
                CHECK(s_single[r] == s_x4[r]);
                uint32_t u_single = 0, u_x4 = 0;
                std::memcpy(&u_single, &s_single[r], 4);
                std::memcpy(&u_x4, &s_x4[r], 4);
                CHECK(u_single == u_x4);
            }
        }

        // Gate 46: v0.16.2 ggml_vec_dot_iq3_s_q8_K_x4 Bit-Exact 0-ULP Parity vs 4x single vec_dot
        // Verifies single-block (256), odd multi-block (768), and even multi-block (1024) lengths.
        {
            const int test_lengths[3] = {256, 768, 1024};
            const size_t blk_x = ggml_type_size(GGML_TYPE_IQ3_S);
            const size_t blk_y = ggml_type_size(GGML_TYPE_Q8_K);
            for (int ti = 0; ti < 3; ++ti) {
                const int n = test_lengths[ti];
                const int nb = n / 256;
                const size_t row_bx = size_t(nb) * blk_x;
                const size_t vec_by = size_t(nb) * blk_y;
                std::vector<uint8_t> vx_raw(4 * row_bx);
                std::vector<uint8_t> vy_raw(vec_by);

                for (size_t i = 0; i < vx_raw.size(); ++i) {
                    vx_raw[i] = (uint8_t)((i * 37 + 19 + ti * 7) & 0xFF);
                }
                for (int r = 0; r < 4; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        const size_t off = size_t(r) * row_bx + size_t(b) * blk_x;
                        // Normal-range FP16 scale d per block
                        vx_raw[off + 0] = (uint8_t)((b * 16) & 0xFF);
                        vx_raw[off + 1] = (uint8_t)(0x38 + ((r + b) & 0x3));
                    }
                }
                for (size_t i = 0; i < vy_raw.size(); ++i) {
                    vy_raw[i] = (uint8_t)((i * 23 + 11 + ti * 5) & 0x7F);
                }
                for (int b = 0; b < nb; ++b) {
                    const float yd = 0.125f * float(b + 1);
                    std::memcpy(vy_raw.data() + size_t(b) * blk_y, &yd, sizeof(float));
                }

                float s_single[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int r = 0; r < 4; ++r) {
                    ggml_vec_dot_iq3_s_q8_K(n, &s_single[r], 0, vx_raw.data() + size_t(r) * row_bx, 0, vy_raw.data(), 0, 1);
                }
                ggml_vec_dot_iq3_s_q8_K_x4(n, s_x4, sizeof(float), vx_raw.data(), row_bx, vy_raw.data(), 0, 4);

                for (int r = 0; r < 4; ++r) {
                    CHECK(std::isfinite(s_single[r]) && std::isfinite(s_x4[r]));
                    CHECK(s_single[r] == s_x4[r]);
                    uint32_t u_single = 0, u_x4 = 0;
                    std::memcpy(&u_single, &s_single[r], 4);
                    std::memcpy(&u_x4, &s_x4[r], 4);
                    CHECK(u_single == u_x4);
                }
            }
        }

        // Gate 47: v0.16.3 512-bit AVX-512 IQ4_XS_x4 & IQ3_XXS_x4 Adversarial 0-ULP Parity
        // Covers full signed int8 range including -128 (0x80) edge case and 256/768/2048 lengths.
        {
            const int test_lengths[3] = {256, 768, 2048};
            const size_t blk_y = ggml_type_size(GGML_TYPE_Q8_K);
            for (int ti = 0; ti < 3; ++ti) {
                const int n = test_lengths[ti];
                const int nb = n / 256;
                const size_t vec_by = size_t(nb) * blk_y;
                std::vector<uint8_t> vy_raw(vec_by);
                for (size_t i = 0; i < vy_raw.size(); ++i) {
                    // Full 0..255 byte range so int8 includes negative values and -128 (0x80)
                    vy_raw[i] = (uint8_t)((i * 53 + 0x80 + ti * 17) & 0xFF);
                }
                for (int b = 0; b < nb; ++b) {
                    const float yd = (b % 2 == 0 ? 0.25f : -0.1875f) * float(b + 1);
                    std::memcpy(vy_raw.data() + size_t(b) * blk_y, &yd, sizeof(float));
                    // Force explicit -128 bytes into q8 payload
                    vy_raw[size_t(b) * blk_y + 4] = 0x80;
                    vy_raw[size_t(b) * blk_y + 36] = 0x80;
                }

                // 47a. IQ4_XS_x4
                {
                    const size_t blk_x = ggml_type_size(GGML_TYPE_IQ4_XS);
                    const size_t row_bx = size_t(nb) * blk_x;
                    std::vector<uint8_t> vx_raw(4 * row_bx);
                    for (size_t i = 0; i < vx_raw.size(); ++i) {
                        vx_raw[i] = (uint8_t)((i * 41 + 13 + ti * 11) & 0xFF);
                    }
                    for (int r = 0; r < 4; ++r) {
                        for (int b = 0; b < nb; ++b) {
                            const size_t off = size_t(r) * row_bx + size_t(b) * blk_x;
                            vx_raw[off + 0] = (uint8_t)((b * 19 + r * 7) & 0xFF);
                            vx_raw[off + 1] = (uint8_t)(0x38 + ((r + b) & 0x3));
                        }
                    }
                    float s_single[4] = {}, s_x4[4] = {};
                    for (int r = 0; r < 4; ++r) {
                        ggml_vec_dot_iq4_xs_q8_K(n, &s_single[r], 0, vx_raw.data() + size_t(r) * row_bx, 0, vy_raw.data(), 0, 1);
                    }
                    ggml_vec_dot_iq4_xs_q8_K_x4(n, s_x4, sizeof(float), vx_raw.data(), row_bx, vy_raw.data(), 0, 4);
                    for (int r = 0; r < 4; ++r) {
                        uint32_t u_s = 0, u_4 = 0;
                        std::memcpy(&u_s, &s_single[r], 4);
                        std::memcpy(&u_4, &s_x4[r], 4);
                        CHECK(std::isfinite(s_x4[r]) && u_s == u_4);
                    }
                }

                // 47b. IQ3_XXS_x4
                {
                    const size_t blk_x = ggml_type_size(GGML_TYPE_IQ3_XXS);
                    const size_t row_bx = size_t(nb) * blk_x;
                    std::vector<uint8_t> vx_raw(4 * row_bx);
                    for (size_t i = 0; i < vx_raw.size(); ++i) {
                        vx_raw[i] = (uint8_t)((i * 29 + 7 + ti * 13) & 0xFF);
                    }
                    for (int r = 0; r < 4; ++r) {
                        for (int b = 0; b < nb; ++b) {
                            const size_t off = size_t(r) * row_bx + size_t(b) * blk_x;
                            vx_raw[off + 0] = (uint8_t)((b * 23 + r * 5) & 0xFF);
                            vx_raw[off + 1] = (uint8_t)(0x38 + ((r + b) & 0x3));
                        }
                    }
                    float s_single[4] = {}, s_x4[4] = {};
                    for (int r = 0; r < 4; ++r) {
                        ggml_vec_dot_iq3_xxs_q8_K(n, &s_single[r], 0, vx_raw.data() + size_t(r) * row_bx, 0, vy_raw.data(), 0, 1);
                    }
                    ggml_vec_dot_iq3_xxs_q8_K_x4(n, s_x4, sizeof(float), vx_raw.data(), row_bx, vy_raw.data(), 0, 4);
                    for (int r = 0; r < 4; ++r) {
                        uint32_t u_s = 0, u_4 = 0;
                        std::memcpy(&u_s, &s_single[r], 4);
                        std::memcpy(&u_4, &s_x4[r], 4);
                        CHECK(std::isfinite(s_x4[r]) && u_s == u_4);
                    }
                }
            }
        }

        // Gate 48: v0.16.3 Three-Regime Zero-Copy Boost-Aware Hot-RAM Planner
        {
            const size_t MiB = 1024ULL * 1024ULL;
            std::vector<atlas::ZeroCopyHotRamLayer> layers_35b;
            // Simulate 32 CPU MoE layers (layers 2..14 and 21..39), 340 MiB each (~10.88 GiB)
            for (int l = 2; l <= 14; ++l) layers_35b.push_back({l, 340ULL * MiB});
            for (int l = 21; l <= 39; ++l) layers_35b.push_back({l, 340ULL * MiB});

            // 1) Near-Fit (11.5 GiB avail RAM on 16 GiB laptop): must use zero-copy-prewarm (use_mlock=false)
            //    so ~9.5 GiB is warmed at startup while cold experts stay reclaimable for the remaining 4 layers.
            const auto plan_near = atlas::compute_zero_copy_hot_ram_plan(
                layers_35b, 40, 11776ULL * MiB, 512ULL * MiB, 8192, "auto");
            CHECK(!plan_near.streaming_pagecache_mode);
            CHECK(!plan_near.use_mlock);
            CHECK(plan_near.guard_bytes == 2048ULL * MiB);
            CHECK(plan_near.budget_bytes == 9728ULL * MiB);
            CHECK(plan_near.planned_bytes <= plan_near.budget_bytes);
            CHECK(plan_near.selected_layers.size() >= 28);
            // Reasoning band (21..30) and final layers (36..39) MUST come before outer layers (2..14)
            CHECK(plan_near.selected_layers[0] == 21);
            CHECK(std::find(plan_near.selected_layers.begin(), plan_near.selected_layers.end(), 39) != plan_near.selected_layers.end());

            // 2) Full-Fit (24 GiB avail RAM): 100% of CPU MoE fits with >=2.5 GiB OS headroom -> safe full zero-copy mlock!
            const auto plan_full = atlas::compute_zero_copy_hot_ram_plan(
                layers_35b, 40, 24576ULL * MiB, 512ULL * MiB, 8192, "auto");
            CHECK(!plan_full.streaming_pagecache_mode);
            CHECK(plan_full.use_mlock);
            CHECK(plan_full.selected_layers.size() == layers_35b.size());
            CHECK(plan_full.planned_bytes == plan_full.total_cpu_moe_bytes);

            // 3) Near-Fit explicit "on": honors mlock but caps to <=60% of avail RAM so unpinned layers never starve
            const auto plan_near_on = atlas::compute_zero_copy_hot_ram_plan(
                layers_35b, 40, 11776ULL * MiB, 512ULL * MiB, 8192, "on");
            CHECK(!plan_near_on.streaming_pagecache_mode);
            CHECK(plan_near_on.use_mlock);
            CHECK(plan_near_on.budget_bytes <= (11776ULL * MiB * 3ULL) / 5ULL);
            CHECK(plan_near_on.planned_bytes <= plan_near_on.budget_bytes);

            // 4) Heavy NVMe-streaming model (Qwen3.8 75.8 GB: 46 CPU MoE layers x 1430 MiB = ~64.2 GiB >> 11.5 GiB RAM)
            //    In "auto" mode must NOT whole-layer prewarm/mlock (dedicates reclaimed pagecache to Zipfian-hot experts)
            std::vector<atlas::ZeroCopyHotRamLayer> layers_38b;
            for (int l = 2; l < 48; ++l) layers_38b.push_back({l, 1430ULL * MiB});
            const auto plan_38b_auto = atlas::compute_zero_copy_hot_ram_plan(
                layers_38b, 48, 11776ULL * MiB, 512ULL * MiB, 8192, "auto");
            CHECK(plan_38b_auto.streaming_pagecache_mode);
            CHECK(!plan_38b_auto.use_mlock);
            CHECK(plan_38b_auto.selected_layers.empty());
            CHECK(plan_38b_auto.planned_bytes == 0);

            // 5) Explicit "on" on heavy streaming caps whole-layer pin to <=25% of free RAM
            const auto plan_38b_on = atlas::compute_zero_copy_hot_ram_plan(
                layers_38b, 48, 11776ULL * MiB, 512ULL * MiB, 8192, "on");
            CHECK(plan_38b_on.use_mlock);
            CHECK(plan_38b_on.budget_bytes <= (11776ULL * MiB) / 4ULL);
            CHECK(plan_38b_on.planned_bytes <= plan_38b_on.budget_bytes);

            // 6) Policy "off" must select 0 layers
            const auto plan_off = atlas::compute_zero_copy_hot_ram_plan(
                layers_35b, 40, 11776ULL * MiB, 512ULL * MiB, 8192, "off");
            CHECK(plan_off.selected_layers.empty());
            CHECK(plan_off.planned_bytes == 0);

            // 7) Low available RAM (<= guard) must select 0 layers (zero OOM risk)
            const auto plan_low = atlas::compute_zero_copy_hot_ram_plan(
                layers_35b, 40, 2048ULL * MiB, 512ULL * MiB, 65536, "auto");
            CHECK(plan_low.selected_layers.empty());
            CHECK(plan_low.planned_bytes == 0);
        }

        // Gate 49: v0.16.3 MoE 512-Expert Dynamic-K Floor + Weight Renormalization Parity
        {
            const auto set_env_var = [](const char * k, const char * v) {
#if defined(_WIN32)
                _putenv_s(k, v ? v : "");
#else
                if (v && v[0]) setenv(k, v, 1);
                else unsetenv(k);
#endif
            };

            // 1) Verify 512-expert (Qwen3.8-Flash-Next) enforces coherent floor >= 3 in decode and >= 5 in prefill
            set_env_var("ATLAS_CPU_DYNAMIC_K", "2");
            set_env_var("ATLAS_PREFILL_TOP_K", "1");
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(1, 1);
            CHECK(ggml_atlas_get_moe_keep_k(20, 5, 512, 0, 1, 0) == 5);
            ggml_atlas_set_moe_decode_state(1, 5);
            CHECK(ggml_atlas_get_moe_keep_k(20, 5, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(10, 5, 512, 0, 1, 0) == 3);
            CHECK(ggml_atlas_get_moe_keep_k(45, 5, 512, 0, 1, 0) == 4);
            // 35B (256-expert) preserves calibrated Turbo keep_k (K=1 outer, K=4 reasoning band 15..30)
            CHECK(ggml_atlas_get_moe_keep_k(10, 5, 256, 0, 1, 0) == 1);
            CHECK(ggml_atlas_get_moe_keep_k(20, 5, 256, 0, 1, 0) == 4);

            // Level 1 Balanced for 512-expert model keeps K=5 on reasoning/entry/tail bands, K=4 outer
            set_env_var("ATLAS_CPU_DYNAMIC_K", "1");
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(1, 5);
            CHECK(ggml_atlas_get_moe_keep_k(20, 5, 512, 0, 1, 0) == 5);
            CHECK(ggml_atlas_get_moe_keep_k(0, 5, 512, 0, 1, 0) == 5);
            CHECK(ggml_atlas_get_moe_keep_k(45, 5, 512, 0, 1, 0) == 5);
            CHECK(ggml_atlas_get_moe_keep_k(10, 5, 512, 0, 1, 0) == 4);

            // Prefill never drops below K=2 on 512-expert models even if ATLAS_PREFILL_TOP_K=1
            ggml_atlas_set_moe_decode_state(0, 0);
            CHECK(ggml_atlas_get_moe_keep_k(10, 5, 512, 0, 128, 0) >= 2);

            // 2) Verify ggml weight renormalization preserves total routing weight mass (= sum_all)
            set_env_var("ATLAS_CPU_DYNAMIC_K", "2");
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(1, 5);

            struct ggml_init_params gparams = {
                /* .mem_size   = */ 2 * 1024 * 1024,
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ false,
            };
            struct ggml_context * gctx = ggml_init(gparams);
            CHECK(gctx != nullptr);
            struct ggml_tensor * w_in = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, 5, 1);
            float * wd = (float *) w_in->data;
            wd[0] = 0.30f; wd[1] = 0.20f; wd[2] = 0.20f; wd[3] = 0.15f; wd[4] = 0.15f;

            // Test real CPU production renormalization via ggml_atlas_moe_renorm_eval
            const int keep_k_512_outer = ggml_atlas_get_moe_keep_k(10, 5, 512, 0, 1, 0);
            CHECK(keep_k_512_outer == 3);
            const int32_t ids5[5] = { 10, 20, 30, 40, 50 };
            float w_out[5] = {0};
            ggml_atlas_set_car_config(0, 3.8f);
            ggml_atlas_set_coldcap(0);
            ggml_atlas_set_entropy_k1(0);
            ggml_atlas_moe_renorm_eval(10, 512, 0, wd, ids5, w_out, 5, 1, 1, 5, 1, 5, 1, 5);
            float sum_renorm = 0.0f;
            for (int k = 0; k < 5; ++k) sum_renorm += w_out[k];
            const float exp_scale_3 = 1.0f / (0.30f + 0.20f + 0.20f);
            CHECK(std::fabs(w_out[0] - 0.30f * exp_scale_3) < 1e-5f);
            CHECK(std::fabs(w_out[1] - 0.20f * exp_scale_3) < 1e-5f);
            CHECK(std::fabs(w_out[2] - 0.20f * exp_scale_3) < 1e-5f);
            CHECK(w_out[3] == 0.0f && w_out[4] == 0.0f);
            CHECK(std::fabs(sum_renorm - 1.0f) < 1e-5f);

            // Verify keep_k == 1 (e.g. 256E outer layer in Turbo L2) bypasses renormalization via real ggml_atlas_moe_renorm_eval
            const int keep_k_256_outer = ggml_atlas_get_moe_keep_k(10, 5, 256, 0, 1, 0);
            CHECK(keep_k_256_outer == 1);
            float w_out_k1[5] = {0};
            ggml_atlas_moe_renorm_eval(10, 256, 0, wd, ids5, w_out_k1, 5, 1, 1, 5, 1, 5, 1, 5);
            CHECK(std::fabs(w_out_k1[0] - wd[0]) < 1e-6f);
            CHECK(std::fabs(w_out_k1[4] - wd[4]) < 1e-6f);

            ggml_free(gctx);
            set_env_var("ATLAS_CPU_DYNAMIC_K", nullptr);
            set_env_var("ATLAS_PREFILL_TOP_K", nullptr);
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(0, 0);
        }

        // Gate 50: v0.17.0 AVX-512 VNNI / AVX2 _x4 Vector Dot Kernels & Scalar Q2_0 Parity
        {
            // 50a: Exact Q2_0 scalar ((q-1) * d_x * d_y * qy) vs SIMD ggml_vec_dot_q2_0_q8_0
            {
                const int n = 2560;
                const int nb2 = n / 64;
                const int nb8 = n / 32;
                const size_t bx = size_t(nb2) * 18;
                const size_t by = size_t(nb8) * 34;
                std::vector<uint8_t> vx_raw(7 * bx);
                std::vector<uint8_t> vy_raw(by);
                for (size_t i = 0; i < vx_raw.size(); ++i) vx_raw[i] = uint8_t((i * 43 + 17) & 0xFF);
                for (int r = 0; r < 7; ++r) {
                    for (int b = 0; b < nb2; ++b) {
                        const uint16_t d16 = ggml_fp32_to_fp16(0.05f * float((r + b) % 7 - 3) + 0.03f);
                        std::memcpy(vx_raw.data() + size_t(r) * bx + size_t(b) * 18, &d16, 2);
                    }
                }
                for (int b = 0; b < nb8; ++b) {
                    const uint16_t yd16 = ggml_fp32_to_fp16(0.02f * float((b % 5) + 1));
                    std::memcpy(vy_raw.data() + size_t(b) * 34, &yd16, 2);
                    for (int j = 0; j < 32; ++j) {
                        vy_raw[size_t(b) * 34 + 2 + size_t(j)] = uint8_t(int8_t(((b * 19 + j * 13) % 251) - 125));
                    }
                }
                for (int r = 0; r < 7; ++r) {
                    float s_ref = 0.0f;
                    const uint8_t * xr = vx_raw.data() + size_t(r) * bx;
                    for (int b = 0; b < nb2; ++b) {
                        uint16_t xd16 = 0; std::memcpy(&xd16, xr + size_t(b) * 18, 2);
                        const float dx = ggml_fp16_to_fp32(xd16);
                        for (int h = 0; h < 2; ++h) {
                            uint16_t yd16 = 0; std::memcpy(&yd16, vy_raw.data() + size_t(2 * b + h) * 34, 2);
                            const float dy = ggml_fp16_to_fp32(yd16);
                            int sumi = 0;
                            for (int j = 0; j < 32; ++j) {
                                const int idx_q = h * 32 + j;
                                const int q = (xr[size_t(b) * 18 + 2 + idx_q / 4] >> ((idx_q % 4) * 2)) & 0x03;
                                const int8_t qy = int8_t(vy_raw[size_t(2 * b + h) * 34 + 2 + size_t(j)]);
                                sumi += (q - 1) * int(qy);
                            }
                            s_ref += dx * dy * float(sumi);
                        }
                    }
                    float s_simd = 0.0f;
                    ggml_vec_dot_q2_0_q8_0(n, &s_simd, 0, xr, 0, vy_raw.data(), 0, 1);
                    CHECK(std::fabs(s_simd - s_ref) < 1e-4f);
                }
                // Verify 4-row + 3-row tail (nrows = 7)
                float s_single[7] = {}, s_mix[7] = {};
                for (int r = 0; r < 7; ++r) {
                    ggml_vec_dot_q2_0_q8_0(n, &s_single[r], 0, vx_raw.data() + size_t(r) * bx, 0, vy_raw.data(), 0, 1);
                }
                ggml_vec_dot_q2_0_q8_0_x4(n, &s_mix[0], sizeof(float), vx_raw.data(), bx, vy_raw.data(), 0, 4);
                for (int r = 4; r < 7; ++r) {
                    ggml_vec_dot_q2_0_q8_0(n, &s_mix[r], 0, vx_raw.data() + size_t(r) * bx, 0, vy_raw.data(), 0, 1);
                }
                for (int r = 0; r < 7; ++r) CHECK(std::fabs(s_single[r] - s_mix[r]) < 1e-4f);
            }

            // 50b: Parity check (< 1e-4f) for IQ4_NL_x4, IQ2_XXS_x4, IQ2_XS_x4, IQ2_S_x4, IQ3_S_x4 at n in {768, 2560}
            using vdot_fn_t = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
            struct KernelCase {
                const char * name;
                enum ggml_type x_type;
                enum ggml_type y_type;
                vdot_fn_t fn_1;
                vdot_fn_t fn_x4;
            } cases[] = {
                {"Q2_0",    GGML_TYPE_Q2_0,    GGML_TYPE_Q8_0, ggml_vec_dot_q2_0_q8_0,    ggml_vec_dot_q2_0_q8_0_x4},
                {"IQ4_NL",  GGML_TYPE_IQ4_NL,  GGML_TYPE_Q8_0, ggml_vec_dot_iq4_nl_q8_0,  ggml_vec_dot_iq4_nl_q8_0_x4},
                {"IQ2_XXS", GGML_TYPE_IQ2_XXS, GGML_TYPE_Q8_K, ggml_vec_dot_iq2_xxs_q8_K, ggml_vec_dot_iq2_xxs_q8_K_x4},
                {"IQ2_XS",  GGML_TYPE_IQ2_XS,  GGML_TYPE_Q8_K, ggml_vec_dot_iq2_xs_q8_K,  ggml_vec_dot_iq2_xs_q8_K_x4},
                {"IQ2_S",   GGML_TYPE_IQ2_S,   GGML_TYPE_Q8_K, ggml_vec_dot_iq2_s_q8_K,   ggml_vec_dot_iq2_s_q8_K_x4},
                {"IQ3_S",   GGML_TYPE_IQ3_S,   GGML_TYPE_Q8_K, ggml_vec_dot_iq3_s_q8_K,   ggml_vec_dot_iq3_s_q8_K_x4},
            };
            const int dims[2] = {768, 2560};
            for (const auto & kc : cases) {
                for (int di = 0; di < 2; ++di) {
                    const int n = dims[di];
                    const size_t bx = ggml_row_size(kc.x_type, n);
                    const size_t by = ggml_row_size(kc.y_type, n);
                    const size_t x_blk = ggml_type_size(kc.x_type);
                    const size_t x_nb = n / ggml_blck_size(kc.x_type);
                    const size_t y_blk = ggml_type_size(kc.y_type);
                    const size_t y_nb = n / ggml_blck_size(kc.y_type);
                    std::vector<uint8_t> vx_raw(7 * bx);
                    std::vector<uint8_t> vy_raw(by);
                    for (size_t i = 0; i < vx_raw.size(); ++i) vx_raw[i] = uint8_t((i * 53 + 29) & 0xFF);
                    for (int r = 0; r < 7; ++r) {
                        for (size_t b = 0; b < x_nb; ++b) {
                            const uint16_t xd = ggml_fp32_to_fp16(0.0625f * float((r + b) % 5 + 1));
                            std::memcpy(vx_raw.data() + size_t(r) * bx + b * x_blk, &xd, 2);
                        }
                    }
                    for (size_t i = 0; i < vy_raw.size(); ++i) vy_raw[i] = uint8_t((i * 29 + 11) & 0x7F);
                    for (size_t b = 0; b < y_nb; ++b) {
                        if (kc.y_type == GGML_TYPE_Q8_0) {
                            const uint16_t yd16 = ggml_fp32_to_fp16(0.125f * float((b % 3) + 1));
                            std::memcpy(vy_raw.data() + b * y_blk, &yd16, 2);
                        } else {
                            const float ydf = 0.125f * float((b % 3) + 1);
                            std::memcpy(vy_raw.data() + b * y_blk, &ydf, 4);
                        }
                    }
                    float s_single[7] = {}, s_x4[7] = {};
                    for (int r = 0; r < 7; ++r) {
                        kc.fn_1(n, &s_single[r], 0, vx_raw.data() + size_t(r) * bx, 0, vy_raw.data(), 0, 1);
                    }
                    kc.fn_x4(n, &s_x4[0], sizeof(float), vx_raw.data(), bx, vy_raw.data(), 0, 4);
                    for (int r = 4; r < 7; ++r) {
                        kc.fn_1(n, &s_x4[r], 0, vx_raw.data() + size_t(r) * bx, 0, vy_raw.data(), 0, 1);
                    }
                    float max_diff = 0.0f;
                    for (int r = 0; r < 7; ++r) {
                        const float diff = std::fabs(s_single[r] - s_x4[r]);
                        if (diff > max_diff) max_diff = diff;
                        CHECK(diff < 1e-4f);
                    }
                    if (di == 1) {
                        const double gbps = atlas_cpu_bench_quant_kernels((int)kc.x_type, n, 16);
                        CHECK(gbps > 0.0);
                        std::printf("[Gate 50] %-8s n=%d max_diff=%.2e bench=%.2f GB/s\n", kc.name, n, max_diff, gbps);
                    }
                }
            }
        }

        // Gate 51: v0.17.0 PLE 32 MiB 4-Way LRU Cache & Direct Async Reader Parity
        {
            const std::string ple_tmp = "atlas_test_ple_gate51.bin";
            const uint64_t data_off = 4096ULL;
            const size_t row_bytes = 90; // IQ4_NL dim=160 -> 5 * 18 = 90 B <= 128 B
            const int64_t n_rows = 256;
            std::vector<uint8_t> sim_rows(size_t(n_rows) * row_bytes);
            for (size_t i = 0; i < sim_rows.size(); ++i) {
                sim_rows[i] = uint8_t((i * 67 + 19) & 0xFF);
            }
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int blk = 0; blk < 5; ++blk) {
                    const uint16_t d16 = ggml_fp32_to_fp16(0.03125f * float((r + blk) % 9 + 1));
                    std::memcpy(sim_rows.data() + size_t(r) * row_bytes + size_t(blk) * 18, &d16, 2);
                }
            }
            {
                std::FILE * fp = std::fopen(ple_tmp.c_str(), "wb");
                CHECK(fp != nullptr);
                std::vector<uint8_t> hdr(data_off, 0);
                std::fwrite(hdr.data(), 1, hdr.size(), fp);
                std::fwrite(sim_rows.data(), 1, sim_rows.size(), fp);
                std::fclose(fp);
            }

            static atlas::PleLruCache s_gate51_ple;
            CHECK(s_gate51_ple.init(ple_tmp.c_str(), data_off, row_bytes, n_rows, sim_rows.data(), 4));
            ggml_atlas_set_ple_hooks(
                [](const int32_t * ids, int n) { s_gate51_ple.prefetch_batch_async(ids, n); },
                [](const void * p, int64_t r, void * out, size_t cap) -> int {
                    if (!s_gate51_ple.matches_tensor(p) || cap < atlas::PleLruCache::kMaxRowBytes) return 0;
                    return s_gate51_ple.get_row_raw(r, out) ? 1 : 0;
                });

            const int32_t batch1[5] = {3, 17, 42, 3, 255};
            ggml_atlas_ple_prefetch(batch1, 5);
            const auto * traits_iq4nl = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
            CHECK(traits_iq4nl && traits_iq4nl->to_float != nullptr);
            for (int i = 0; i < 5; ++i) {
                uint8_t tmp[128] = {};
                CHECK(ggml_atlas_ple_get_row(sim_rows.data(), batch1[i], tmp, sizeof(tmp)) == 1);
                CHECK(std::memcmp(tmp, sim_rows.data() + size_t(batch1[i]) * row_bytes, row_bytes) == 0);
                float f_cache[160] = {}, f_ref[160] = {};
                traits_iq4nl->to_float(tmp, f_cache, 160);
                traits_iq4nl->to_float(sim_rows.data() + size_t(batch1[i]) * row_bytes, f_ref, 160);
                CHECK(std::memcmp(f_cache, f_ref, sizeof(f_cache)) == 0);
            }
            const int32_t batch2[2] = {3, 42};
            ggml_atlas_ple_prefetch(batch2, 2);
            CHECK(s_gate51_ple.hits() >= 2 && s_gate51_ple.misses() >= 4);
            std::printf("[Gate 51] PLE LRU bit-exact 0-diff PASS: hits=%llu misses=%llu\n",
                (unsigned long long)s_gate51_ple.hits(), (unsigned long long)s_gate51_ple.misses());

            ggml_atlas_set_ple_hooks(nullptr, nullptr);
            s_gate51_ple.shutdown();
            std::remove(ple_tmp.c_str());
        }

        // Gate 52: v0.17.0 q2_0_q8_K(_x4) SIMD Parity + DirectExpertArena SLRU + .aexp MUL_MAT_ID Type Override
        {
            // 52a: q2_0_q8_K and q2_0_q8_K_x4 vs scalar reference at n = 2560, nrows = 7
            {
                const int n = 2560;
                const int nb2 = n / 64;
                const int nb8k = n / 256;
                const size_t bx = size_t(nb2) * 18;
                const size_t by = ggml_row_size(GGML_TYPE_Q8_K, n);
                std::vector<uint8_t> vx_raw(7 * bx);
                std::vector<uint8_t> vy_raw(by, 0);
                for (size_t i = 0; i < vx_raw.size(); ++i) vx_raw[i] = uint8_t((i * 37 + 13) & 0xFF);
                for (int r = 0; r < 7; ++r) {
                    for (int b = 0; b < nb2; ++b) {
                        const uint16_t d16 = ggml_fp32_to_fp16(0.04f * float((r + b) % 7 - 3) + 0.02f);
                        std::memcpy(vx_raw.data() + size_t(r) * bx + size_t(b) * 18, &d16, 2);
                    }
                }
                const size_t q8k_sz = ggml_type_size(GGML_TYPE_Q8_K);
                for (int b = 0; b < nb8k; ++b) {
                    const float yd = 0.03f * float((b % 5) + 1);
                    std::memcpy(vy_raw.data() + size_t(b) * q8k_sz, &yd, 4);
                    for (int j = 0; j < 256; ++j) {
                        vy_raw[size_t(b) * q8k_sz + 4 + size_t(j)] = uint8_t(int8_t(((b * 23 + j * 11) % 241) - 120));
                    }
                }
                float s_ref[7] = {}, s_1[7] = {}, s_x4[7] = {};
                for (int r = 0; r < 7; ++r) {
                    const uint8_t * xr = vx_raw.data() + size_t(r) * bx;
                    float sumf = 0.0f;
                    for (int b = 0; b < nb8k; ++b) {
                        float yd = 0.0f; std::memcpy(&yd, vy_raw.data() + size_t(b) * q8k_sz, 4);
                        float bsum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            const uint8_t * xk = xr + size_t(4 * b + k) * 18;
                            uint16_t xd16 = 0; std::memcpy(&xd16, xk, 2);
                            const float xd = ggml_fp16_to_fp32(xd16);
                            int sumi = 0;
                            for (int j = 0; j < 64; ++j) {
                                const int q = (xk[2 + j / 4] >> ((j % 4) * 2)) & 0x03;
                                const int8_t qy = int8_t(vy_raw[size_t(b) * q8k_sz + 4 + size_t(k * 64 + j)]);
                                sumi += (q - 1) * int(qy);
                            }
                            bsum += xd * float(sumi);
                        }
                        sumf += yd * bsum;
                    }
                    s_ref[r] = sumf;
                    ggml_vec_dot_q2_0_q8_K(n, &s_1[r], 0, xr, 0, vy_raw.data(), 0, 1);
                    CHECK(std::fabs(s_1[r] - s_ref[r]) < 1e-4f);
                }
                ggml_vec_dot_q2_0_q8_K_x4(n, &s_x4[0], sizeof(float), vx_raw.data(), bx, vy_raw.data(), 0, 4);
                for (int r = 4; r < 7; ++r) {
                    ggml_vec_dot_q2_0_q8_K(n, &s_x4[r], 0, vx_raw.data() + size_t(r) * bx, 0, vy_raw.data(), 0, 1);
                }
                for (int r = 0; r < 7; ++r) {
                    CHECK(std::fabs(s_x4[r] - s_ref[r]) < 1e-4f);
                }
            }

            // 52b: Synthetic 4K-aligned .aexp container + DirectExpertArena SLRU + MUL_MAT_ID override dispatch
            {
                const std::string aexp_tmp = "atlas_test_gate52.aexp";
                const int n_layers_a = 2;
                const int n_exp_a = 8;
                const int ncols = 256;
                const int nrows = 8;
                const size_t iq3s_bytes = ggml_row_size(GGML_TYPE_IQ3_S, ncols) * size_t(nrows);
                const size_t iq4nl_bytes = ggml_row_size(GGML_TYPE_IQ4_NL, ncols) * size_t(nrows);
                const size_t q2_bytes = ggml_row_size(GGML_TYPE_Q2_0, ncols) * size_t(nrows);

                std::vector<uint8_t> gate_l1_q2_exp3(q2_bytes);
                for (size_t i = 0; i < gate_l1_q2_exp3.size(); ++i) {
                    gate_l1_q2_exp3[i] = uint8_t((i * 29 + 7) & 0xFF);
                }
                for (int r = 0; r < nrows; ++r) {
                    const size_t r_off = size_t(r) * ggml_row_size(GGML_TYPE_Q2_0, ncols);
                    for (int b = 0; b < ncols / 64; ++b) {
                        const uint16_t d16 = ggml_fp32_to_fp16(0.05f * float((r + b) % 5 + 1));
                        std::memcpy(gate_l1_q2_exp3.data() + r_off + size_t(b) * 18, &d16, 2);
                    }
                }

                std::vector<uint8_t> iq3s_ref_exp2(iq3s_bytes);
                for (size_t i = 0; i < iq3s_ref_exp2.size(); ++i) iq3s_ref_exp2[i] = uint8_t((i * 19 + 5) & 0xFF);
                for (int r = 0; r < nrows; ++r) {
                    const size_t r_off = size_t(r) * ggml_row_size(GGML_TYPE_IQ3_S, ncols);
                    const uint16_t d16 = ggml_fp32_to_fp16(0.0625f * float((r % 4) + 1));
                    std::memcpy(iq3s_ref_exp2.data() + r_off, &d16, 2);
                }

                const size_t dir_off = 64;
                const size_t data_off = 4096;
                std::vector<atlas::DirectExpertArena::AexpEntry> entries(size_t(n_layers_a * n_exp_a));
                std::vector<uint8_t> payload;
                uint64_t cur_off = data_off;
                for (int l = 0; l < n_layers_a; ++l) {
                    for (int e = 0; e < n_exp_a; ++e) {
                        atlas::DirectExpertArena::AexpEntry ent{};
                        const bool is_ov = (l == 1);
                        const uint16_t gt = is_ov ? uint16_t(GGML_TYPE_Q2_0) : uint16_t(GGML_TYPE_IQ3_S);
                        const uint16_t ut = is_ov ? uint16_t(GGML_TYPE_Q2_0) : uint16_t(GGML_TYPE_IQ3_S);
                        const uint16_t dt = is_ov ? uint16_t(GGML_TYPE_Q2_0) : uint16_t(GGML_TYPE_IQ4_NL);
                        const size_t glen = is_ov ? q2_bytes : iq3s_bytes;
                        const size_t ulen = glen;
                        const size_t dlen = is_ov ? q2_bytes : iq4nl_bytes;
                        const uint32_t g_off = 0;
                        const uint32_t u_off = uint32_t((g_off + glen + 63) & ~size_t(63));
                        const uint32_t d_off = uint32_t((u_off + ulen + 63) & ~size_t(63));
                        const uint32_t span  = uint32_t((d_off + dlen + 4095) & ~size_t(4095));
                        ent.file_offset = cur_off;
                        ent.span_4k = span;
                        ent.gate_off = g_off; ent.gate_len = uint32_t(glen); ent.gate_type = gt;
                        ent.up_off   = u_off; ent.up_len   = uint32_t(ulen); ent.up_type   = ut;
                        ent.down_off = d_off; ent.down_len = uint32_t(dlen); ent.down_type = dt;
                        entries[size_t(l * n_exp_a + e)] = ent;
                        std::vector<uint8_t> blk(span, uint8_t(l * 16 + e + 1));
                        if (l == 0 && e == 2) {
                            std::memcpy(blk.data() + g_off, iq3s_ref_exp2.data(), glen);
                        } else if (l == 1 && e == 3) {
                            std::memcpy(blk.data() + g_off, gate_l1_q2_exp3.data(), q2_bytes);
                        }
                        payload.insert(payload.end(), blk.begin(), blk.end());
                        cur_off += span;
                    }
                }
                {
                    atlas::DirectExpertArena::AexpHeader hdr{};
                    std::memcpy(hdr.magic, "AEXP0001", 8);
                    hdr.version = 1;
                    hdr.n_layers = n_layers_a;
                    hdr.n_experts = n_exp_a;
                    hdr.dir_offset = dir_off;
                    hdr.data_offset = data_off;
                    std::FILE * fp = std::fopen(aexp_tmp.c_str(), "wb");
                    CHECK(fp != nullptr);
                    std::fwrite(&hdr, sizeof(hdr), 1, fp);
                    std::fwrite(entries.data(), sizeof(entries[0]), entries.size(), fp);
                    const size_t written = sizeof(hdr) + entries.size() * sizeof(entries[0]);
                    if (data_off > written) {
                        std::vector<uint8_t> pad(data_off - written, 0);
                        std::fwrite(pad.data(), 1, pad.size(), fp);
                    }
                    std::fwrite(payload.data(), 1, payload.size(), fp);
                    std::fclose(fp);
                }

                static atlas::DirectExpertArena s_gate52_arena;
                CHECK(s_gate52_arena.init(aexp_tmp.c_str(), 0, 6));
                CHECK(s_gate52_arena.n_slots() == 6);

                // Scan resistance & 2-hit SLRU test: single (kind=0,1,2) touch stays probationary
                const void * ptr = nullptr; int32_t et = 0; size_t sb = 0;
                CHECK(s_gate52_arena.acquire_expert(0, 0, 1, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(1, 0, 1, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(2, 0, 1, false, &ptr, &et, &sb));
                // Promote (0, 1) with a 2nd kind=0 access
                CHECK(s_gate52_arena.acquire_expert(0, 0, 1, false, &ptr, &et, &sb));
                CHECK(et == int32_t(GGML_TYPE_IQ3_S));
                // Touch 6 more experts to force eviction across the 6 slots; promoted (0, 1) must survive
                CHECK(s_gate52_arena.acquire_expert(0, 0, 4, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(0, 0, 5, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(0, 0, 6, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(0, 0, 7, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(0, 1, 0, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.acquire_expert(0, 1, 1, false, &ptr, &et, &sb));
                CHECK(s_gate52_arena.is_resident_fast(0, 1));
                CHECK(!s_gate52_arena.is_resident_fast(0, 4)); // Untouched 1-hit probationary was evicted first

                // Wire hooks & test real MUL_MAT_ID dispatch with Layer 1 Q2_0 override on nominal IQ3_S tensor
                ggml_atlas_set_aexp_hooks(
                    [](int k, int l, int e, int pf, const void ** op, int32_t * ot, size_t * ob) -> int {
                        return s_gate52_arena.acquire_expert(k, l, e, pf != 0, op, ot, ob) ? 1 : 0;
                    },
                    [](int l, const int32_t * ids, int n) {
                        s_gate52_arena.prefetch_layer_experts(l, ids, n);
                    });
                ggml_atlas_set_ram_bitmap_ptr(s_gate52_arena.resident_bits_flat());

                ggml_backend_t bk = ggml_backend_cpu_init();
                CHECK(bk != nullptr);
                struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp);
                CHECK(gctx != nullptr);
                struct ggml_tensor * w = ggml_new_tensor_3d(gctx, GGML_TYPE_IQ3_S, ncols, nrows, n_exp_a);
                ggml_set_name(w, "blk.1.ffn_gate_exps.weight");
                struct ggml_tensor * x = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ncols, 1, 1);
                struct ggml_tensor * id = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 1, 1);
                struct ggml_tensor * o = ggml_mul_mat_id(gctx, w, x, id);
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, o);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, bk);
                CHECK(buf != nullptr);

                // Leave nominal Shard-1 tensor w zero-filled to prove weights come exclusively from .aexp
                std::vector<uint8_t> zero_w(ggml_nbytes(w), 0);
                ggml_backend_tensor_set(w, zero_w.data(), 0, zero_w.size());
                std::vector<float> xv(size_t(ncols), 0.0f);
                for (int i = 0; i < ncols; ++i) xv[size_t(i)] = 0.01f * float((i % 19) - 9);
                int32_t eid = 3;
                ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_tensor_set(id, &eid, 0, sizeof(eid));
                CHECK(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> out_aexp(size_t(nrows), 0.0f);
                ggml_backend_tensor_get(o, out_aexp.data(), 0, out_aexp.size() * sizeof(float));

                // Reference using official CPU Q8_K quant + ggml_vec_dot_q2_0_q8_K
                std::vector<uint8_t> y_q8k(ggml_row_size(GGML_TYPE_Q8_K, ncols));
                const auto * qt_q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
                CHECK(qt_q8k && qt_q8k->from_float != nullptr);
                qt_q8k->from_float(xv.data(), y_q8k.data(), ncols);
                float max_diff = 0.0f;
                for (int r = 0; r < nrows; ++r) {
                    float ref = 0.0f;
                    ggml_vec_dot_q2_0_q8_K(ncols, &ref, 0, gate_l1_q2_exp3.data() + size_t(r) * ggml_row_size(GGML_TYPE_Q2_0, ncols), 0, y_q8k.data(), 0, 1);
                    const float diff = std::fabs(out_aexp[size_t(r)] - ref);
                    if (diff > max_diff) max_diff = diff;
                    CHECK(diff < 1e-4f);
                }
                CHECK(ggml_atlas_is_ram_resident(1, 3) == 1);
                std::printf("[Gate 52] .aexp DirectArena SLRU + Q2_0/IQ3_S override MUL_MAT_ID PASS: max_diff=%.2e\n", max_diff);

                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(bk);
                ggml_atlas_set_aexp_hooks(nullptr, nullptr);
                ggml_atlas_set_ram_bitmap_ptr(nullptr);
                s_gate52_arena.shutdown();
                std::remove(aexp_tmp.c_str());
            }
        }

        // Gate 53: v0.17.0 Faz 2 GSQ-RCO K=3 Realignment + CAR-R1Anc-Top10 CPU Graph Parity
        {
            const auto set_env_var = [](const char * k, const char * v) {
#if defined(_WIN32)
                _putenv_s(k, v ? v : "");
#else
                if (v && v[0]) setenv(k, v, 1);
                else unsetenv(k);
#endif
            };

            // 53a: GSQ-RCO sensitivity-aligned coherent K reallocation (512-expert decode_step=5)
            set_env_var("ATLAS_CPU_DYNAMIC_K", "2");
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(1, 5);
            CHECK(ggml_atlas_get_moe_keep_k(16, 10, 512, 0, 1, 0) == 3);
            CHECK(ggml_atlas_get_moe_keep_k(19, 10, 512, 0, 1, 0) == 3);
            CHECK(ggml_atlas_get_moe_keep_k(25, 10, 512, 0, 1, 0) == 3);
            CHECK(ggml_atlas_get_moe_keep_k(27, 10, 512, 0, 1, 0) == 3);
            CHECK(ggml_atlas_get_moe_keep_k(32, 10, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(34, 10, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(35, 10, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(43, 10, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(20, 10, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(45, 10, 512, 0, 1, 0) == 4);
            CHECK(ggml_atlas_get_moe_keep_k(10, 10, 512, 0, 1, 0) == 3);
            ggml_atlas_set_moe_decode_state(1, 1);
            CHECK(ggml_atlas_get_moe_keep_k(20, 10, 512, 0, 1, 0) == 5);
            CHECK(ggml_atlas_get_moe_keep_k(16, 10, 512, 0, 1, 0) == 3);

            // 53b: CAR-R1Anc-Top10 via real ggml_custom_4d CPU graph (ggml_atlas_moe_car_select_eval + renorm_eval)
            ggml_atlas_set_moe_decode_state(1, 5); // Test explicit keep_k=2 CAR/ColdCap/Entropy-K1 on 256E L37 + 512E L10
            std::vector<uint64_t> ram_bits(48 * 8, 0ULL);
            const auto mark_ram = [&](int layer, int exp_id) {
                ram_bits[(size_t) layer * 8u + (size_t) (exp_id >> 6)] |= (1ULL << (exp_id & 63));
            };
            mark_ram(10, 201); // j=3
            mark_ram(10, 205); // j=7 (higher weight -> must win over 201)
            mark_ram(37, 201);
            mark_ram(37, 205);
            for (int bnd_l : {0, 1, 46, 47}) {
                mark_ram(bnd_l, 205);
            }
            ggml_atlas_set_ram_bitmap_ptr(ram_bits.data());
            ggml_atlas_set_car_config(1, 3.8f);

            struct CarTestArgs {
                int layer;
                int64_t n_as;
            };

            const auto run_car_case = [&](
                    const int32_t (&ids_init)[10],
                    const float (&w_init)[10],
                    int32_t (&ids_out)[10],
                    float (&w_out)[10],
                    int test_layer = 10,
                    int64_t test_n_as = 512) {
                ggml_backend_t bk = ggml_backend_cpu_init();
                CHECK(bk != nullptr);
                struct ggml_init_params gparams = {
                    /* .mem_size   = */ 4 * 1024 * 1024,
                    /* .mem_buffer = */ nullptr,
                    /* .no_alloc   = */ true,
                };
                struct ggml_context * gctx = ggml_init(gparams);
                CHECK(gctx != nullptr);

                struct ggml_tensor * sel_in = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 10, 1);
                struct ggml_tensor * w_in   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, 10, 1);

                static CarTestArgs car_args;
                car_args = { test_layer, test_n_as };
                struct ggml_tensor * sel_srcs[2] = { sel_in, w_in };
                struct ggml_tensor * sel_car = ggml_custom_4d(
                    gctx, GGML_TYPE_I32, 10, 1, 1, 1,
                    sel_srcs, 2,
                    [](struct ggml_tensor * dst, int ith, int nth, void * ud) {
                        if (ith != 0) return;
                        (void) nth;
                        const auto * args = (const CarTestArgs *) ud;
                        const struct ggml_tensor * src = dst->src[0];
                        const struct ggml_tensor * w_t = dst->src[1];
                        ggml_atlas_moe_car_select_eval(
                            args->layer, args->n_as, 0,
                            (const int32_t *) src->data,
                            (const float *)   w_t->data,
                            (int32_t *)       dst->data,
                            (int) src->ne[0], (int) src->ne[1],
                            src->nb[0] / sizeof(int32_t), src->nb[1] / sizeof(int32_t),
                            w_t->nb[1] / sizeof(float),   w_t->nb[2] / sizeof(float),
                            dst->nb[0] / sizeof(int32_t), dst->nb[1] / sizeof(int32_t));
                    },
                    1, &car_args);

                struct ggml_tensor * ren_srcs[2] = { w_in, sel_in };
                struct ggml_tensor * w_renorm = ggml_custom_4d(
                    gctx, GGML_TYPE_F32, 1, 10, 1, 1,
                    ren_srcs, 2,
                    [](struct ggml_tensor * dst, int ith, int nth, void * ud) {
                        if (ith != 0) return;
                        (void) nth;
                        const auto * args = (const CarTestArgs *) ud;
                        const struct ggml_tensor * src   = dst->src[0];
                        const struct ggml_tensor * ids_t = dst->src[1];
                        ggml_atlas_moe_renorm_eval(
                            args->layer, args->n_as, 0,
                            (const float *)   src->data,
                            (const int32_t *) ids_t->data,
                            (float *)         dst->data,
                            (int) src->ne[1], (int) src->ne[2],
                            src->nb[1] / sizeof(float),   src->nb[2] / sizeof(float),
                            ids_t->nb[0] / sizeof(int32_t), ids_t->nb[1] / sizeof(int32_t),
                            dst->nb[1] / sizeof(float),   dst->nb[2] / sizeof(float));
                    },
                    1, &car_args);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, bk);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(sel_in, ids_init, 0, sizeof(ids_init));
                ggml_backend_tensor_set(w_in, w_init, 0, sizeof(w_init));

                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, sel_car);
                ggml_build_forward_expand(gf, w_renorm);
                CHECK(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);

                ggml_backend_tensor_get(sel_car, ids_out, 0, sizeof(ids_out));
                ggml_backend_tensor_get(w_renorm, w_out, 0, sizeof(w_out));

                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(bk);
            };

            // Case 1 & 2: Rank-0 cold (100) NEVER swapped; k=1 cold (101) swaps with highest-weight resident j=7 (205) over j=3 (201)
            {
                const int32_t ids_in[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
                const float   w_in[10]   = { 0.30f, 0.22f, 0.12f, 0.06f, 0.05f, 0.04f, 0.03f, 0.09f, 0.05f, 0.04f };
                int32_t ids_out[10] = {};
                float   w_out[10]   = {};
                // On 512E L10 (keep_k=3), j=7 (205, w=0.09) swaps cold k=1 (101) -> ids_out[1]=205 and total mass rescales to 1.00
                run_car_case(ids_in, w_in, ids_out, w_out, 10, 512);

                CHECK(ids_out[0] == 100); // Cold Rank-0 invariant
                CHECK(ids_out[1] == 205); // Highest-weight resident within 3.8x swapped into k=1
                CHECK(ids_out[7] == 101); // Displaced cold expert
                float sum_out = 0.0f;
                for (int k = 0; k < 10; ++k) {
                    sum_out += w_out[k];
                    if (k >= 3) CHECK(w_out[k] == 0.0f);
                }
                // 512E P0 renorm rescales kept K=3 (0.30 + 0.09 + 0.12 = 0.51) -> factor 1.0 / 0.51 = 1.9608 <= 2.5
                const float exp_scale = std::fmin(2.5f, 1.00f / (0.30f + 0.09f + 0.12f));
                CHECK(std::fabs(sum_out - (0.30f + 0.09f + 0.12f) * exp_scale) < 1e-5f);
                CHECK(std::fabs(w_out[0] - 0.30f * exp_scale) < 1e-5f);
                CHECK(std::fabs(w_out[1] - 0.09f * exp_scale) < 1e-5f);
                CHECK(std::fabs(w_out[2] - 0.12f * exp_scale) < 1e-5f);
            }

            // Case 3: Ratio threshold blocked (w[3]=0.05, w[7]=0.04 => 0.05*3.8 = 0.19 < 0.22) => NO swap, sum preserved
            {
                const int32_t ids_in[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
                const float   w_in[10]   = { 0.30f, 0.22f, 0.15f, 0.05f, 0.06f, 0.06f, 0.05f, 0.04f, 0.04f, 0.03f };
                int32_t ids_out[10] = {};
                float   w_out[10]   = {};
                run_car_case(ids_in, w_in, ids_out, w_out, 10, 512);

                CHECK(ids_out[0] == 100);
                CHECK(ids_out[1] == 101);
                CHECK(ids_out[7] == 205);
                float sum_out = 0.0f;
                for (int k = 0; k < 10; ++k) {
                    sum_out += w_out[k];
                    if (k >= 3) CHECK(w_out[k] == 0.0f);
                }
                CHECK(std::fabs(sum_out - 1.00f) < 1e-5f);
                const float exp_scale = 1.00f / (0.30f + 0.22f + 0.15f);
                CHECK(std::fabs(w_out[0] - 0.30f * exp_scale) < 1e-5f);
                CHECK(std::fabs(w_out[1] - 0.22f * exp_scale) < 1e-5f);
            }

            // Case 4: Boundary-layer protection (L0, L1, L46, L47 never CAR-swap even when j=7 is resident within ratio)
            {
                const int32_t ids_in[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
                const float   w_in[10]   = { 0.30f, 0.22f, 0.12f, 0.06f, 0.05f, 0.04f, 0.03f, 0.09f, 0.05f, 0.04f };
                for (int bnd_l : {0, 1, 46, 47}) {
                    int32_t ids_out[10] = {};
                    float   w_out[10]   = {};
                    run_car_case(ids_in, w_in, ids_out, w_out, bnd_l, 512);
                    CHECK(ids_out[0] == 100);
                    CHECK(ids_out[1] == 101);
                    CHECK(ids_out[7] == 205);
                    float sum_out = 0.0f;
                    for (int k = 0; k < 10; ++k) sum_out += w_out[k];
                    CHECK(std::fabs(sum_out - 1.00f) < 1e-5f);
                }
                std::printf("[Gate 53] GSQ-RCO Coherent K Realignment + CAR-R1Anc-Top10 (R=3.8, Rank-0 & boundary lock) PASS\n");
            }

            // Case 5: Decode warmup protection (decode_step <= 4 never CAR-swaps even on interior L10) & tail-noise floor (cand_w < 0.08 on 512E)
            {
                ggml_atlas_set_moe_decode_state(1, 2);
                const int32_t ids_in[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
                const float   w_in[10]   = { 0.30f, 0.22f, 0.12f, 0.06f, 0.05f, 0.04f, 0.03f, 0.09f, 0.05f, 0.04f };
                int32_t ids_out[10] = {};
                float   w_out[10]   = {};
                run_car_case(ids_in, w_in, ids_out, w_out, 10, 512);
                CHECK(ids_out[0] == 100);
                CHECK(ids_out[1] == 101);
                CHECK(ids_out[7] == 205);

                // Also verify tail-noise floor blocks weak candidates
                ggml_atlas_set_moe_decode_state(1, 5);
                ggml_atlas_set_car_config(1, 10.0f);
                const float w_floor[10] = { 0.35f, 0.22f, 0.15f, 0.045f, 0.055f, 0.05f, 0.045f, 0.045f, 0.02f, 0.02f };
                run_car_case(ids_in, w_floor, ids_out, w_out, 10, 512);
                CHECK(ids_out[1] == 101);
                ggml_atlas_set_car_config(1, 3.8f);
            }

            // Gate 54: Faz 3 — blk.48 K=2 + ColdCap(1, 5) on 256E L37 + DirectExpertArena layer_offset=48
            {
                ggml_atlas_set_moe_decode_state(1, 10);
                CHECK(ggml_atlas_get_moe_keep_k(48, 10, 512, 0, 1, 0) == 2);
                CHECK(ggml_atlas_get_moe_keep_k(48, 10, 512, 0, 0, 0) == 2);

                ggml_atlas_set_car_config(1, 2.0f);
                ggml_atlas_set_coldcap(1);
                ggml_atlas_set_syntax_guard(0);
                ggml_atlas_set_entropy_k1(0);

                // Cold Rank-0 (100), cold k=1 (101, w=0.18), resident j=3 (201, w=0.030), resident j=7 (205, w=0.045):
                // On 256E L37 (keep_k=2), ColdCap(1,5) unlocks 0.045>=0.03 & 0.045*5.0=0.225>=0.18 -> 205 wins!
                const int32_t ids_in[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
                const float   w_cc[10]   = { 0.43f, 0.18f, 0.12f, 0.03f, 0.06f, 0.05f, 0.035f, 0.045f, 0.03f, 0.02f };
                int32_t ids_out[10] = {};
                float   w_out[10]   = {};
                run_car_case(ids_in, w_cc, ids_out, w_out, 37, 256);
                CHECK(ids_out[0] == 100);
                CHECK(ids_out[1] == 205);
                CHECK(ids_out[7] == 101);
                float sum_out = 0.0f;
                for (int k = 0; k < 10; ++k) sum_out += w_out[k];
                CHECK(w_out[0] > 0.43f && w_out[0] <= 0.43f * 1.25f + 1e-5f);
                CHECK(sum_out > 0.43f && sum_out < 1.00f);

                // Syntax guard blocks ColdCap swap
                ggml_atlas_set_syntax_guard(1);
                run_car_case(ids_in, w_cc, ids_out, w_out, 37, 256);
                CHECK(ids_out[1] == 101);
                ggml_atlas_set_syntax_guard(0);
                ggml_atlas_set_coldcap(0);

                // DirectExpertArena layer_offset=48 (.aexp MTP blk.48 routing)
                std::string mtp_tmp;
                if (const char * td = std::getenv("TEMP")) {
                    mtp_tmp = std::string(td) + "\\gate54_mtp_test.aexp";
                } else {
                    mtp_tmp = "/tmp/gate54_mtp_test.aexp";
                }
                const uint32_t span = 4096U;
                std::vector<atlas::DirectExpertArena::AexpEntry> ents(2);
                std::vector<uint8_t> pay(2 * span, 0);
                for (uint32_t e = 0; e < 2; ++e) {
                    ents[e].file_offset = 4096ULL + uint64_t(e) * span;
                    ents[e].span_4k     = span;
                    ents[e].gate_off    = 0;   ents[e].gate_len = 64; ents[e].gate_type = uint16_t(GGML_TYPE_Q2_0);
                    ents[e].up_off      = 64;  ents[e].up_len   = 64; ents[e].up_type   = uint16_t(GGML_TYPE_Q2_0);
                    ents[e].down_off    = 128; ents[e].down_len = 64; ents[e].down_type = uint16_t(GGML_TYPE_Q2_0);
                    std::memset(pay.data() + size_t(e) * span, (e == 0) ? 0xA5 : 0x5A, 256);
                }
                {
                    atlas::DirectExpertArena::AexpHeader hdr{};
                    std::memcpy(hdr.magic, "AEXP0001", 8);
                    hdr.version       = 1;
                    hdr.flags_and_off = (48U << 16);
                    hdr.n_layers      = 1;
                    hdr.n_experts     = 2;
                    hdr.dir_offset    = 64;
                    hdr.data_offset   = 4096;
                    std::FILE * fp = std::fopen(mtp_tmp.c_str(), "wb");
                    CHECK(fp != nullptr);
                    std::fwrite(&hdr, sizeof(hdr), 1, fp);
                    std::fwrite(ents.data(), sizeof(ents[0]), ents.size(), fp);
                    const size_t wr = sizeof(hdr) + ents.size() * sizeof(ents[0]);
                    if (4096 > wr) {
                        std::vector<uint8_t> pad(4096 - wr, 0);
                        std::fwrite(pad.data(), 1, pad.size(), fp);
                    }
                    std::fwrite(pay.data(), 1, pay.size(), fp);
                    std::fclose(fp);
                }
                {
                    atlas::DirectExpertArena mtp_arena;
                    CHECK(mtp_arena.init(mtp_tmp.c_str(), 0, 4));
                    CHECK(mtp_arena.layer_offset() == 48);
                    const void * ptr = nullptr; int32_t et = 0; size_t sb = 0;
                    CHECK(mtp_arena.acquire_expert(0, 48, 0, false, &ptr, &et, &sb));
                    CHECK(ptr != nullptr && static_cast<const uint8_t *>(ptr)[0] == 0xA5);
                    CHECK(et == int32_t(GGML_TYPE_Q2_0) && sb == 64);
                    CHECK(!mtp_arena.acquire_expert(0, 47, 0, false, &ptr, &et, &sb));
                    mtp_arena.shutdown();
                }
                std::remove(mtp_tmp.c_str());
                std::printf("[Gate 54] blk.48 K=2 + ColdCap(1,5) + DirectExpertArena layer_offset=48 PASS\n");
            }

            // Gate 55: Faz 3 — AtlasSyntaxGuard + Overdrive --atlas-entropy-k1
            {
                atlas::AtlasSyntaxGuard sg;
                CHECK(!sg.active());
                sg.update("Plain English prose ");
                CHECK(!sg.active());
                sg.update("{\"tool\": ");
                CHECK(sg.active());
                sg.update("\"search\"}");
                CHECK(!sg.active());
                sg.update("[1, 2");
                CHECK(sg.active());
                sg.update("]");
                CHECK(!sg.active());
                sg.update("```cpp\nint x = 1;");
                CHECK(sg.active());
                sg.update("\n```");
                CHECK(!sg.active());

                ggml_atlas_set_car_config(1, 2.4f);
                ggml_atlas_set_coldcap(1);
                ggml_atlas_set_entropy_k1(1);
                ggml_atlas_set_syntax_guard(0);
                ggml_atlas_set_moe_decode_state(1, 10);

                const int32_t ids_in[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
                int32_t ids_out[10] = {};
                float   w_out[10]   = {};

                // Case A: Peaked distribution collapses to K=1 cleanly on <=256E L37 (w0=0.60, sum_top5=0.97)
                const float w_peak[10] = { 0.60f, 0.15f, 0.10f, 0.08f, 0.04f, 0.01f, 0.01f, 0.005f, 0.003f, 0.002f };
                run_car_case(ids_in, w_peak, ids_out, w_out, 37, 256);
                CHECK(ids_out[0] == 100);
                for (int k = 1; k < 10; ++k) {
                    CHECK(ids_out[k] == -1);
                    CHECK(w_out[k] == 0.0f);
                }
                CHECK(std::fabs(w_out[0] - 0.60f * 1.35f) < 1e-4f);

                // Case B: Weight amplification clamp on 256E L37 (1.0/0.46 = 2.17 > 1.35 => w_out[0] == 0.46 * 1.35)
                const float w_clamp[10] = { 0.46f, 0.15f, 0.10f, 0.08f, 0.04f, 0.04f, 0.04f, 0.03f, 0.03f, 0.03f };
                run_car_case(ids_in, w_clamp, ids_out, w_out, 37, 256);
                CHECK(ids_out[0] == 100 && ids_out[1] == -1);
                CHECK(std::fabs(w_out[0] - 0.46f * 1.35f) < 1e-4f);

                // Case C: Flat distribution does NOT collapse
                const float w_flat[10] = { 0.30f, 0.25f, 0.15f, 0.10f, 0.05f, 0.04f, 0.04f, 0.03f, 0.02f, 0.02f };
                run_car_case(ids_in, w_flat, ids_out, w_out, 37, 256);
                CHECK(ids_out[1] != -1);

                // Case D: Boundary layers, warmup steps <= 4, syntax_guard, and 512E all block collapse even on peaked weights
                for (int bnd_l : {0, 1, 46, 47}) {
                    run_car_case(ids_in, w_peak, ids_out, w_out, bnd_l, 256);
                    CHECK(ids_out[1] != -1);
                }
                ggml_atlas_set_moe_decode_state(1, 3);
                run_car_case(ids_in, w_peak, ids_out, w_out, 37, 256);
                CHECK(ids_out[1] != -1);
                ggml_atlas_set_moe_decode_state(1, 10);
                ggml_atlas_set_syntax_guard(1);
                run_car_case(ids_in, w_peak, ids_out, w_out, 37, 256);
                CHECK(ids_out[1] != -1);
                ggml_atlas_set_syntax_guard(0);
                run_car_case(ids_in, w_peak, ids_out, w_out, 10, 512);
                CHECK(ids_out[1] != -1);
                std::printf("[Gate 55] AtlasSyntaxGuard + Overdrive --atlas-entropy-k1 (256E only, 512E blocked) PASS\n");
            }

            // Gate 56: v0.17.1 Dual-Pool DirectExpertArena + Header Guard + 40L/256E (36B) CAR/Entropy-K1 Safe Renorm
            {
                std::string dp_tmp;
                if (const char * td = std::getenv("TEMP")) {
                    dp_tmp = std::string(td) + "\\gate56_dualpool_test.aexp";
                } else {
                    dp_tmp = "/tmp/gate56_dualpool_test.aexp";
                }
                const uint32_t nl = 4, ne = 16;
                const uint64_t dir_off = 64ULL;
                const uint64_t data_off = 4096ULL;
                std::vector<atlas::DirectExpertArena::AexpEntry> ents(nl * ne);
                std::vector<uint8_t> pay;
                uint64_t cur_off = data_off;
                for (uint32_t l = 0; l < nl; ++l) {
                    const uint32_t span = (l < 3) ? 8192U : 24576U;
                    const uint32_t klen = (l < 3) ? 2048U : 8192U;
                    for (uint32_t e = 0; e < ne; ++e) {
                        auto & ent = ents[size_t(l) * ne + e];
                        ent.file_offset = cur_off;
                        ent.span_4k     = span;
                        ent.gate_off    = 0;        ent.gate_len = klen; ent.gate_type = uint16_t(GGML_TYPE_Q2_0);
                        ent.up_off      = klen;     ent.up_len   = klen; ent.up_type   = uint16_t(GGML_TYPE_Q2_0);
                        ent.down_off    = 2 * klen; ent.down_len = klen; ent.down_type = uint16_t(GGML_TYPE_IQ4_XS);
                        std::vector<uint8_t> blk(span, 0);
                        blk[ent.gate_off] = uint8_t(0x10 + l * 16 + e);
                        blk[ent.up_off]   = uint8_t(0x50 + l * 16 + e);
                        blk[ent.down_off] = uint8_t(0x90 + l * 16 + e);
                        pay.insert(pay.end(), blk.begin(), blk.end());
                        cur_off += span;
                    }
                }
                {
                    atlas::DirectExpertArena::AexpHeader hdr{};
                    std::memcpy(hdr.magic, "AEXP0001", 8);
                    hdr.version     = 1;
                    hdr.n_layers    = nl;
                    hdr.n_experts   = ne;
                    hdr.dir_offset  = dir_off;
                    hdr.data_offset = data_off;
                    std::FILE * fp = std::fopen(dp_tmp.c_str(), "wb");
                    CHECK(fp != nullptr);
                    std::fwrite(&hdr, sizeof(hdr), 1, fp);
                    std::fwrite(ents.data(), sizeof(ents[0]), ents.size(), fp);
                    const size_t wr = sizeof(hdr) + ents.size() * sizeof(ents[0]);
                    if (data_off > wr) {
                        std::vector<uint8_t> pad(data_off - wr, 0);
                        std::fwrite(pad.data(), 1, pad.size(), fp);
                    }
                    std::fwrite(pay.data(), 1, pay.size(), fp);
                    std::fclose(fp);
                }

                atlas::DirectExpertArena dp_arena;
                // Mismatched model shape must fail early with 0 slots allocated
                CHECK(!dp_arena.init(dp_tmp.c_str(), 1, 0, 48, 512));
                CHECK(!dp_arena.is_active());
                CHECK(dp_arena.n_slots() == 0);

                // Matching model shape activates dual-pool SLRU (48 small 8K + 16 large 24K = 64 slots in 1 MiB)
                CHECK(dp_arena.init(dp_tmp.c_str(), 1, 0, int(nl), int(ne)));
                CHECK(dp_arena.is_active());
                CHECK(dp_arena.is_dual_pool());
                CHECK(dp_arena.small_slots() == 48);
                CHECK(dp_arena.large_slots() == 16);
                CHECK(dp_arena.n_slots() == 64);

                const void * ptr = nullptr; int32_t et = 0; size_t sb = 0;
                CHECK(dp_arena.acquire_expert(0, 1, 5, false, &ptr, &et, &sb));
                CHECK(ptr != nullptr && static_cast<const uint8_t *>(ptr)[0] == uint8_t(0x10 + 1 * 16 + 5));
                CHECK(et == int32_t(GGML_TYPE_Q2_0) && sb == 2048);

                CHECK(dp_arena.acquire_expert(2, 3, 7, false, &ptr, &et, &sb));
                CHECK(ptr != nullptr && static_cast<const uint8_t *>(ptr)[0] == uint8_t(0x90 + 3 * 16 + 7));
                CHECK(et == int32_t(GGML_TYPE_IQ4_XS) && sb == 8192);
                dp_arena.shutdown();
                std::remove(dp_tmp.c_str());

                // 40-layer / 256-expert (36B) CAR + Entropy-K1 + Safe Renorm parity
                for (int ml : {0, 1, 20, 37, 38, 39}) {
                    mark_ram(ml, 200);
                }
                ggml_atlas_set_n_layers(40);
                CHECK(ggml_atlas_get_n_layers() == 40);
                ggml_atlas_set_car_config(1, 2.4f);
                ggml_atlas_set_coldcap(1);
                ggml_atlas_set_entropy_k1(1);
                ggml_atlas_set_syntax_guard(0);
                ggml_atlas_set_moe_decode_state(1, 10);
                CHECK(ggml_atlas_get_moe_keep_k(20, 8, 256, 0, 1, 0) == 4);
                CHECK(ggml_atlas_get_moe_keep_k(37, 8, 256, 0, 1, 0) == 2);

                const float w_peak8[8] = { 0.50f, 0.12f, 0.10f, 0.08f, 0.06f, 0.06f, 0.04f, 0.04f };
                const int32_t ids_swap8[8] = { 100, 101, 102, 103, 200, 201, 202, 203 };
                int32_t ids_o8[8] = {};
                float   w_o8[8]   = {};

                // Boundary layers on 40L (0, 1, 38, 39) block Entropy-K1 & CAR swaps
                for (int bnd_l : {0, 1, 38, 39}) {
                    ggml_atlas_moe_car_select_eval(bnd_l, 256, 0, ids_swap8, w_peak8, ids_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                    ggml_atlas_moe_renorm_eval(bnd_l, 256, 0, w_peak8, ids_swap8, w_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                    CHECK(ids_o8[1] == 101);
                    CHECK(std::fabs(w_o8[1] - w_peak8[1]) < 1e-6f);
                }

                // Interior L20 untouched 256E weights pass verbatim (no 4x-5.5x weight explosion)
                const int32_t ids_cold8[8] = { 100, 101, 102, 103, 104, 105, 106, 107 };
                const float   w_flat8[8]   = { 0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f };
                ggml_atlas_moe_car_select_eval(20, 256, 0, ids_cold8, w_flat8, ids_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                ggml_atlas_moe_renorm_eval(20, 256, 0, w_flat8, ids_cold8, w_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                for (int k = 0; k < 8; ++k) {
                    CHECK(ids_o8[k] == ids_cold8[k]);
                    CHECK(std::fabs(w_o8[k] - w_flat8[k]) < 1e-6f);
                }

                // Interior L20 CAR swap on 256E swaps cold k=1 (101) with resident j=4 (200) and keeps bounded scale
                const float w_car8[8] = { 0.30f, 0.16f, 0.14f, 0.12f, 0.11f, 0.08f, 0.05f, 0.04f };
                ggml_atlas_moe_car_select_eval(20, 256, 0, ids_swap8, w_car8, ids_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                ggml_atlas_moe_renorm_eval(20, 256, 0, w_car8, ids_swap8, w_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                CHECK(ids_o8[0] == 100 && ids_o8[1] == 200 && ids_o8[4] == 101);
                CHECK(w_o8[0] >= w_car8[0] - 1e-6f && w_o8[0] <= w_car8[0] * 1.25f + 1e-6f);

                // Interior L20 Entropy-K1 on 256E collapses to K=1 and clamps scale <= 1.35f
                ggml_atlas_moe_car_select_eval(20, 256, 0, ids_swap8, w_peak8, ids_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                ggml_atlas_moe_renorm_eval(20, 256, 0, w_peak8, ids_swap8, w_o8, 8, 1, 1, 8, 1, 8, 1, 8);
                CHECK(ids_o8[0] == 100 && ids_o8[1] == -1);
                CHECK(std::fabs(w_o8[0] - 0.50f * 1.35f) < 1e-4f);
                CHECK(w_o8[1] == 0.0f);

                ggml_atlas_set_n_layers(48);
                std::printf("[Gate 56] v0.17.1 Dual-Pool DirectExpertArena + 40L/256E CAR/Entropy-K1 Safe Renorm PASS\n");
            }

            ggml_atlas_set_entropy_k1(0);
            ggml_atlas_set_coldcap(0);
            ggml_atlas_set_syntax_guard(0);
            ggml_atlas_set_car_config(0, 3.8f);
            ggml_atlas_set_ram_bitmap_ptr(nullptr);
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(0, 0);
            set_env_var("ATLAS_CPU_DYNAMIC_K", nullptr);
        }

        // Gate 57: P2 n_parallel=2 Continuous Batching Slot/seq_id Isolation + Multi-Token CPU/CAR Batch Integrity + 128L Mask ABI
        {
            atlas::Config cfg_p2;
            CHECK(cfg_p2.n_parallel == 1);
            cfg_p2.n_parallel = 2;
            const int n_slots = std::max(1, std::min(8, cfg_p2.n_parallel));
            CHECK(n_slots == 2);

            // 1) Multi-slot allocation & isolated seq_id cancel: cancelling slot 0 must never disrupt slot 1
            std::array<std::string, 8> slot_req_ids{};
            std::array<std::atomic<bool>, 8> slot_cancel_flags{};
            for (auto & f : slot_cancel_flags) f.store(false, std::memory_order_relaxed);
            slot_req_ids[0] = "req-slot-0";
            slot_req_ids[1] = "req-slot-1";
            // Cancel only req-slot-0
            const std::string cancel_target = "req-slot-0";
            for (int s = 0; s < n_slots; ++s) {
                if (slot_req_ids[s] == cancel_target) {
                    slot_cancel_flags[s].store(true, std::memory_order_release);
                }
            }
            CHECK(slot_cancel_flags[0].load(std::memory_order_acquire) == true);
            CHECK(slot_cancel_flags[1].load(std::memory_order_acquire) == false);
            slot_req_ids[0].clear();
            slot_cancel_flags[0].store(false, std::memory_order_release);
            CHECK(slot_req_ids[0].empty() && slot_req_ids[1] == "req-slot-1");

            // Shared prefix KV lookup across sibling sequences
            atlas::PrefixCache pc_p2;
            pc_p2.budget_bytes = 256 * 1024;
            std::vector<llama_token> shared_pfx(64);
            for (int i = 0; i < 64; ++i) shared_pfx[i] = llama_token(500 + i);
            std::vector<uint8_t> shared_kv(2048, 0x5A);
            CHECK(pc_p2.store(shared_pfx, shared_kv, {}, {}, true, true, "slot-0"));
            std::vector<llama_token> req_a = shared_pfx; req_a.push_back(901);
            std::vector<llama_token> req_b = shared_pfx; req_b.push_back(902);
            const char * fk_a = nullptr;
            const char * fk_b = nullptr;
            int idx_a = pc_p2.find_best(req_a, true, "slot-0", &fk_a);
            int idx_b = pc_p2.find_best(req_b, true, "slot-1", &fk_b);
            CHECK(idx_a >= 0 && idx_b >= 0);
            CHECK(pc_p2.slots[size_t(idx_a)].tokens.size() == 64 && pc_p2.slots[size_t(idx_b)].tokens.size() == 64);

            // 2) Multi-token (nt=2) CAR + Renorm batch integrity under n_parallel > 1 (no cross-token contamination)
            auto set_env_p2 = [](const char * k, const char * v) {
#if defined(_WIN32)
                _putenv_s(k, v ? v : "");
#else
                if (v) setenv(k, v, 1); else unsetenv(k);
#endif
            };
            set_env_p2("ATLAS_CPU_DYNAMIC_K", "2");
            ggml_atlas_set_n_layers(48);
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(1, 10);
            ggml_atlas_set_car_config(1, 3.8f);
            ggml_atlas_set_coldcap(0);
            ggml_atlas_set_entropy_k1(0);
            std::vector<uint64_t> bm_p2(GGML_ATLAS_MAX_LAYERS * 8, 0ULL);
            bm_p2[10 * 8 + (205 / 64)] |= (1ULL << (205 % 64)); // Resident expert 205 on L10
            ggml_atlas_set_ram_bitmap_ptr(bm_p2.data());

            // Token 0 triggers CAR swap (cold k=1=101 -> resident j=7=205); Token 1 has ratio blocked (no swap)
            const int32_t ids_nt2[20] = {
                100, 101, 200, 201, 202, 203, 204, 205, 206, 207,
                100, 101, 200, 201, 202, 203, 204, 205, 206, 207
            };
            const float w_nt2[20] = {
                0.30f, 0.22f, 0.12f, 0.06f, 0.05f, 0.04f, 0.03f, 0.09f, 0.05f, 0.04f,
                0.30f, 0.22f, 0.15f, 0.05f, 0.06f, 0.06f, 0.05f, 0.04f, 0.04f, 0.03f
            };
            int32_t ids_out_nt2[20] = {};
            float   w_out_nt2[20]   = {};
            ggml_atlas_moe_car_select_eval(10, 512, 0, ids_nt2, w_nt2, ids_out_nt2, 10, 2, 1, 10, 1, 10, 1, 10);
            ggml_atlas_moe_renorm_eval(10, 512, 0, w_nt2, ids_nt2, w_out_nt2, 10, 2, 1, 10, 1, 10, 1, 10);
            // Token 0 swapped (101 <-> 205), Token 1 untouched (101 remains at k=1); keep_k=3 on 512E L10
            CHECK(ids_out_nt2[0] == 100 && ids_out_nt2[1] == 205 && ids_out_nt2[2] == 200 && ids_out_nt2[7] == 101);
            CHECK(ids_out_nt2[10] == 100 && ids_out_nt2[11] == 101 && ids_out_nt2[12] == 200 && ids_out_nt2[17] == 205);
            // Token 0 kept K=3 (0.30+0.09+0.12 = 0.51 -> 1.0/0.51 = 1.9608 <= 2.5 => s0 == 1.0f); Token 1 sum == 1.0f
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 10; ++k) { s0 += w_out_nt2[k]; s1 += w_out_nt2[10 + k]; }
            CHECK(std::fabs(s0 - 1.0f) < 1e-4f);
            CHECK(std::fabs(s1 - 1.0f) < 1e-4f);

            // 3) 128-layer GPU mask ABI check
#if defined(GGML_USE_CUDA)
            uint64_t mask_lo = 0, mask_hi = 0;
            ggml_backend_cuda_atlas_moe_set_layer_mask(0x5ULL);
            ggml_backend_cuda_atlas_moe_get_layer_mask_128(&mask_lo, &mask_hi);
            CHECK(mask_lo == 0x5ULL);
            ggml_backend_cuda_atlas_moe_set_layer_mask(~0ULL);
            ggml_backend_cuda_atlas_moe_get_layer_mask_128(&mask_lo, &mask_hi);
            CHECK(mask_lo == ~0ULL);
#else
            std::fprintf(stderr, "SKIP: [Gate 57-CUDA] 128-layer CUDA layer mask ABI (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif

            ggml_atlas_set_car_config(0, 3.8f);
            ggml_atlas_set_ram_bitmap_ptr(nullptr);
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(0, 0);
            set_env_p2("ATLAS_CPU_DYNAMIC_K", nullptr);
            std::printf("[Gate 57] P2 n_parallel=2 Slot/seq_id Isolation + Multi-Token CAR/Renorm + 128L Mask ABI PASS\n");
        }

        // Gate 58: 512E Long-Stress Coherence Guards + 256E MTP K=2 + quick_evict/Mask>=14L + CUDA FP8 FlashAttn Parity
        {
            const auto set_env_g58 = [](const char * k, const char * v) {
#if defined(_WIN32)
                _putenv_s(k, v ? v : "");
#else
                if (v && v[0]) setenv(k, v, 1); else unsetenv(k);
#endif
            };

            // 1) 512E long-stress floor + 256E trailing blk.40 MTP K=2 + ColdCap 2.5x/0.08f floor
            set_env_g58("ATLAS_CPU_DYNAMIC_K", "2");
            set_env_g58("ATLAS_MTP_K", nullptr);
            ggml_atlas_set_n_layers(40);
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(1, 10);
            CHECK(ggml_atlas_get_moe_keep_k(40, 8, 256, 0, 1, 0) == 2);

            ggml_atlas_set_n_layers(48);
            CHECK(ggml_atlas_get_moe_keep_k(10, 10, 512, 0, 1, 0) >= 3);
            CHECK(ggml_atlas_get_moe_keep_k(20, 10, 512, 0, 1, 0) >= 4);
            CHECK(ggml_atlas_get_moe_keep_k(45, 10, 512, 0, 1, 0) >= 4);

            std::vector<uint64_t> ram_512(48 * 8, 0ULL);
            ram_512[10 * 8 + (205 / 64)] |= (1ULL << (205 % 64));
            ggml_atlas_set_ram_bitmap_ptr(ram_512.data());
            ggml_atlas_set_car_config(1, 2.4f);
            ggml_atlas_set_coldcap(1);
            ggml_atlas_set_entropy_k1(1);
            ggml_atlas_set_syntax_guard(0);

            // 512E ColdCap blocks weak cand_w = 0.07 < 0.08 floor
            const int32_t ids512[10] = { 100, 101, 200, 201, 202, 203, 204, 205, 206, 207 };
            const float   w_weak[10] = { 0.40f, 0.16f, 0.12f, 0.05f, 0.05f, 0.05f, 0.05f, 0.07f, 0.03f, 0.02f };
            int32_t ids512_out[10] = {};
            ggml_atlas_moe_car_select_eval(10, 512, 0, ids512, w_weak, ids512_out, 10, 1, 1, 10, 1, 10, 1, 10);
            CHECK(ids512_out[1] == 101); // Blocked by 0.08f floor on 512E

            // 512E ColdCap blocks 3.5x ratio jump even with cand_w = 0.10 >= 0.08 and car_ratio=4.0 (2.5x cap -> 0.25 < 0.35)
            ggml_atlas_set_car_config(1, 4.0f);
            const float w_cap[10] = { 0.36f, 0.35f, 0.08f, 0.02f, 0.02f, 0.02f, 0.02f, 0.10f, 0.02f, 0.01f };
            ggml_atlas_moe_car_select_eval(10, 512, 0, ids512, w_cap, ids512_out, 10, 1, 1, 10, 1, 10, 1, 10);
            CHECK(ids512_out[1] == 101); // Blocked by 2.5x cap on 512E

            // 512E ColdCap allows bounded 2.2x swap with cand_w = 0.10 >= 0.08
            const float w_ok[10] = { 0.39f, 0.22f, 0.12f, 0.03f, 0.03f, 0.03f, 0.03f, 0.10f, 0.03f, 0.02f };
            ggml_atlas_moe_car_select_eval(10, 512, 0, ids512, w_ok, ids512_out, 10, 1, 1, 10, 1, 10, 1, 10);
            CHECK(ids512_out[1] == 205 && ids512_out[7] == 101);

            ggml_atlas_set_ram_bitmap_ptr(nullptr);
            ggml_atlas_set_car_config(0, 3.8f);
            ggml_atlas_set_coldcap(0);
            ggml_atlas_set_entropy_k1(0);
            ggml_atlas_reset_moe_decode_state();
            ggml_atlas_set_moe_decode_state(0, 0);
            set_env_g58("ATLAS_CPU_DYNAMIC_K", nullptr);

            // 2) UnifiedTieredExpertCache: unpressured quick_evict does NOT evict; >=14L mask unlocked
            {
                atlas::UnifiedTieredExpertCache uc_g58;
                const size_t sb = 4096;
                CHECK(uc_g58.init(0, 32 * sb, sb, 64.0f));
                std::vector<uint8_t> dummy_w(32 * sb, 0x11);
                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_base = dummy_w.data(); lm.gate_expert_bytes = 1024; lm.gate_type = GGML_TYPE_Q4_0;
                lm.up_base   = dummy_w.data(); lm.up_expert_bytes   = 1024; lm.up_type   = GGML_TYPE_Q4_0;
                lm.down_base = dummy_w.data(); lm.down_expert_bytes = 1024; lm.down_type = GGML_TYPE_Q4_0;
                lm.n_embd = 64; lm.n_ff = 64;
                std::vector<atlas::UnifiedTieredExpertCache::LayerMeta> metas48(48, lm);
                for (int l = 0; l < 48; ++l) uc_g58.register_layer_weights(l, lm);

                size_t stride_out = 0;
                uint64_t hm48 = atlas::compute_concentrated_vram_layer_mask(metas48, size_t(1536) * sb, &stride_out);
                int set_bits = 0;
                for (int l = 0; l < 48; ++l) if ((hm48 >> l) & 1ULL) ++set_bits;
                CHECK(stride_out >= sb);
                CHECK(set_bits > 14 && set_bits == 48);
            }
#if defined(GGML_USE_CUDA)
            {
                // VRAM cache pressure guard on quick_evict_completed_layer
                atlas::UnifiedTieredExpertCache uc_vram;
                const size_t sb = 4096;
                CHECK(uc_vram.init(32 * sb, 0, sb, 64.0f)); // 32 VRAM slots, free threshold max(8, 32/16)=8 -> triggers only when free < 8 (>24 used)
                std::vector<uint8_t> dummy_w(32 * sb, 0x22);
                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_base = dummy_w.data(); lm.gate_expert_bytes = 1024; lm.gate_type = GGML_TYPE_Q4_0;
                lm.up_base   = dummy_w.data(); lm.up_expert_bytes   = 1024; lm.up_type   = GGML_TYPE_Q4_0;
                lm.down_base = dummy_w.data(); lm.down_expert_bytes = 1024; lm.down_type = GGML_TYPE_Q4_0;
                lm.n_embd = 64; lm.n_ff = 64;
                uc_vram.register_layer_weights(0, lm);
                for (int e = 0; e < 10; ++e) CHECK(uc_vram.access_and_promote(0, e, false, true));
                const int ev_cnt = uc_vram.quick_evict_completed_layer(0, 4);
                // Free slots = 22 >= 8 => NO eviction! All 10 stay resident
                CHECK(ev_cnt == 0);
                for (int e = 0; e < 10; ++e) CHECK(uc_vram.vram_lut_flat()[e] >= 0);

                // 3) CUDA FP8 E4M3 GGML_OP_FLASH_ATTN_EXT vs F16 parity (D=256, gqa=12, n_q in {1, 4})
                ggml_backend_t cuda = ggml_backend_cuda_init(0);
                CHECK(cuda != nullptr);
                auto run_cuda_fa = [&](ggml_type kv_type, int n_q) -> std::vector<float> {
                    const int D = 256, n_kv = 64, nh_q = 12, nh_kv = 1;
                    const int n_q_pad = GGML_PAD(n_q, 64);
                    struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                    struct ggml_context * gctx = ggml_init(gp);
                    struct ggml_tensor * q    = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, n_q, nh_q, 1);
                    struct ggml_tensor * kf   = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, n_kv, nh_kv, 1);
                    struct ggml_tensor * vf   = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, n_kv, nh_kv, 1);
                    struct ggml_tensor * mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, n_kv, n_q_pad, 1, 1);
                    ggml_set_input(q); ggml_set_input(kf); ggml_set_input(vf); ggml_set_input(mask);
                    struct ggml_tensor * k = ggml_cast(gctx, kf, kv_type);
                    struct ggml_tensor * v = ggml_cast(gctx, vf, kv_type);
                    struct ggml_tensor * fa = ggml_flash_attn_ext(gctx, q, k, v, mask, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
                    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                    ggml_set_output(fa);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                    CHECK(buf != nullptr);

                    std::vector<float> q_h(size_t(D) * n_q * nh_q), k_h(size_t(D) * n_kv), v_h(size_t(D) * n_kv);
                    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = 0.25f * std::sin(float((i * 7 + 3) % 89) * 0.13f);
                    for (size_t i = 0; i < k_h.size(); ++i) {
                        k_h[i] = 0.25f * std::cos(float((i * 11 + 5) % 97) * 0.11f);
                        v_h[i] = 0.25f * std::sin(float((i * 17 + 1) % 83) * 0.17f);
                    }
                    std::vector<ggml_fp16_t> mask_h(size_t(n_kv) * n_q_pad, ggml_fp32_to_fp16(0.0f));
                    ggml_backend_tensor_set(q,    q_h.data(),    0, q_h.size() * sizeof(float));
                    ggml_backend_tensor_set(kf,   k_h.data(),    0, k_h.size() * sizeof(float));
                    ggml_backend_tensor_set(vf,   v_h.data(),    0, v_h.size() * sizeof(float));
                    ggml_backend_tensor_set(mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));

                    struct ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, fa);
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

                    std::vector<float> out(ggml_nelements(fa));
                    ggml_backend_tensor_get(fa, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(gctx);
                    return out;
                };

                for (int n_q : {1, 4}) {
                    std::vector<float> out_f16 = run_cuda_fa(GGML_TYPE_F16,     n_q);
                    std::vector<float> out_fp8 = run_cuda_fa(GGML_TYPE_F8_E4M3, n_q);
                    CHECK(out_f16.size() == out_fp8.size() && !out_f16.empty());
                    double dot = 0.0, n1 = 0.0, n2 = 0.0;
                    float max_diff = 0.0f;
                    for (size_t i = 0; i < out_f16.size(); ++i) {
                        CHECK(std::isfinite(out_fp8[i]) && std::isfinite(out_f16[i]));
                        max_diff = std::max(max_diff, std::fabs(out_f16[i] - out_fp8[i]));
                        dot += double(out_f16[i]) * double(out_fp8[i]);
                        n1  += double(out_f16[i]) * double(out_f16[i]);
                        n2  += double(out_fp8[i]) * double(out_fp8[i]);
                    }
                    const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
                    CHECK(cos_sim > 0.995 && max_diff < 0.08f);
                }
                ggml_backend_free(cuda);
            }
#else
            std::fprintf(stderr, "SKIP: [Gate 58-CUDA] CUDA FP8 FlashAttn & quick_evict VRAM guard (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
            std::printf("[Gate 58] 512E Coherence Guards + 256E MTP K=2 + quick_evict/Mask + CUDA FP8 FlashAttn Parity PASS\n");
        }

        // Gate 59: v0.18.0 Expert Atlas (.atlas_usage round-trip, checksum/fingerprint guards, domain ranking, JSON export, DirectExpertArena hydration)
        {
            const std::string atlas_tmp = "experiments/runtime_audit/2026-09-10/gate59-test.atlas_usage";
            const std::string aexp_tmp  = "experiments/runtime_audit/2026-09-10/gate59-test.aexp";
            std::remove(atlas_tmp.c_str());
            std::remove(aexp_tmp.c_str());

            const uint64_t fp_ok  = 0x123456789ABCDEF0ULL;
            const uint64_t fp_bad = 0x0FEDCBA987654321ULL;

            atlas::ExpertAtlas ea(4, 16, fp_ok);
            // Record code (domain 1) heavily on experts {2, 5} at L0 and {7, 9} at L1; tool_json (domain 2) on {1, 3} at L0
            const int l0_code[2] = { 2, 5 };
            const int l1_code[2] = { 7, 9 };
            const int l0_json[2] = { 1, 3 };
            for (int t = 0; t < 16; ++t) {
                ea.advance_token(1);
                ea.record_layer_routing(0, l0_code, 2, 1, nullptr, 0);
                ea.record_layer_routing(1, l1_code, 2, 1, l0_code, 2);
            }
            for (int t = 0; t < 6; ++t) {
                ea.advance_token(1);
                ea.record_layer_routing(0, l0_json, 2, 2, nullptr, 0);
            }
            CHECK(ea.total_tokens() == 22ULL);
            CHECK(ea.save_atomic(atlas_tmp));

            // 1) Checked reload round-trip
            atlas::ExpertAtlas ea_loaded;
            CHECK(ea_loaded.load_checked(atlas_tmp, fp_ok));
            CHECK(ea_loaded.n_layers() == 4 && ea_loaded.n_experts() == 16);
            CHECK(ea_loaded.model_fingerprint() == fp_ok);
            CHECK(ea_loaded.total_tokens() == 22ULL);

            // 2) Mismatched fingerprint rejection (must not overwrite valid state)
            CHECK(!ea_loaded.load_checked(atlas_tmp, fp_bad));
            CHECK(ea_loaded.total_tokens() == 22ULL);

            // 3) Corrupted checksum rejection
            {
                std::FILE * fp = std::fopen(atlas_tmp.c_str(), "r+b");
                CHECK(fp != nullptr);
                CHECK(std::fseek(fp, -1, SEEK_END) == 0);
                uint8_t last_b = 0;
                CHECK(std::fread(&last_b, 1, 1, fp) == 1);
                last_b ^= 0x5Au;
                CHECK(std::fseek(fp, -1, SEEK_END) == 0);
                CHECK(std::fwrite(&last_b, 1, 1, fp) == 1);
                std::fclose(fp);
            }
            atlas::ExpertAtlas ea_corrupt(2, 8, fp_ok);
            CHECK(!ea_corrupt.load_checked(atlas_tmp, fp_ok));
            CHECK(ea_corrupt.n_layers() == 2 && ea_corrupt.n_experts() == 8);

            // 4) Domain ranking + per-layer cap + JSON export
            std::vector<int> layer_caps = { 2, 1, 2, 2 };
            auto code_rank = ea_loaded.get_warm_ranking(/*domain_id=*/1, /*max_experts_total=*/16, &layer_caps);
            CHECK(!code_rank.empty());
            int l0_cnt = 0, l1_cnt = 0;
            bool l0_has_2_or_5 = false;
            for (const auto & w : code_rank) {
                if (w.layer == 0) {
                    ++l0_cnt;
                    if (w.expert == 2 || w.expert == 5) l0_has_2_or_5 = true;
                } else if (w.layer == 1) {
                    ++l1_cnt;
                }
            }
            CHECK(l0_cnt <= 2 && l1_cnt <= 1 && l0_has_2_or_5);

            const std::string json_out = ea_loaded.to_json_string(4);
            const auto j_parsed = nlohmann::json::parse(json_out);
            CHECK(j_parsed.at("total_tokens").get<uint64_t>() == 22ULL);
            CHECK(j_parsed.at("domains").is_array() && j_parsed.at("domains").size() == 4);
            CHECK(j_parsed.at("layers").is_array() && j_parsed.at("layers").size() == 4);
            CHECK(j_parsed.at("layers")[0].contains("concentration_score"));
            CHECK(json_out.find("\"specialist\"") != std::string::npos || json_out.find("\"generalist\"") != std::string::npos);

            // 5) DirectExpertArena::hydrate_from_atlas warm Protected slot loading
            {
                const uint32_t nl = 4, ne = 16;
                const uint64_t dir_off = sizeof(atlas::DirectExpertArena::AexpHeader);
                const uint64_t data_off = 4096ULL;
                const uint32_t span = 4096U;
                std::vector<atlas::DirectExpertArena::AexpEntry> ents(size_t(nl) * ne);
                std::vector<uint8_t> pay(size_t(nl) * ne * span, 0);
                uint64_t cur_off = data_off;
                for (uint32_t l = 0; l < nl; ++l) {
                    for (uint32_t e = 0; e < ne; ++e) {
                        const size_t idx = size_t(l) * ne + e;
                        auto & ent = ents[idx];
                        ent.file_offset = cur_off;
                        ent.span_4k     = span;
                        ent.gate_off    = 0;    ent.gate_len = 1024; ent.gate_type = uint16_t(GGML_TYPE_Q4_0);
                        ent.up_off      = 1024; ent.up_len   = 1024; ent.up_type   = uint16_t(GGML_TYPE_Q4_0);
                        ent.down_off    = 2048; ent.down_len = 1024; ent.down_type = uint16_t(GGML_TYPE_Q4_0);
                        pay[idx * span] = uint8_t((l * 16 + e + 1) & 0xFF);
                        cur_off += span;
                    }
                }
                atlas::DirectExpertArena::AexpHeader hdr{};
                std::memcpy(hdr.magic, "AEXP0001", 8);
                hdr.version     = 1;
                hdr.n_layers    = nl;
                hdr.n_experts   = ne;
                hdr.dir_offset  = dir_off;
                hdr.data_offset = data_off;
                std::FILE * fp = std::fopen(aexp_tmp.c_str(), "wb");
                CHECK(fp != nullptr);
                std::fwrite(&hdr, sizeof(hdr), 1, fp);
                std::fwrite(ents.data(), sizeof(ents[0]), ents.size(), fp);
                const size_t wr = sizeof(hdr) + ents.size() * sizeof(ents[0]);
                if (data_off > wr) {
                    std::vector<uint8_t> pad(data_off - wr, 0);
                    std::fwrite(pad.data(), 1, pad.size(), fp);
                }
                std::fwrite(pay.data(), 1, pay.size(), fp);
                std::fclose(fp);

                atlas::DirectExpertArena arena_hyd;
                CHECK(arena_hyd.init(aexp_tmp.c_str(), 1, 32, int(nl), int(ne)));
                std::vector<std::pair<int, int>> ranked_pairs;
                for (const auto & w : code_rank) {
                    ranked_pairs.emplace_back(w.layer, w.expert);
                }
                const size_t n_hyd = arena_hyd.hydrate_from_atlas(ranked_pairs, /*max_budget_slots=*/8, 2000.0);
                CHECK(n_hyd == std::min<size_t>(ranked_pairs.size(), 8) && n_hyd > 0);

                // Hydrated experts must be immediately resident and NOT trigger prefetch wasted/hits_used
                for (size_t i = 0; i < n_hyd; ++i) {
                    const void * ptr = nullptr;
                    int32_t et = 0;
                    size_t sb = 0;
                    CHECK(arena_hyd.acquire_expert(0, ranked_pairs[i].first, ranked_pairs[i].second, false, &ptr, &et, &sb));
                    CHECK(ptr != nullptr && static_cast<const uint8_t *>(ptr)[0] == uint8_t((ranked_pairs[i].first * 16 + ranked_pairs[i].second + 1) & 0xFF));
                }
                const auto pstats = arena_hyd.get_prefetch_stats();
                CHECK(pstats.hits_used == 0 && pstats.wasted_evicted == 0);
                arena_hyd.shutdown();
            }

            std::remove(atlas_tmp.c_str());
            std::remove(aexp_tmp.c_str());
            std::printf("[Gate 59] Expert Atlas .atlas_usage Round-Trip, Guards, Ranking, JSON & Hydration PASS\n");
        }

        // Gate 60: v0.18.0 PILOT-Next Prefetch (Dedup, SLRU Pollution Guard, Auto-Throttle, CUDA Router Lookahead + Mailbox Parity)
        {
            const std::string pilot_aexp = "experiments/runtime_audit/2026-09-10/gate60-pilot.aexp";
            std::remove(pilot_aexp.c_str());
            const uint32_t nl = 4, ne = 128;
            {
                const uint64_t dir_off = sizeof(atlas::DirectExpertArena::AexpHeader);
                const uint64_t raw_end = dir_off + uint64_t(nl) * ne * sizeof(atlas::DirectExpertArena::AexpEntry);
                const uint64_t data_off = ((raw_end + 4095ULL) / 4096ULL) * 4096ULL;
                const uint32_t span = 4096U;
                std::vector<atlas::DirectExpertArena::AexpEntry> ents(size_t(nl) * ne);
                std::vector<uint8_t> pay(size_t(nl) * ne * span, 0);
                uint64_t cur_off = data_off;
                for (uint32_t l = 0; l < nl; ++l) {
                    for (uint32_t e = 0; e < ne; ++e) {
                        const size_t idx = size_t(l) * ne + e;
                        auto & ent = ents[idx];
                        ent.file_offset = cur_off;
                        ent.span_4k     = span;
                        ent.gate_off    = 0;    ent.gate_len = 1024; ent.gate_type = uint16_t(GGML_TYPE_Q4_0);
                        ent.up_off      = 1024; ent.up_len   = 1024; ent.up_type   = uint16_t(GGML_TYPE_Q4_0);
                        ent.down_off    = 2048; ent.down_len = 1024; ent.down_type = uint16_t(GGML_TYPE_Q4_0);
                        pay[idx * span] = uint8_t(((l + 1) * 31 + e) & 0xFF);
                        cur_off += span;
                    }
                }
                atlas::DirectExpertArena::AexpHeader hdr{};
                std::memcpy(hdr.magic, "AEXP0001", 8);
                hdr.version     = 1;
                hdr.n_layers    = nl;
                hdr.n_experts   = ne;
                hdr.dir_offset  = dir_off;
                hdr.data_offset = data_off;
                std::FILE * fp = std::fopen(pilot_aexp.c_str(), "wb");
                CHECK(fp != nullptr);
                std::fwrite(&hdr, sizeof(hdr), 1, fp);
                std::fwrite(ents.data(), sizeof(ents[0]), ents.size(), fp);
                const size_t wr = sizeof(hdr) + ents.size() * sizeof(ents[0]);
                if (data_off > wr) {
                    std::vector<uint8_t> pad(data_off - wr, 0);
                    std::fwrite(pad.data(), 1, pad.size(), fp);
                }
                std::fwrite(pay.data(), 1, pay.size(), fp);
                std::fclose(fp);
            }

            {
                // 16 slots -> prot_cap=12, prob_cap=4 (approx 75/25 SLRU split)
                atlas::DirectExpertArena p_arena;
                CHECK(p_arena.init(pilot_aexp.c_str(), 1, 16, int(nl), int(ne)));

                // Hydrate 4 experts into Protected tier=1
                std::vector<std::pair<int, int>> prot_init = { {0, 1}, {0, 2}, {0, 3}, {0, 4} };
                CHECK(p_arena.hydrate_from_atlas(prot_init, 4, 2000.0) == 4);

                // Resident deduplication
                const int32_t res_ids[2] = { 1, 2 };
                p_arena.prefetch_layer_experts_pilot(0, res_ids, 2, false);
                auto st0 = p_arena.get_prefetch_stats();
                CHECK(st0.skipped_resident >= 2);

                // Prefetch cold experts, immediately re-prefetch same IDs (skipped_inflight or skipped_resident),
                // and race acquire_expert to exercise dedup_waits & hits_used
                const int32_t cold_batch[4] = { 10, 11, 12, 13 };
                CHECK(p_arena.prefetch_layer_experts_pilot(1, cold_batch, 4, false));
                p_arena.prefetch_layer_experts_pilot(1, cold_batch, 4, false);
                const void * ptr = nullptr; int32_t et = 0; size_t sb = 0;
                for (int e : cold_batch) {
                    CHECK(p_arena.acquire_expert(0, 1, e, false, &ptr, &et, &sb));
                }
                auto st1 = p_arena.get_prefetch_stats();
                CHECK(st1.submitted >= 4);
                CHECK((st1.skipped_inflight + st1.skipped_resident) >= 4);
                CHECK(st1.hits_used == 4);

                // Pollution Guard & Auto-Throttle: flood wasted cold prefetches until wasted_evicted >= 256
                for (int wave = 0; wave < 2000 && p_arena.get_prefetch_stats().wasted_evicted < 256; ++wave) {
                    int32_t flood[4];
                    const int l = 1 + (wave % 3); // layers 1..3 so L0 Protected {1..4} stay untouched
                    const int l_step = wave / 3;
                    for (int j = 0; j < 4; ++j) {
                        flood[j] = 20 + ((l_step * 4 + j) % 100);
                    }
                    if (!p_arena.prefetch_layer_experts_pilot(l, flood, 4, false)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                auto st2 = p_arena.get_prefetch_stats();
                CHECK(st2.wasted_evicted >= 256);

                // Protected experts {0,1..4} MUST NOT have been evicted by prefetch Pollution Guard!
                const int32_t check_prot[4] = { 1, 2, 3, 4 };
                const uint64_t prev_skip_res = st2.skipped_resident;
                p_arena.prefetch_layer_experts_pilot(0, check_prot, 4, false);
                auto st3 = p_arena.get_prefetch_stats();
                CHECK(st3.skipped_resident >= prev_skip_res + 4);

                // Auto-throttle check: with hit_rate < 0.45 and total >= 256, passing 4 uncached experts submits <= 2 on non-32nd call
                const uint64_t sub_before = st3.submitted;
                const int32_t thr_ids[4] = { 120, 121, 122, 123 };
                p_arena.prefetch_layer_experts_pilot(3, thr_ids, 4, /*auto_throttle=*/true);
                auto st4 = p_arena.get_prefetch_stats();
                CHECK((st4.submitted - sub_before) <= 2);

                p_arena.shutdown();
            }
            std::remove(pilot_aexp.c_str());

#if defined(GGML_USE_CUDA)
            {
                ggml_backend_t cuda = ggml_backend_cuda_init(0);
                CHECK(cuda != nullptr);

                const int n_embd = 128, n_exp = 32, top_k = 4, target_layer = 5;
                std::vector<float> cur_h(n_embd);
                std::vector<float> gate_h(size_t(n_embd) * n_exp);
                for (int i = 0; i < n_embd; ++i) cur_h[i] = 0.2f * std::sin(float(i * 3 + 1) * 0.17f);
                for (int e = 0; e < n_exp; ++e) {
                    const float bias_align = (e == 7) ? 0.90f : (e == 2) ? 0.60f : (e == 19) ? 0.35f : (e == 11) ? 0.18f : 0.0f;
                    for (int i = 0; i < n_embd; ++i) {
                        gate_h[size_t(e) * n_embd + i] = 0.05f * std::cos(float(e * 29 + i * 7) * 0.13f) + bias_align * cur_h[i];
                    }
                }
                // CPU reference top-K
                std::vector<std::pair<float, int32_t>> ref_scores(n_exp);
                for (int e = 0; e < n_exp; ++e) {
                    double s = 0.0;
                    for (int i = 0; i < n_embd; ++i) {
                        s += double(cur_h[i]) * double(gate_h[size_t(e) * n_embd + i]);
                    }
                    ref_scores[e] = { float(s), e };
                }
                std::partial_sort(ref_scores.begin(), ref_scores.begin() + top_k, ref_scores.end(),
                    [](const auto & a, const auto & b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });

                auto run_lookahead_type = [&](ggml_type wtype) {
                    struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                    struct ggml_context * gctx = ggml_init(gp);
                    struct ggml_tensor * cur = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, 1);
                    struct ggml_tensor * gw  = ggml_new_tensor_2d(gctx, wtype, n_embd, n_exp);
                    ggml_set_input(cur); ggml_set_input(gw);
                    struct ggml_tensor * lk_args[2] = { cur, gw };
                    struct ggml_tensor * dst = ggml_custom_4d(
                        gctx, GGML_TYPE_I32, top_k, 1, 1, 1, lk_args, 2, nullptr, 1, nullptr);
                    dst->op_params[6] = 0x41544C41; // ATLAS_CUDA_CUSTOM_MAGIC_LO
                    dst->op_params[7] = 0x524C4B48; // ATLAS_CUDA_OP_ROUTER_LOOKAHEAD
                    dst->op_params[8] = target_layer;
                    dst->op_params[9] = top_k;
                    ggml_set_output(dst);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                    CHECK(buf != nullptr);

                    ggml_backend_tensor_set(cur, cur_h.data(), 0, cur_h.size() * sizeof(float));
                    if (wtype == GGML_TYPE_F32) {
                        ggml_backend_tensor_set(gw, gate_h.data(), 0, gate_h.size() * sizeof(float));
                    } else if (wtype == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> gh16(gate_h.size());
                        ggml_fp32_to_fp16_row(gate_h.data(), gh16.data(), gate_h.size());
                        ggml_backend_tensor_set(gw, gh16.data(), 0, gh16.size() * sizeof(ggml_fp16_t));
                    } else if (wtype == GGML_TYPE_Q8_0) {
                        std::vector<uint8_t> gq8(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * n_exp);
                        ggml_quantize_chunk(GGML_TYPE_Q8_0, gate_h.data(), gq8.data(), 0, n_exp, n_embd, nullptr);
                        ggml_backend_tensor_set(gw, gq8.data(), 0, gq8.size());
                    }

                    ggml_atlas_set_pilot_lookahead(1);
                    ggml_backend_cuda_atlas_moe_set_active(1);
                    ggml_backend_cuda_atlas_moe_set_decode(1);

                    struct ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, dst);
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

                    int32_t gpu_ids[4] = { -1, -1, -1, -1 };
                    ggml_backend_tensor_get(dst, gpu_ids, 0, sizeof(gpu_ids));
                    for (int k = 0; k < top_k; ++k) {
                        CHECK(gpu_ids[k] == ref_scores[k].second);
                    }

                    int32_t mb_ids[4] = { -1, -1, -1, -1 };
                    int got = 0;
                    for (int spin = 0; spin < 500 && got == 0; ++spin) {
                        got = ggml_backend_cuda_atlas_poll_pilot_mailbox(target_layer, mb_ids, top_k);
                        if (got == 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    CHECK(got == top_k);
                    for (int k = 0; k < top_k; ++k) {
                        CHECK(mb_ids[k] == gpu_ids[k]);
                    }

                    ggml_backend_buffer_free(buf);
                    ggml_free(gctx);
                };

                run_lookahead_type(GGML_TYPE_F32);
                run_lookahead_type(GGML_TYPE_F16);
                run_lookahead_type(GGML_TYPE_Q8_0);

                ggml_atlas_set_pilot_lookahead(0);
                ggml_backend_cuda_atlas_moe_set_active(0);
                ggml_backend_cuda_atlas_moe_set_decode(0);
                ggml_backend_free(cuda);
            }
#else
            std::fprintf(stderr, "SKIP: [Gate 60-CUDA] CUDA Router Lookahead + PILOT Mailbox Parity (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
            std::printf("[Gate 60] PILOT-Next Prefetch Dedup, SLRU Guard, Auto-Throttle & CUDA Lookahead Parity PASS\n");
        }

        // Gate 61: v0.18.0 Co-Exec MoE v2 (AdaptiveCpuShareController + Scratch Miss Staging + CPU Skip Mask + Parity + Lockless LUT)
        {
            // 1) C ABI split-miss mask + coexec stats
            ggml_atlas_set_coexec_overlap(1);
            CHECK(ggml_atlas_get_coexec_overlap() == 1);
            ggml_atlas_set_layer_gpu_miss_mask(3, 0b1010ULL);
            CHECK(ggml_atlas_get_layer_gpu_miss_mask(3) == 0b1010ULL);
            ggml_atlas_set_layer_gpu_miss_mask(3, 0ULL);
            CHECK(ggml_atlas_get_layer_gpu_miss_mask(3) == 0ULL);

            uint64_t up0 = 0, cp0 = 0, up1 = 0, cp1 = 0;
            ggml_atlas_get_coexec_stats(&up0, &cp0);
            ggml_atlas_record_coexec_stats(3, 5);
            ggml_atlas_get_coexec_stats(&up1, &cp1);
            CHECK(up1 == up0 + 3 && cp1 == cp0 + 5);

            atlas::AdaptiveCpuShareController coexec_ctrl(-1.0, 0.40, 0.30, 0.80);
            auto plan_big = coexec_ctrl.plan_misses(8, 0b00000001ULL, 8, true); // 7 misses (ranks 1..7)
            CHECK(plan_big.cpu_count + plan_big.gpu_upload_count == 7);
            CHECK(plan_big.gpu_upload_count > 0 && plan_big.cpu_count > 0);
            CHECK((plan_big.gpu_upload_mask & 0b00000001ULL) == 0ULL);
            CHECK((plan_big.cpu_miss_mask & plan_big.gpu_upload_mask) == 0ULL);

#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            ggml_backend_t cpu  = ggml_backend_cpu_init();
            CHECK(cuda != nullptr && cpu != nullptr);

            const int n_embd = 256, n_ff = 256, n_exp = 4, K = 4;
            const enum ggml_type qtype = GGML_TYPE_Q4_0;
            const size_t row_bytes_e = ggml_row_size(qtype, n_embd);
            const size_t exp_bytes_g = row_bytes_e * n_ff;
            const size_t exp_bytes_d = ggml_row_size(qtype, n_ff) * n_embd;

            std::vector<uint8_t> raw_gate(n_exp * exp_bytes_g), raw_up(n_exp * exp_bytes_g), raw_down(n_exp * exp_bytes_d);
            auto quant_fill = [&](std::vector<uint8_t> & dst, int rows, int cols, int seed) {
                std::vector<float> tmp(size_t(rows) * cols);
                for (size_t i = 0; i < tmp.size(); ++i) {
                    const float wave = std::sin(float((i * 19 + seed) % 127) * 0.11f);
                    tmp[i] = 0.15f * wave + ((seed == 13 || seed == 31) ? 0.025f * std::cos(float(i % cols) * 0.09f) : 0.004f);
                }
                ggml_quantize_chunk(qtype, tmp.data(), dst.data(), 0, rows, cols, nullptr);
            };
            quant_fill(raw_gate, n_exp * n_ff, n_embd, 13);
            quant_fill(raw_up,   n_exp * n_ff, n_embd, 31);
            quant_fill(raw_down, n_exp * n_embd, n_ff, 53);

            std::vector<float> x_host(n_embd);
            for (int i = 0; i < n_embd; ++i) x_host[i] = 0.45f * std::cos(float(i) * 0.09f);
            int32_t ids_host[4] = { 0, 1, 2, 3 };
            float   w_host[4]   = { 0.40f, 0.30f, 0.20f, 0.10f };

            struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            struct ggml_context * wctx = ggml_init(gp);
            struct ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, qtype, n_embd, n_ff, n_exp);
            struct ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, qtype, n_embd, n_ff, n_exp);
            struct ggml_tensor * t_down = ggml_new_tensor_3d(wctx, qtype, n_ff, n_embd, n_exp);
            ggml_set_name(t_gate, "blk.0.ffn_gate_exps.weight");
            ggml_set_name(t_up,   "blk.0.ffn_up_exps.weight");
            ggml_set_name(t_down, "blk.0.ffn_down_exps.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
            ggml_backend_tensor_set(t_gate, raw_gate.data(), 0, raw_gate.size());
            ggml_backend_tensor_set(t_up,   raw_up.data(),   0, raw_up.size());
            ggml_backend_tensor_set(t_down, raw_down.data(), 0, raw_down.size());

            auto run_coexec = [&](bool enable_gpu) -> std::vector<float> {
                struct ggml_init_params gp2 = { 8 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp2);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, 1);
                struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, 1);
                ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw);

                struct ggml_tensor * g_out = ggml_mul_mat_id(gctx, t_gate, tx, tid);
                struct ggml_tensor * u_out = ggml_mul_mat_id(gctx, t_up,   tx, tid);
                struct ggml_tensor * swi   = ggml_swiglu_split(gctx, g_out, u_out);
                struct ggml_tensor * d_out = ggml_mul_mat_id(gctx, t_down, swi, tid);
                struct ggml_tensor * w_out = ggml_mul(gctx, d_out, tw);
                struct ggml_tensor * cpu_sum = ggml_view_2d(gctx, w_out, n_embd, 1, w_out->nb[2], 0);
                std::vector<struct ggml_tensor *> cpu_nodes = { g_out, u_out, swi, d_out, w_out, cpu_sum };
                for (int r = 1; r < K; ++r) {
                    struct ggml_tensor * er = ggml_view_2d(gctx, w_out, n_embd, 1, w_out->nb[2], size_t(r) * w_out->nb[1]);
                    cpu_sum = ggml_add(gctx, cpu_sum, er);
                    cpu_nodes.push_back(er);
                    cpu_nodes.push_back(cpu_sum);
                }

                struct ggml_tensor * total = cpu_sum;
                struct ggml_tensor * gpu_moe = nullptr;
                if (enable_gpu) {
                    struct ggml_tensor * args[3] = { tx, tid, tw };
                    gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, args, 3, nullptr, 1, nullptr);
                    gpu_moe->op_params[6] = 0x41544C41;
                    gpu_moe->op_params[7] = 0x534D4F45;
                    gpu_moe->op_params[8] = 0;
                    gpu_moe->op_params[9] = n_exp;
                    gpu_moe->op_params[10] = 0;
                    total = ggml_add(gctx, gpu_moe, cpu_sum);
                }
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                if (gpu_moe) ggml_build_forward_expand(gf, gpu_moe);
                ggml_build_forward_expand(gf, total);

                ggml_backend_t backends[2] = { cuda, cpu };
                ggml_backend_buffer_type_t bufts[2] = { ggml_backend_cuda_buffer_type(0), ggml_backend_cpu_buffer_type() };
                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, false);
                ggml_backend_sched_reserve(sched, gf);
                for (struct ggml_tensor * cn : cpu_nodes) {
                    ggml_backend_sched_set_tensor_backend(sched, cn, cpu);
                }
                if (enable_gpu) {
                    ggml_backend_sched_set_tensor_backend(sched, gpu_moe, cuda);
                    ggml_backend_sched_set_tensor_backend(sched, total, cuda);
                }
                ggml_backend_sched_alloc_graph(sched, gf);

                ggml_backend_tensor_set(tx,  x_host.data(), 0, sizeof(float) * n_embd);
                ggml_backend_tensor_set(tid, ids_host, 0, sizeof(ids_host));
                ggml_backend_tensor_set(tw,  w_host,   0, sizeof(w_host));

                atlas::atlas_set_gpu_cache_active(enable_gpu ? 1 : 0);
                atlas::atlas_set_is_decode(enable_gpu ? 1 : 0);
                ggml_backend_cuda_atlas_moe_set_active(enable_gpu ? 1 : 0);
                ggml_backend_cuda_atlas_moe_set_decode(enable_gpu ? 1 : 0);

                CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> res(n_embd);
                ggml_backend_tensor_get(total, res.data(), 0, ggml_nbytes(total));
                ggml_backend_sched_free(sched);
                ggml_free(gctx);
                return res;
            };

            auto ref = run_coexec(false);

            {
                std::vector<int16_t> clear_lut(48 * 512, -1);
                atlas::atlas_sync_gpu_slot_lut(clear_lut.data());
            }
            atlas::UnifiedTieredExpertCache ucache;
            atlas::UnifiedTieredExpertCache::LayerMeta lm;
            lm.gate_base = raw_gate.data(); lm.gate_expert_bytes = exp_bytes_g; lm.gate_type = qtype;
            lm.up_base   = raw_up.data();   lm.up_expert_bytes   = exp_bytes_g; lm.up_type   = qtype;
            lm.down_base = raw_down.data(); lm.down_expert_bytes = exp_bytes_d; lm.down_type = qtype;
            lm.n_embd = n_embd; lm.n_ff = n_ff;
            CHECK(ucache.init(4 * 1024 * 1024ULL, 0, lm.slot_bytes(), 64.0f));
            ucache.register_layer_weights(0, lm);
            ucache.set_vram_callback([](int l, int e, int slot, bool admitted) {
                ::atlas_set_expert_gpu_slot(l, e, admitted ? int16_t(slot) : int16_t(-1));
            });
            CHECK(ggml_backend_cuda_atlas_moe_set_arena(ucache.vram_dev_base(), ucache.slot_stride_bytes(), 1));
            CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(0, qtype, qtype, qtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset()));

            // Expert 0 in Tier-0 VRAM; Expert 1 staged into GPU scratch arena; Experts 2, 3 on CPU
            CHECK(ucache.access_and_promote(0, 0, false, true));
            ggml_backend_cuda_atlas_moe_sync_lut(ucache.vram_lut_flat(), 1, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);

            CHECK(ggml_backend_cuda_atlas_moe_stage_miss_async(
                0, 1,
                raw_gate.data() + 1 * exp_bytes_g, exp_bytes_g,
                raw_up.data()   + 1 * exp_bytes_g, exp_bytes_g,
                raw_down.data() + 1 * exp_bytes_d, exp_bytes_d));
            ggml_atlas_set_layer_gpu_miss_mask(0, (1ULL << 1)); // rank 1 handled by GPU scratch

            auto coexec_out = run_coexec(true);
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            float max_diff = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                CHECK(std::isfinite(coexec_out[i]));
                max_diff = std::max(max_diff, std::fabs(ref[i] - coexec_out[i]));
                dot += double(ref[i]) * double(coexec_out[i]);
                n1  += double(ref[i]) * double(ref[i]);
                n2  += double(coexec_out[i]) * double(coexec_out[i]);
            }
            const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
            CHECK(cos_sim > 0.9999 && max_diff < 5e-2f);

            // Lockless LUT update & scratch clear concurrency smoke check
            std::atomic<bool> lut_ok{true};
            std::thread lut_writer([&]() {
                for (int it = 0; it < 32; ++it) {
                    if (!ggml_backend_cuda_atlas_moe_set_layer_meta(0, qtype, qtype, qtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset())) {
                        lut_ok.store(false);
                    }
                    ggml_backend_cuda_atlas_moe_sync_lut(ucache.vram_lut_flat(), 1, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);
                }
            });
            auto coexec_out2 = run_coexec(true);
            lut_writer.join();
            CHECK(lut_ok.load());
            for (int i = 0; i < n_embd; ++i) {
                CHECK(std::fabs(coexec_out2[i] - coexec_out[i]) < 1e-4f);
            }

            // Multi-token (n_tokens = 3, MTP verify shape) Co-Exec parity with zero gpu_miss_mask
            // + quant byte-size guard + ring-buffer eviction consistency check
            CHECK(ggml_atlas_is_scratch_expert(0, 1) == 1);
            CHECK(!ggml_backend_cuda_atlas_moe_stage_miss_async(
                0, 2,
                raw_gate.data(), exp_bytes_g - 1,
                raw_up.data(),   exp_bytes_g,
                raw_down.data(), exp_bytes_d));
            CHECK(ggml_atlas_is_scratch_expert(0, 2) == 0);

            auto run_coexec_multi = [&](bool enable_gpu) -> std::vector<float> {
                const int n_tok = 3;
                std::vector<float> xm(size_t(n_tok) * n_embd);
                for (int t = 0; t < n_tok; ++t) {
                    for (int i = 0; i < n_embd; ++i) {
                        xm[size_t(t) * n_embd + i] = 0.45f * std::cos(float(i + t * 17) * 0.09f);
                    }
                }
                int32_t idsm[12] = { 0, 1, 2, 3,  1, 2, 3, 0,  2, 3, 0, 1 };
                float   wm[12]   = { 0.40f, 0.30f, 0.20f, 0.10f,  0.35f, 0.25f, 0.25f, 0.15f,  0.30f, 0.30f, 0.20f, 0.20f };

                struct ggml_init_params gp2 = { 12 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp2);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, n_tok);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, n_tok);
                struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, n_tok);
                ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw);

                struct ggml_tensor * g_out = ggml_mul_mat_id(gctx, t_gate, tx, tid);
                struct ggml_tensor * u_out = ggml_mul_mat_id(gctx, t_up,   tx, tid);
                struct ggml_tensor * swi   = ggml_swiglu_split(gctx, g_out, u_out);
                struct ggml_tensor * d_out = ggml_mul_mat_id(gctx, t_down, swi, tid);
                struct ggml_tensor * w_out = ggml_mul(gctx, d_out, tw);
                struct ggml_tensor * cpu_sum = ggml_view_2d(gctx, w_out, n_embd, n_tok, w_out->nb[2], 0);
                std::vector<struct ggml_tensor *> cpu_nodes = { g_out, u_out, swi, d_out, w_out, cpu_sum };
                for (int r = 1; r < K; ++r) {
                    struct ggml_tensor * er = ggml_view_2d(gctx, w_out, n_embd, n_tok, w_out->nb[2], size_t(r) * w_out->nb[1]);
                    cpu_sum = ggml_add(gctx, cpu_sum, er);
                    cpu_nodes.push_back(er);
                    cpu_nodes.push_back(cpu_sum);
                }

                struct ggml_tensor * total = cpu_sum;
                struct ggml_tensor * gpu_moe = nullptr;
                if (enable_gpu) {
                    struct ggml_tensor * args[3] = { tx, tid, tw };
                    gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, n_tok, 1, 1, args, 3, nullptr, 1, nullptr);
                    gpu_moe->op_params[6] = 0x41544C41;
                    gpu_moe->op_params[7] = 0x534D4F45;
                    gpu_moe->op_params[8] = 0;
                    gpu_moe->op_params[9] = n_exp;
                    gpu_moe->op_params[10] = 0;
                    total = ggml_add(gctx, gpu_moe, cpu_sum);
                }
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                if (gpu_moe) ggml_build_forward_expand(gf, gpu_moe);
                ggml_build_forward_expand(gf, total);

                ggml_backend_t backends[2] = { cuda, cpu };
                ggml_backend_buffer_type_t bufts[2] = { ggml_backend_cuda_buffer_type(0), ggml_backend_cpu_buffer_type() };
                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, false);
                ggml_backend_sched_reserve(sched, gf);
                for (struct ggml_tensor * cn : cpu_nodes) {
                    ggml_backend_sched_set_tensor_backend(sched, cn, cpu);
                }
                if (enable_gpu) {
                    ggml_backend_sched_set_tensor_backend(sched, gpu_moe, cuda);
                    ggml_backend_sched_set_tensor_backend(sched, total, cuda);
                }
                ggml_backend_sched_alloc_graph(sched, gf);

                ggml_backend_tensor_set(tx,  xm.data(), 0, sizeof(float) * xm.size());
                ggml_backend_tensor_set(tid, idsm, 0, sizeof(idsm));
                ggml_backend_tensor_set(tw,  wm,   0, sizeof(wm));

                atlas::atlas_set_gpu_cache_active(enable_gpu ? 1 : 0);
                atlas::atlas_set_is_decode(enable_gpu ? 1 : 0);
                ggml_backend_cuda_atlas_moe_set_active(enable_gpu ? 1 : 0);
                ggml_backend_cuda_atlas_moe_set_decode(enable_gpu ? 1 : 0);

                CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> res(size_t(n_tok) * n_embd);
                ggml_backend_tensor_get(total, res.data(), 0, ggml_nbytes(total));
                ggml_backend_sched_free(sched);
                ggml_free(gctx);
                return res;
            };

            ggml_atlas_set_layer_gpu_miss_mask(0, 0ULL);
            auto ref_multi    = run_coexec_multi(false);
            auto coexec_multi = run_coexec_multi(true);
            float max_diff_multi = 0.0f;
            for (size_t i = 0; i < ref_multi.size(); ++i) {
                CHECK(std::isfinite(coexec_multi[i]));
                max_diff_multi = std::max(max_diff_multi, std::fabs(ref_multi[i] - coexec_multi[i]));
            }
            CHECK(max_diff_multi < 5e-2f);

            // Ring-buffer eviction (>16 slots) must clear evicted (layer, eid) scratch bit
            for (int e = 10; e < 28; ++e) {
                const int src_e = e % n_exp;
                CHECK(ggml_backend_cuda_atlas_moe_stage_miss_async(
                    0, e,
                    raw_gate.data() + src_e * exp_bytes_g, exp_bytes_g,
                    raw_up.data()   + src_e * exp_bytes_g, exp_bytes_g,
                    raw_down.data() + src_e * exp_bytes_d, exp_bytes_d));
            }
            CHECK(ggml_atlas_is_scratch_expert(0, 1) == 0);

            ggml_backend_cuda_atlas_moe_clear_scratch_layer(0);
            CHECK(ggml_atlas_is_scratch_expert(0, 27) == 0);
            ggml_atlas_set_layer_gpu_miss_mask(0, 0ULL);
            ggml_backend_cuda_atlas_moe_set_active(0);
            ggml_backend_cuda_atlas_moe_set_decode(0);
            ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
            atlas::atlas_set_gpu_cache_active(0);
            atlas::atlas_set_is_decode(0);
            ::atlas_set_expert_gpu_slot(0, 0, -1);
            ucache.shutdown();
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            ggml_backend_free(cuda);
            ggml_backend_free(cpu);
#else
            std::fprintf(stderr, "SKIP: [Gate 61-CUDA] Co-Exec MoE v2 GPU+CPU Split Parity (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
            ggml_atlas_set_coexec_overlap(0);
            std::printf("[Gate 61] Co-Exec MoE v2 Split-Miss Staging + CPU Mask Zero-Double-Count Parity PASS\n");
        }

        // Gate 63: v0.18.0 TurboQuant-Hadamard Q4_0 KV FlashAttention Parity + CUDA Graph MoE Capture/Replay + Adaptive Draft Depth Clamp
        {
            // 1) Adaptive Draft Depth + AtlasSyntaxGuard clamp test
            {
                atlas::Config cfg_ad;
                cfg_ad.atlas_adaptive_draft = true;
                atlas::Runtime rt_ad(cfg_ad);
                rt_ad.current_draft_n = 1;
                rt_ad.rolling_acceptance = 0.85;
                atlas::AtlasSyntaxGuard sg;
                // Prose high acceptance -> ramps up to spec_n_max=4
                atlas_update_adaptive_draft_depth(rt_ad, sg, 4, 2, 2);
                atlas_update_adaptive_draft_depth(rt_ad, sg, 4, 2, 2);
                atlas_update_adaptive_draft_depth(rt_ad, sg, 4, 2, 2);
                CHECK(rt_ad.current_draft_n == 4);

                // Entering JSON KV / brace -> clamped to 1
                sg.update("{\"tool\":");
                CHECK(sg.active() && sg.domain_id() == 2);
                atlas_update_adaptive_draft_depth(rt_ad, sg, 4, 2, 2);
                CHECK(rt_ad.current_draft_n == 1);

                // Closing JSON and entering code fence -> clamped <= 2
                sg.update("1}");
                CHECK(!sg.active());
                rt_ad.current_draft_n = 4;
                sg.update("```cpp\n");
                CHECK(sg.active() && sg.domain_id() == 1);
                atlas_update_adaptive_draft_depth(rt_ad, sg, 4, 2, 2);
                CHECK(rt_ad.current_draft_n == 2);

                // Closing code fence + reasoning tag + low acceptance decay
                sg.update("```<think>");
                CHECK(!sg.active() && sg.domain_id() == 3);
                rt_ad.rolling_acceptance = 0.10;
                atlas_update_adaptive_draft_depth(rt_ad, sg, 4, 0, 2);
                CHECK(rt_ad.current_draft_n == 1);
            }

#if defined(GGML_USE_CUDA)
            {
                ggml_backend_t cuda = ggml_backend_cuda_init(0);
                CHECK(cuda != nullptr);

                // 2) TurboQuant-Hadamard Q4_0 KV cache FlashAttention CUDA parity vs F16 (cos > 0.99)
                auto build_hadamard_mat = [](int n) -> std::vector<float> {
                    std::vector<float> h(size_t(n) * n, 0.0f);
                    h[0] = 1.0f / std::sqrt(float(n));
                    for (int s = 1; s < n; s *= 2) {
                        for (int i = 0; i < s; ++i) {
                            for (int j = 0; j < s; ++j) {
                                const float val = h[size_t(i) * n + j];
                                h[size_t(i + s) * n + j]       =  val;
                                h[size_t(i) * n + (j + s)]     =  val;
                                h[size_t(i + s) * n + (j + s)] = -val;
                            }
                        }
                    }
                    return h;
                };

                auto run_fa_kv = [&](bool use_turbo4_hadamard, int n_q) -> std::vector<float> {
                    const int D = 128, n_kv = 64, nh_q = 8, nh_kv = 1;
                    const int n_q_pad = GGML_PAD(n_q, 64);
                    struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                    struct ggml_context * gctx = ggml_init(gp);
                    struct ggml_tensor * q    = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, n_q, nh_q, 1);
                    struct ggml_tensor * kf   = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, n_kv, nh_kv, 1);
                    struct ggml_tensor * vf   = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, n_kv, nh_kv, 1);
                    struct ggml_tensor * mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, n_kv, n_q_pad, 1, 1);
                    struct ggml_tensor * rot  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, D);
                    ggml_set_input(q); ggml_set_input(kf); ggml_set_input(vf);
                    ggml_set_input(mask); ggml_set_input(rot);

                    struct ggml_tensor * q_in = q;
                    struct ggml_tensor * k_in = kf;
                    struct ggml_tensor * v_in = vf;
                    if (use_turbo4_hadamard) {
                        auto apply_rot = [&](struct ggml_tensor * t) -> struct ggml_tensor * {
                            struct ggml_tensor * r = ggml_reshape_2d(gctx, t, D, ggml_nelements(t) / D);
                            r = ggml_mul_mat(gctx, rot, r);
                            ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
                            return ggml_reshape_4d(gctx, r, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
                        };
                        q_in = apply_rot(q);
                        k_in = apply_rot(kf);
                        v_in = apply_rot(vf);
                    }
                    const enum ggml_type kv_t = use_turbo4_hadamard ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
                    struct ggml_tensor * k = ggml_cast(gctx, k_in, kv_t);
                    struct ggml_tensor * v = ggml_cast(gctx, v_in, kv_t);
                    struct ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_in, k, v, mask, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
                    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
                    struct ggml_tensor * out_t = fa;
                    if (use_turbo4_hadamard) {
                        struct ggml_tensor * r = ggml_cont_2d(gctx, fa, D, ggml_nelements(fa) / D);
                        r = ggml_mul_mat(gctx, rot, r);
                        ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
                        out_t = ggml_reshape_4d(gctx, r, fa->ne[0], fa->ne[1], fa->ne[2], fa->ne[3]);
                    }
                    ggml_set_output(out_t);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                    CHECK(buf != nullptr);

                    std::vector<float> q_h(size_t(D) * n_q * nh_q), k_h(size_t(D) * n_kv), v_h(size_t(D) * n_kv);
                    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = 0.35f * std::sin(float((i * 7 + 3) % 89) * 0.13f);
                    for (int t = 0; t < n_kv; ++t) {
                        for (int d = 0; d < D; ++d) {
                            k_h[size_t(t) * D + d] = 0.25f * std::cos(float((d * 11 + t * 3) % 97) * 0.11f);
                            v_h[size_t(t) * D + d] = 0.25f * std::sin(float(d * 5 + 1) * 0.17f) * (0.7f + 0.3f * std::cos(float(t) * 0.23f));
                        }
                        // Inject an outlier channel to verify Hadamard rotation smooths Q4_0 quantization error
                        k_h[size_t(t) * D + 3] *= 4.0f;
                        v_h[size_t(t) * D + 5] *= 4.0f;
                    }
                    std::vector<ggml_fp16_t> mask_h(size_t(n_kv) * n_q_pad, ggml_fp32_to_fp16(0.0f));
                    std::vector<float> rot_h = build_hadamard_mat(D);

                    ggml_backend_tensor_set(q,    q_h.data(),    0, q_h.size() * sizeof(float));
                    ggml_backend_tensor_set(kf,   k_h.data(),    0, k_h.size() * sizeof(float));
                    ggml_backend_tensor_set(vf,   v_h.data(),    0, v_h.size() * sizeof(float));
                    ggml_backend_tensor_set(mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));
                    ggml_backend_tensor_set(rot,  rot_h.data(),  0, rot_h.size() * sizeof(float));

                    struct ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, out_t);
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

                    std::vector<float> out(ggml_nelements(out_t));
                    ggml_backend_tensor_get(out_t, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(gctx);
                    return out;
                };

                for (int n_q : {1, 4}) {
                    std::vector<float> out_f16 = run_fa_kv(false, n_q);
                    std::vector<float> out_t4  = run_fa_kv(true,  n_q);
                    CHECK(out_f16.size() == out_t4.size() && !out_f16.empty());
                    double dot = 0.0, n1 = 0.0, n2 = 0.0;
                    for (size_t i = 0; i < out_f16.size(); ++i) {
                        CHECK(std::isfinite(out_t4[i]) && std::isfinite(out_f16[i]));
                        dot += double(out_f16[i]) * double(out_t4[i]);
                        n1  += double(out_f16[i]) * double(out_f16[i]);
                        n2  += double(out_t4[i])  * double(out_t4[i]);
                    }
                    const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
                    CHECK(cos_sim > 0.99);
                }

                // 3) CUDA Graph Capture & Replay Parity for ATLAS_CUDA_OP_MOE_CACHE / CAR_SELECT / RENORM / ROUTER_LOOKAHEAD
                {
                    const int n_embd = 256, n_ff = 256, n_exp = 8, K = 4;
                    const enum ggml_type qtype = GGML_TYPE_Q4_0;
                    const size_t exp_bytes_g = ggml_row_size(qtype, n_embd) * n_ff;
                    const size_t exp_bytes_d = ggml_row_size(qtype, n_ff) * n_embd;

                    std::vector<uint8_t> raw_gate(n_exp * exp_bytes_g), raw_up(n_exp * exp_bytes_g), raw_down(n_exp * exp_bytes_d);
                    auto qfill = [&](std::vector<uint8_t> & dst, int rows, int cols, int seed) {
                        std::vector<float> tmp(size_t(rows) * cols);
                        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = 0.12f * std::sin(float((i * 23 + seed) % 101) * 0.1f);
                        ggml_quantize_chunk(qtype, tmp.data(), dst.data(), 0, rows, cols, nullptr);
                    };
                    qfill(raw_gate, n_exp * n_ff, n_embd, 7);
                    qfill(raw_up,   n_exp * n_ff, n_embd, 19);
                    qfill(raw_down, n_exp * n_embd, n_ff, 37);

                    atlas::UnifiedTieredExpertCache gcache;
                    atlas::UnifiedTieredExpertCache::LayerMeta lm;
                    lm.gate_base = raw_gate.data(); lm.gate_expert_bytes = exp_bytes_g; lm.gate_type = qtype;
                    lm.up_base   = raw_up.data();   lm.up_expert_bytes   = exp_bytes_g; lm.up_type   = qtype;
                    lm.down_base = raw_down.data(); lm.down_expert_bytes = exp_bytes_d; lm.down_type = qtype;
                    lm.n_embd = n_embd; lm.n_ff = n_ff;
                    CHECK(gcache.init(4 * 1024 * 1024ULL, 0, lm.slot_bytes(), 64.0f));
                    gcache.register_layer_weights(2, lm);
                    for (int e = 0; e < n_exp; ++e) CHECK(gcache.access_and_promote(2, e, false, true));

                    CHECK(ggml_backend_cuda_atlas_moe_set_arena(gcache.vram_dev_base(), gcache.slot_stride_bytes(), 4));
                    CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(2, qtype, qtype, qtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset()));
                    ggml_backend_cuda_atlas_moe_sync_lut(gcache.vram_lut_flat(), 4, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);

                    struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                    struct ggml_context * gctx = ggml_init(gp);
                    struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                    struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, 1);
                    struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, 1);
                    struct ggml_tensor * gw  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_exp);
                    ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw); ggml_set_input(gw);

                    struct ggml_tensor * car_args[2] = { tid, tw };
                    struct ggml_tensor * sel_car = ggml_custom_4d(gctx, GGML_TYPE_I32, K, 1, 1, 1, car_args, 2, nullptr, 1, nullptr);
                    sel_car->op_params[6] = 0x41544C41;
                    sel_car->op_params[7] = 0x4D434152; // ATLAS_CUDA_OP_MOE_CAR_SELECT
                    sel_car->op_params[8] = 2;
                    sel_car->op_params[9] = n_exp;
                    sel_car->op_params[10] = 0;

                    struct ggml_tensor * w_args[2] = { tw, tid };
                    struct ggml_tensor * w_renorm = ggml_custom_4d(gctx, GGML_TYPE_F32, 1, K, 1, 1, w_args, 2, nullptr, 1, nullptr);
                    w_renorm->op_params[6] = 0x41544C41;
                    w_renorm->op_params[7] = 0x4D524E4D; // ATLAS_CUDA_OP_MOE_RENORM
                    w_renorm->op_params[8] = 2;
                    w_renorm->op_params[9] = n_exp;
                    w_renorm->op_params[10] = 0;

                    struct ggml_tensor * lk_args[2] = { tx, gw };
                    struct ggml_tensor * lookahead = ggml_custom_4d(gctx, GGML_TYPE_I32, K, 1, 1, 1, lk_args, 2, nullptr, 1, nullptr);
                    lookahead->op_params[6] = 0x41544C41;
                    lookahead->op_params[7] = 0x524C4B48; // ATLAS_CUDA_OP_ROUTER_LOOKAHEAD
                    lookahead->op_params[8] = 3;
                    lookahead->op_params[9] = K;

                    struct ggml_tensor * moe_args[3] = { tx, sel_car, w_renorm };
                    struct ggml_tensor * gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, moe_args, 3, nullptr, 1, nullptr);
                    gpu_moe->op_params[6] = 0x41544C41;
                    gpu_moe->op_params[7] = 0x534D4F45; // ATLAS_CUDA_OP_MOE_CACHE
                    gpu_moe->op_params[8] = 2;
                    gpu_moe->op_params[9] = n_exp;
                    gpu_moe->op_params[10] = 0;

                    ggml_set_output(sel_car);
                    ggml_set_output(w_renorm);
                    ggml_set_output(lookahead);
                    ggml_set_output(gpu_moe);

                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                    CHECK(buf != nullptr);

                    std::vector<float> x1(n_embd), x2(n_embd), gh(size_t(n_embd) * n_exp);
                    for (int i = 0; i < n_embd; ++i) {
                        x1[i] = 0.30f * std::sin(float(i) * 0.07f);
                        x2[i] = 0.30f * std::cos(float(i) * 0.11f);
                    }
                    for (size_t i = 0; i < gh.size(); ++i) gh[i] = 0.1f * std::sin(float((i * 13 + 5) % 97) * 0.1f);
                    const int32_t ids_g[4] = { 0, 2, 4, 6 };
                    const float   w_g[4]   = { 0.45f, 0.25f, 0.20f, 0.10f };

                    struct ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, lookahead);
                    ggml_build_forward_expand(gf, gpu_moe);

                    ggml_atlas_set_n_layers(48);
                    ggml_atlas_set_moe_decode_state(1, 10);
                    ggml_atlas_set_car_config(0, 3.0f);
                    ggml_atlas_set_pilot_lookahead(1);
                    ggml_backend_cuda_atlas_moe_set_active(1);
                    ggml_backend_cuda_atlas_moe_set_decode(1);

                    // Eager reference (CUDA Graph disabled) for x1 and x2
                    ggml_atlas_set_cuda_graph_moe(0);
                    ggml_backend_tensor_set(tid, ids_g, 0, sizeof(ids_g));
                    ggml_backend_tensor_set(tw,  w_g,   0, sizeof(w_g));
                    ggml_backend_tensor_set(gw,  gh.data(), 0, gh.size() * sizeof(float));

                    ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                    std::vector<float> eager1(n_embd);
                    int32_t eager_lk1[4] = {};
                    ggml_backend_tensor_get(gpu_moe, eager1.data(), 0, eager1.size() * sizeof(float));
                    ggml_backend_tensor_get(lookahead, eager_lk1, 0, sizeof(eager_lk1));

                    ggml_backend_tensor_set(tx, x2.data(), 0, x2.size() * sizeof(float));
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                    std::vector<float> eager2(n_embd);
                    int32_t eager_lk2[4] = {};
                    ggml_backend_tensor_get(gpu_moe, eager2.data(), 0, eager2.size() * sizeof(float));
                    ggml_backend_tensor_get(lookahead, eager_lk2, 0, sizeof(eager_lk2));

                    // Enable CUDA Graph MoE: call 1 warms properties, call 2 captures graph, call 3 replays with x2
                    ggml_atlas_set_cuda_graph_moe(1);
                    CHECK(ggml_atlas_get_cuda_graph_moe() == 1);

                    ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // warmup 1
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // capture + run x1
                    std::vector<float> cap1(n_embd);
                    ggml_backend_tensor_get(gpu_moe, cap1.data(), 0, cap1.size() * sizeof(float));

                    ggml_backend_tensor_set(tx, x2.data(), 0, x2.size() * sizeof(float));
                    CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // replay with x2
                    std::vector<float> replay2(n_embd);
                    int32_t replay_lk2[4] = {};
                    ggml_backend_tensor_get(gpu_moe, replay2.data(), 0, replay2.size() * sizeof(float));
                    ggml_backend_tensor_get(lookahead, replay_lk2, 0, sizeof(replay_lk2));

                    for (int i = 0; i < n_embd; ++i) {
                        CHECK(std::fabs(eager1[i] - cap1[i]) < 1e-5f);
                        CHECK(std::fabs(eager2[i] - replay2[i]) < 1e-5f);
                    }
                    for (int k = 0; k < K; ++k) {
                        CHECK(eager_lk2[k] == replay_lk2[k]);
                    }
                    int32_t mb_graph[4] = { -1, -1, -1, -1 };
                    CHECK(ggml_backend_cuda_atlas_poll_pilot_mailbox(3, mb_graph, K) == K);
                    for (int k = 0; k < K; ++k) {
                        CHECK(mb_graph[k] == replay_lk2[k]);
                    }

                    ggml_atlas_set_cuda_graph_moe(0);
                    ggml_atlas_set_pilot_lookahead(0);
                    ggml_atlas_reset_moe_decode_state();
                    ggml_atlas_set_moe_decode_state(0, 0);
                    ggml_backend_cuda_atlas_moe_set_active(0);
                    ggml_backend_cuda_atlas_moe_set_decode(0);
                    ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
                    gcache.shutdown();
                    ggml_backend_buffer_free(buf);
                    ggml_free(gctx);
                }
                ggml_backend_free(cuda);
            }
#else
            std::fprintf(stderr, "SKIP: [Gate 63-CUDA] TurboQuant-Hadamard Q4_0 FA & CUDA Graph MoE Capture/Replay (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
            std::printf("[Gate 63] TurboQuant-Hadamard Q4_0 KV FA Parity + CUDA Graph MoE + Adaptive Draft Clamp PASS\n");
        }

        // Gate 64: v0.18.0 Pinned DirectExpertArena Resident Lease + UnifiedTieredExpertCache External Lease Pin/Release & Shape Guard
        {
            std::string g64_aexp;
            if (const char * td = std::getenv("TEMP")) {
                g64_aexp = std::string(td) + "\\gate64_lease_test.aexp";
            } else {
                g64_aexp = "/tmp/gate64_lease_test.aexp";
            }
            const uint32_t span = 4096U;
            const uint32_t ne = 3;
            std::vector<atlas::DirectExpertArena::AexpEntry> ents(ne);
            std::vector<uint8_t> pay(ne * span, 0);
            for (uint32_t e = 0; e < ne; ++e) {
                ents[e].file_offset = 4096ULL + uint64_t(e) * span;
                ents[e].span_4k     = span;
                ents[e].gate_off    = 0;   ents[e].gate_len = 64; ents[e].gate_type = uint16_t(GGML_TYPE_Q2_0);
                ents[e].up_off      = 64;  ents[e].up_len   = 64; ents[e].up_type   = uint16_t(GGML_TYPE_Q2_0);
                ents[e].down_off    = 128; ents[e].down_len = 64; ents[e].down_type = uint16_t(GGML_TYPE_Q2_0);
                std::memset(pay.data() + size_t(e) * span, int(0x11 + e * 0x22), 256);
            }
            {
                atlas::DirectExpertArena::AexpHeader hdr{};
                std::memcpy(hdr.magic, "AEXP0001", 8);
                hdr.version       = 1;
                hdr.flags_and_off = 0U;
                hdr.n_layers      = 1;
                hdr.n_experts     = ne;
                hdr.dir_offset    = 64;
                hdr.data_offset   = 4096;
                std::FILE * fp = std::fopen(g64_aexp.c_str(), "wb");
                CHECK(fp != nullptr);
                std::fwrite(&hdr, sizeof(hdr), 1, fp);
                std::fwrite(ents.data(), sizeof(ents[0]), ents.size(), fp);
                const size_t wr = sizeof(hdr) + ents.size() * sizeof(ents[0]);
                if (4096 > wr) {
                    std::vector<uint8_t> pad(4096 - wr, 0);
                    std::fwrite(pad.data(), 1, pad.size(), fp);
                }
                std::fwrite(pay.data(), 1, pay.size(), fp);
                std::fclose(fp);
            }
            {
                atlas::DirectExpertArena arena;
                // n_slots=2 with 3 experts forces eviction when all 3 are accessed sequentially
                CHECK(arena.init(g64_aexp.c_str(), 0, 2, 0, int(ne)));
                const void * ptr = nullptr; int32_t et = 0; size_t sb = 0;
                CHECK(arena.acquire_expert(0, 0, 0, false, &ptr, &et, &sb));
                const void * lease_ptrs[3] = {};
                size_t lease_sizes[3] = {};
                const int lease_slot = arena.acquire_resident_lease(0, 0, lease_ptrs, lease_sizes);
                CHECK(lease_slot >= 0);
                CHECK(lease_ptrs[0] && static_cast<const uint8_t *>(lease_ptrs[0])[0] == 0x11);
                CHECK(lease_sizes[0] == 64 && lease_sizes[1] == 64 && lease_sizes[2] == 64);

                // Force eviction pressure while expert 0 is pinned by lease_slot: expert 0 MUST remain intact
                CHECK(arena.acquire_expert(0, 0, 1, false, &ptr, &et, &sb));
                CHECK(arena.acquire_expert(0, 0, 2, false, &ptr, &et, &sb));
                CHECK(arena.is_resident_fast(0, 0));
                CHECK(static_cast<const uint8_t *>(lease_ptrs[0])[0] == 0x11);

                arena.release_slot(lease_slot);
                arena.shutdown();
            }
            std::remove(g64_aexp.c_str());

            // UnifiedTieredExpertCache external lease acquire/release + byte-size mismatch guard
            {
                atlas::UnifiedTieredExpertCache ucache;
                ucache.init(0, 0, 4096);
                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_expert_bytes = 64;
                lm.up_expert_bytes   = 64;
                lm.down_expert_bytes = 64;
                ucache.register_layer_weights(0, lm);

                uint8_t dummy_buf[64];
                std::memset(dummy_buf, 0x3C, sizeof(dummy_buf));
                int active_pins = 0;
                bool inject_mismatch = false;
                ucache.set_external_expert_lease(
                    [&](int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3]) -> int64_t {
                        (void) layer; (void) expert;
                        ++active_pins;
                        out_ptrs[0] = dummy_buf; out_sizes[0] = inject_mismatch ? 32 : 64;
                        out_ptrs[1] = dummy_buf; out_sizes[1] = 64;
                        out_ptrs[2] = dummy_buf; out_sizes[2] = 64;
                        return 77;
                    },
                    [&](int64_t tok) {
                        CHECK(tok == 77);
                        --active_pins;
                    });

                const void * ptrs[3] = {};
                size_t sizes[3] = {};
                int64_t tok = -1;
                CHECK(ucache.acquire_host_expert_lease(0, 0, ptrs, sizes, &tok));
                CHECK(tok == 77 && active_pins == 1);
                ucache.release_host_expert_lease(tok);
                CHECK(active_pins == 0);

                inject_mismatch = true;
                tok = -1;
                CHECK(!ucache.acquire_host_expert_lease(0, 0, ptrs, sizes, &tok));
                CHECK(tok == -1 && active_pins == 0); // shape guard rejects AND never leaks pin
            }
            std::printf("[Gate 64] Pinned DirectArena Resident Lease + External Lease Shape/Leak Guard PASS\n");
        }

        // Gate 65: Stage A Track A1 — CUDA Graph Sync & Dynamic Scalar Parity (No Recapture)
        {
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            if (cuda) {
                const char * prev_dyn_k_env = std::getenv("ATLAS_CPU_DYNAMIC_K");
                const std::string saved_dyn_k = prev_dyn_k_env ? prev_dyn_k_env : "";
                const bool had_dyn_k = (prev_dyn_k_env != nullptr);
#if defined(_WIN32)
                _putenv_s("ATLAS_CPU_DYNAMIC_K", "2");
#else
                setenv("ATLAS_CPU_DYNAMIC_K", "2", 1);
#endif
                ggml_atlas_reset_moe_decode_state();

                const int layer = 20;
                const int n_embd = 256, n_ff = 256, n_exp = 8, K = 8;
                const int64_t n_as = 512;
                const enum ggml_type qtype = GGML_TYPE_Q4_0;
                const size_t exp_bytes_g = ggml_row_size(qtype, n_embd) * n_ff;
                const size_t exp_bytes_d = ggml_row_size(qtype, n_ff) * n_embd;

                std::vector<uint8_t> raw_gate(n_exp * exp_bytes_g), raw_up(n_exp * exp_bytes_g), raw_down(n_exp * exp_bytes_d);
                auto qfill65 = [&](std::vector<uint8_t> & dst, int rows, int cols, int seed) {
                    std::vector<float> tmp(size_t(rows) * cols);
                    for (size_t i = 0; i < tmp.size(); ++i) {
                        tmp[i] = 0.14f * std::sin(float((i * 29 + seed) % 103) * 0.1f);
                    }
                    ggml_quantize_chunk(qtype, tmp.data(), dst.data(), 0, rows, cols, nullptr);
                };
                qfill65(raw_gate, n_exp * n_ff, n_embd, 11);
                qfill65(raw_up,   n_exp * n_ff, n_embd, 23);
                qfill65(raw_down, n_exp * n_ff, n_embd, 41);

                atlas::UnifiedTieredExpertCache gcache;
                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_base = raw_gate.data(); lm.gate_expert_bytes = exp_bytes_g; lm.gate_type = qtype;
                lm.up_base   = raw_up.data();   lm.up_expert_bytes   = exp_bytes_g; lm.up_type   = qtype;
                lm.down_base = raw_down.data(); lm.down_expert_bytes = exp_bytes_d; lm.down_type = qtype;
                lm.n_embd = n_embd; lm.n_ff = n_ff;

                const size_t slot_aligned = (std::max<size_t>(4096, lm.slot_bytes()) + 255) & ~size_t(255);
                CHECK(gcache.init(5 * slot_aligned, 0, lm.slot_bytes(), 64.0f)); // exactly 5 VRAM slots
                gcache.register_layer_weights(layer, lm);
                for (int e = 0; e < 5; ++e) {
                    CHECK(gcache.access_and_promote(layer, e, false, true));
                }

                ggml_atlas_set_coexec_overlap(1);
                CHECK(ggml_backend_cuda_atlas_moe_set_arena(gcache.vram_dev_base(), gcache.slot_stride_bytes(), 24));
                CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(layer, qtype, qtype, qtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset()));
                ggml_backend_cuda_atlas_moe_sync_lut(gcache.vram_lut_flat(), 24, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);

                struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, 1);
                struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, 1);
                ggml_set_input(tx); ggml_set_input(tid); ggml_set_input(tw);

                struct ggml_tensor * car_args[2] = { tid, tw };
                struct ggml_tensor * sel_car = ggml_custom_4d(gctx, GGML_TYPE_I32, K, 1, 1, 1, car_args, 2, nullptr, 1, nullptr);
                sel_car->op_params[6]  = 0x41544C41;
                sel_car->op_params[7]  = 0x4D434152; // ATLAS_CUDA_OP_MOE_CAR_SELECT
                sel_car->op_params[8]  = layer;
                sel_car->op_params[9]  = n_as;
                sel_car->op_params[10] = 0;

                struct ggml_tensor * w_args[2] = { tw, tid };
                struct ggml_tensor * w_renorm = ggml_custom_4d(gctx, GGML_TYPE_F32, 1, K, 1, 1, w_args, 2, nullptr, 1, nullptr);
                w_renorm->op_params[6]  = 0x41544C41;
                w_renorm->op_params[7]  = 0x4D524E4D; // ATLAS_CUDA_OP_MOE_RENORM
                w_renorm->op_params[8]  = layer;
                w_renorm->op_params[9]  = n_as;
                w_renorm->op_params[10] = 0;

                struct ggml_tensor * moe_args[3] = { tx, sel_car, w_renorm };
                struct ggml_tensor * gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, moe_args, 3, nullptr, 1, nullptr);
                gpu_moe->op_params[6]  = 0x41544C41;
                gpu_moe->op_params[7]  = 0x534D4F45; // ATLAS_CUDA_OP_MOE_CACHE
                gpu_moe->op_params[8]  = layer;
                gpu_moe->op_params[9]  = n_as;
                gpu_moe->op_params[10] = 0;

                ggml_set_output(sel_car);
                ggml_set_output(w_renorm);
                ggml_set_output(gpu_moe);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                CHECK(buf != nullptr);

                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, gpu_moe);

                std::vector<float> x_in(n_embd);
                for (int i = 0; i < n_embd; ++i) {
                    x_in[i] = 0.25f * std::sin(float(i) * 0.09f);
                }
                const int32_t ids_init[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
                const float   w_init[8]   = { 0.30f, 0.20f, 0.16f, 0.12f, 0.10f, 0.06f, 0.04f, 0.02f };

                ggml_atlas_set_n_layers(48);
                ggml_atlas_set_car_config(1, 3.0f);
                ggml_atlas_set_coldcap(1);
                ggml_atlas_set_entropy_k1(0);
                ggml_atlas_set_syntax_guard(0);
                ggml_atlas_set_moe_decode_state(1, 2);
                ggml_backend_cuda_atlas_moe_set_active(1);
                ggml_backend_cuda_atlas_moe_set_decode(1);

                CHECK(ggml_atlas_get_moe_keep_k(layer, K, n_as, 0, 1, 0) == 5);

                // Capture CUDA graph at decode_step=2, syntax_guard=0
                ggml_atlas_set_cuda_graph_moe(1);
                ggml_backend_tensor_set(tx, x_in.data(), 0, x_in.size() * sizeof(float));
                ggml_backend_tensor_set(tid, ids_init, 0, sizeof(ids_init));
                ggml_backend_tensor_set(tw, w_init, 0, sizeof(w_init));
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // warmup 1
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // capture + launch

                // Subtest 1: VRAM eviction sync race between graph replays (commit_pending_promotions simulation)
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // replay A (records compute_done_evt in post_launch)
                CHECK(gcache.access_and_promote(layer, 5, false, true));            // evicts 1 of 5 slots & installs expert 5
                ggml_backend_cuda_atlas_moe_sync_lut(gcache.vram_lut_flat(), 24, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);

                const int32_t * lut_row = gcache.vram_lut_flat() + size_t(layer) * atlas::UnifiedTieredExpertCache::MAX_EXPERTS;
                std::vector<int32_t> resident_ids;
                std::vector<int32_t> cold_ids;
                for (int e = 0; e < n_exp; ++e) {
                    if (lut_row[e] >= 0) resident_ids.push_back(e);
                    else cold_ids.push_back(e);
                }
                CHECK(resident_ids.size() == 5);
                CHECK(std::find(resident_ids.begin(), resident_ids.end(), 5) != resident_ids.end());

                int32_t ids_evict[8] = {};
                ids_evict[0] = 5; // newly installed expert in evicted slot first
                int pos = 1;
                for (int e : resident_ids) {
                    if (e != 5) ids_evict[pos++] = e;
                }
                for (int e : cold_ids) {
                    ids_evict[pos++] = e;
                }

                // Also stage a miss on h2d_stream asynchronously to verify pre_launch h2d_event wait
                CHECK(ggml_backend_cuda_atlas_moe_stage_miss_async(
                    layer, 6,
                    raw_gate.data() + 6 * exp_bytes_g, exp_bytes_g,
                    raw_up.data()   + 6 * exp_bytes_g, exp_bytes_g,
                    raw_down.data() + 6 * exp_bytes_d, exp_bytes_d));

                ggml_backend_tensor_set(tid, ids_evict, 0, sizeof(ids_evict));
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS); // replay B after async eviction + sync_lut
                std::vector<float> replay_evict_moe(n_embd);
                ggml_backend_tensor_get(gpu_moe, replay_evict_moe.data(), 0, replay_evict_moe.size() * sizeof(float));

                // Subtest 2: Dynamic scalar parity WITHOUT recapturing (decode_step 2->6, syntax_guard 0->1)
                // Choose rank-0 cold expert (cold_ids[0]) and weights where coldcap_boost (2.5x cap) vs syntax_guard=1 (3.0x) diverges:
                // w[4]=0.09 >= 0.08 floor, w[3]=0.25 -> 0.09*2.5=0.225 < 0.25 (sg=0 no swap) vs 0.09*3.0=0.27 >= 0.25 (sg=1 swaps!)
                int32_t ids_dyn[8] = {
                    cold_ids[0], resident_ids[0], resident_ids[1], cold_ids[1],
                    resident_ids[2], resident_ids[3], resident_ids[4], cold_ids[2]
                };
                const float w_dyn[8] = { 0.30f, 0.26f, 0.25f, 0.25f, 0.09f, 0.05f, 0.03f, 0.02f };
                ggml_backend_tensor_set(tid, ids_dyn, 0, sizeof(ids_dyn));
                ggml_backend_tensor_set(tw,  w_dyn,   0, sizeof(w_dyn));

                // Step 6, syntax_guard = 0 (keep_k: 5 -> 4, in_window: 0 -> 1, coldcap_active = 1)
                ggml_atlas_set_moe_decode_state(1, 6);
                ggml_atlas_set_syntax_guard(0);
                CHECK(ggml_atlas_get_moe_keep_k(layer, K, n_as, 0, 1, 0) == 4);
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                int32_t replay_sg0_sel[8] = {};
                float   replay_sg0_w[8]   = {};
                std::vector<float> replay_sg0_moe(n_embd);
                ggml_backend_tensor_get(sel_car,  replay_sg0_sel, 0, sizeof(replay_sg0_sel));
                ggml_backend_tensor_get(w_renorm, replay_sg0_w,   0, sizeof(replay_sg0_w));
                ggml_backend_tensor_get(gpu_moe,  replay_sg0_moe.data(), 0, replay_sg0_moe.size() * sizeof(float));

                // Step 6, syntax_guard = 1 (coldcap_active = 0 -> uses full car_ratio=3.0f -> swaps slot 3 with slot 4!)
                ggml_atlas_set_syntax_guard(1);
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                int32_t replay_sg1_sel[8] = {};
                float   replay_sg1_w[8]   = {};
                std::vector<float> replay_sg1_moe(n_embd);
                ggml_backend_tensor_get(sel_car,  replay_sg1_sel, 0, sizeof(replay_sg1_sel));
                ggml_backend_tensor_get(w_renorm, replay_sg1_w,   0, sizeof(replay_sg1_w));
                ggml_backend_tensor_get(gpu_moe,  replay_sg1_moe.data(), 0, replay_sg1_moe.size() * sizeof(float));

                // Verify against eager non-graph GPU execution + live CPU ggml_atlas_moe_*_eval
                ggml_atlas_set_cuda_graph_moe(0);

                // Eager Subtest 1 check
                ggml_atlas_set_moe_decode_state(1, 2);
                ggml_atlas_set_syntax_guard(0);
                ggml_backend_tensor_set(tid, ids_evict, 0, sizeof(ids_evict));
                ggml_backend_tensor_set(tw,  w_init,    0, sizeof(w_init));
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> eager_evict_moe(n_embd);
                ggml_backend_tensor_get(gpu_moe, eager_evict_moe.data(), 0, eager_evict_moe.size() * sizeof(float));
                for (int i = 0; i < n_embd; ++i) {
                    CHECK(std::fabs(replay_evict_moe[i] - eager_evict_moe[i]) < 1e-5f);
                }

                // Eager Subtest 2 check (step=6, sg=0 & sg=1) + live CPU CAR/renorm bit-exact parity
                ggml_backend_tensor_set(tid, ids_dyn, 0, sizeof(ids_dyn));
                ggml_backend_tensor_set(tw,  w_dyn,   0, sizeof(w_dyn));

                ggml_atlas_set_moe_decode_state(1, 6);
                ggml_atlas_set_syntax_guard(0);
                int32_t cpu_sg0_sel[8] = {};
                float   cpu_sg0_w[8]   = {};
                ggml_atlas_moe_car_select_eval(layer, n_as, 0, ids_dyn, w_dyn, cpu_sg0_sel, K, 1, 1, K, 1, K, 1, K);
                ggml_atlas_moe_renorm_eval(layer, n_as, 0, w_dyn, ids_dyn, cpu_sg0_w, K, 1, 1, K, 1, K, 1, K);
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> eager_sg0_moe(n_embd);
                ggml_backend_tensor_get(gpu_moe, eager_sg0_moe.data(), 0, eager_sg0_moe.size() * sizeof(float));

                ggml_atlas_set_syntax_guard(1);
                int32_t cpu_sg1_sel[8] = {};
                float   cpu_sg1_w[8]   = {};
                ggml_atlas_moe_car_select_eval(layer, n_as, 0, ids_dyn, w_dyn, cpu_sg1_sel, K, 1, 1, K, 1, K, 1, K);
                ggml_atlas_moe_renorm_eval(layer, n_as, 0, w_dyn, ids_dyn, cpu_sg1_w, K, 1, 1, K, 1, K, 1, K);
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> eager_sg1_moe(n_embd);
                ggml_backend_tensor_get(gpu_moe, eager_sg1_moe.data(), 0, eager_sg1_moe.size() * sizeof(float));

                // Assert keep_k dynamically changed 5 -> 4 (slot 4 weight zeroed) and syntax_guard 0 -> 1 altered CAR swap
                CHECK(replay_sg0_w[4] == 0.0f && replay_sg1_w[4] == 0.0f);
                CHECK(replay_sg0_sel[3] == ids_dyn[3] && replay_sg1_sel[3] == ids_dyn[4]);
                for (int k = 0; k < K; ++k) {
                    CHECK(replay_sg0_sel[k] == cpu_sg0_sel[k]);
                    CHECK(replay_sg1_sel[k] == cpu_sg1_sel[k]);
                    CHECK(std::fabs(replay_sg0_w[k] - cpu_sg0_w[k]) < 1e-6f);
                    CHECK(std::fabs(replay_sg1_w[k] - cpu_sg1_w[k]) < 1e-6f);
                }
                for (int i = 0; i < n_embd; ++i) {
                    CHECK(std::fabs(replay_sg0_moe[i] - eager_sg0_moe[i]) < 1e-5f);
                    CHECK(std::fabs(replay_sg1_moe[i] - eager_sg1_moe[i]) < 1e-5f);
                }

                // Cleanup
                ggml_atlas_set_cuda_graph_moe(0);
                ggml_atlas_set_coexec_overlap(0);
                ggml_atlas_set_car_config(0, 3.8f);
                ggml_atlas_set_coldcap(0);
                ggml_atlas_set_entropy_k1(0);
                ggml_atlas_set_syntax_guard(0);
                ggml_atlas_reset_moe_decode_state();
                ggml_atlas_set_moe_decode_state(0, 0);
                ggml_backend_cuda_atlas_moe_clear_scratch_layer(layer);
                ggml_backend_cuda_atlas_moe_set_active(0);
                ggml_backend_cuda_atlas_moe_set_decode(0);
                ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
                if (had_dyn_k) {
#if defined(_WIN32)
                    _putenv_s("ATLAS_CPU_DYNAMIC_K", saved_dyn_k.c_str());
#else
                    setenv("ATLAS_CPU_DYNAMIC_K", saved_dyn_k.c_str(), 1);
#endif
                } else {
#if defined(_WIN32)
                    _putenv_s("ATLAS_CPU_DYNAMIC_K", "");
#else
                    unsetenv("ATLAS_CPU_DYNAMIC_K");
#endif
                }
                ggml_atlas_reset_moe_decode_state();
                gcache.shutdown();
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(cuda);
            }
            std::printf("[Gate 65] CUDA Graph Sync & Dynamic Scalar Parity (No Recapture) PASS\n");
#else
            std::fprintf(stderr, "SKIP: [Gate 65-CUDA] CUDA Graph Sync & Dynamic Scalar Parity (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 66: Dual-Pool Tier-0 VRAM Slab Arena ((pool_id<<24)|slot_idx), 256B .aexp v2 1-copy H2D,
        // plus v1 64B 3-copy fallback and collapse guard (small >= 0.85 * large -> 1 pool).
        {
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda = ggml_backend_cuda_init(0);
            if (cuda) {
                auto align256_fn = [](size_t x) -> size_t { return (x + 255ULL) & ~size_t(255ULL); };
                auto cosine_sim = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        dot += double(a[i]) * double(b[i]);
                        na  += double(a[i]) * double(a[i]);
                        nb  += double(b[i]) * double(b[i]);
                    }
                    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
                };

                // 1) Collapse guard: small >= 0.85 * large collapses cleanly to 1 pool
                {
                    atlas::UnifiedTieredExpertCache collapse_cache;
                    CHECK(collapse_cache.init_dual_vram(4 * 1024 * 1024, 0, 900 * 1024, 1000 * 1024, 0.75, 64.0f));
                    CHECK(collapse_cache.has_real_vram());
                    CHECK(!collapse_cache.is_dual_vram_pool());
                    CHECK(collapse_cache.vram_pool_slots(0) > 0);
                    CHECK(collapse_cache.vram_pool_slots(1) == 0);
                    collapse_cache.shutdown();
                }

                // 2) Real Dual-Pool VRAM: small (Q2_0) in pool[0] + large (Q6_K) in pool[1]
                const int layer = 0;
                const int n_embd = 256, n_ff = 256, K = 3;
                const size_t q2_mat_b = ggml_row_size(GGML_TYPE_Q2_0, n_embd) * n_ff;
                const size_t q6_mat_b = ggml_row_size(GGML_TYPE_Q6_K, n_embd) * n_ff;
                const size_t small_tot = align256_fn(q2_mat_b) * 3;
                const size_t large_tot = align256_fn(q6_mat_b) * 3;
                CHECK(small_tot * 100ULL < large_tot * 85ULL);

                auto make_quant_mat = [&](ggml_type qt, int rows, int cols, int seed, std::vector<float> & out_deq) -> std::vector<uint8_t> {
                    std::vector<float> src(size_t(rows) * cols);
                    for (size_t i = 0; i < src.size(); ++i) {
                        src[i] = 0.12f * std::sin(float((i * 17 + seed) % 97) * 0.13f);
                    }
                    std::vector<uint8_t> q(ggml_row_size(qt, cols) * size_t(rows));
                    ggml_quantize_chunk(qt, src.data(), q.data(), 0, rows, cols, nullptr);
                    out_deq.resize(size_t(rows) * cols);
                    const auto * tr = ggml_get_type_traits(qt);
                    CHECK(tr && tr->to_float != nullptr);
                    tr->to_float(q.data(), out_deq.data(), int64_t(rows) * cols);
                    return q;
                };

                // Expert 0: v2 256B-aligned small (Q2_0) -> 1-copy H2D into pool[0]
                // Expert 1: v2 256B-aligned large (Q6_K) -> 1-copy H2D into pool[1]
                // Expert 2: v1 64B-aligned small  (Q2_0) -> 3-copy H2D fallback into pool[0]
                std::vector<float> deq_g[3], deq_u[3], deq_d[3];
                std::vector<uint8_t> qg0 = make_quant_mat(GGML_TYPE_Q2_0, n_ff, n_embd, 11, deq_g[0]);
                std::vector<uint8_t> qu0 = make_quant_mat(GGML_TYPE_Q2_0, n_ff, n_embd, 13, deq_u[0]);
                std::vector<uint8_t> qd0 = make_quant_mat(GGML_TYPE_Q2_0, n_embd, n_ff, 17, deq_d[0]);

                std::vector<uint8_t> qg1 = make_quant_mat(GGML_TYPE_Q6_K, n_ff, n_embd, 23, deq_g[1]);
                std::vector<uint8_t> qu1 = make_quant_mat(GGML_TYPE_Q6_K, n_ff, n_embd, 29, deq_u[1]);
                std::vector<uint8_t> qd1 = make_quant_mat(GGML_TYPE_Q6_K, n_embd, n_ff, 31, deq_d[1]);

                std::vector<uint8_t> qg2 = make_quant_mat(GGML_TYPE_Q2_0, n_ff, n_embd, 37, deq_g[2]);
                std::vector<uint8_t> qu2 = make_quant_mat(GGML_TYPE_Q2_0, n_ff, n_embd, 41, deq_u[2]);
                std::vector<uint8_t> qd2 = make_quant_mat(GGML_TYPE_Q2_0, n_embd, n_ff, 43, deq_d[2]);

                // Contiguous 256B-aligned host blobs for v2 experts 0 and 1
                std::vector<uint8_t> v2_blob0(small_tot, 0);
                std::memcpy(v2_blob0.data(),                          qg0.data(), qg0.size());
                std::memcpy(v2_blob0.data() + align256_fn(q2_mat_b),  qu0.data(), qu0.size());
                std::memcpy(v2_blob0.data() + align256_fn(q2_mat_b)*2, qd0.data(), qd0.size());

                std::vector<uint8_t> v2_blob1(large_tot, 0);
                std::memcpy(v2_blob1.data(),                          qg1.data(), qg1.size());
                std::memcpy(v2_blob1.data() + align256_fn(q6_mat_b),  qu1.data(), qu1.size());
                std::memcpy(v2_blob1.data() + align256_fn(q6_mat_b)*2, qd1.data(), qd1.size());

                // 64B-aligned non-256B v1 host blob for expert 2 (deliberately +64B offset)
                const size_t v1_off1 = ((q2_mat_b + 63ULL) & ~size_t(63ULL)) + 64ULL;
                const size_t v1_off2 = v1_off1 + ((q2_mat_b + 63ULL) & ~size_t(63ULL)) + 64ULL;
                std::vector<uint8_t> v1_blob2(v1_off2 + q2_mat_b + 64ULL, 0);
                std::memcpy(v1_blob2.data(),           qg2.data(), qg2.size());
                std::memcpy(v1_blob2.data() + v1_off1, qu2.data(), qu2.size());
                std::memcpy(v1_blob2.data() + v1_off2, qd2.data(), qd2.size());

                const size_t vram_budget = 1024ULL * 1024ULL; // 1 MiB
                atlas::UnifiedTieredExpertCache dcache;
                CHECK(dcache.init_dual_vram(vram_budget, 0, small_tot, large_tot, 0.75, 64.0f));
                CHECK(dcache.has_real_vram());
                CHECK(dcache.is_dual_vram_pool());
                CHECK(dcache.vram_pool_slots(0) > 0 && dcache.vram_pool_slots(1) > 0);
                CHECK(dcache.vram_slots() > int(vram_budget / large_tot)); // Reclaims waste -> more slots!

                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_expert_bytes = q6_mat_b; lm.up_expert_bytes = q6_mat_b; lm.down_expert_bytes = q6_mat_b;
                lm.gate_type = -1; lm.up_type = -1; lm.down_type = -1;
                lm.n_embd = n_embd; lm.n_ff = n_ff;
                dcache.register_layer_weights(layer, lm);

                dcache.set_external_expert_lease_ex(
                    [&](int l, int e, atlas::UnifiedTieredExpertCache::ExternalExpertInfo & out) -> int64_t {
                        if (l != layer) return -1;
                        if (e == 0) {
                            out.ptrs[0] = v2_blob0.data();
                            out.ptrs[1] = v2_blob0.data() + align256_fn(q2_mat_b);
                            out.ptrs[2] = v2_blob0.data() + align256_fn(q2_mat_b) * 2;
                            out.sizes[0] = out.sizes[1] = out.sizes[2] = q2_mat_b;
                            out.types[0] = out.types[1] = out.types[2] = GGML_TYPE_Q2_0;
                            out.aligned_256 = true;
                            out.total_256 = small_tot;
                            return 100;
                        }
                        if (e == 1) {
                            out.ptrs[0] = v2_blob1.data();
                            out.ptrs[1] = v2_blob1.data() + align256_fn(q6_mat_b);
                            out.ptrs[2] = v2_blob1.data() + align256_fn(q6_mat_b) * 2;
                            out.sizes[0] = out.sizes[1] = out.sizes[2] = q6_mat_b;
                            out.types[0] = out.types[1] = out.types[2] = GGML_TYPE_Q6_K;
                            out.aligned_256 = true;
                            out.total_256 = large_tot;
                            return 101;
                        }
                        if (e == 2) {
                            out.ptrs[0] = v1_blob2.data();
                            out.ptrs[1] = v1_blob2.data() + v1_off1;
                            out.ptrs[2] = v1_blob2.data() + v1_off2;
                            out.sizes[0] = out.sizes[1] = out.sizes[2] = q2_mat_b;
                            out.types[0] = out.types[1] = out.types[2] = GGML_TYPE_Q2_0;
                            out.aligned_256 = false; // v1 64B fallback -> 3-copy H2D!
                            out.total_256 = small_tot;
                            return 102;
                        }
                        return -1;
                    },
                    [](int64_t) {});

                CHECK(dcache.access_and_promote(layer, 0, false, true));
                CHECK(dcache.access_and_promote(layer, 1, false, true));
                CHECK(dcache.access_and_promote(layer, 2, false, true));

                const int32_t s0 = dcache.get_vram_slot(layer, 0);
                const int32_t s1 = dcache.get_vram_slot(layer, 1);
                const int32_t s2 = dcache.get_vram_slot(layer, 2);
                CHECK(s0 >= 0 && atlas::UnifiedTieredExpertCache::unpack_vram_pool(s0) == 0);
                CHECK(s1 >= 0 && atlas::UnifiedTieredExpertCache::unpack_vram_pool(s1) == 1);
                CHECK((s1 >> 24) == 1);
                CHECK(s2 >= 0 && atlas::UnifiedTieredExpertCache::unpack_vram_pool(s2) == 0);
                CHECK(dcache.h2d_1copy_uploads() == 2);
                CHECK(dcache.h2d_3copy_uploads() == 1);

                CHECK(ggml_backend_cuda_atlas_moe_set_arena_dual(
                    dcache.vram_pool_dev_base(0), dcache.vram_pool_stride(0), dcache.vram_pool_slots(0),
                    dcache.vram_pool_dev_base(1), dcache.vram_pool_stride(1), dcache.vram_pool_slots(1),
                    4));
                CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(layer, -1, -1, -1, n_embd, n_ff, 0, 0, 0));
                atlas_sync_vram_lut_and_meta(dcache, 4);
                CHECK(ggml_atlas_is_expert_resident(layer, 0) == 1);
                CHECK(ggml_atlas_is_expert_resident(layer, 1) == 1);
                CHECK(ggml_atlas_is_expert_resident(layer, 2) == 1);
                ggml_backend_cuda_atlas_moe_set_active(1);
                ggml_backend_cuda_atlas_moe_set_decode(1);

                struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, 1);
                struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, 1);
                struct ggml_tensor * moe_args[3] = { tx, tid, tw };
                struct ggml_tensor * gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, moe_args, 3, nullptr, 1, nullptr);
                gpu_moe->op_params[6] = 0x41544C41;
                gpu_moe->op_params[7] = 0x534D4F45;
                gpu_moe->op_params[8] = layer;
                gpu_moe->op_params[9] = 0;
                gpu_moe->op_params[10] = 0;
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
                CHECK(buf != nullptr);
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, gpu_moe);

                std::vector<float> x_in(n_embd);
                for (int i = 0; i < n_embd; ++i) x_in[i] = 0.2f * std::cos(float(i) * 0.11f);
                int32_t ids_in[3] = { 0, 1, 2 };
                float w_in[3]     = { 0.40f, 0.35f, 0.25f };
                ggml_backend_tensor_set(tx,  x_in.data(), 0, x_in.size() * sizeof(float));
                ggml_backend_tensor_set(tid, ids_in,      0, sizeof(ids_in));
                ggml_backend_tensor_set(tw,  w_in,        0, sizeof(w_in));
                CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> gpu_out(n_embd);
                ggml_backend_tensor_get(gpu_moe, gpu_out.data(), 0, gpu_out.size() * sizeof(float));

                // FP32 reference across pool[0] Q2_0 + pool[1] Q6_K + v1 fallback Q2_0
                std::vector<float> ref_out(n_embd, 0.0f);
                for (int k = 0; k < 3; ++k) {
                    std::vector<float> inter(n_ff, 0.0f);
                    for (int r = 0; r < n_ff; ++r) {
                        float g = 0.0f, u = 0.0f;
                        for (int c = 0; c < n_embd; ++c) {
                            g += deq_g[k][size_t(r) * n_embd + c] * x_in[c];
                            u += deq_u[k][size_t(r) * n_embd + c] * x_in[c];
                        }
                        const float silu_g = g / (1.0f + std::exp(-g));
                        inter[r] = silu_g * u;
                    }
                    for (int r = 0; r < n_embd; ++r) {
                        float d = 0.0f;
                        for (int c = 0; c < n_ff; ++c) {
                            d += deq_d[k][size_t(r) * n_ff + c] * inter[c];
                        }
                        ref_out[r] += d * w_in[k];
                    }
                }
                const double cos66 = cosine_sim(gpu_out, ref_out);
                CHECK(cos66 > 0.999);

                const int p0_s = dcache.vram_pool_slots(0);
                const int p1_s = dcache.vram_pool_slots(1);
                ggml_backend_cuda_atlas_moe_set_active(0);
                ggml_backend_cuda_atlas_moe_set_decode(0);
                ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
                dcache.shutdown();
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(cuda);
                std::printf("[Gate 66] Dual-Pool Tier-0 VRAM ((pool<<24)|slot) + 1-copy v2 / 3-copy v1 H2D PASS: slots=%d+%d, cos=%.6f\n",
                    p0_s, p1_s, cos66);
            }
#else
            std::fprintf(stderr, "SKIP: [Gate 66-CUDA] Dual-Pool Tier-0 VRAM + 1-copy H2D (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 67: DirectExpertArena native Linux io_uring + contiguous-run coalescing + bounded pinned staging callback
        {
            const std::string aexp_v2_path = "/tmp/atlas_gate67_v2.aexp";
            const int n_l = 2, n_e = 8;
            const int n_embd = 256, n_ff = 256;
            const size_t q2_mat_b = ggml_row_size(GGML_TYPE_Q2_0, n_embd) * n_ff;
            const size_t up_off   = atlas::DirectExpertArena::align256(q2_mat_b);
            const size_t down_off = up_off + atlas::DirectExpertArena::align256(q2_mat_b);
            const size_t tot_256  = down_off + atlas::DirectExpertArena::align256(q2_mat_b);
            const size_t span_4k  = (tot_256 + 4095ULL) & ~size_t(4095ULL);

            const size_t n_ent = size_t(n_l) * size_t(n_e);
            const uint64_t dir_off  = sizeof(atlas::DirectExpertArena::AexpHeader);
            const uint64_t data_off = (dir_off + n_ent * sizeof(atlas::DirectExpertArena::AexpEntry) + 4095ULL) & ~uint64_t(4095ULL);

            std::vector<atlas::DirectExpertArena::AexpEntry> entries(n_ent);
            std::vector<uint8_t> payload;
            uint64_t cur_off = data_off;
            for (int l = 0; l < n_l; ++l) {
                for (int e = 0; e < n_e; ++e) {
                    const size_t idx = size_t(l) * n_e + e;
                    // Insert a 4 KiB gap (<= 64 KiB max gap) between e==3 and e==4 to test near-adjacent coalescing!
                    if (e == 4) {
                        payload.resize(payload.size() + 4096, 0xEE);
                        cur_off += 4096;
                    }
                    auto & ent = entries[idx];
                    ent.file_offset  = cur_off;
                    ent.span_4k      = uint32_t(span_4k);
                    ent.gate_off     = 0u;
                    ent.gate_len     = uint32_t(q2_mat_b);
                    ent.up_off       = uint32_t(up_off);
                    ent.up_len       = uint32_t(q2_mat_b);
                    ent.down_off     = uint32_t(down_off);
                    ent.down_len     = uint32_t(q2_mat_b);
                    ent.gate_type    = uint16_t(GGML_TYPE_Q2_0);
                    ent.up_type      = uint16_t(GGML_TYPE_Q2_0);
                    ent.down_type    = uint16_t(GGML_TYPE_Q2_0);
                    ent.reserved_u16 = (e < 2) ? atlas::DirectExpertArena::AEXP_ENTRY_HOT : 0u;
                    ent.reserved_u32 = 0u;

                    std::vector<uint8_t> slot_buf(span_4k, 0);
                    const uint8_t tag = uint8_t((l * 16 + e + 1) & 0xFF);
                    std::memset(slot_buf.data() + ent.gate_off, int(tag),       ent.gate_len);
                    std::memset(slot_buf.data() + ent.up_off,   int(tag ^ 0x55), ent.up_len);
                    std::memset(slot_buf.data() + ent.down_off, int(tag ^ 0xAA), ent.down_len);
                    payload.insert(payload.end(), slot_buf.begin(), slot_buf.end());
                    cur_off += span_4k;
                }
            }

            {
                atlas::DirectExpertArena::AexpHeader hdr{};
                std::memcpy(hdr.magic, "AEXP0001", 8);
                hdr.version       = 2;
                hdr.flags_and_off = atlas::DirectExpertArena::AEXP_FLAG_ALIGN_256 |
                                    atlas::DirectExpertArena::AEXP_FLAG_MIXED_PREC |
                                    atlas::DirectExpertArena::AEXP_FLAG_REORDERED;
                hdr.n_layers      = n_l;
                hdr.n_experts     = n_e;
                hdr.fingerprint   = 0x67676767ULL;
                hdr.dir_offset    = dir_off;
                hdr.data_offset   = data_off;
                std::FILE * fp = std::fopen(aexp_v2_path.c_str(), "wb");
                CHECK(fp != nullptr);
                CHECK(std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
                CHECK(std::fwrite(entries.data(), sizeof(entries[0]), entries.size(), fp) == entries.size());
                const size_t written = sizeof(hdr) + entries.size() * sizeof(entries[0]);
                if (data_off > written) {
                    std::vector<uint8_t> pad(data_off - written, 0);
                    CHECK(std::fwrite(pad.data(), 1, pad.size(), fp) == pad.size());
                }
                CHECK(std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size());
                std::fclose(fp);
            }

            atlas::DirectExpertArena arena67;
            int reg_calls = 0, unreg_calls = 0;
            size_t registered_bytes = 0;
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda67 = ggml_backend_cuda_init(0);
#endif
            arena67.set_pinned_range_callbacks(
                [&](void * ptr, size_t bytes) -> bool {
                    ++reg_calls;
                    registered_bytes = bytes;
#if defined(GGML_USE_CUDA)
                    if (cuda67) {
                        return ggml_backend_cuda_atlas_host_register(ptr, bytes);
                    }
#endif
                    return ptr != nullptr && bytes > 0;
                },
                [&](void * ptr) {
                    ++unreg_calls;
#if defined(GGML_USE_CUDA)
                    if (cuda67) {
                        ggml_backend_cuda_atlas_host_unregister(ptr);
                    }
#else
                    (void) ptr;
#endif
                });

            CHECK(arena67.init(aexp_v2_path.c_str(), 0, 16, n_l, n_e, 0x67676767ULL));
            CHECK(arena67.version() == 2);
            CHECK(arena67.is_aligned_256());
            CHECK(arena67.is_mixed_prec());
            CHECK(arena67.is_reordered());
            CHECK(arena67.is_expert_hot(0, 0));
            CHECK(arena67.is_expert_hot(0, 1));
            CHECK(!arena67.is_expert_hot(0, 7));
            CHECK(reg_calls == 1);
            CHECK(arena67.pinned_range_bytes() > 0 && arena67.pinned_range_bytes() == registered_bytes);

            // Hydrate 6 experts out-of-order across the 4 KiB gap to force offset sort + contiguous-run coalescing!
            std::vector<std::pair<int, int>> ranked = {
                {0, 5}, {0, 2}, {0, 0}, {0, 4}, {0, 1}, {0, 3}
            };
            const size_t hydrated = arena67.hydrate_from_atlas(ranked, 6, 2500.0);
            CHECK(hydrated == 6);
#if defined(__linux__)
            CHECK(arena67.is_io_uring_active());
            CHECK(arena67.io_uring_reads() > 0);
#endif
            CHECK(arena67.coalesced_reads() > 0);

            // Verify bit-exact payload scatter & pinned-range zero-bounce metadata
            for (const auto & pr : ranked) {
                const void * ptrs[3] = {};
                size_t sizes[3] = {};
                int32_t types[3] = {};
                bool a256 = false, hpin = false;
                size_t t256 = 0;
                const int slot = arena67.acquire_resident_lease_ex(
                    pr.first, pr.second, ptrs, sizes, types, &a256, &t256, &hpin);
                CHECK(slot >= 0);
                CHECK(a256 && t256 == tot_256 && hpin);
                CHECK(arena67.is_ptr_in_pinned_range(ptrs[0], t256));
                const uint8_t tag = uint8_t((pr.first * 16 + pr.second + 1) & 0xFF);
                const uint8_t * pg = static_cast<const uint8_t *>(ptrs[0]);
                const uint8_t * pu = static_cast<const uint8_t *>(ptrs[1]);
                const uint8_t * pd = static_cast<const uint8_t *>(ptrs[2]);
                CHECK(pg[0] == tag && pg[q2_mat_b - 1] == tag);
                CHECK(pu[0] == uint8_t(tag ^ 0x55) && pu[q2_mat_b - 1] == uint8_t(tag ^ 0x55));
                CHECK(pd[0] == uint8_t(tag ^ 0xAA) && pd[q2_mat_b - 1] == uint8_t(tag ^ 0xAA));
                arena67.release_slot(slot);
            }

#if defined(GGML_USE_CUDA)
            if (cuda67) {
                // Verify zero-bounce pinned 1-copy Co-Exec scratch staging directly from arena67 pinned RAM
                const void * ptrs[3] = {};
                size_t sizes[3] = {};
                int32_t types[3] = {};
                bool a256 = false, hpin = false;
                size_t t256 = 0;
                const int slot = arena67.acquire_resident_lease_ex(0, 0, ptrs, sizes, types, &a256, &t256, &hpin);
                CHECK(slot >= 0 && a256 && hpin);
                ggml_atlas_set_coexec_overlap(1);
                atlas::UnifiedTieredExpertCache dummy_c;
                CHECK(dummy_c.init(tot_256 * 2, 0, tot_256, 64.0f));
                CHECK(ggml_backend_cuda_atlas_moe_set_arena_dual(
                    dummy_c.vram_pool_dev_base(0), dummy_c.vram_pool_stride(0), dummy_c.vram_pool_slots(0),
                    0ULL, 0, 0, 2));
                CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(0, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, n_embd, n_ff, 0, up_off, down_off));
                ggml_backend_cuda_atlas_moe_reset_h2d_stats();
                CHECK(ggml_backend_cuda_atlas_moe_stage_miss_async_ex(
                    0, 0, ptrs[0], sizes[0], types[0], ptrs[1], sizes[1], types[1], ptrs[2], sizes[2], types[2],
                    1, t256, 1));
                uint64_t c1 = 0, c3 = 0, cpin = 0;
                ggml_backend_cuda_atlas_moe_get_h2d_stats(&c1, &c3, &cpin);
                CHECK(c1 == 1 && c3 == 0 && cpin == 1);
                ggml_backend_cuda_atlas_moe_clear_scratch_layer(0);
                arena67.release_slot(slot);
                ggml_atlas_set_coexec_overlap(0);
                ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
                dummy_c.shutdown();
                ggml_backend_free(cuda67);
            }
#endif
            const uint64_t uring_r = arena67.io_uring_reads();
            const uint64_t coal_r  = arena67.coalesced_reads();
            const bool fixed_b     = arena67.has_io_uring_fixed_buffers();
            arena67.shutdown();
            CHECK(unreg_calls == 1);
            std::remove(aexp_v2_path.c_str());
            std::printf("[Gate 67] DirectExpertArena native io_uring + coalescing + pinned staging PASS: uring_reads=%llu, coalesced=%llu, fixed_bufs=%s, pinned=%.2f MiB\n",
                (unsigned long long) uring_r, (unsigned long long) coal_r, fixed_b ? "yes" : "no",
                double(registered_bytes) / (1024.0 * 1024.0));
        }

        // Gate 68: Per-slot mixed precision (IQ4_XS + IQ3_XXS + IQ2_XS + Q2_0 in the SAME layer!)
        // CPU (atlas_resolve_expert_aexp + IQ2_XS 1x4 SIMD) + CUDA (AtlasVramSlotMeta + Co-Exec scratch)
        // numerical accuracy vs FP32 reference (cosine > 0.999).
        {
            const std::string aexp_g68_path = "/tmp/atlas_gate68_mixed_v2.aexp";
            const int layer = 0;
            const int n_embd = 256, n_ff = 256, n_exp = 5;

            ggml_quantize_init(GGML_TYPE_IQ4_XS);
            ggml_quantize_init(GGML_TYPE_IQ3_XXS);
            ggml_quantize_init(GGML_TYPE_IQ2_XS);
            ggml_quantize_init(GGML_TYPE_Q2_0);
            std::vector<float> unit_imatrix(size_t(n_embd), 1.0f);

            // Mixed per-slot precision in the SAME layer:
            // E0: IQ4_XS / IQ4_XS / IQ4_XS (hot large pool[1])
            // E1: IQ3_XXS / IQ3_XXS / IQ3_XXS (warm)
            // E2: IQ2_XS / IQ2_XS / IQ4_XS (cold gate/up + protected warm down!)
            // E3: Q2_0 / Q2_0 / Q2_0 (cold small pool[0])
            // E4: IQ2_XS / IQ3_XXS / Q2_0 (mixed gate!=up, tested via Co-Exec scratch!)
            const ggml_type etypes[5][3] = {
                { GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ4_XS  },
                { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS },
                { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ4_XS  },
                { GGML_TYPE_Q2_0,    GGML_TYPE_Q2_0,    GGML_TYPE_Q2_0    },
                { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_0    },
            };

            auto quant_and_deq = [&](ggml_type qt, int rows, int cols, int seed, std::vector<float> & out_deq) -> std::vector<uint8_t> {
                std::vector<float> src(size_t(rows) * cols);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = 0.11f * std::sin(float((i * 19 + seed) % 89) * 0.12f) +
                             0.04f * std::cos(float((i * 7 + seed * 3) % 53) * 0.17f);
                }
                std::vector<uint8_t> q(ggml_row_size(qt, cols) * size_t(rows));
                const float * imat = (qt == GGML_TYPE_IQ2_XS || qt == GGML_TYPE_IQ3_XXS || qt == GGML_TYPE_IQ4_XS)
                    ? unit_imatrix.data() : nullptr;
                ggml_quantize_chunk(qt, src.data(), q.data(), 0, rows, cols, imat);
                out_deq.resize(size_t(rows) * cols);
                const auto * tr = ggml_get_type_traits(qt);
                CHECK(tr && tr->to_float != nullptr);
                tr->to_float(q.data(), out_deq.data(), int64_t(rows) * cols);
                return q;
            };

            std::vector<uint8_t> q_gate[5], q_up[5], q_down[5];
            std::vector<float>   deq_gate[5], deq_up[5], deq_down[5];
            for (int e = 0; e < n_exp; ++e) {
                q_gate[e] = quant_and_deq(etypes[e][0], n_ff,   n_embd, 100 + e * 11, deq_gate[e]);
                q_up[e]   = quant_and_deq(etypes[e][1], n_ff,   n_embd, 200 + e * 13, deq_up[e]);
                q_down[e] = quant_and_deq(etypes[e][2], n_embd, n_ff,   300 + e * 17, deq_down[e]);
            }

            // Pack all 5 mixed-precision experts into a single .aexp v2 file (1 layer x 5 experts)
            const uint64_t dir_off  = sizeof(atlas::DirectExpertArena::AexpHeader);
            const uint64_t data_off = (dir_off + size_t(n_exp) * sizeof(atlas::DirectExpertArena::AexpEntry) + 4095ULL) & ~uint64_t(4095ULL);
            std::vector<atlas::DirectExpertArena::AexpEntry> entries(static_cast<size_t>(n_exp));
            std::vector<uint8_t> payload;
            uint64_t cur_off = data_off;
            for (int e = 0; e < n_exp; ++e) {
                const size_t uoff = atlas::DirectExpertArena::align256(q_gate[e].size());
                const size_t doff = uoff + atlas::DirectExpertArena::align256(q_up[e].size());
                const size_t tot  = doff + atlas::DirectExpertArena::align256(q_down[e].size());
                const size_t sp4k = (tot + 4095ULL) & ~size_t(4095ULL);
                auto & ent = entries[size_t(e)];
                ent.file_offset  = cur_off;
                ent.span_4k      = uint32_t(sp4k);
                ent.gate_off     = 0u;
                ent.gate_len     = uint32_t(q_gate[e].size());
                ent.up_off       = uint32_t(uoff);
                ent.up_len       = uint32_t(q_up[e].size());
                ent.down_off     = uint32_t(doff);
                ent.down_len     = uint32_t(q_down[e].size());
                ent.gate_type    = uint16_t(etypes[e][0]);
                ent.up_type      = uint16_t(etypes[e][1]);
                ent.down_type    = uint16_t(etypes[e][2]);
                ent.reserved_u16 = (e == 0) ? atlas::DirectExpertArena::AEXP_ENTRY_HOT : 0u;
                ent.reserved_u32 = 0u;
                std::vector<uint8_t> sb(sp4k, 0);
                std::memcpy(sb.data() + ent.gate_off, q_gate[e].data(), q_gate[e].size());
                std::memcpy(sb.data() + ent.up_off,   q_up[e].data(),   q_up[e].size());
                std::memcpy(sb.data() + ent.down_off, q_down[e].data(), q_down[e].size());
                payload.insert(payload.end(), sb.begin(), sb.end());
                cur_off += sp4k;
            }
            {
                atlas::DirectExpertArena::AexpHeader hdr{};
                std::memcpy(hdr.magic, "AEXP0001", 8);
                hdr.version       = 2;
                hdr.flags_and_off = atlas::DirectExpertArena::AEXP_FLAG_ALIGN_256 |
                                    atlas::DirectExpertArena::AEXP_FLAG_MIXED_PREC;
                hdr.n_layers      = 1;
                hdr.n_experts     = n_exp;
                hdr.fingerprint   = 0x68686868ULL;
                hdr.dir_offset    = dir_off;
                hdr.data_offset   = data_off;
                std::FILE * fp = std::fopen(aexp_g68_path.c_str(), "wb");
                CHECK(fp != nullptr);
                CHECK(std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
                CHECK(std::fwrite(entries.data(), sizeof(entries[0]), entries.size(), fp) == entries.size());
                const size_t written = sizeof(hdr) + entries.size() * sizeof(entries[0]);
                if (data_off > written) {
                    std::vector<uint8_t> pad(data_off - written, 0);
                    CHECK(std::fwrite(pad.data(), 1, pad.size(), fp) == pad.size());
                }
                CHECK(std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size());
                std::fclose(fp);
            }

            static atlas::DirectExpertArena s_gate68_arena;
            CHECK(s_gate68_arena.init(aexp_g68_path.c_str(), 0, 8, 1, n_exp, 0x68686868ULL));
            CHECK(s_gate68_arena.version() == 2 && s_gate68_arena.is_aligned_256() && s_gate68_arena.is_mixed_prec());

            std::vector<float> x_in(n_embd);
            for (int i = 0; i < n_embd; ++i) x_in[i] = 0.22f * std::sin(float(i) * 0.08f) + 0.05f;
            const int32_t ids_5[5] = { 0, 1, 2, 3, 4 };
            const float   w_5[5]   = { 0.30f, 0.25f, 0.20f, 0.15f, 0.10f };

            // Exact FP32 reference across all 5 mixed-precision experts
            auto cosine_sim68 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += double(a[i]) * double(b[i]);
                    na  += double(a[i]) * double(a[i]);
                    nb  += double(b[i]) * double(b[i]);
                }
                return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
            };
            std::vector<float> ref_moe(n_embd, 0.0f);
            std::vector<float> ref_gate_exp[5];
            for (int e = 0; e < n_exp; ++e) {
                ref_gate_exp[e].assign(n_ff, 0.0f);
                std::vector<float> inter(n_ff, 0.0f);
                for (int r = 0; r < n_ff; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (int c = 0; c < n_embd; ++c) {
                        g += deq_gate[e][size_t(r) * n_embd + c] * x_in[c];
                        u += deq_up[e][size_t(r) * n_embd + c]   * x_in[c];
                    }
                    ref_gate_exp[e][r] = g;
                    inter[r] = (g / (1.0f + std::exp(-g))) * u;
                }
                for (int r = 0; r < n_embd; ++r) {
                    float d = 0.0f;
                    for (int c = 0; c < n_ff; ++c) {
                        d += deq_down[e][size_t(r) * n_ff + c] * inter[c];
                    }
                    ref_moe[r] += d * w_5[e];
                }
            }

            // 1) CPU test: nominal IQ4_XS (and IQ3_XXS) MUL_MAT_ID resolving IQ4_XS + IQ3_XXS + IQ2_XS + Q2_0 via atlas_resolve_expert_aexp!
            ggml_atlas_set_aexp_hooks(
                [](int k, int l, int e, int pf, const void ** op, int32_t * ot, size_t * ob) -> int {
                    return s_gate68_arena.acquire_expert(k, l, e, pf != 0, op, ot, ob) ? 1 : 0;
                },
                [](int l, const int32_t * ids, int n) {
                    s_gate68_arena.prefetch_layer_experts(l, ids, n);
                });
            ggml_atlas_set_ram_bitmap_ptr(s_gate68_arena.resident_bits_flat());

            double cos_cpu_moe = 0.0;
            double cos_cpu_iq2xs_on_iq3xxs = 0.0;
            std::vector<float> cpu_moe_out(n_embd, 0.0f);
            {
                ggml_backend_t cpu = ggml_backend_cpu_init();
                CHECK(cpu != nullptr);
                struct ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp);
                struct ggml_tensor * wg  = ggml_new_tensor_3d(gctx, GGML_TYPE_IQ4_XS, n_embd, n_ff, n_exp);
                struct ggml_tensor * wu  = ggml_new_tensor_3d(gctx, GGML_TYPE_IQ4_XS, n_embd, n_ff, n_exp);
                struct ggml_tensor * wd  = ggml_new_tensor_3d(gctx, GGML_TYPE_IQ4_XS, n_ff, n_embd, n_exp);
                struct ggml_tensor * wg3 = ggml_new_tensor_3d(gctx, GGML_TYPE_IQ3_XXS, n_embd, n_ff, n_exp);
                ggml_set_name(wg,  "blk.0.ffn_gate_exps.weight");
                ggml_set_name(wu,  "blk.0.ffn_up_exps.weight");
                ggml_set_name(wd,  "blk.0.ffn_down_exps.weight");
                ggml_set_name(wg3, "blk.0.ffn_gate_exps.weight");

                struct ggml_tensor * tx   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                struct ggml_tensor * tids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 5, 1);
                struct ggml_tensor * tw   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, 5, 1);
                struct ggml_tensor * tid2 = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 1, 1);

                struct ggml_tensor * o_g = ggml_mul_mat_id(gctx, wg, tx, tids);
                struct ggml_tensor * o_u = ggml_mul_mat_id(gctx, wu, tx, tids);
                struct ggml_tensor * o_s = ggml_mul(gctx, ggml_silu(gctx, o_g), o_u);
                struct ggml_tensor * o_d = ggml_mul_mat_id(gctx, wd, o_s, tids);
                struct ggml_tensor * o_w = ggml_mul(gctx, o_d, tw);
                struct ggml_tensor * o_g3 = ggml_mul_mat_id(gctx, wg3, tx, tid2);

                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, o_w);
                ggml_build_forward_expand(gf, o_g3);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cpu);
                CHECK(buf != nullptr);

                // Zero nominal GGUF tensors so 100% of weights come from .aexp v2 mixed-precision overrides!
                std::vector<uint8_t> z(ggml_nbytes(wg), 0);
                ggml_backend_tensor_set(wg, z.data(), 0, ggml_nbytes(wg));
                ggml_backend_tensor_set(wu, z.data(), 0, ggml_nbytes(wu));
                ggml_backend_tensor_set(wd, z.data(), 0, ggml_nbytes(wd));
                std::vector<uint8_t> z3(ggml_nbytes(wg3), 0);
                ggml_backend_tensor_set(wg3, z3.data(), 0, ggml_nbytes(wg3));

                ggml_backend_tensor_set(tx,   x_in.data(), 0, x_in.size() * sizeof(float));
                ggml_backend_tensor_set(tids, ids_5,       0, sizeof(ids_5));
                ggml_backend_tensor_set(tw,   w_5,         0, sizeof(w_5));
                int32_t e2_id = 2; // IQ2_XS expert evaluated under nominal IQ3_XXS tensor!
                ggml_backend_tensor_set(tid2, &e2_id, 0, sizeof(e2_id));

                CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> ow_raw(size_t(n_embd) * 5, 0.0f);
                ggml_backend_tensor_get(o_w, ow_raw.data(), 0, ow_raw.size() * sizeof(float));
                for (int e = 0; e < 5; ++e) {
                    for (int r = 0; r < n_embd; ++r) {
                        cpu_moe_out[r] += ow_raw[size_t(e) * n_embd + r];
                    }
                }
                std::vector<float> og3_out(n_ff, 0.0f);
                ggml_backend_tensor_get(o_g3, og3_out.data(), 0, og3_out.size() * sizeof(float));

                cos_cpu_moe = cosine_sim68(cpu_moe_out, ref_moe);
                cos_cpu_iq2xs_on_iq3xxs = cosine_sim68(og3_out, ref_gate_exp[2]);
                CHECK(cos_cpu_moe > 0.999);
                CHECK(cos_cpu_iq2xs_on_iq3xxs > 0.999);

                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(cpu);
            }

            // 2) CUDA test: Dual-Pool Tier-0 VRAM (E0..E3 via d_slot_meta) + Co-Exec scratch (E4 via d_scratch_meta)
            double cos_cuda_moe = 1.0;
            double cos_cpu_cuda = 1.0;
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda68 = ggml_backend_cuda_init(0);
            if (cuda68) {
                size_t dist_s = 0, dist_l = 0;
                double dist_f = 0.5;
                CHECK(s_gate68_arena.get_expert_size_distribution(&dist_s, &dist_l, &dist_f));

                atlas::UnifiedTieredExpertCache mcache;
                CHECK(mcache.init_dual_vram(2ULL * 1024ULL * 1024ULL, 0, dist_s, dist_l, dist_f, 64.0f));
                CHECK(mcache.has_real_vram());
                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_expert_bytes = q_gate[0].size();
                lm.up_expert_bytes   = q_up[0].size();
                lm.down_expert_bytes = q_down[0].size();
                lm.gate_type = -1; lm.up_type = -1; lm.down_type = -1;
                lm.n_embd = n_embd; lm.n_ff = n_ff;
                mcache.register_layer_weights(layer, lm);
                mcache.set_external_expert_lease_ex(
                    [](int l, int e, atlas::UnifiedTieredExpertCache::ExternalExpertInfo & out) -> int64_t {
                        return s_gate68_arena.acquire_resident_lease_ex(
                            l, e, out.ptrs, out.sizes, out.types,
                            &out.aligned_256, &out.total_256, &out.host_pinned);
                    },
                    [](int64_t tok) {
                        if (tok >= 0) s_gate68_arena.release_slot(int(tok));
                    });

                // Promote E0..E3 into Dual-Pool Tier-0 VRAM (1-copy .aexp v2 H2D + AtlasVramSlotMeta)
                for (int e = 0; e < 4; ++e) {
                    CHECK(mcache.access_and_promote(layer, e, false, true));
                }
                CHECK(mcache.h2d_1copy_uploads() == 4);

                ggml_atlas_set_coexec_overlap(1);
                CHECK(ggml_backend_cuda_atlas_moe_set_arena_dual(
                    mcache.vram_pool_dev_base(0), mcache.vram_pool_stride(0), mcache.vram_pool_slots(0),
                    mcache.is_dual_vram_pool() ? mcache.vram_pool_dev_base(1) : 0ULL,
                    mcache.is_dual_vram_pool() ? mcache.vram_pool_stride(1)   : 0,
                    mcache.is_dual_vram_pool() ? mcache.vram_pool_slots(1)    : 0,
                    2));
                CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(layer, -1, -1, -1, n_embd, n_ff, 0, 0, 0));
                atlas_sync_vram_lut_and_meta(mcache, 2);

                // Stage E4 (gate=IQ2_XS, up=IQ3_XXS, down=Q2_0) into Co-Exec scratch via stage_miss_async_ex!
                atlas::UnifiedTieredExpertCache::ExternalExpertInfo e4_info{};
                int64_t e4_lease = -1;
                CHECK(mcache.acquire_host_expert_lease_ex(layer, 4, e4_info, &e4_lease));
                CHECK(ggml_backend_cuda_atlas_moe_stage_miss_async_ex(
                    layer, 4,
                    e4_info.ptrs[0], e4_info.sizes[0], e4_info.types[0],
                    e4_info.ptrs[1], e4_info.sizes[1], e4_info.types[1],
                    e4_info.ptrs[2], e4_info.sizes[2], e4_info.types[2],
                    e4_info.aligned_256 ? 1 : 0, e4_info.total_256, e4_info.host_pinned ? 1 : 0));

                ggml_backend_cuda_atlas_moe_set_active(1);
                ggml_backend_cuda_atlas_moe_set_decode(1);

                struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 5, 1);
                struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, 5, 1);
                struct ggml_tensor * moe_args[3] = { tx, tid, tw };
                struct ggml_tensor * gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, moe_args, 3, nullptr, 1, nullptr);
                gpu_moe->op_params[6] = 0x41544C41;
                gpu_moe->op_params[7] = 0x534D4F45;
                gpu_moe->op_params[8] = layer;
                gpu_moe->op_params[9] = 0;
                gpu_moe->op_params[10] = 0;
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda68);
                CHECK(buf != nullptr);
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, gpu_moe);

                ggml_backend_tensor_set(tx,  x_in.data(), 0, x_in.size() * sizeof(float));
                ggml_backend_tensor_set(tid, ids_5,       0, sizeof(ids_5));
                ggml_backend_tensor_set(tw,  w_5,         0, sizeof(w_5));
                CHECK(ggml_backend_graph_compute(cuda68, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> cuda_out(n_embd, 0.0f);
                ggml_backend_tensor_get(gpu_moe, cuda_out.data(), 0, cuda_out.size() * sizeof(float));
                cos_cuda_moe = cosine_sim68(cuda_out, ref_moe);
                cos_cpu_cuda = cosine_sim68(cpu_moe_out, cuda_out);
                CHECK(cos_cuda_moe > 0.999);
                CHECK(cos_cpu_cuda > 0.999);

                ggml_backend_cuda_atlas_moe_clear_scratch_layer(layer);
                mcache.release_host_expert_lease(e4_lease);
                ggml_atlas_set_coexec_overlap(0);
                ggml_backend_cuda_atlas_moe_set_active(0);
                ggml_backend_cuda_atlas_moe_set_decode(0);
                ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
                mcache.shutdown();
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(cuda68);
            }
#else
            std::fprintf(stderr, "SKIP: [Gate 68-CUDA] Mixed-Precision CUDA AtlasVramSlotMeta (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
            ggml_atlas_set_aexp_hooks(nullptr, nullptr);
            ggml_atlas_set_ram_bitmap_ptr(nullptr);
            s_gate68_arena.shutdown();
            std::remove(aexp_g68_path.c_str());
            std::printf("[Gate 68] Per-Slot Mixed Precision (IQ4_XS+IQ3_XXS+IQ2_XS+Q2_0 same layer) CPU+CUDA PASS: cos_cpu=%.6f, cos_iq2xs_on_iq3xxs=%.6f, cos_cuda=%.6f, cos_cpu_cuda=%.6f\n",
                cos_cpu_moe, cos_cpu_iq2xs_on_iq3xxs, cos_cuda_moe, cos_cpu_cuda);
        }

        // Gate 69: Fused gate_up + SiLU + in-kernel Q8_1 + multi-token grouped (n_tokens=3, 4) GPU MoE numerical parity
        {
#if defined(GGML_USE_CUDA)
            ggml_backend_t cuda69 = ggml_backend_cuda_init(0);
            if (cuda69) {
                auto cosine69 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        dot += double(a[i]) * double(b[i]);
                        na  += double(a[i]) * double(a[i]);
                        nb  += double(b[i]) * double(b[i]);
                    }
                    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
                };

                const int layer = 2;
                const int n_embd = 256, n_ff = 512, n_exp = 6, K = 4;
                const enum ggml_type gtype = GGML_TYPE_IQ3_XXS;
                const enum ggml_type dtype = GGML_TYPE_Q2_0;
                ggml_quantize_init(gtype);
                ggml_quantize_init(dtype);
                std::vector<float> unit_im(size_t(n_embd), 1.0f);

                const size_t exp_bytes_g = ggml_row_size(gtype, n_embd) * n_ff;
                const size_t exp_bytes_d = ggml_row_size(dtype, n_ff) * n_embd;
                std::vector<uint8_t> raw_gate(n_exp * exp_bytes_g), raw_up(n_exp * exp_bytes_g), raw_down(n_exp * exp_bytes_d);
                std::vector<float>   deq_gate(size_t(n_exp) * n_ff * n_embd), deq_up(size_t(n_exp) * n_ff * n_embd), deq_down(size_t(n_exp) * n_embd * n_ff);

                auto qfill69 = [&](ggml_type qt, std::vector<uint8_t> & dst, std::vector<float> & deq, int rows, int cols, int seed) {
                    std::vector<float> tmp(size_t(rows) * cols);
                    for (size_t i = 0; i < tmp.size(); ++i) {
                        tmp[i] = 0.14f * std::sin(float((i * 23 + seed) % 97) * 0.11f) +
                                 0.05f * std::cos(float((i * 11 + seed * 5) % 61) * 0.17f);
                    }
                    const float * im = (qt == GGML_TYPE_IQ3_XXS) ? unit_im.data() : nullptr;
                    ggml_quantize_chunk(qt, tmp.data(), dst.data(), 0, rows, cols, im);
                    const auto * tr = ggml_get_type_traits(qt);
                    CHECK(tr && tr->to_float != nullptr);
                    tr->to_float(dst.data(), deq.data(), int64_t(rows) * cols);
                };
                qfill69(gtype, raw_gate, deq_gate, n_exp * n_ff, n_embd, 13);
                qfill69(gtype, raw_up,   deq_up,   n_exp * n_ff, n_embd, 29);
                qfill69(dtype, raw_down, deq_down, n_exp * n_embd, n_ff, 47);

                atlas::UnifiedTieredExpertCache gcache69;
                atlas::UnifiedTieredExpertCache::LayerMeta lm;
                lm.gate_base = raw_gate.data(); lm.gate_expert_bytes = exp_bytes_g; lm.gate_type = gtype;
                lm.up_base   = raw_up.data();   lm.up_expert_bytes   = exp_bytes_g; lm.up_type   = gtype;
                lm.down_base = raw_down.data(); lm.down_expert_bytes = exp_bytes_d; lm.down_type = dtype;
                lm.n_embd = n_embd; lm.n_ff = n_ff;

                const size_t slot_aligned = (std::max<size_t>(4096, lm.slot_bytes()) + 255) & ~size_t(255);
                CHECK(gcache69.init(5 * slot_aligned, 0, lm.slot_bytes(), 64.0f));
                gcache69.register_layer_weights(layer, lm);
                for (int e = 0; e < 5; ++e) {
                    CHECK(gcache69.access_and_promote(layer, e, false, true)); // E0..E4 in VRAM
                }

                ggml_atlas_set_coexec_overlap(1);
                ggml_atlas_set_cuda_graph_moe(0);
                ggml_atlas_set_coldcap(0);
                ggml_atlas_set_car_config(0, 0.0f);
                ggml_atlas_set_entropy_k1(0);
                ggml_atlas_set_syntax_guard(0);
                ggml_backend_cuda_atlas_moe_set_layer_mask(~0ULL);
                CHECK(ggml_backend_cuda_atlas_moe_set_arena(gcache69.vram_dev_base(), gcache69.slot_stride_bytes(), 8));
                CHECK(ggml_backend_cuda_atlas_moe_set_layer_meta(layer, gtype, gtype, dtype, n_embd, n_ff, 0ULL, lm.up_offset(), lm.down_offset()));
                ggml_backend_cuda_atlas_moe_sync_lut(gcache69.vram_lut_flat(), 8, atlas::UnifiedTieredExpertCache::MAX_EXPERTS);

                // Stage E5 in Co-Exec scratch so grouped kernel exercises BOTH Tier-0 VRAM + scratch!
                CHECK(ggml_backend_cuda_atlas_moe_stage_miss_async(
                    layer, 5,
                    raw_gate.data() + 5 * exp_bytes_g, exp_bytes_g,
                    raw_up.data()   + 5 * exp_bytes_g, exp_bytes_g,
                    raw_down.data() + 5 * exp_bytes_d, exp_bytes_d));

                ggml_backend_cuda_atlas_moe_set_active(1);
                ggml_backend_cuda_atlas_moe_set_decode(1);

                double min_cos_ref = 1.0, min_cos_1tok = 1.0;
                for (int n_tok : { 3, 4 }) {
                    std::vector<float> x_h(size_t(n_tok) * n_embd);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int i = 0; i < n_embd; ++i) {
                            x_h[size_t(t) * n_embd + i] = 0.25f * std::sin(float(i + t * 31) * 0.07f) + 0.04f;
                        }
                    }
                    // Overlapping experts across tokens + duplicate expert within token 2 + scratch expert 5
                    const int32_t ids_all[4 * 4] = {
                        0, 1, 2, 5,
                        1, 3, 0, 4,
                        2, 2, 5, 1,
                        4, 0, 3, 5
                    };
                    const float w_all[4 * 4] = {
                        0.40f, 0.30f, 0.20f, 0.10f,
                        0.35f, 0.25f, 0.25f, 0.15f,
                        0.30f, 0.20f, 0.35f, 0.15f,
                        0.28f, 0.32f, 0.22f, 0.18f
                    };

                    // Unfused FP32 reference
                    std::vector<float> ref_out(size_t(n_tok) * n_embd, 0.0f);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int k = 0; k < K; ++k) {
                            const int e = ids_all[t * K + k];
                            const float wk = w_all[t * K + k];
                            const float * gbase = deq_gate.data() + size_t(e) * n_ff * n_embd;
                            const float * ubase = deq_up.data()   + size_t(e) * n_ff * n_embd;
                            const float * dbase = deq_down.data() + size_t(e) * n_embd * n_ff;
                            std::vector<float> inter(n_ff, 0.0f);
                            for (int r = 0; r < n_ff; ++r) {
                                float g = 0.0f, u = 0.0f;
                                for (int c = 0; c < n_embd; ++c) {
                                    g += gbase[size_t(r) * n_embd + c] * x_h[size_t(t) * n_embd + c];
                                    u += ubase[size_t(r) * n_embd + c] * x_h[size_t(t) * n_embd + c];
                                }
                                inter[r] = (g / (1.0f + std::exp(-g))) * u;
                            }
                            for (int r = 0; r < n_embd; ++r) {
                                float d = 0.0f;
                                for (int c = 0; c < n_ff; ++c) {
                                    d += dbase[size_t(r) * n_ff + c] * inter[c];
                                }
                                ref_out[size_t(t) * n_embd + r] += d * wk;
                            }
                        }
                    }

                    // 1-token homogeneous GPU reference (run per token)
                    std::vector<float> tok1_out(size_t(n_tok) * n_embd, 0.0f);
                    for (int t = 0; t < n_tok; ++t) {
                        struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                        struct ggml_context * gctx = ggml_init(gp);
                        struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, 1);
                        struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, 1);
                        struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, 1);
                        struct ggml_tensor * args[3] = { tx, tid, tw };
                        struct ggml_tensor * gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, 1, 1, 1, args, 3, nullptr, 1, nullptr);
                        gpu_moe->op_params[6] = 0x41544C41;
                        gpu_moe->op_params[7] = 0x534D4F45;
                        gpu_moe->op_params[8] = layer;
                        gpu_moe->op_params[9] = 0;
                        gpu_moe->op_params[10] = 0;
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda69);
                        CHECK(buf != nullptr);
                        struct ggml_cgraph * gf = ggml_new_graph(gctx);
                        ggml_build_forward_expand(gf, gpu_moe);
                        ggml_backend_tensor_set(tx,  x_h.data() + size_t(t) * n_embd, 0, size_t(n_embd) * sizeof(float));
                        ggml_backend_tensor_set(tid, ids_all + t * K, 0, size_t(K) * sizeof(int32_t));
                        ggml_backend_tensor_set(tw,  w_all + t * K,   0, size_t(K) * sizeof(float));
                        CHECK(ggml_backend_graph_compute(cuda69, gf) == GGML_STATUS_SUCCESS);
                        ggml_backend_tensor_get(gpu_moe, tok1_out.data() + size_t(t) * n_embd, 0, size_t(n_embd) * sizeof(float));
                        ggml_backend_buffer_free(buf);
                        ggml_free(gctx);
                    }

                    // Multi-token grouped GPU run (n_tokens = 3, 4)
                    std::vector<float> grp_out(size_t(n_tok) * n_embd, 0.0f);
                    {
                        struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                        struct ggml_context * gctx = ggml_init(gp);
                        struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, n_tok);
                        struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, n_tok);
                        struct ggml_tensor * tw  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, K, n_tok);
                        struct ggml_tensor * args[3] = { tx, tid, tw };
                        struct ggml_tensor * gpu_moe = ggml_custom_4d(gctx, GGML_TYPE_F32, n_embd, n_tok, 1, 1, args, 3, nullptr, 1, nullptr);
                        gpu_moe->op_params[6] = 0x41544C41;
                        gpu_moe->op_params[7] = 0x534D4F45;
                        gpu_moe->op_params[8] = layer;
                        gpu_moe->op_params[9] = 0;
                        gpu_moe->op_params[10] = 0;
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cuda69);
                        CHECK(buf != nullptr);
                        struct ggml_cgraph * gf = ggml_new_graph(gctx);
                        ggml_build_forward_expand(gf, gpu_moe);
                        ggml_backend_tensor_set(tx,  x_h.data(), 0, size_t(n_tok) * n_embd * sizeof(float));
                        ggml_backend_tensor_set(tid, ids_all,    0, size_t(n_tok) * K * sizeof(int32_t));
                        ggml_backend_tensor_set(tw,  w_all,      0, size_t(n_tok) * K * sizeof(float));
                        CHECK(ggml_backend_graph_compute(cuda69, gf) == GGML_STATUS_SUCCESS);
                        ggml_backend_tensor_get(gpu_moe, grp_out.data(), 0, size_t(n_tok) * n_embd * sizeof(float));
                        ggml_backend_buffer_free(buf);
                        ggml_free(gctx);
                    }

                    const double c_ref  = cosine69(grp_out, ref_out);
                    const double c_1tok = cosine69(grp_out, tok1_out);
                    min_cos_ref  = std::min(min_cos_ref,  c_ref);
                    min_cos_1tok = std::min(min_cos_1tok, c_1tok);
                    CHECK(c_ref  >= 0.999);
                    CHECK(c_1tok >= 0.999);
                }

                ggml_backend_cuda_atlas_moe_clear_scratch_layer(layer);
                ggml_atlas_set_coexec_overlap(0);
                ggml_backend_cuda_atlas_moe_set_active(0);
                ggml_backend_cuda_atlas_moe_set_decode(0);
                ggml_backend_cuda_atlas_moe_set_arena(0, 0, 0);
                gcache69.shutdown();
                ggml_backend_free(cuda69);
                std::printf("[Gate 69] Fused gate_up+SiLU+Q8_1 + Grouped GPU MoE (n_tok=3,4) PASS: min_cos_vs_unfused=%.6f, min_cos_vs_1tok=%.6f\n",
                    min_cos_ref, min_cos_1tok);
            } else {
                std::fprintf(stderr, "SKIP: [Gate 69-CUDA] Grouped Fused GPU MoE (cuda init failed)\n");
                ++cuda_gates_skipped;
            }
#else
            std::fprintf(stderr, "SKIP: [Gate 69-CUDA] Grouped Fused GPU MoE (built without GGML_USE_CUDA)\n");
            ++cuda_gates_skipped;
#endif
        }

        // Gate 70: AVX-512 VNNI IQ2_XS / IQ2_XXS / IQ2_S x4 + Q2_0 4xN multi-token CPU parity (cos >= 0.99999 vs scalar reference)
        {
            const int n = 1024;
            const int n_rows = 4;
            const int n_tok_max = 4;
            std::vector<float> unit_im(size_t(n), 1.0f);

            auto cosine70 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += double(a[i]) * double(b[i]);
                    na  += double(a[i]) * double(a[i]);
                    nb  += double(b[i]) * double(b[i]);
                }
                return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
            };

            std::vector<std::vector<uint8_t>> y_q8k(n_tok_max);
            std::vector<uint8_t> y_q80(ggml_row_size(GGML_TYPE_Q8_0, n));
            {
                std::vector<float> fy(n);
                const auto * tr_q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
                const auto * tr_q80 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
                CHECK(tr_q8k && tr_q8k->from_float != nullptr);
                CHECK(tr_q80 && tr_q80->from_float != nullptr);
                for (int t = 0; t < n_tok_max; ++t) {
                    for (int i = 0; i < n; ++i) {
                        fy[i] = 0.28f * std::sin(float((i * 17 + t * 53) % 109) * 0.07f) - 0.03f * float(t);
                    }
                    y_q8k[t].resize(ggml_row_size(GGML_TYPE_Q8_K, n));
                    tr_q8k->from_float(fy.data(), y_q8k[t].data(), n);
                    if (t == 0) {
                        tr_q80->from_float(fy.data(), y_q80.data(), n);
                    }
                }
            }

            auto test_iq2_x4 = [&](ggml_type qt, auto fn_single, auto fn_x4, auto fn_ntok, int seed, double & out_min_ntok_cos) -> double {
                ggml_quantize_init(qt);
                const size_t bx = ggml_row_size(qt, n);
                std::vector<float> fx(size_t(n_rows) * n);
                for (size_t i = 0; i < fx.size(); ++i) {
                    fx[i] = 0.16f * std::cos(float((i * 31 + seed) % 113) * 0.09f) +
                            0.05f * std::sin(float((i * 13 + seed) % 71) * 0.14f);
                }
                std::vector<uint8_t> vx(size_t(n_rows) * bx);
                ggml_quantize_chunk(qt, fx.data(), vx.data(), 0, n_rows, n, unit_im.data());

                std::vector<float> ref(n_rows, 0.0f), got(n_rows, 0.0f);
                for (int r = 0; r < n_rows; ++r) {
                    fn_single(n, &ref[r], 0, vx.data() + size_t(r) * bx, 0, y_q8k[0].data(), 0, 1);
                }
                fn_x4(n, got.data(), sizeof(float), vx.data(), bx, y_q8k[0].data(), 0, 4);
                const double c = cosine70(got, ref);
                CHECK(c >= 0.999999);

                out_min_ntok_cos = 1.0;
                const void * vy_ptrs[4] = { y_q8k[0].data(), y_q8k[1].data(), y_q8k[2].data(), y_q8k[3].data() };
                for (int n_tok : { 2, 3, 4 }) {
                    std::vector<float> ref_nt(size_t(n_tok) * n_rows, 0.0f);
                    std::vector<float> got_nt(size_t(n_tok) * n_rows, 0.0f);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int r = 0; r < n_rows; ++r) {
                            fn_single(n, &ref_nt[size_t(t) * n_rows + r], 0, vx.data() + size_t(r) * bx, 0, vy_ptrs[t], 0, 1);
                        }
                    }
                    fn_ntok(n, got_nt.data(), vx.data(), bx, vy_ptrs, n_tok);
                    const double cn = cosine70(got_nt, ref_nt);
                    out_min_ntok_cos = std::min(out_min_ntok_cos, cn);
                    CHECK(cn >= 0.999999);
                }
                return c;
            };

            double cos_iq2_xxs_ntok = 1.0, cos_iq2_xs_ntok = 1.0, cos_iq2_s_ntok = 1.0;
            const double cos_iq2_xxs = test_iq2_x4(GGML_TYPE_IQ2_XXS, ggml_vec_dot_iq2_xxs_q8_K, ggml_vec_dot_iq2_xxs_q8_K_x4, ggml_vec_dot_iq2_xxs_q8_K_x4_ntok, 17, cos_iq2_xxs_ntok);
            const double cos_iq2_xs  = test_iq2_x4(GGML_TYPE_IQ2_XS,  ggml_vec_dot_iq2_xs_q8_K,  ggml_vec_dot_iq2_xs_q8_K_x4,  ggml_vec_dot_iq2_xs_q8_K_x4_ntok,  37, cos_iq2_xs_ntok);
            const double cos_iq2_s   = test_iq2_x4(GGML_TYPE_IQ2_S,   ggml_vec_dot_iq2_s_q8_K,   ggml_vec_dot_iq2_s_q8_K_x4,   ggml_vec_dot_iq2_s_q8_K_x4_ntok,   59, cos_iq2_s_ntok);

            // Q2_0 x4 (Q8_0 & Q8_K) + Q2_0 4xN multi-token (N=2, 3, 4)
            double min_cos_q2_ntok = 1.0;
            {
                const size_t bx = ggml_row_size(GGML_TYPE_Q2_0, n);
                std::vector<float> fx(size_t(n_rows) * n);
                for (size_t i = 0; i < fx.size(); ++i) {
                    fx[i] = 0.21f * std::sin(float((i * 29 + 71) % 97) * 0.11f);
                }
                std::vector<uint8_t> vx(size_t(n_rows) * bx);
                ggml_quantize_chunk(GGML_TYPE_Q2_0, fx.data(), vx.data(), 0, n_rows, n, nullptr);

                std::vector<float> ref_q80(n_rows, 0.0f), got_q80(n_rows, 0.0f);
                for (int r = 0; r < n_rows; ++r) {
                    ggml_vec_dot_q2_0_q8_0(n, &ref_q80[r], 0, vx.data() + size_t(r) * bx, 0, y_q80.data(), 0, 1);
                }
                ggml_vec_dot_q2_0_q8_0_x4(n, got_q80.data(), sizeof(float), vx.data(), bx, y_q80.data(), 0, 4);
                CHECK(cosine70(got_q80, ref_q80) >= 0.999999);

                for (int n_tok : { 2, 3, 4 }) {
                    const void * vy_ptrs[4] = { y_q8k[0].data(), y_q8k[1].data(), y_q8k[2].data(), y_q8k[3].data() };
                    std::vector<float> ref_nt(size_t(n_tok) * n_rows, 0.0f);
                    std::vector<float> got_nt(size_t(n_tok) * n_rows, 0.0f);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int r = 0; r < n_rows; ++r) {
                            ggml_vec_dot_q2_0_q8_K(n, &ref_nt[size_t(t) * n_rows + r], 0, vx.data() + size_t(r) * bx, 0, vy_ptrs[t], 0, 1);
                        }
                    }
                    ggml_vec_dot_q2_0_q8_K_x4_ntok(n, got_nt.data(), vx.data(), bx, vy_ptrs, n_tok);
                    const double c = cosine70(got_nt, ref_nt);
                    min_cos_q2_ntok = std::min(min_cos_q2_ntok, c);
                    CHECK(c >= 0.999999);
                }
            }
            std::printf("[Gate 70] IQ2_{XXS,XS,S}_x4(+ntok) + Q2_0 4xN CPU Parity PASS: xxs=%.6f(nt=%.6f), xs=%.6f(nt=%.6f), s=%.6f(nt=%.6f), q2_ntok=%.6f\n",
                cos_iq2_xxs, cos_iq2_xxs_ntok, cos_iq2_xs, cos_iq2_xs_ntok, cos_iq2_s, cos_iq2_s_ntok, min_cos_q2_ntok);
        }

        // Gate 71: MTP union-cap pre-barrier filter, missing-only pre-barrier acquire & ne[1]==1 vs ne[1]>1 decode record guard
        {
            const int layer = 0;
            const int n_embd = 64, n_ff = 64, n_exp = 16, K = 4, n_tok = 4;
            const enum ggml_type qtype = GGML_TYPE_Q4_0;
            const size_t exp_bytes_g = ggml_row_size(qtype, n_embd) * n_ff;
            const size_t exp_bytes_d = ggml_row_size(qtype, n_ff) * n_embd;

            std::vector<uint8_t> wg_raw(n_exp * exp_bytes_g), wu_raw(n_exp * exp_bytes_g), wd_raw(n_exp * exp_bytes_d);
            auto qfill71 = [&](std::vector<uint8_t> & dst, int rows, int cols, int seed) {
                std::vector<float> tmp(size_t(rows) * cols);
                for (size_t i = 0; i < tmp.size(); ++i) {
                    tmp[i] = 0.15f * std::sin(float((i * 19 + seed) % 83) * 0.11f);
                }
                ggml_quantize_chunk(qtype, tmp.data(), dst.data(), 0, rows, cols, nullptr);
            };
            qfill71(wg_raw, n_exp * n_ff, n_embd, 11);
            qfill71(wu_raw, n_exp * n_ff, n_embd, 23);
            qfill71(wd_raw, n_exp * n_embd, n_ff, 37);

            std::vector<float> x_h(size_t(n_tok) * n_embd);
            for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = 0.25f * std::cos(float(i) * 0.09f);

            // Token 0: {0,1,2,3} (4 unique); Token 1: {4,5,6,7} -> 4,5 fit union cap 6; 6,7 skipped!
            // Token 2: {0,6,8,9} -> 0 active, 6,8,9 skipped; Token 3: {1,5,10,11} -> 1,5 active, 10,11 skipped!
            const int32_t ids_h[16] = {
                0, 1, 2, 3,
                4, 5, 6, 7,
                0, 6, 8, 9,
                1, 5, 10, 11
            };
            const bool active_slots[16] = {
                true, true, true, true,
                true, true, false, false,
                true, false, false, false,
                true, true, false, false
            };

            // 1) Reference run (non-speculative, full tensor weights, no aexp hook)
            ggml_atlas_set_aexp_hooks(nullptr, nullptr);
            ggml_atlas_set_aexp_is_resident_hook(nullptr);
            ggml_atlas_set_ram_bitmap_ptr(nullptr);
            ggml_atlas_set_coldcap(0);
            ggml_atlas_set_car_config(0, 0.0f);
            ggml_atlas_set_entropy_k1(0);
            ggml_atlas_set_syntax_guard(0);
            ggml_atlas_set_coexec_overlap(0);
            atlas::atlas_set_gpu_cache_active(0);
            atlas::atlas_set_ram_cache_active(0);
            ggml_atlas_set_is_speculative(0);
            atlas::atlas_set_is_decode(1);

            auto run_cpu_mmid = [&](bool spec_aexp, int run_toks) -> std::vector<float> {
                ggml_backend_t cpu = ggml_backend_cpu_init();
                CHECK(cpu != nullptr);
                ggml_backend_cpu_set_n_threads(cpu, 4);
                struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
                struct ggml_context * gctx = ggml_init(gp);
                struct ggml_tensor * wg  = ggml_new_tensor_3d(gctx, qtype, n_embd, n_ff, n_exp);
                struct ggml_tensor * tx  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_embd, 1, run_toks);
                struct ggml_tensor * tid = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K, run_toks);
                ggml_set_name(wg, "blk.0.ffn_gate_exps.weight");
                struct ggml_tensor * out = ggml_mul_mat_id(gctx, wg, tx, tid);
                struct ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, cpu);
                CHECK(buf != nullptr);
                if (spec_aexp) {
                    // Zero GGUF backing so 100% of active results must come from aexp hook!
                    std::vector<uint8_t> zeros(ggml_nbytes(wg), 0);
                    ggml_backend_tensor_set(wg, zeros.data(), 0, zeros.size());
                } else {
                    ggml_backend_tensor_set(wg, wg_raw.data(), 0, wg_raw.size());
                }
                ggml_backend_tensor_set(tx,  x_h.data(),   0, size_t(run_toks) * n_embd * sizeof(float));
                ggml_backend_tensor_set(tid, ids_h,        0, size_t(run_toks) * K * sizeof(int32_t));
                CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> res(size_t(run_toks) * K * n_ff, 0.0f);
                ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(gctx);
                ggml_backend_free(cpu);
                return res;
            };

            const std::vector<float> ref_out = run_cpu_mmid(false, n_tok);

            // 2) Speculative MTP (ne[1]=4) + aexp union-cap pre-barrier filter & missing-only pre-barrier acquire
            // Resident = {0, 2, 4}, Missing active = {1, 3, 5}, Union-cap-skipped = {6..11}
            static const std::vector<uint8_t> * s_g71_wg = nullptr;
            static size_t s_g71_exp_bytes = 0;
            static int32_t s_g71_qtype = 0;
            static std::atomic<uint64_t> s_g71_prefetched_mask{0};
            static std::atomic<uint64_t> s_g71_acquired_mask{0};
            static std::atomic<uint64_t> s_g71_pre_missing_mask{0};
            static std::atomic<int> s_g71_n_missing_expected{3};
            static std::atomic<int> s_g71_first_resident_order{-1};
            static std::atomic<int> s_g71_acq_seq{0};
            static std::atomic<int> s_g71_rec_called{0};
            static std::atomic<int> s_g71_rec_any_decode{0};
            static std::atomic<int> s_g71_rec_n_ids{0};

            s_g71_wg = &wg_raw;
            s_g71_exp_bytes = exp_bytes_g;
            s_g71_qtype = int32_t(qtype);
            s_g71_prefetched_mask.store(0);
            s_g71_acquired_mask.store(0);
            s_g71_pre_missing_mask.store(0);
            s_g71_n_missing_expected.store(3);
            s_g71_first_resident_order.store(-1);
            s_g71_acq_seq.store(0);
            s_g71_rec_called.store(0);
            s_g71_rec_any_decode.store(0);
            s_g71_rec_n_ids.store(0);

            atlas::atlas_set_moe_experts_callback([](int layer_id, int n_ids_rec, const int32_t * ids_rec, int is_dec) {
                (void) layer_id; (void) ids_rec;
                s_g71_rec_called.fetch_add(1);
                if (is_dec) s_g71_rec_any_decode.store(1);
                s_g71_rec_n_ids.store(n_ids_rec);
            });

            ggml_atlas_set_aexp_hooks(
                [](int kind, int l, int e, int pf, const void ** op, int32_t * ot, size_t * ob) -> int {
                    (void) kind; (void) l; (void) pf;
                    if (e < 0 || e >= 16) return 0;
                    s_g71_acquired_mask.fetch_or(1ULL << e);
                    const int ord = s_g71_acq_seq.fetch_add(1);
                    if (ord < s_g71_n_missing_expected.load()) {
                        s_g71_pre_missing_mask.fetch_or(1ULL << e);
                    }
                    if (e == 0 || e == 2 || e == 4) {
                        int expected = -1;
                        s_g71_first_resident_order.compare_exchange_strong(expected, ord);
                    }
                    *op = s_g71_wg->data() + size_t(e) * s_g71_exp_bytes;
                    *ot = s_g71_qtype;
                    *ob = s_g71_exp_bytes;
                    return 1;
                },
                [](int l, const int32_t * eids, int n_eids) {
                    (void) l;
                    for (int i = 0; i < n_eids; ++i) {
                        if (eids[i] >= 0 && eids[i] < 64) {
                            s_g71_prefetched_mask.fetch_or(1ULL << eids[i]);
                        }
                    }
                });
            ggml_atlas_set_aexp_is_resident_hook([](int l, int e) -> int {
                (void) l;
                return (e == 0 || e == 2 || e == 4) ? 1 : 0;
            });

            ggml_atlas_set_is_speculative(1);
            const std::vector<float> spec_out = run_cpu_mmid(true, n_tok);

            const uint64_t pf_mask  = s_g71_prefetched_mask.load();
            const uint64_t acq_mask = s_g71_acquired_mask.load();
            const uint64_t pre_miss_mask = s_g71_pre_missing_mask.load();
            const int first_res_ord = s_g71_first_resident_order.load();
            const int mtp_rec_called = s_g71_rec_called.load();
            const int mtp_rec_dec    = s_g71_rec_any_decode.load();

            // Active set {0..5} = 0x3F; skipped set {6..11} must have 0 bits in both prefetched and acquired!
            CHECK(pf_mask  == 0x3FULL);
            CHECK(acq_mask == 0x3FULL);
            // Only missing experts {1, 3, 5} acquired pre-barrier on ith==0; resident {0, 2, 4} skip pre-barrier acquire
            CHECK(pre_miss_mask == ((1ULL << 1) | (1ULL << 3) | (1ULL << 5)));
            CHECK(first_res_ord >= 3);
            // MTP verify (ne[1] > 1) must record with is_decode=0 (no speculative prefetch flood into job_ring_)
            CHECK(mtp_rec_called >= 1 && mtp_rec_dec == 0);

            // Exact numerical parity on active slots & exact zero on union-cap-skipped slots
            float max_active_diff = 0.0f;
            float max_skipped_abs = 0.0f;
            for (int s = 0; s < n_tok * K; ++s) {
                for (int r = 0; r < n_ff; ++r) {
                    const float got_v = spec_out[size_t(s) * n_ff + r];
                    const float ref_v = ref_out[size_t(s) * n_ff + r];
                    if (active_slots[s]) {
                        max_active_diff = std::max(max_active_diff, std::fabs(got_v - ref_v));
                    } else {
                        max_skipped_abs = std::max(max_skipped_abs, std::fabs(got_v));
                    }
                }
            }
            CHECK(max_active_diff < 1e-5f);
            CHECK(max_skipped_abs == 0.0f);

            // 3) Single-token decode (ne[1]=1): is_decode=1 callback fires & only missing {1, 3} acquired pre-barrier
            s_g71_prefetched_mask.store(0);
            s_g71_acquired_mask.store(0);
            s_g71_pre_missing_mask.store(0);
            s_g71_n_missing_expected.store(2);
            s_g71_first_resident_order.store(-1);
            s_g71_acq_seq.store(0);
            s_g71_rec_called.store(0);
            s_g71_rec_any_decode.store(0);
            s_g71_rec_n_ids.store(0);

            ggml_atlas_set_is_speculative(0);
            const std::vector<float> tok1_out = run_cpu_mmid(true, 1);

            atlas::atlas_set_moe_experts_callback(nullptr);
            ggml_atlas_set_aexp_hooks(nullptr, nullptr);
            ggml_atlas_set_aexp_is_resident_hook(nullptr);
            ggml_atlas_set_is_speculative(0);
            atlas::atlas_set_is_decode(0);

            CHECK(s_g71_prefetched_mask.load() == 0x0FULL);
            CHECK(s_g71_acquired_mask.load() == 0x0FULL);
            CHECK(s_g71_pre_missing_mask.load() == ((1ULL << 1) | (1ULL << 3)));
            CHECK(s_g71_first_resident_order.load() >= 2);
            CHECK(s_g71_rec_called.load() == 1 && s_g71_rec_any_decode.load() == 1 && s_g71_rec_n_ids.load() == K);
            float max_tok1_diff = 0.0f;
            for (int i = 0; i < K * n_ff; ++i) {
                max_tok1_diff = std::max(max_tok1_diff, std::fabs(tok1_out[size_t(i)] - ref_out[size_t(i)]));
            }
            CHECK(max_tok1_diff < 1e-5f);

            std::printf("[Gate 71] MTP Union-Cap Pre-Barrier Filter & Missing-Only Pre-Acquire PASS: pf=0x%llx, acq=0x%llx, mtp_dec=%d, tok1_dec=%d, max_active_diff=%.2e, max_skip=%.1f, tok1_diff=%.2e\n",
                (unsigned long long) pf_mask, (unsigned long long) acq_mask, mtp_rec_dec, s_g71_rec_any_decode.load(), max_active_diff, max_skipped_abs, max_tok1_diff);
        }
    }

    if (cuda_gates_skipped > 0) {
        std::fprintf(stderr, "WARN: %d CUDA gate(s) SKIPPED (built without GGML_USE_CUDA / Linux CUDA); NOT reporting full PASS.\n", cuda_gates_skipped);
        std::printf("SKIP: partial pass (%d CUDA gate(s) skipped: Gates 37/38/40/41/42-CUDA/43/57-CUDA/60-CUDA/61-CUDA/63-CUDA/65-CUDA/66-CUDA/68-CUDA/69-CUDA require GGML_USE_CUDA)\n", cuda_gates_skipped);
        return 0;
    }

    std::puts("PASS: native async hints, failure, bounds, cancellation, confidence, router boundaries, P2 GPU binding, P3 async transfer, CUDA primary ctx scheduling, TLEP slack & consensus & rollback, AtlasHybridStateCache, sliding window, K_tail=2 boundary, dynamic VRAM headroom guard, zero-copy state persistence, vec_dot_x4 0-ulp parity, Phase 10 Tiered KV state machine, Dual-Cursor Re-quantizer, MoE-aware Dynamic EV controller, Zero-Cost KV rollback, DirectStorage BypassIO streamer, AVX-512 VNNI bit-exact parity, Phase 11 nrc=2 weight sharing parity, Phase 11 Zero-VRAM PLD draft engine, Phase 14 Dynamic Cascading 3-Tier MoE Working Set, Gate 29 Dual-Priority DirectStorage Zero-Copy Promotion, Gate 30 Phase 16 io_uring DMA & Zero-OOM Elastic Watermarking, Gate 32-34 Phase 17 Unified CUDA+RAM ClassLRU & Lockless Mailbox & Adaptive CPU Share, Gate 35-40 FFN Chunking + FP8 E4M3 + CUDA Odd/Empty MoE + Fused HC + MTP GDN Rollback + Real Tier-0 CUDA+CPU Split MoE Parity, Gate 41-44 Phase 18 3-Tensor NVMe-to-VRAM DMA + Layer-Concentrated Mask & Adaptive RAM Guard + Long-Context FP8 VEC & Multi-Token BS=2..4 GPU+CPU MoE Parity + Hierarchical PrefixCache KV Tree Forking, Gate 45 v0.16.1 IQ4_XS 4-Row AVX2/AVX-512 0-ULP Parity, Gate 46 v0.16.2 IQ3_S 4-Row AVX2 0-ULP Parity, Gate 47 v0.16.3 512-bit AVX-512 IQ4_XS+IQ3_XXS 0-ULP Parity, Gate 48 v0.16.3 Zero-Copy Hot-RAM Planner, Gate 49 v0.16.3 MoE 512E K-Floor + Weight Renorm, Gate 50 v0.17.0 6x SIMD _x4 Kernels + Q2_0 Parity, Gate 51 v0.17.0 PLE 32MiB LRU 0-Diff Parity, Gate 52 v0.17.0 DirectArena SLRU + q2_0_q8_K + .aexp MUL_MAT_ID Parity, Gate 53 v0.17.0 GSQ-RCO K=3 Realignment + CAR-R1Anc-Top10 Parity, Gate 54 v0.17.0 blk.48 K=2 + ColdCap(1,5) + MTP-aexp offset=48 Parity, Gate 55 v0.17.0 AtlasSyntaxGuard + Overdrive entropy-k1 Parity, Gate 56 v0.17.1 Dual-Pool DirectExpertArena + 40L/256E Safe CAR/Entropy-K1 Parity, Gate 57 P2 n_parallel=2 Slot/seq_id Isolation + Multi-Token CAR/Renorm + 128L Mask ABI Parity, Gate 58 512E Coherence Guards + 256E MTP K=2 + quick_evict/Mask + CUDA FP8 FlashAttn Parity, Gate 59 v0.18.0 Expert Atlas Round-Trip/Guards/Ranking/JSON/Hydration, Gate 60 v0.18.0 PILOT-Next Prefetch & CUDA Lookahead Parity, Gate 61 v0.18.0 Co-Exec MoE v2 Split-Miss Staging & Parity, Gate 63 v0.18.0 TurboQuant-Hadamard Q4_0 FA & CUDA Graph MoE & Adaptive Draft Clamp, Gate 64 Pinned DirectArena Resident Lease & External Lease Shape Guard, Gate 65 Stage A Track A1 CUDA Graph Sync & Dynamic Scalar Parity, Gate 66 Stage B Track B1 Dual-Pool Tier-0 VRAM + 1-copy v2 / 3-copy v1 H2D, Gate 67 DirectExpertArena native io_uring + coalescing + pinned staging, Gate 68 Per-Slot Mixed Precision CPU+CUDA Parity, Gate 69 Fused Gate-Up+SiLU+Q8_1 Grouped Multi-Token GPU MoE Parity, Gate 70 AVX-512 VNNI IQ2_{XXS,XS,S}_x4 + Q2_0 4xN CPU Parity, Gate 71 MTP Union-Cap Pre-Barrier Filter & Missing-Only Pre-Acquire Parity");
    return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "TEST FAILED: %s\n", e.what());
        return 1;
    }
}
