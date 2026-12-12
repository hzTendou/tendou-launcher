#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace atlas {

// ---------------------------------------------------------------------------
// Phase 1.3 (PR #31233): O(1) ClassLRU with Exponential CRF Decay
// Shared across Tier-0 CUDA VRAM Arena and Tier-1 Locked DDR5 RAM Arena.
// ---------------------------------------------------------------------------
class ClassLRUPolicy {
public:
    static constexpr int NUM_CLASSES = 8;

    struct SlotNode {
        int      layer              = -1;
        int      expert             = -1;
        float    crf_score          = 0.0f;
        uint64_t last_step          = 0;
        int8_t   cls                = -1;
        int      prev               = -1;
        int      next               = -1;
        bool     occupied           = false;
        bool     in_flight_reserved = false;
    };

    ClassLRUPolicy() = default;

    void init(int max_slots, float half_life_tokens = 128.0f) {
        max_slots_ = std::max(0, max_slots);
        half_life_ = std::max(1.0f, half_life_tokens);
        nodes_.assign(size_t(max_slots_), SlotNode{});
        for (int c = 0; c < NUM_CLASSES; ++c) {
            head_[c] = -1;
            tail_[c] = -1;
            counts_[c] = 0;
        }
        used_count_ = 0;
        reserved_count_ = 0;
        free_stack_.clear();
        free_stack_.reserve(size_t(max_slots_));
        for (int s = max_slots_ - 1; s >= 0; --s) {
            free_stack_.push_back(s);
        }
        key_to_slot_.clear();
        reserved_key_to_slot_.clear();
    }

    int max_slots() const { return max_slots_; }
    int used_slots() const { return used_count_; }
    int reserved_slots() const { return reserved_count_; }
    int free_slots() const { return int(free_stack_.size()); }

    bool is_reserved_key(int layer, int expert) const {
        return reserved_key_to_slot_.find(pack_key(layer, expert)) != reserved_key_to_slot_.end();
    }

    bool is_slot_reserved(int slot) const {
        if (slot < 0 || slot >= max_slots_) return false;
        return nodes_[size_t(slot)].in_flight_reserved;
    }

    int lookup_slot(int layer, int expert) const {
        auto it = key_to_slot_.find(pack_key(layer, expert));
        return (it != key_to_slot_.end()) ? it->second : -1;
    }

    const SlotNode * get_node(int slot) const {
        if (slot < 0 || slot >= max_slots_) return nullptr;
        return &nodes_[size_t(slot)];
    }

    // Update CRF score on hit: S = boost + S_prev * 2^(-(step - last_step) / half_life)
    void touch(int slot, uint64_t step, float layer_boost = 1.0f) {
        if (slot < 0 || slot >= max_slots_) return;
        SlotNode & n = nodes_[size_t(slot)];
        if (!n.occupied) return;

        const uint64_t dt = (step >= n.last_step) ? (step - n.last_step) : 0ULL;
        const float decay = (dt == 0) ? 1.0f : std::exp2f(-float(dt) / half_life_);
        n.crf_score = std::max(1.0f, layer_boost + n.crf_score * decay);
        n.last_step = step;

        const int8_t new_cls = score_to_class(n.crf_score);
        unlink(slot);
        link_front(slot, new_cls);
    }

    // Acquire a free slot and admit (layer, expert). Returns slot index or -1 if full.
    int admit(int layer, int expert, uint64_t step, float layer_boost = 1.0f) {
        if (is_reserved_key(layer, expert)) return -1;
        const int existing = lookup_slot(layer, expert);
        if (existing >= 0) {
            touch(existing, step, layer_boost);
            return existing;
        }
        if (free_stack_.empty()) return -1;
        const int slot = free_stack_.back();
        free_stack_.pop_back();

        SlotNode & n = nodes_[size_t(slot)];
        n.layer              = layer;
        n.expert             = expert;
        n.crf_score          = std::max(1.0f, layer_boost);
        n.last_step          = step;
        n.occupied           = true;
        n.in_flight_reserved = false;
        n.prev               = -1;
        n.next               = -1;
        n.cls                = -1;

        key_to_slot_[pack_key(layer, expert)] = slot;
        used_count_++;
        link_front(slot, score_to_class(n.crf_score));
        return slot;
    }

    // Reserve a free slot for in-flight async DMA without linking into eviction lists or key_to_slot_.
    int reserve_free_slot(int layer, int expert) {
        const uint64_t key = pack_key(layer, expert);
        if (key_to_slot_.find(key) != key_to_slot_.end()) return -1;
        if (reserved_key_to_slot_.find(key) != reserved_key_to_slot_.end()) return -1;
        if (free_stack_.empty()) return -1;

        const int slot = free_stack_.back();
        free_stack_.pop_back();

        SlotNode & n = nodes_[size_t(slot)];
        n.layer              = layer;
        n.expert             = expert;
        n.crf_score          = 0.0f;
        n.last_step          = 0;
        n.occupied           = false;
        n.in_flight_reserved = true;
        n.prev               = -1;
        n.next               = -1;
        n.cls                = -1;

        reserved_key_to_slot_[key] = slot;
        reserved_count_++;
        return slot;
    }

    // Finalize an in-flight reserved slot into an occupied ClassLRU slot.
    bool commit_reserved_slot(int slot, int layer, int expert, uint64_t step, float layer_boost = 1.0f) {
        if (slot < 0 || slot >= max_slots_) return false;
        SlotNode & n = nodes_[size_t(slot)];
        if (!n.in_flight_reserved || n.occupied) return false;
        if (n.layer != layer || n.expert != expert) return false;

        const uint64_t key = pack_key(layer, expert);
        if (key_to_slot_.find(key) != key_to_slot_.end()) return false;

        reserved_key_to_slot_.erase(key);
        if (reserved_count_ > 0) reserved_count_--;

        n.in_flight_reserved = false;
        n.occupied           = true;
        n.crf_score          = std::max(1.0f, layer_boost);
        n.last_step          = step;
        n.prev               = -1;
        n.next               = -1;
        n.cls                = -1;

        key_to_slot_[key] = slot;
        used_count_++;
        link_front(slot, score_to_class(n.crf_score));
        return true;
    }

    // Abort an in-flight reserved slot and return it to the free stack cleanly.
    bool abort_reserved_slot(int slot) {
        if (slot < 0 || slot >= max_slots_) return false;
        SlotNode & n = nodes_[size_t(slot)];
        if (!n.in_flight_reserved || n.occupied) return false;

        reserved_key_to_slot_.erase(pack_key(n.layer, n.expert));
        if (reserved_count_ > 0) reserved_count_--;

        n.in_flight_reserved = false;
        n.occupied           = false;
        n.layer              = -1;
        n.expert             = -1;
        n.crf_score          = 0.0f;
        n.last_step          = 0;
        n.prev               = -1;
        n.next               = -1;
        n.cls                = -1;

        free_stack_.push_back(slot);
        return true;
    }

    // Lazily decay stale high-class tail candidates so old hot experts age out over time.
    void lazy_age_tails(uint64_t current_step, int per_class_budget = 4) {
        if (current_step == 0 || half_life_ <= 0.0f) return;
        for (int c = NUM_CLASSES - 1; c >= 1; --c) {
            int cur = tail_[c];
            int budget = per_class_budget;
            int guard = counts_[c] + 1;
            while (cur >= 0 && budget-- > 0 && guard-- > 0) {
                SlotNode & n = nodes_[size_t(cur)];
                const int prev = n.prev;
                if (n.occupied && !n.in_flight_reserved && current_step > n.last_step) {
                    const uint64_t dt = current_step - n.last_step;
                    const float decayed = n.crf_score * std::exp2f(-float(dt) / half_life_);
                    const int8_t new_cls = score_to_class(decayed);
                    n.crf_score = decayed;
                    n.last_step = current_step;
                    if (new_cls < c) {
                        unlink(cur);
                        link_back(cur, new_cls);
                    }
                }
                cur = prev;
            }
        }
    }

    // Evict lowest-class LRU slot that is not protected or in-flight reserved. Returns evicted slot id, or -1.
    int evict_victim(const std::function<bool(int, int)> & is_protected = nullptr,
                     int * out_layer = nullptr,
                     int * out_expert = nullptr,
                     uint64_t current_step = 0) {
        if (current_step > 0) {
            lazy_age_tails(current_step);
        }
        for (int c = 0; c < NUM_CLASSES; ++c) {
            int cur = tail_[c];
            int guard = counts_[c] + 1;
            while (cur >= 0 && guard-- > 0) {
                const int prev = nodes_[size_t(cur)].prev;
                const SlotNode & n = nodes_[size_t(cur)];
                if (!n.in_flight_reserved && (!is_protected || !is_protected(n.layer, n.expert))) {
                    if (out_layer)  *out_layer  = n.layer;
                    if (out_expert) *out_expert = n.expert;
                    release(cur);
                    return cur;
                }
                cur = prev;
            }
        }
        return -1;
    }

    bool release(int slot) {
        if (slot < 0 || slot >= max_slots_) return false;
        SlotNode & n = nodes_[size_t(slot)];
        if (!n.occupied || n.in_flight_reserved) return false;
        key_to_slot_.erase(pack_key(n.layer, n.expert));
        unlink(slot);
        n.occupied  = false;
        n.layer     = -1;
        n.expert    = -1;
        n.crf_score = 0.0f;
        free_stack_.push_back(slot);
        if (used_count_ > 0) used_count_--;
        return true;
    }

    void clear() {
        init(max_slots_, half_life_);
    }

    int class_count(int c) const {
        return (c >= 0 && c < NUM_CLASSES) ? counts_[c] : 0;
    }

private:
    int max_slots_ = 0;
    float half_life_ = 128.0f;
    int used_count_ = 0;
    int reserved_count_ = 0;
    std::vector<SlotNode> nodes_;
    std::vector<int> free_stack_;
    std::unordered_map<uint64_t, int> key_to_slot_;
    std::unordered_map<uint64_t, int> reserved_key_to_slot_;
    int head_[NUM_CLASSES]   = {};
    int tail_[NUM_CLASSES]   = {};
    int counts_[NUM_CLASSES] = {};

    static inline uint64_t pack_key(int layer, int expert) {
        return (uint64_t(uint32_t(layer)) << 32) | uint64_t(uint32_t(expert));
    }

    static inline int8_t score_to_class(float score) {
        uint32_t s = (score >= 1.0f) ? uint32_t(score) : 1u;
        int8_t cls = 0;
        while (s >>= 1) {
            if (++cls >= NUM_CLASSES - 1) return NUM_CLASSES - 1;
        }
        return cls;
    }

    void unlink(int slot) {
        SlotNode & n = nodes_[size_t(slot)];
        const int8_t c = n.cls;
        if (c < 0 || c >= NUM_CLASSES) return;
        if (n.prev >= 0) nodes_[size_t(n.prev)].next = n.next;
        else             head_[c] = n.next;
        if (n.next >= 0) nodes_[size_t(n.next)].prev = n.prev;
        else             tail_[c] = n.prev;
        n.prev = -1;
        n.next = -1;
        n.cls  = -1;
        if (counts_[c] > 0) counts_[c]--;
    }

    void link_front(int slot, int8_t c) {
        if (c < 0) c = 0;
        if (c >= NUM_CLASSES) c = NUM_CLASSES - 1;
        SlotNode & n = nodes_[size_t(slot)];
        n.cls  = c;
        n.prev = -1;
        n.next = head_[c];
        if (head_[c] >= 0) nodes_[size_t(head_[c])].prev = slot;
        else               tail_[c] = slot;
        head_[c] = slot;
        counts_[c]++;
    }

    void link_back(int slot, int8_t c) {
        if (c < 0) c = 0;
        if (c >= NUM_CLASSES) c = NUM_CLASSES - 1;
        SlotNode & n = nodes_[size_t(slot)];
        n.cls  = c;
        n.next = -1;
        n.prev = tail_[c];
        if (tail_[c] >= 0) nodes_[size_t(tail_[c])].next = slot;
        else               head_[c] = slot;
        tail_[c] = slot;
        counts_[c]++;
    }
};

// ---------------------------------------------------------------------------
// Phase 0.2: Real CUDA Driver Device Arena & Zero-Copy Mapped Host Helper
// Uses libcuda.so.1 / nvcuda.dll dynamically so it works in all binaries.
// ---------------------------------------------------------------------------
class CudaDriverMemBridge {
public:
    struct Api {
        bool initialized = false;
        bool available   = false;
#if defined(_WIN32)
        using cuInit_t                = int (__stdcall *)(unsigned int);
        using cuGetCtx_t              = int (__stdcall *)(void **);
        using cuRetainCtx_t           = int (__stdcall *)(void **, int);
        using cuReleaseCtx_t          = int (__stdcall *)(int);
        using cuSetCtx_t              = int (__stdcall *)(void *);
        using cuMemAlloc_t            = int (__stdcall *)(uint64_t *, size_t);
        using cuMemFree_t             = int (__stdcall *)(uint64_t);
        using cuMemHostAlloc_t        = int (__stdcall *)(void **, size_t, unsigned int);
        using cuMemFreeHost_t         = int (__stdcall *)(void *);
        using cuMemHostGetDevPtr_t    = int (__stdcall *)(uint64_t *, void *, unsigned int);
        using cuMemcpyHtoDAsync_t     = int (__stdcall *)(uint64_t, const void *, size_t, void *);
        using cuMemcpyDtoHAsync_t     = int (__stdcall *)(void *, uint64_t, size_t, void *);
        using cuStreamCreate_t        = int (__stdcall *)(void **, unsigned int);
        using cuStreamDestroy_t       = int (__stdcall *)(void *);
        using cuStreamSync_t          = int (__stdcall *)(void *);
        using cuEventCreate_t         = int (__stdcall *)(void **, unsigned int);
        using cuEventDestroy_t        = int (__stdcall *)(void *);
        using cuEventRecord_t         = int (__stdcall *)(void *, void *);
        using cuEventQuery_t          = int (__stdcall *)(void *);
        using cuEventSync_t           = int (__stdcall *)(void *);
#else
        using cuInit_t                = int (*)(unsigned int);
        using cuGetCtx_t              = int (*)(void **);
        using cuRetainCtx_t           = int (*)(void **, int);
        using cuReleaseCtx_t          = int (*)(int);
        using cuSetCtx_t              = int (*)(void *);
        using cuMemAlloc_t            = int (*)(uint64_t *, size_t);
        using cuMemFree_t             = int (*)(uint64_t);
        using cuMemHostAlloc_t        = int (*)(void **, size_t, unsigned int);
        using cuMemFreeHost_t         = int (*)(void *);
        using cuMemHostGetDevPtr_t    = int (*)(uint64_t *, void *, unsigned int);
        using cuMemcpyHtoDAsync_t     = int (*)(uint64_t, const void *, size_t, void *);
        using cuMemcpyDtoHAsync_t     = int (*)(void *, uint64_t, size_t, void *);
        using cuStreamCreate_t        = int (*)(void **, unsigned int);
        using cuStreamDestroy_t       = int (*)(void *);
        using cuStreamSync_t          = int (*)(void *);
        using cuEventCreate_t         = int (*)(void **, unsigned int);
        using cuEventDestroy_t        = int (*)(void *);
        using cuEventRecord_t         = int (*)(void *, void *);
        using cuEventQuery_t          = int (*)(void *);
        using cuEventSync_t           = int (*)(void *);
#endif
        cuInit_t             fnInit           = nullptr;
        cuGetCtx_t           fnGetCtx         = nullptr;
        cuRetainCtx_t        fnRetainCtx      = nullptr;
        cuReleaseCtx_t       fnReleaseCtx     = nullptr;
        cuSetCtx_t           fnSetCtx         = nullptr;
        cuMemAlloc_t         fnMemAlloc       = nullptr;
        cuMemFree_t          fnMemFree        = nullptr;
        cuMemHostAlloc_t     fnMemHostAlloc   = nullptr;
        cuMemFreeHost_t      fnMemFreeHost    = nullptr;
        cuMemHostGetDevPtr_t fnHostGetDevPtr  = nullptr;
        cuMemcpyHtoDAsync_t  fnHtoDAsync      = nullptr;
        cuMemcpyDtoHAsync_t  fnDtoHAsync      = nullptr;
        cuStreamCreate_t     fnStreamCreate   = nullptr;
        cuStreamDestroy_t    fnStreamDestroy  = nullptr;
        cuStreamSync_t       fnStreamSync     = nullptr;
        cuEventCreate_t      fnEventCreate    = nullptr;
        cuEventDestroy_t     fnEventDestroy   = nullptr;
        cuEventRecord_t      fnEventRecord    = nullptr;
        cuEventQuery_t       fnEventQuery     = nullptr;
        cuEventSync_t        fnEventSync      = nullptr;
    };

    static Api & api() {
        static Api s_api = load_api();
        return s_api;
    }

    static void release_retained_context() noexcept {
        primary_ctx_holder().release();
    }

    static bool ensure_context() {
        Api & a = api();
        if (!a.available) return false;
        // Fast path: if a CUDA context is already current on this thread, never retain again
        if (a.fnGetCtx) {
            void * cur = nullptr;
            if (a.fnGetCtx(&cur) == 0 && cur != nullptr) {
                return true;
            }
        }
        static std::once_flag s_cu_init_once;
        std::call_once(s_cu_init_once, [&a]() {
            if (a.fnInit) a.fnInit(0);
        });
        if (a.fnGetCtx) {
            void * cur = nullptr;
            if (a.fnGetCtx(&cur) == 0 && cur != nullptr) {
                return true;
            }
        }
        if (a.fnRetainCtx && a.fnSetCtx) {
            PrimaryCtxHolder & h = primary_ctx_holder();
            std::lock_guard<std::mutex> lk(h.mtx);
            if (!h.retained) {
                void * ctx = nullptr;
                if (a.fnRetainCtx(&ctx, 0) == 0 && ctx) {
                    h.ctx      = ctx;
                    h.device   = 0;
                    h.retained = true;
                }
            }
            if (h.ctx) {
                return a.fnSetCtx(h.ctx) == 0;
            }
        }
        return false;
    }

    static uint64_t alloc_device(size_t bytes) {
        if (bytes == 0 || !ensure_context()) return 0;
        uint64_t dev_ptr = 0;
        if (api().fnMemAlloc(&dev_ptr, bytes) == 0) return dev_ptr;
        return 0;
    }

    static void free_device(uint64_t dev_ptr) {
        if (!dev_ptr || !ensure_context()) return;
        api().fnMemFree(dev_ptr);
    }

    static bool alloc_mapped_host(size_t bytes, void ** out_host, uint64_t * out_dev) {
        if (!out_host || !out_dev || bytes == 0 || !ensure_context()) return false;
        // CU_MEMHOSTALLOC_PORTABLE (0x01) | CU_MEMHOSTALLOC_DEVICEMAP (0x02)
        void * host_ptr = nullptr;
        if (api().fnMemHostAlloc(&host_ptr, bytes, 0x03u) != 0 || !host_ptr) {
            return false;
        }
        uint64_t dev_ptr = 0;
        if (api().fnHostGetDevPtr(&dev_ptr, host_ptr, 0) != 0 || !dev_ptr) {
            api().fnMemFreeHost(host_ptr);
            return false;
        }
        std::memset(host_ptr, 0, bytes);
        *out_host = host_ptr;
        *out_dev  = dev_ptr;
        return true;
    }

    static void free_mapped_host(void * host_ptr) {
        if (!host_ptr || !ensure_context()) return;
        api().fnMemFreeHost(host_ptr);
    }

    static bool copy_h2d_async(uint64_t dst_dev, const void * src_host, size_t bytes, void * stream = nullptr) {
        if (!dst_dev || !src_host || bytes == 0 || !ensure_context()) return false;
        return api().fnHtoDAsync(dst_dev, src_host, bytes, stream) == 0;
    }

    static bool copy_d2h_async(void * dst_host, uint64_t src_dev, size_t bytes, void * stream = nullptr) {
        if (!dst_host || !src_dev || bytes == 0 || !ensure_context()) return false;
        return api().fnDtoHAsync(dst_host, src_dev, bytes, stream) == 0;
    }

    static void * create_stream(bool non_blocking = true) {
        if (!ensure_context() || !api().fnStreamCreate) return nullptr;
        void * s = nullptr;
        if (api().fnStreamCreate(&s, non_blocking ? 1u : 0u) == 0) return s;
        return nullptr;
    }

    static void destroy_stream(void * s) {
        if (s && ensure_context() && api().fnStreamDestroy) api().fnStreamDestroy(s);
    }

    static bool sync_stream(void * s) {
        if (!ensure_context() || !api().fnStreamSync) return false;
        return api().fnStreamSync(s) == 0;
    }

private:
    struct PrimaryCtxHolder {
        void *     ctx      = nullptr;
        bool       retained = false;
        int        device   = 0;
        std::mutex mtx;

        ~PrimaryCtxHolder() { release(); }

        void release() noexcept {
            std::lock_guard<std::mutex> lk(mtx);
            if (retained) {
                Api & a = CudaDriverMemBridge::api();
                if (a.fnReleaseCtx) {
                    a.fnReleaseCtx(device);
                }
                retained = false;
                ctx      = nullptr;
            }
        }
    };

    static PrimaryCtxHolder & primary_ctx_holder() {
        static PrimaryCtxHolder s_holder;
        return s_holder;
    }

    static Api load_api() {
        Api a;
        a.initialized = true;
#if defined(_WIN32)
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        if (!h) h = LoadLibraryA("nvcuda.dll");
        if (!h) return a;
        auto sym = [&](const char * name) -> void * { return (void *)GetProcAddress(h, name); };
#else
        void * h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!h) return a;
        auto sym = [&](const char * name) -> void * { return dlsym(h, name); };
#endif
        a.fnInit          = (Api::cuInit_t)sym("cuInit");
        a.fnGetCtx        = (Api::cuGetCtx_t)sym("cuCtxGetCurrent");
        a.fnRetainCtx     = (Api::cuRetainCtx_t)sym("cuDevicePrimaryCtxRetain");
        a.fnReleaseCtx    = (Api::cuReleaseCtx_t)sym("cuDevicePrimaryCtxRelease_v2");
        if (!a.fnReleaseCtx) a.fnReleaseCtx = (Api::cuReleaseCtx_t)sym("cuDevicePrimaryCtxRelease");
        a.fnSetCtx        = (Api::cuSetCtx_t)sym("cuCtxSetCurrent");
        a.fnMemAlloc      = (Api::cuMemAlloc_t)sym("cuMemAlloc_v2");
        if (!a.fnMemAlloc) a.fnMemAlloc = (Api::cuMemAlloc_t)sym("cuMemAlloc");
        a.fnMemFree       = (Api::cuMemFree_t)sym("cuMemFree_v2");
        if (!a.fnMemFree) a.fnMemFree = (Api::cuMemFree_t)sym("cuMemFree");
        a.fnMemHostAlloc  = (Api::cuMemHostAlloc_t)sym("cuMemHostAlloc");
        a.fnMemFreeHost   = (Api::cuMemFreeHost_t)sym("cuMemFreeHost");
        a.fnHostGetDevPtr = (Api::cuMemHostGetDevPtr_t)sym("cuMemHostGetDevicePointer_v2");
        if (!a.fnHostGetDevPtr) a.fnHostGetDevPtr = (Api::cuMemHostGetDevPtr_t)sym("cuMemHostGetDevicePointer");
        a.fnHtoDAsync     = (Api::cuMemcpyHtoDAsync_t)sym("cuMemcpyHtoDAsync_v2");
        if (!a.fnHtoDAsync) a.fnHtoDAsync = (Api::cuMemcpyHtoDAsync_t)sym("cuMemcpyHtoDAsync");
        a.fnDtoHAsync     = (Api::cuMemcpyDtoHAsync_t)sym("cuMemcpyDtoHAsync_v2");
        if (!a.fnDtoHAsync) a.fnDtoHAsync = (Api::cuMemcpyDtoHAsync_t)sym("cuMemcpyDtoHAsync");
        a.fnStreamCreate  = (Api::cuStreamCreate_t)sym("cuStreamCreate");
        a.fnStreamDestroy = (Api::cuStreamDestroy_t)sym("cuStreamDestroy_v2");
        if (!a.fnStreamDestroy) a.fnStreamDestroy = (Api::cuStreamDestroy_t)sym("cuStreamDestroy");
        a.fnStreamSync    = (Api::cuStreamSync_t)sym("cuStreamSynchronize");
        a.fnEventCreate   = (Api::cuEventCreate_t)sym("cuEventCreate");
        a.fnEventDestroy  = (Api::cuEventDestroy_t)sym("cuEventDestroy_v2");
        a.fnEventRecord   = (Api::cuEventRecord_t)sym("cuEventRecord");
        a.fnEventQuery    = (Api::cuEventQuery_t)sym("cuEventQuery");
        a.fnEventSync     = (Api::cuEventSync_t)sym("cuEventSynchronize");
        a.available = (a.fnMemAlloc && a.fnMemFree && a.fnHtoDAsync && a.fnDtoHAsync);
        return a;
    }
};

// ---------------------------------------------------------------------------
// Phase 1.2 (PR #32076): Lockless Zero-Copy Mapped Host Router Mailbox
// Avoids per-layer cudaDeviceSynchronize / ggml_backend_tensor_get stalls.
// ---------------------------------------------------------------------------
struct alignas(64) LayerRouterMailbox {
    uint64_t seq_ready;         // GPU writes monotonic seq after routing + D2H copy
    uint64_t gpu_hit_mask;      // Bit i = 1 if top-k slot i executed on GPU
    uint64_t cpu_miss_mask;     // Bit i = 1 if top-k slot i must execute on CPU
    int32_t  layer;
    int32_t  n_tokens;
    int32_t  k;
    int32_t  reserved;
    int32_t  expert_ids[64];
    float    expert_weights[64];
};

class MappedRouterMailboxRing {
public:
    static constexpr int MAX_LAYERS = 128;

    MappedRouterMailboxRing() = default;
    ~MappedRouterMailboxRing() { release(); }

    MappedRouterMailboxRing(const MappedRouterMailboxRing &) = delete;
    MappedRouterMailboxRing & operator=(const MappedRouterMailboxRing &) = delete;

    bool init() {
        if (host_slots_) return true;
        const size_t bytes = size_t(MAX_LAYERS) * sizeof(LayerRouterMailbox);
        void * h = nullptr;
        uint64_t d = 0;
        if (CudaDriverMemBridge::alloc_mapped_host(bytes, &h, &d)) {
            host_slots_ = static_cast<LayerRouterMailbox *>(h);
            dev_slots_  = d;
            is_cuda_mapped_ = true;
            return true;
        }
        fallback_slots_.assign(size_t(MAX_LAYERS), LayerRouterMailbox{});
        host_slots_ = fallback_slots_.data();
        dev_slots_  = 0;
        is_cuda_mapped_ = false;
        return true;
    }

    void release() {
        if (is_cuda_mapped_ && host_slots_) {
            CudaDriverMemBridge::free_mapped_host(host_slots_);
        }
        host_slots_ = nullptr;
        dev_slots_  = 0;
        is_cuda_mapped_ = false;
        fallback_slots_.clear();
    }

    void publish_cpu_snapshot(int layer, uint64_t seq, uint64_t gpu_mask, uint64_t cpu_mask,
                              int n_tokens, int k, const int32_t * ids, const float * weights) {
        if (!host_slots_ || layer < 0 || layer >= MAX_LAYERS) return;
        LayerRouterMailbox & m = host_slots_[layer];
        m.layer         = layer;
        m.n_tokens      = n_tokens;
        m.k             = k;
        m.gpu_hit_mask  = gpu_mask;
        m.cpu_miss_mask = cpu_mask;
        const int count = std::min(64, std::max(0, n_tokens * k));
        for (int i = 0; i < count; ++i) {
            m.expert_ids[i]     = ids ? ids[i] : -1;
            m.expert_weights[i] = weights ? weights[i] : 0.0f;
        }
        std::atomic_thread_fence(std::memory_order_release);
        reinterpret_cast<std::atomic<uint64_t> *>(&m.seq_ready)->store(seq, std::memory_order_release);
    }

    bool poll_layer_ready(int layer, uint64_t expected_seq, LayerRouterMailbox & out, int max_spins = 20000) const {
        if (!host_slots_ || layer < 0 || layer >= MAX_LAYERS) return false;
        const auto * seq_ptr = reinterpret_cast<const std::atomic<uint64_t> *>(&host_slots_[layer].seq_ready);
        for (int s = 0; s < max_spins; ++s) {
            if (seq_ptr->load(std::memory_order_acquire) >= expected_seq) {
                std::atomic_thread_fence(std::memory_order_acquire);
                out = host_slots_[layer];
                return true;
            }
            if ((s & 63) == 63) std::this_thread::yield();
        }
        return false;
    }

    LayerRouterMailbox * host_ptr() const { return host_slots_; }
    uint64_t device_ptr() const { return dev_slots_; }
    bool is_cuda_mapped() const { return is_cuda_mapped_; }

private:
    LayerRouterMailbox * host_slots_ = nullptr;
    uint64_t dev_slots_ = 0;
    bool is_cuda_mapped_ = false;
    std::vector<LayerRouterMailbox> fallback_slots_;
};

// ---------------------------------------------------------------------------
// Phase 1.1 (PR #30966 Evolution): Closed-Loop Adaptive CPU Share Controller
// Balances GPU hit + upload work vs CPU AVX-512 miss work without stalls.
// ---------------------------------------------------------------------------
struct AdaptiveCpuShareDecision {
    double   effective_cpu_share = 1.0;
    uint64_t cpu_miss_mask       = 0;
    uint64_t gpu_upload_mask     = 0;
    int      cpu_count           = 0;
    int      gpu_upload_count    = 0;
};

class AdaptiveCpuShareController {
public:
    // user_share < 0 => auto closed-loop mode; [0.0, 1.0] => fixed user share
    explicit AdaptiveCpuShareController(double user_share = -1.0,
                                        double cpu_expert_ms = 0.45,
                                        double gpu_upload_expert_ms = 0.32,
                                        double gpu_dense_overlap_ms = 0.90)
        : user_share_(user_share),
          cpu_expert_ms_(std::max(0.02, cpu_expert_ms)),
          gpu_upload_expert_ms_(std::max(0.02, gpu_upload_expert_ms)),
          gpu_dense_overlap_ms_(std::max(0.05, gpu_dense_overlap_ms)) {}

    void set_user_share(double s) { user_share_ = s; }
    double get_user_share() const { return user_share_; }

    void update_observed_timings(double cpu_ms_per_exp, double gpu_overlap_ms) {
        if (cpu_ms_per_exp > 0.01 && cpu_ms_per_exp < 50.0) {
            cpu_expert_ms_ = 0.85 * cpu_expert_ms_ + 0.15 * cpu_ms_per_exp;
        }
        if (gpu_overlap_ms > 0.01 && gpu_overlap_ms < 50.0) {
            gpu_dense_overlap_ms_ = 0.85 * gpu_dense_overlap_ms_ + 0.15 * gpu_overlap_ms;
        }
    }

    AdaptiveCpuShareDecision plan_misses(int k,
                                         uint64_t gpu_hit_mask,
                                         int free_or_evictable_vram_slots,
                                         bool allow_async_gpu_upload) const {
        AdaptiveCpuShareDecision out;
        int miss_indices[64];
        int n_miss = 0;
        const int clamped_k = std::min(64, std::max(0, k));
        for (int i = 0; i < clamped_k; ++i) {
            if (((gpu_hit_mask >> i) & 1ULL) == 0ULL) {
                miss_indices[n_miss++] = i;
            }
        }
        if (n_miss == 0) {
            out.effective_cpu_share = 0.0;
            return out;
        }

        double share = 1.0;
        if (user_share_ >= 0.0) {
            share = std::min(1.0, std::max(0.0, user_share_));
        } else if (allow_async_gpu_upload && free_or_evictable_vram_slots > 0) {
            // How many misses can CPU finish completely hidden behind GPU dense+hits?
            const int hidden_cpu_cap = std::max(1, int(std::floor(gpu_dense_overlap_ms_ / cpu_expert_ms_)));
            if (n_miss <= hidden_cpu_cap) {
                share = 1.0;
            } else {
                // Split excess misses proportionally between CPU time and GPU H2D+compute time
                const int optimal_cpu = std::max(hidden_cpu_cap,
                    int(std::round((double(n_miss) * gpu_upload_expert_ms_) / (cpu_expert_ms_ + gpu_upload_expert_ms_))));
                share = std::min(1.0, double(optimal_cpu) / double(n_miss));
            }
        }

        int n_cpu = int(std::round(share * double(n_miss)));
        if (!allow_async_gpu_upload || free_or_evictable_vram_slots <= 0) {
            n_cpu = n_miss;
        }
        n_cpu = std::max(0, std::min(n_miss, n_cpu));
        const int n_gpu_up = std::min(n_miss - n_cpu, std::max(0, free_or_evictable_vram_slots));
        n_cpu = n_miss - n_gpu_up; // Ensure every miss is assigned!

        for (int idx = 0; idx < n_miss; ++idx) {
            const int bit = miss_indices[idx];
            if (idx < n_gpu_up) {
                out.gpu_upload_mask |= (1ULL << bit);
                out.gpu_upload_count++;
            } else {
                out.cpu_miss_mask |= (1ULL << bit);
                out.cpu_count++;
            }
        }
        out.effective_cpu_share = double(out.cpu_count) / double(n_miss);
        return out;
    }

private:
    double user_share_            = -1.0;
    double cpu_expert_ms_         = 0.45;
    double gpu_upload_expert_ms_  = 0.32;
    double gpu_dense_overlap_ms_  = 0.90;
};

// ---------------------------------------------------------------------------
// Phase 18 WP1.2: Layer-Concentrated VRAM Pinning & Adaptive RAM Lock Policy
// ---------------------------------------------------------------------------
inline uint64_t compute_recommended_vram_layer_mask(int n_layers, int vram_slots, int layer_cap = 0) {
    if (vram_slots <= 0) return 0ULL;
    n_layers = std::max(1, std::min(48, n_layers));
    const int cap = (layer_cap > 0)
        ? std::min(layer_cap, n_layers)
        : std::max(1, std::min(n_layers, vram_slots / 64));
    if (cap >= n_layers) {
        return (n_layers >= 64) ? ~0ULL : ((1ULL << n_layers) - 1ULL);
    }
    const int front = cap / 2;
    const int back  = cap - front;
    uint64_t mask = 0ULL;
    for (int i = 0; i < front; ++i) {
        mask |= (1ULL << i);
    }
    for (int i = n_layers - back; i < n_layers; ++i) {
        if (i >= 0 && i < 64) {
            mask |= (1ULL << i);
        }
    }
    return mask;
}

inline size_t compute_adaptive_ram_budget(size_t requested_ram_bytes,
                                          size_t total_os_ram_bytes,
                                          size_t avail_os_ram_bytes,
                                          size_t model_file_bytes,
                                          int active_k,
                                          size_t prompt_cache_bytes,
                                          const std::string & ram_lock_policy = "auto") {
    if (ram_lock_policy == "off" || requested_ram_bytes == 0) {
        return 0;
    }
    const size_t base_guard = size_t(2560ULL) * 1024ULL * 1024ULL;
    const size_t ram_guard = (prompt_cache_bytes > (SIZE_MAX - base_guard))
        ? SIZE_MAX
        : (base_guard + prompt_cache_bytes);
    const size_t safe_ram = (avail_os_ram_bytes > ram_guard)
        ? (avail_os_ram_bytes - ram_guard)
        : 0;
    if (ram_lock_policy == "on") {
        return std::min(requested_ram_bytes, safe_ram);
    }
    // "auto" (default)
    constexpr size_t k17GiB  = 17ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t k8GiB   = 8ULL  * 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t k512MiB = 512ULL * 1024ULL * 1024ULL;
    if (total_os_ram_bytes > 0 &&
        total_os_ram_bytes <= k17GiB &&
        model_file_bytes > 2ULL * total_os_ram_bytes &&
        active_k > 0 && active_k <= 5) {
        return 0;
    }
    if (avail_os_ram_bytes < k8GiB) {
        return std::min(std::min(requested_ram_bytes, safe_ram), k512MiB);
    }
    return std::min(requested_ram_bytes, safe_ram);
}

// ---------------------------------------------------------------------------
// v0.16.3: Zero-Copy Boost-Aware Hot-RAM THP Pinning Planner
// Maximizes Host RAM residency for CPU MoE tensors directly in mmap without
// duplicating bytes into a separate heap copy or causing OS swap/OOM.
// ---------------------------------------------------------------------------
struct ZeroCopyHotRamLayer {
    int    layer = -1;
    size_t bytes = 0;
};

struct ZeroCopyHotRamPlan {
    size_t           budget_bytes             = 0;
    size_t           guard_bytes              = 0;
    size_t           planned_bytes            = 0;
    size_t           total_cpu_moe_bytes      = 0;
    bool             streaming_pagecache_mode = false;
    bool             use_mlock                = false;
    std::vector<int> selected_layers;
};

inline int zero_copy_layer_priority(int layer, int n_layers) {
    if (layer < 2) return 3;                                // Anchor layers (K=4)
    if (layer >= 15 && layer <= 30) return 3;               // Core reasoning band (K=2..4)
    if (n_layers > 4 && layer >= n_layers - 4) return 3;    // Final output layers (K=2..4)
    if (layer > 30) return 2;                               // Upper mid layers
    return 1;                                               // Outer layers (2..14)
}

inline ZeroCopyHotRamPlan compute_zero_copy_hot_ram_plan(
        const std::vector<ZeroCopyHotRamLayer> & cpu_layers,
        int n_model_layers,
        size_t avail_os_ram_bytes,
        size_t prompt_cache_bytes,
        uint32_t n_ctx,
        const std::string & ram_lock_policy = "auto") {
    ZeroCopyHotRamPlan plan;
    for (const auto & cl : cpu_layers) {
        if (cl.layer >= 0 && cl.bytes > 0) {
            plan.total_cpu_moe_bytes += cl.bytes;
        }
    }

    // Three-regime Zero-Copy Hot-RAM Planner (v0.16.3):
    // 1. Full-Fit CPU MoE (total_cpu_moe <= avail_ram - safe_guard, e.g. 35B on >=24 GiB RAM):
    //    Zero unpinned layers remain, so zero-copy mlock pins 100% of CPU MoE weights safely.
    // 2. Near-Fit CPU MoE (safe_budget < total_cpu_moe <= 1.5x avail_ram, e.g. 35B ~11.6 GiB on 16 GiB RAM):
    //    Whole-layer mlock of ~9.5 GiB traps cold unused experts in unreclaimable RAM and starves the
    //    remaining unpinned layers (causing kswapd stalls & warm TPS regression). Instead, "auto" uses
    //    zero-copy-prewarm (MADV_HUGEPAGE on selected layers + MADV_WILLNEED + parallel page-touch) so
    //    ~9.5 GiB is hot in RAM at startup while Linux LRU can seamlessly evict unused cold experts to
    //    keep active experts from ALL layers resident during warm multi-turn decode.
    // 3. Heavy NVMe-Streaming CPU MoE (> 1.5x avail_ram, e.g. Qwen3.8 75.8 GB / 122B on 16 GiB RAM):
    //    Skip whole-layer prewarm/mlock/THP in "auto" mode; GPU-shadow page-cache reclamation dedicates
    //    all available Host RAM to dynamic Zipfian-hot experts across all layers.
    const bool heavy_nvme_streaming =
        (avail_os_ram_bytes > 0) &&
        (plan.total_cpu_moe_bytes > (avail_os_ram_bytes / 2ULL) * 3ULL);

    const size_t base_guard =
        (!heavy_nvme_streaming && avail_os_ram_bytes >= (size_t(10ULL) << 30))
            ? (size_t(1536ULL) * 1024ULL * 1024ULL)
            : (size_t(2048ULL) * 1024ULL * 1024ULL);
    const size_t ctx_extra  = (n_ctx >= 32768u) ? (size_t(512ULL) * 1024ULL * 1024ULL) : 0ULL;
    const size_t safe_pc    = std::min<size_t>(prompt_cache_bytes, size_t(2048ULL) * 1024ULL * 1024ULL);
    plan.guard_bytes        = base_guard + safe_pc + ctx_extra;

    if (ram_lock_policy == "off" || avail_os_ram_bytes <= plan.guard_bytes || cpu_layers.empty()) {
        return plan;
    }

    if (heavy_nvme_streaming && ram_lock_policy != "on") {
        plan.streaming_pagecache_mode = true;
        return plan;
    }

    size_t raw_budget = avail_os_ram_bytes - plan.guard_bytes;
    const size_t full_fit_guard = std::max<size_t>(plan.guard_bytes, size_t(2048ULL) * 1024ULL * 1024ULL + safe_pc + ctx_extra);
    const bool full_fit = (!heavy_nvme_streaming) &&
                          (avail_os_ram_bytes > full_fit_guard) &&
                          (plan.total_cpu_moe_bytes <= (avail_os_ram_bytes - full_fit_guard));

    if (heavy_nvme_streaming) {
        // Explicit --ram-lock-policy on on heavy streaming: cap whole-layer pinning to 25% of free RAM
        raw_budget = std::min<size_t>(raw_budget, avail_os_ram_bytes / 4ULL);
        plan.use_mlock = true;
    } else if (full_fit) {
        // All CPU MoE layers fit with safe OS headroom -> zero unpinned layers -> safe full zero-copy mlock
        plan.guard_bytes = full_fit_guard;
        raw_budget = avail_os_ram_bytes - full_fit_guard;
        plan.use_mlock = true;
    } else if (ram_lock_policy == "on") {
        // Explicit --ram-lock-policy on in near-fit regime: cap mlock to 60% of avail RAM so unpinned
        // layers + OS keep >=40% reclaimable page cache (prevents kswapd/NVMe thrashing).
        raw_budget = std::min<size_t>(raw_budget, (avail_os_ram_bytes * 3ULL) / 5ULL);
        plan.use_mlock = true;
    } else {
        // Near-fit "auto": zero-copy-prewarm into Hot RAM (reclaimable page cache, zero starvation)
        plan.use_mlock = false;
    }
    plan.budget_bytes = raw_budget;

    struct ScoredLayer {
        int    layer;
        size_t bytes;
        int    prio;
    };
    std::vector<ScoredLayer> ranked;
    ranked.reserve(cpu_layers.size());
    for (const auto & cl : cpu_layers) {
        if (cl.layer >= 0 && cl.bytes > 0) {
            ranked.push_back({cl.layer, cl.bytes, zero_copy_layer_priority(cl.layer, n_model_layers)});
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const ScoredLayer & a, const ScoredLayer & b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        return a.layer < b.layer;
    });

    for (const auto & r : ranked) {
        if (plan.planned_bytes + r.bytes <= plan.budget_bytes) {
            plan.selected_layers.push_back(r.layer);
            plan.planned_bytes += r.bytes;
        }
    }
    return plan;
}

#ifndef ATLAS_VRAM_SLOT_META_DEFINED
#define ATLAS_VRAM_SLOT_META_DEFINED
typedef struct AtlasVramSlotMeta {
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    int16_t  gate_type;
    int16_t  up_type;
    int16_t  down_type;
    uint16_t pad;
} AtlasVramSlotMeta;
#endif

static_assert(sizeof(AtlasVramSlotMeta) == 20, "AtlasVramSlotMeta must be 20 bytes");

// ---------------------------------------------------------------------------
// Phase 18 WP3: Race-Free 3-Tensor Async NVMe -> Tier-0 VRAM Reservation
// ---------------------------------------------------------------------------
struct AsyncVramReservation {
    int      slot        = -1;
    int      layer       = -1;
    int      expert      = -1;
    uint64_t dev_ptrs[3] = {0, 0, 0};
    size_t   bytes[3]    = {0, 0, 0};
    bool valid() const { return slot >= 0; }
};

// ---------------------------------------------------------------------------
// Phase 0.2 + 1.3 + v0.19 .aexp v2: Unified Real Dual-Pool Tier-0 CUDA + Tier-1 RAM Cache
// Backed by genuine CUdeviceptr VRAM and mlock/VirtualLock DDR5 expert weight storage.
// ---------------------------------------------------------------------------
class UnifiedTieredExpertCache {
public:
    static constexpr int     MAX_LAYERS            = 128;
    static constexpr int     MAX_EXPERTS           = 512;
    static constexpr int32_t ATLAS_VRAM_POOL_SHIFT = 24;
    static constexpr int32_t ATLAS_VRAM_SLOT_MASK  = 0x00FFFFFF;
    using AsyncVramReservation = atlas::AsyncVramReservation;

    static inline int32_t pack_vram_slot(int pool_id, int slot_idx) noexcept {
        return ((pool_id & 1) << ATLAS_VRAM_POOL_SHIFT) | (slot_idx & ATLAS_VRAM_SLOT_MASK);
    }
    static inline int unpack_vram_pool(int32_t packed) noexcept {
        return (packed >> ATLAS_VRAM_POOL_SHIFT) & 1;
    }
    static inline int unpack_vram_slot(int32_t packed) noexcept {
        return packed & ATLAS_VRAM_SLOT_MASK;
    }

    struct ExternalExpertInfo {
        const void * ptrs[3]     = { nullptr, nullptr, nullptr };
        size_t       sizes[3]    = { 0, 0, 0 };
        int32_t      types[3]    = { -1, -1, -1 };
        bool         aligned_256 = false;
        size_t       total_256   = 0;
        bool         host_pinned = false;
    };

    struct ExpertTensorView {
        const uint8_t * gate_host = nullptr;
        const uint8_t * up_host   = nullptr;
        const uint8_t * down_host = nullptr;
        size_t gate_bytes = 0;
        size_t up_bytes   = 0;
        size_t down_bytes = 0;
        size_t total_bytes() const { return gate_bytes + up_bytes + down_bytes; }
    };

    struct LayerMeta {
        size_t gate_expert_bytes = 0;
        size_t up_expert_bytes   = 0;
        size_t down_expert_bytes = 0;
        size_t slot_bytes() const {
            return align256(gate_expert_bytes) + align256(up_expert_bytes) + align256(down_expert_bytes);
        }
        size_t up_offset() const { return align256(gate_expert_bytes); }
        size_t down_offset() const { return align256(gate_expert_bytes) + align256(up_expert_bytes); }
        int32_t gate_type = -1;
        int32_t up_type   = -1;
        int32_t down_type = -1;
        int64_t n_embd    = 0;
        int64_t n_ff      = 0;
        const uint8_t * gate_base = nullptr;
        const uint8_t * up_base   = nullptr;
        const uint8_t * down_base = nullptr;
    };

    UnifiedTieredExpertCache() {
        for (int l = 0; l < MAX_LAYERS; ++l) {
            for (int e = 0; e < MAX_EXPERTS; ++e) {
                vram_lut_[l][e].store(-1, std::memory_order_relaxed);
                ram_lut_[l][e].store(-1, std::memory_order_relaxed);
            }
        }
    }
    ~UnifiedTieredExpertCache() { shutdown(); }

    UnifiedTieredExpertCache(const UnifiedTieredExpertCache &) = delete;
    UnifiedTieredExpertCache & operator=(const UnifiedTieredExpertCache &) = delete;

    // Advance the CRF token clock ONCE per decoded token (prevents 384x/token half-life collapse).
    void advance_token_step() noexcept {
        step_.fetch_add(1, std::memory_order_acq_rel);
    }

    uint64_t token_step() const noexcept {
        return step_.load(std::memory_order_acquire);
    }

    // Track active GPU forward-pass window so mid-forward-pass async DMA never evicts live VRAM slots.
    void set_forward_pass_active(bool active) noexcept {
        forward_pass_active_.store(active, std::memory_order_release);
    }

    bool is_forward_pass_active() const noexcept {
        return forward_pass_active_.load(std::memory_order_acquire);
    }

    bool init(size_t vram_budget_bytes,
              size_t ram_budget_bytes,
              size_t slot_stride_bytes,
              float crf_half_life = 128.0f) {
        return init_dual_vram(
            vram_budget_bytes,
            ram_budget_bytes,
            slot_stride_bytes,
            slot_stride_bytes,
            1.0,
            crf_half_life);
    }

    // .aexp v2 Dual-Pool Tier-0 VRAM Slab Arena:
    // pool[0] = small (256B-aligned median expert size), pool[1] = large (256B-aligned max expert size).
    // Automatically collapses to 1 pool if small_stride >= 0.85 * large_stride or budget cannot fit both.
    bool init_dual_vram(size_t vram_budget_bytes,
                        size_t ram_budget_bytes,
                        size_t small_stride_bytes,
                        size_t large_stride_bytes,
                        double small_expert_fraction = 0.75,
                        float crf_half_life = 128.0f) {
        std::lock_guard<std::mutex> lk(mtx_);
        shutdown_unlocked();

        const size_t large_s = align256(std::max<size_t>(4096, std::max(small_stride_bytes, large_stride_bytes)));
        size_t small_s = align256(std::max<size_t>(4096, small_stride_bytes));
        if (small_s > large_s) small_s = large_s;
        slot_stride_bytes_ = large_s;
        mailbox_.init();

        const bool want_dual = (small_s * 100ULL < large_s * 85ULL) &&
                               (vram_budget_bytes >= small_s + large_s);

        // 1. Real Tier-0 CUDA VRAM Arena (single or dual slab pools backed by 1 contiguous allocation)
        int slots_0 = 0;
        int slots_1 = 0;
        size_t stride_0 = large_s;
        size_t stride_1 = 0;
        if (want_dual) {
            const double f_s = std::clamp(small_expert_fraction, 0.05, 0.95);
            const double w_s = f_s * double(small_s);
            const double w_l = (1.0 - f_s) * double(large_s);
            double small_budget_frac = w_s / std::max(1.0, w_s + w_l);
            // Honor v2 hot-weighted pool priority while keeping both pools non-empty (8%-92% VRAM)
            small_budget_frac = std::clamp(small_budget_frac, 0.08, 0.92);
            const size_t budget_0 = size_t(double(vram_budget_bytes) * small_budget_frac);
            slots_0 = int(budget_0 / small_s);
            const size_t rem = (size_t(slots_0) * small_s <= vram_budget_bytes)
                ? (vram_budget_bytes - size_t(slots_0) * small_s)
                : 0;
            slots_1 = int(rem / large_s);
            if (slots_1 == 0 && vram_budget_bytes >= small_s + large_s) {
                slots_1 = 1;
                slots_0 = int((vram_budget_bytes - large_s) / small_s);
            }
            if (slots_0 == 0 && vram_budget_bytes >= small_s + large_s) {
                slots_0 = 1;
                slots_1 = int((vram_budget_bytes - small_s) / large_s);
            }
            const size_t used_b = size_t(slots_0) * small_s + size_t(slots_1) * large_s;
            if (vram_budget_bytes > used_b) {
                slots_0 += int((vram_budget_bytes - used_b) / small_s);
            }
            if (slots_0 > 0 && slots_1 > 0) {
                stride_0 = small_s;
                stride_1 = large_s;
            } else {
                slots_0 = int(vram_budget_bytes / large_s);
                slots_1 = 0;
                stride_0 = large_s;
                stride_1 = 0;
            }
        } else {
            slots_0 = int(vram_budget_bytes / large_s);
            slots_1 = 0;
            stride_0 = large_s;
            stride_1 = 0;
        }

        const size_t pool0_bytes = size_t(slots_0) * stride_0;
        const size_t pool1_bytes = size_t(slots_1) * stride_1;
        const size_t total_vram_bytes = pool0_bytes + pool1_bytes;
        if (total_vram_bytes > 0) {
            vram_dev_base_ = CudaDriverMemBridge::alloc_device(total_vram_bytes);
            if (vram_dev_base_ != 0) {
                vram_total_bytes_ = total_vram_bytes;
                dual_vram_pool_   = (slots_1 > 0 && stride_1 > 0);
                vram_slots_       = slots_0 + slots_1;

                vram_pools_[0].dev_base = vram_dev_base_;
                vram_pools_[0].stride   = stride_0;
                vram_pools_[0].n_slots  = slots_0;
                vram_pools_[0].policy.init(slots_0, crf_half_life);
                vram_pools_[0].slot_meta.assign(size_t(slots_0), AtlasVramSlotMeta{0, 0, 0, -1, -1, -1, 0});
                vram_pools_[0].meta_dirty = false;

                if (dual_vram_pool_) {
                    vram_pools_[1].dev_base = vram_dev_base_ + pool0_bytes;
                    vram_pools_[1].stride   = stride_1;
                    vram_pools_[1].n_slots  = slots_1;
                    vram_pools_[1].policy.init(slots_1, crf_half_life);
                    vram_pools_[1].slot_meta.assign(size_t(slots_1), AtlasVramSlotMeta{0, 0, 0, -1, -1, -1, 0});
                    vram_pools_[1].meta_dirty = false;
                } else {
                    vram_pools_[1] = VramPool{};
                }
                h2d_stream_ = CudaDriverMemBridge::create_stream(true);
            }
        }

        // 2. Real Tier-1 Locked Host RAM Arena (genuine expert weight bytes, zero mmap thrash)
        const int r_slots = int(ram_budget_bytes / slot_stride_bytes_);
        if (r_slots > 0) {
            const size_t r_bytes = size_t(r_slots) * slot_stride_bytes_;
            ram_host_base_ = alloc_locked_ram(r_bytes, ram_locked_);
            if (ram_host_base_) {
                ram_slots_ = r_slots;
                ram_policy_.init(r_slots, crf_half_life * 2.0f);
            }
        }

        for (int l = 0; l < MAX_LAYERS; ++l) {
            for (int e = 0; e < MAX_EXPERTS; ++e) {
                vram_lut_[l][e].store(-1, std::memory_order_relaxed);
                ram_lut_[l][e].store(-1, std::memory_order_relaxed);
            }
        }
        std::memset(access_freq_, 0, sizeof(access_freq_));
        std::memset(step_hits_,   0, sizeof(step_hits_));
        touched_pairs_.clear();
        step_.store(0, std::memory_order_relaxed);
        forward_pass_active_.store(false, std::memory_order_release);
        h2d_1copy_uploads_.store(0, std::memory_order_relaxed);
        h2d_3copy_uploads_.store(0, std::memory_order_relaxed);
        h2d_pinned_uploads_.store(0, std::memory_order_relaxed);
        initialized_ = true;
        return true;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mtx_);
        shutdown_unlocked();
    }

    void register_layer_weights(int layer, const LayerMeta & meta) {
        if (layer < 0 || layer >= MAX_LAYERS) return;
        std::lock_guard<std::mutex> lk(mtx_);
        layer_meta_[layer] = meta;
    }

    // Lookup Tier-0 VRAM slot (-1 if miss)
    inline int32_t get_vram_slot(int layer, int expert) const {
        if (layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) return -1;
        return vram_lut_[layer][expert].load(std::memory_order_acquire);
    }

    // Lookup Tier-1 Locked RAM pointer for specific tensor (kind: 0=gate, 1=up, 2=down)
    inline const void * get_ram_tensor_ptr(int layer, int expert, int kind) const {
        if (!ram_host_base_ || layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) return nullptr;
        const int32_t rslot = ram_lut_[layer][expert].load(std::memory_order_acquire);
        if (rslot < 0) return nullptr;
        const LayerMeta & m = layer_meta_[layer];
        const size_t base_off = size_t(rslot) * slot_stride_bytes_;
        if (kind == 0) return ram_host_base_ + base_off;
        if (kind == 1) return ram_host_base_ + base_off + align256(m.gate_expert_bytes);
        if (kind == 2) return ram_host_base_ + base_off + align256(m.gate_expert_bytes) + align256(m.up_expert_bytes);
        return nullptr;
    }

    inline uint64_t get_vram_slot_dev_ptr(int packed_slot, int layer, int kind) const {
        if (!vram_dev_base_ || packed_slot < 0 || layer < 0 || layer >= MAX_LAYERS) return 0;
        const int pool_id  = unpack_vram_pool(packed_slot);
        const int slot_idx = unpack_vram_slot(packed_slot);
        if (pool_id < 0 || pool_id >= 2 || (!dual_vram_pool_ && pool_id != 0)) return 0;
        const VramPool & vp = vram_pools_[pool_id];
        if (!vp.dev_base || slot_idx < 0 || slot_idx >= vp.n_slots) return 0;
        const uint64_t base_dev = vp.dev_base + size_t(slot_idx) * vp.stride;
        if (size_t(slot_idx) < vp.slot_meta.size() && vp.slot_meta[size_t(slot_idx)].gate_type >= 0) {
            const AtlasVramSlotMeta & sm = vp.slot_meta[size_t(slot_idx)];
            if (kind == 0) return base_dev + sm.gate_off;
            if (kind == 1) return base_dev + sm.up_off;
            if (kind == 2) return base_dev + sm.down_off;
            return 0;
        }
        const LayerMeta & m = layer_meta_[layer];
        if (kind == 0) return base_dev;
        if (kind == 1) return base_dev + align256(m.gate_expert_bytes);
        if (kind == 2) return base_dev + align256(m.gate_expert_bytes) + align256(m.up_expert_bytes);
        return 0;
    }

    // Record access and optionally promote missing expert to Tier-1 RAM (real memcpy from mmap)
    // and/or Tier-0 VRAM (real cuMemcpyHtoDAsync). Returns true if resident in Tier-0 VRAM.
    using SlotEventCallback = std::function<void(int layer, int expert, int slot, bool admitted)>;

    void set_ram_callback(SlotEventCallback cb) {
        std::lock_guard<std::mutex> lk(mtx_);
        on_ram_event_ = std::move(cb);
    }

    void set_vram_callback(SlotEventCallback cb) {
        std::lock_guard<std::mutex> lk(mtx_);
        on_vram_event_ = std::move(cb);
    }

    using ExternalExpertSourceFn  = std::function<bool(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3])>;
    using ExternalExpertLeaseFn   = std::function<int64_t(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3])>;
    using ExternalExpertLeaseExFn = std::function<int64_t(int layer, int expert, ExternalExpertInfo & out_info)>;
    using ExternalExpertReleaseFn = std::function<void(int64_t lease_token)>;

    void set_external_expert_source(ExternalExpertSourceFn fn) {
        std::lock_guard<std::mutex> lk(mtx_);
        external_expert_source_ = std::move(fn);
    }

    void set_external_expert_lease(ExternalExpertLeaseFn lease_fn, ExternalExpertReleaseFn release_fn) {
        std::lock_guard<std::mutex> lk(mtx_);
        external_expert_lease_   = std::move(lease_fn);
        external_expert_release_ = std::move(release_fn);
    }

    void set_external_expert_lease_ex(ExternalExpertLeaseExFn lease_ex_fn, ExternalExpertReleaseFn release_fn) {
        std::lock_guard<std::mutex> lk(mtx_);
        external_expert_lease_ex_ = std::move(lease_ex_fn);
        external_expert_release_  = std::move(release_fn);
    }

    // Phase 18 WP1.2: Layer-concentrated Tier-0 VRAM mask (default ~0ULL = all layers)
    void set_vram_layer_mask(uint64_t mask) {
        vram_layer_mask_lo_.store(mask, std::memory_order_release);
        vram_layer_mask_hi_.store((mask == ~0ULL) ? ~0ULL : 0ULL, std::memory_order_release);
    }

    void set_vram_layer_mask_128(uint64_t mask_lo, uint64_t mask_hi) {
        vram_layer_mask_lo_.store(mask_lo, std::memory_order_release);
        vram_layer_mask_hi_.store(mask_hi, std::memory_order_release);
    }

    uint64_t vram_layer_mask() const {
        return vram_layer_mask_lo_.load(std::memory_order_acquire);
    }

    bool is_vram_layer_allowed(int layer) const noexcept {
        if (layer < 0 || layer >= MAX_LAYERS) return false;
        const uint64_t word = (layer < 64)
            ? vram_layer_mask_lo_.load(std::memory_order_acquire)
            : vram_layer_mask_hi_.load(std::memory_order_acquire);
        return ((word >> (layer & 63)) & 1ULL) != 0ULL;
    }

    // Online layer-heat calibration for --atlas-vram-layer-cap auto:
    // Ranks stride-compatible layers by observed expert reuse concentration (hits / unique_experts).
    uint64_t calibrate_vram_layer_mask_from_heat(
            const uint64_t * layer_hits,
            const uint64_t * layer_unique_experts,
            int n_layers) const {
        if (!layer_hits || !layer_unique_experts || vram_slots_ <= 0 || slot_stride_bytes_ == 0) {
            return vram_layer_mask_lo_.load(std::memory_order_acquire);
        }
        struct HeatCand {
            double score;
            int layer;
        };
        const int lim = std::min<int>(64, std::min<int>(n_layers, MAX_LAYERS));
        std::vector<HeatCand> cands;
        cands.reserve(size_t(lim));
        for (int l = 0; l < lim; ++l) {
            const LayerMeta & m = layer_meta_[l];
            const size_t sb = m.slot_bytes();
            const bool types_ok = (m.gate_type >= 0 && m.up_type >= 0 && m.down_type >= 0) ||
                                  (m.gate_type < 0 && m.up_type < 0 && m.down_type < 0 && m.n_embd > 0 && m.n_ff > 0);
            if (sb == 0 || sb > slot_stride_bytes_ || !types_ok) {
                continue;
            }
            const double h = double(layer_hits[l]);
            const double u = double(std::max<uint64_t>(1, layer_unique_experts[l]));
            // Higher reuse concentration (hits per unique expert) and higher total heat win VRAM slots
            const double score = (h > 0.0) ? ((h / u) * (1.0 + 0.1 * std::log1p(h))) : 0.0;
            cands.push_back({score, l});
        }
        if (cands.empty()) {
            return vram_layer_mask_lo_.load(std::memory_order_acquire);
        }
        std::sort(cands.begin(), cands.end(), [](const HeatCand & a, const HeatCand & b) {
            if (a.score != b.score) return a.score > b.score;
            return a.layer < b.layer;
        });
        int target_layers = std::max(1, std::min<int>(int(cands.size()), std::max(1, vram_slots_ / 32)));
        uint64_t mask = 0ULL;
        if (target_layers >= int(cands.size())) {
            for (const auto & c : cands) {
                mask |= (1ULL << c.layer);
            }
        } else {
            for (int i = 0; i < target_layers; ++i) {
                mask |= (1ULL << cands[size_t(i)].layer);
            }
        }
        return mask;
    }

    // Real OD-MoE quick-evict hook: demotes completed-layer cold slots outside active forward pass
    // only when VRAM headroom is under pressure and never evicts hot/recently-used experts.
    int quick_evict_completed_layer(int completed_layer, int max_evict = 2) {
        if (completed_layer < 0 || completed_layer >= MAX_LAYERS || max_evict <= 0) return 0;
        if (forward_pass_active_.load(std::memory_order_acquire)) return 0;
        std::lock_guard<std::mutex> lk(mtx_);
        if (!initialized_ || !has_real_vram()) return 0;
        int evicted = 0;
        const uint64_t cur_step = step_.load(std::memory_order_acquire);
        const int n_pools = dual_vram_pool_ ? 2 : 1;
        for (int p = 0; p < n_pools && evicted < max_evict; ++p) {
            VramPool & vp = vram_pools_[p];
            if (vp.n_slots <= 0) continue;
            const int pressure_thresh = std::max(8, vp.policy.max_slots() / 16);
            if (vp.policy.free_slots() >= pressure_thresh) {
                continue;
            }
            auto protect_others = [&](int l, int e) -> bool {
                if (l != completed_layer) return true;
                if (e >= 0 && e < MAX_EXPERTS && step_hits_[l][e] > 0) return true;
                const int slot = vp.policy.lookup_slot(l, e);
                const auto * node = vp.policy.get_node(slot);
                if (node && (node->cls >= 2 || (cur_step >= node->last_step && (cur_step - node->last_step) <= 8ULL))) {
                    return true;
                }
                return false;
            };
            while (evicted < max_evict) {
                int ev_l = -1, ev_e = -1;
                const int ev = vp.policy.evict_victim(protect_others, &ev_l, &ev_e, cur_step);
                if (ev < 0) break;
                if (ev_l >= 0 && ev_l < MAX_LAYERS && ev_e >= 0 && ev_e < MAX_EXPERTS) {
                    const int32_t packed_ev = pack_vram_slot(p, ev);
                    vram_lut_[ev_l][ev_e].store(-1, std::memory_order_release);
                    lut_dirty_.store(true, std::memory_order_release);
                    if (on_vram_event_) on_vram_event_(ev_l, ev_e, packed_ev, false);
                    ++evicted;
                }
            }
        }
        return evicted;
    }

    // Phase 18 WP3: Async DMA LUT dirty tracking
    bool consume_lut_dirty() {
        return lut_dirty_.exchange(false, std::memory_order_acq_rel);
    }

    bool is_lut_dirty() const {
        return lut_dirty_.load(std::memory_order_acquire);
    }

    void clear_lut_dirty() {
        lut_dirty_.store(false, std::memory_order_release);
    }

    // Phase 18 WP3: Reserve a non-evictable Tier-0 VRAM destination slot for async 3-tensor DMA.
    // Mid-forward-pass eviction is forbidden by default (allow_evict=false or forward_pass_active_):
    // if no free slot is available and eviction is unsafe, returns an invalid/empty reservation.
    AsyncVramReservation reserve_async_vram_slot(
            int layer,
            int expert,
            const std::function<bool(int, int)> & is_protected = nullptr,
            bool allow_evict = false) {
        AsyncVramReservation out;
        if (layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) return out;

        std::lock_guard<std::mutex> lk(mtx_);
        if (!initialized_ || !has_real_vram()) return out;

        if (!is_vram_layer_allowed(layer)) return out;

        const LayerMeta & m = layer_meta_[layer];
        const size_t needed = m.slot_bytes();
        const int pool_id = select_vram_pool_for_bytes(needed);
        if (pool_id < 0) return out;
        VramPool & vp = vram_pools_[pool_id];

        if (vram_lut_[layer][expert].load(std::memory_order_acquire) >= 0) return out;
        if (is_reserved_any_pool_unlocked(layer, expert)) return out;

        if (vp.policy.free_slots() == 0) {
            if (!allow_evict || forward_pass_active_.load(std::memory_order_acquire)) {
                return out; // Never evict a live VRAM slot mid-forward-pass
            }
            auto effective_protected = [&](int l, int e) -> bool {
                if (l >= 0 && l < MAX_LAYERS && e >= 0 && e < MAX_EXPERTS && step_hits_[l][e] > 0) {
                    return true;
                }
                return is_protected && is_protected(l, e);
            };
            int ev_l = -1, ev_e = -1;
            const int ev = vp.policy.evict_victim(
                effective_protected, &ev_l, &ev_e, step_.load(std::memory_order_acquire));
            if (ev < 0) {
                return out; // All VRAM slots are in-flight reserved or protected
            }
            if (ev_l >= 0 && ev_l < MAX_LAYERS && ev_e >= 0 && ev_e < MAX_EXPERTS) {
                const int32_t packed_ev = pack_vram_slot(pool_id, ev);
                vram_lut_[ev_l][ev_e].store(-1, std::memory_order_release);
                lut_dirty_.store(true, std::memory_order_release);
                if (on_vram_event_) on_vram_event_(ev_l, ev_e, packed_ev, false);
            }
        }

        const int slot_idx = vp.policy.reserve_free_slot(layer, expert);
        if (slot_idx < 0) return out;

        const uint64_t dev_base = vp.dev_base + size_t(slot_idx) * vp.stride;
        out.slot        = pack_vram_slot(pool_id, slot_idx);
        out.layer       = layer;
        out.expert      = expert;
        out.dev_ptrs[0] = dev_base;
        out.dev_ptrs[1] = dev_base + m.up_offset();
        out.dev_ptrs[2] = dev_base + m.down_offset();
        out.bytes[0]    = m.gate_expert_bytes;
        out.bytes[1]    = m.up_expert_bytes;
        out.bytes[2]    = m.down_expert_bytes;
        return out;
    }

    // Finalize an async NVMe -> VRAM promotion after CUDA DMA event completes.
    bool commit_async_vram_slot(int layer, int expert, int packed_slot) {
        if (layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS || packed_slot < 0) return false;

        std::lock_guard<std::mutex> lk(mtx_);
        if (!initialized_ || !has_real_vram()) return false;
        const int pool_id  = unpack_vram_pool(packed_slot);
        const int slot_idx = unpack_vram_slot(packed_slot);
        if (pool_id < 0 || pool_id >= 2 || (!dual_vram_pool_ && pool_id != 0)) return false;
        VramPool & vp = vram_pools_[pool_id];
        if (slot_idx < 0 || slot_idx >= vp.n_slots) return false;

        const uint64_t cur_step = step_.load(std::memory_order_acquire);
        const float boost = layer_importance(layer);
        if (!vp.policy.commit_reserved_slot(slot_idx, layer, expert, cur_step, boost)) {
            return false;
        }

        const LayerMeta & m = layer_meta_[layer];
        if (size_t(slot_idx) < vp.slot_meta.size()) {
            AtlasVramSlotMeta sm{};
            sm.gate_off  = 0u;
            sm.up_off    = uint32_t(m.up_offset());
            sm.down_off  = uint32_t(m.down_offset());
            sm.gate_type = int16_t(m.gate_type);
            sm.up_type   = int16_t(m.up_type);
            sm.down_type = int16_t(m.down_type);
            sm.pad       = 0u;
            vp.slot_meta[size_t(slot_idx)] = sm;
            vp.meta_dirty = true;
        }

        vram_lut_[layer][expert].store(packed_slot, std::memory_order_release);
        lut_dirty_.store(true, std::memory_order_release);
        dma_promoted_.fetch_add(1, std::memory_order_relaxed);
        h2d_bytes_copied_.fetch_add(
            m.gate_expert_bytes + m.up_expert_bytes + m.down_expert_bytes,
            std::memory_order_relaxed);
        if (on_vram_event_) on_vram_event_(layer, expert, packed_slot, true);
        return true;
    }

    // Release an in-flight reserved VRAM slot cleanly on DMA error or shutdown.
    void abort_async_vram_slot(int packed_slot) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!initialized_ || packed_slot < 0) return;
        const int pool_id  = unpack_vram_pool(packed_slot);
        const int slot_idx = unpack_vram_slot(packed_slot);
        if (pool_id < 0 || pool_id >= 2 || (!dual_vram_pool_ && pool_id != 0)) return;
        VramPool & vp = vram_pools_[pool_id];
        if (slot_idx < 0 || slot_idx >= vp.n_slots) return;
        vp.policy.abort_reserved_slot(slot_idx);
    }

    bool access_and_promote(int layer, int expert, bool promote_to_ram, bool promote_to_vram,
                            const std::function<bool(int, int)> & is_protected = nullptr) {
        if (layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cur_step = step_.load(std::memory_order_acquire);
        const float boost = layer_importance(layer);

        const int32_t vslot = vram_lut_[layer][expert].load(std::memory_order_acquire);
        if (vslot >= 0) {
            const int pid  = unpack_vram_pool(vslot);
            const int sidx = unpack_vram_slot(vslot);
            if (pid >= 0 && pid < 2) {
                vram_pools_[pid].policy.touch(sidx, cur_step, boost);
            }
            vram_hits_++;
            return true;
        }
        vram_misses_++;

        int32_t rslot = ram_lut_[layer][expert].load(std::memory_order_acquire);
        if (rslot >= 0) {
            ram_policy_.touch(rslot, cur_step, boost);
            ram_hits_++;
        } else {
            ram_misses_++;
            if (promote_to_ram && ram_slots_ > 0) {
                rslot = admit_ram_unlocked(layer, expert, boost, is_protected);
            }
        }

        const bool layer_vram_allowed = is_vram_layer_allowed(layer);
        if (promote_to_vram && layer_vram_allowed && vram_slots_ > 0 && vram_dev_base_ != 0) {
            const int new_vslot = admit_vram_unlocked(layer, expert, rslot, boost, is_protected, true);
            if (new_vslot >= 0) return true;
        }
        return false;
    }

    // Race-free two-phase promotion API (zero heap allocs, zero layer starvation):
    // During llama_decode, accumulate per-(layer, expert) access histograms without mutating active LUTs.
    // Between llama_decode calls, commit_pending_promotions() fills free VRAM/RAM slots immediately and
    // applies scan-resistant 2-hit admission + bounded replacement once caches are warm.
    void touch_or_queue_candidate(int layer, int expert, float score = 1.0f) {
        if (layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) return;
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cur_step = step_.load(std::memory_order_acquire);
        if (access_freq_[layer][expert] < 65535u) {
            access_freq_[layer][expert]++;
        }
        const float boost = layer_importance(layer) * std::max(0.25f, score);
        const int32_t vslot = vram_lut_[layer][expert].load(std::memory_order_acquire);
        if (vslot >= 0) {
            const int pid  = unpack_vram_pool(vslot);
            const int sidx = unpack_vram_slot(vslot);
            if (pid >= 0 && pid < 2) {
                vram_pools_[pid].policy.touch(sidx, cur_step, boost);
            }
            vram_hits_++;
            return;
        }
        vram_misses_++;
        const int32_t rslot = ram_lut_[layer][expert].load(std::memory_order_acquire);
        if (rslot >= 0) {
            ram_policy_.touch(rslot, cur_step, boost);
            ram_hits_++;
        } else {
            ram_misses_++;
        }
        if (step_hits_[layer][expert] == 0) {
            touched_pairs_.push_back({layer, expert});
        }
        step_hits_[layer][expert]++;
    }

    // Returns true if vram_lut changed (caller should sync vram_lut to CPU + CUDA).
    bool commit_pending_promotions(
            AdaptiveCpuShareController & share_ctrl,
            bool promote_ram,
            bool promote_vram,
            int max_vram_uploads = 48,
            const std::function<bool(int, int)> & is_protected = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (touched_pairs_.empty()) {
            return lut_dirty_.exchange(false, std::memory_order_acq_rel);
        }

        std::vector<PendingCandidate> unique_cands;
        unique_cands.reserve(touched_pairs_.size());
        for (const auto & p : touched_pairs_) {
            const uint32_t hits = step_hits_[p.first][p.second];
            step_hits_[p.first][p.second] = 0;
            if (hits == 0) continue;
            // Prioritize recurring experts across ALL 48 layers using cumulative frequency + step hits
            const float val = layer_importance(p.first) * (float(hits) + 0.5f * std::min<float>(float(access_freq_[p.first][p.second]), 16.0f));
            unique_cands.push_back({p.first, p.second, val});
        }
        touched_pairs_.clear();
        if (unique_cands.empty()) {
            return lut_dirty_.exchange(false, std::memory_order_acq_rel);
        }

        std::sort(unique_cands.begin(), unique_cands.end(), [](const PendingCandidate & a, const PendingCandidate & b) {
            return a.score > b.score;
        });

        bool vram_changed = false;
        int vram_uploaded = 0;
        int ram_uploaded  = 0;

        const bool has_ext_source = (external_expert_lease_ex_ && external_expert_release_) ||
                                    (external_expert_lease_ && external_expert_release_) ||
                                    bool(external_expert_source_);
        const bool vram_has_free = (vram_free_slots_unlocked() > 0);
        const bool ram_has_free  = (ram_policy_.free_slots() > 0);
        const int warm_replace_cap = has_ext_source ? 2 : 6;
        const int warm_vram_cap  = std::min<int>(max_vram_uploads, vram_has_free ? std::min<int>(vram_slots_, 256) : warm_replace_cap);
        const int warm_ram_cap   = ram_has_free ? std::min<int>(ram_slots_, 512) : 16;

        // Compute PR #30966 share budget on effective miss pool
        const int n_pool = std::min<int>(64, (int)unique_cands.size());
        const auto dec = share_ctrl.plan_misses(n_pool, 0ULL, std::max(1, vram_slots_), promote_vram);
        int vram_cap = 0;
        if (promote_vram) {
            if (vram_has_free) {
                vram_cap = std::min<int>(warm_vram_cap, (int)unique_cands.size());
            } else {
                const int by_share = std::max(1, dec.gpu_upload_count);
                vram_cap = std::min<int>(warm_vram_cap, by_share);
            }
        }

        std::vector<int64_t> active_ext_leases;
        const uint16_t min_vram_freq = (!vram_has_free && has_ext_source) ? 4 : 2;
        for (const auto & c : unique_cands) {
            int32_t rslot = ram_lut_[c.layer][c.expert].load(std::memory_order_acquire);
            if (rslot < 0 && promote_ram && ram_slots_ > 0 && ram_uploaded < warm_ram_cap) {
                if (ram_has_free || access_freq_[c.layer][c.expert] >= 2) {
                    rslot = admit_ram_unlocked(c.layer, c.expert, c.score, is_protected);
                    if (rslot >= 0) ram_uploaded++;
                }
            }
            const bool layer_vram_allowed = is_vram_layer_allowed(c.layer);
            if (promote_vram && layer_vram_allowed && vram_slots_ > 0 && vram_dev_base_ != 0 &&
                vram_lut_[c.layer][c.expert].load(std::memory_order_acquire) < 0 && vram_uploaded < vram_cap) {
                // Scan-resistant 2-hit (or 4-hit Zero-H2D external) admission once VRAM is full
                if (vram_has_free || access_freq_[c.layer][c.expert] >= min_vram_freq) {
                    const int new_vslot = admit_vram_unlocked(c.layer, c.expert, rslot, c.score, is_protected, false, &active_ext_leases);
                    if (new_vslot >= 0) {
                        vram_uploaded++;
                        vram_changed = true;
                    }
                }
            }
        }
        if (vram_uploaded > 0 && h2d_stream_) {
            CudaDriverMemBridge::sync_stream(h2d_stream_);
        }
        if (external_expert_release_) {
            for (int64_t tok : active_ext_leases) {
                if (tok >= 0) external_expert_release_(tok);
            }
        }
        const bool was_dirty = lut_dirty_.exchange(false, std::memory_order_acq_rel);
        return vram_changed || was_dirty;
    }

    /** Seed empty Tier-0 VRAM slots from ranked warm experts without inflating miss counters. */
    size_t seed_vram_from_ranking(const std::vector<std::pair<int, int>> & ranked, size_t max_slots = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!initialized_ || !has_real_vram() || vram_used_unlocked() > 0 || ranked.empty()) {
            return 0;
        }
        size_t limit = (size_t(vram_slots_) * 60ULL) / 100ULL;
        if (max_slots > 0) {
            limit = std::min(limit, max_slots);
        }
        if (limit == 0) {
            return 0;
        }
        std::vector<int64_t> active_ext_leases;
        size_t seeded = 0;
        for (const auto & p : ranked) {
            if (seeded >= limit || vram_free_slots_unlocked() == 0) {
                break;
            }
            const int l = p.first;
            const int e = p.second;
            if (l < 0 || l >= MAX_LAYERS || e < 0 || e >= MAX_EXPERTS) continue;
            if (!is_vram_layer_allowed(l)) continue;
            if (vram_lut_[l][e].load(std::memory_order_acquire) >= 0) continue;
            const int32_t rslot = ram_lut_[l][e].load(std::memory_order_acquire);
            if (admit_vram_unlocked(l, e, rslot, layer_importance(l), nullptr, false, &active_ext_leases) >= 0) {
                ++seeded;
            }
        }
        if (seeded > 0) {
            if (h2d_stream_) {
                CudaDriverMemBridge::sync_stream(h2d_stream_);
            }
            lut_dirty_.store(true, std::memory_order_release);
        }
        if (external_expert_release_) {
            for (int64_t tok : active_ext_leases) {
                if (tok >= 0) external_expert_release_(tok);
            }
        }
        return seeded;
    }

    /** Resolve host pointers/sizes with an explicit external slot pin lease (must call release_host_expert_lease). */
    bool acquire_host_expert_lease(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3], int64_t * out_lease) const {
        if (out_lease) *out_lease = -1;
        if (!initialized_ || layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) {
            return false;
        }
        const LayerMeta & m = layer_meta_[layer];
        if (m.up_expert_bytes == 0 || m.down_expert_bytes == 0) {
            return false;
        }
        const bool has_gate = (m.gate_expert_bytes > 0);
        const int32_t rslot = ram_lut_[layer][expert].load(std::memory_order_acquire);
        if (rslot >= 0 && ram_host_base_) {
            const uint8_t * base = ram_host_base_ + size_t(rslot) * slot_stride_bytes_;
            out_ptrs[0]  = has_gate ? base : nullptr;
            out_sizes[0] = m.gate_expert_bytes;
            const size_t off1 = align256(m.gate_expert_bytes);
            out_ptrs[1]  = base + off1;
            out_sizes[1] = m.up_expert_bytes;
            const size_t off2 = off1 + align256(m.up_expert_bytes);
            out_ptrs[2]  = base + off2;
            out_sizes[2] = m.down_expert_bytes;
            return true;
        }
        if (external_expert_lease_ && external_expert_release_) {
            const int64_t tok = external_expert_lease_(layer, expert, out_ptrs, out_sizes);
            if (tok >= 0) {
                const bool ok = (!has_gate || out_ptrs[0]) && out_ptrs[1] && out_ptrs[2] &&
                                out_sizes[0] == m.gate_expert_bytes &&
                                out_sizes[1] == m.up_expert_bytes &&
                                out_sizes[2] == m.down_expert_bytes;
                if (!ok) {
                    external_expert_release_(tok);
                    return false;
                }
                if (out_lease) *out_lease = tok;
                return true;
            }
            return false;
        }
        if (external_expert_source_ && external_expert_source_(layer, expert, out_ptrs, out_sizes)) {
            return (!has_gate || out_ptrs[0]) && out_ptrs[1] && out_ptrs[2] &&
                   out_sizes[0] == m.gate_expert_bytes &&
                   out_sizes[1] == m.up_expert_bytes &&
                   out_sizes[2] == m.down_expert_bytes;
        }
        if ((!has_gate || m.gate_base) && m.up_base && m.down_base) {
            out_ptrs[0]  = has_gate ? (m.gate_base + size_t(expert) * m.gate_expert_bytes) : nullptr;
            out_sizes[0] = m.gate_expert_bytes;
            out_ptrs[1]  = m.up_base + size_t(expert) * m.up_expert_bytes;
            out_sizes[1] = m.up_expert_bytes;
            out_ptrs[2]  = m.down_base + size_t(expert) * m.down_expert_bytes;
            out_sizes[2] = m.down_expert_bytes;
            return true;
        }
        return false;
    }

    void release_host_expert_lease(int64_t lease) const {
        if (lease >= 0 && external_expert_release_) {
            external_expert_release_(lease);
        }
    }

    /** Resolve host pointers/sizes for Co-Exec miss staging (RAM cache -> external arena -> mmap). */
    bool get_host_expert_ptrs(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3]) const {
        if (!initialized_ || layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) {
            return false;
        }
        const LayerMeta & m = layer_meta_[layer];
        if (m.up_expert_bytes == 0 || m.down_expert_bytes == 0) {
            return false;
        }
        const bool has_gate = (m.gate_expert_bytes > 0);
        const int32_t rslot = ram_lut_[layer][expert].load(std::memory_order_acquire);
        if (rslot >= 0 && ram_host_base_) {
            const uint8_t * base = ram_host_base_ + size_t(rslot) * slot_stride_bytes_;
            out_ptrs[0]  = has_gate ? base : nullptr;
            out_sizes[0] = m.gate_expert_bytes;
            const size_t off1 = align256(m.gate_expert_bytes);
            out_ptrs[1]  = base + off1;
            out_sizes[1] = m.up_expert_bytes;
            const size_t off2 = off1 + align256(m.up_expert_bytes);
            out_ptrs[2]  = base + off2;
            out_sizes[2] = m.down_expert_bytes;
            return true;
        }
        if (external_expert_source_ && external_expert_source_(layer, expert, out_ptrs, out_sizes)) {
            return (!has_gate || out_ptrs[0]) && out_ptrs[1] && out_ptrs[2] &&
                   (!has_gate || out_sizes[0] > 0) && out_sizes[1] > 0 && out_sizes[2] > 0;
        }
        if ((!has_gate || m.gate_base) && m.up_base && m.down_base) {
            out_ptrs[0]  = has_gate ? (m.gate_base + size_t(expert) * m.gate_expert_bytes) : nullptr;
            out_sizes[0] = m.gate_expert_bytes;
            out_ptrs[1]  = m.up_base + size_t(expert) * m.up_expert_bytes;
            out_sizes[1] = m.up_expert_bytes;
            out_ptrs[2]  = m.down_base + size_t(expert) * m.down_expert_bytes;
            out_sizes[2] = m.down_expert_bytes;
            return true;
        }
        return false;
    }

    /** Resolve extended host pointers/sizes/types/alignment with explicit external pin lease. */
    bool acquire_host_expert_lease_ex(int layer, int expert, ExternalExpertInfo & out_info, int64_t * out_lease) const {
        out_info = ExternalExpertInfo{};
        if (out_lease) *out_lease = -1;
        if (!initialized_ || layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) {
            return false;
        }
        const LayerMeta & m = layer_meta_[layer];
        const int32_t rslot = ram_lut_[layer][expert].load(std::memory_order_acquire);
        if (rslot >= 0 && ram_host_base_ &&
            m.gate_expert_bytes > 0 && m.up_expert_bytes > 0 && m.down_expert_bytes > 0) {
            const uint8_t * base = ram_host_base_ + size_t(rslot) * slot_stride_bytes_;
            const size_t off1 = align256(m.gate_expert_bytes);
            const size_t off2 = off1 + align256(m.up_expert_bytes);
            out_info.ptrs[0]     = base;
            out_info.ptrs[1]     = base + off1;
            out_info.ptrs[2]     = base + off2;
            out_info.sizes[0]    = m.gate_expert_bytes;
            out_info.sizes[1]    = m.up_expert_bytes;
            out_info.sizes[2]    = m.down_expert_bytes;
            out_info.types[0]    = m.gate_type;
            out_info.types[1]    = m.up_type;
            out_info.types[2]    = m.down_type;
            out_info.aligned_256 = true;
            out_info.total_256   = off2 + align256(m.down_expert_bytes);
            out_info.host_pinned = false;
            return true;
        }
        if (external_expert_lease_ex_ && external_expert_release_) {
            const int64_t tok = external_expert_lease_ex_(layer, expert, out_info);
            if (tok >= 0) {
                const bool ok = out_info.ptrs[0] && out_info.ptrs[1] && out_info.ptrs[2] &&
                                out_info.sizes[0] > 0 && out_info.sizes[1] > 0 && out_info.sizes[2] > 0 &&
                                out_info.types[0] >= 0 && out_info.types[1] >= 0 && out_info.types[2] >= 0;
                if (!ok) {
                    external_expert_release_(tok);
                    out_info = ExternalExpertInfo{};
                    return false;
                }
                if (out_lease) *out_lease = tok;
                return true;
            }
            return false;
        }
        if (acquire_host_expert_lease(layer, expert, out_info.ptrs, out_info.sizes, out_lease)) {
            out_info.types[0]    = m.gate_type;
            out_info.types[1]    = m.up_type;
            out_info.types[2]    = m.down_type;
            out_info.aligned_256 = false;
            out_info.total_256   = align256(out_info.sizes[0]) + align256(out_info.sizes[1]) + align256(out_info.sizes[2]);
            out_info.host_pinned = false;
            return true;
        }
        return false;
    }

    bool has_real_vram() const { return vram_dev_base_ != 0 && vram_slots_ > 0; }
    bool has_real_ram()  const { return ram_host_base_ != nullptr && ram_slots_ > 0; }
    bool is_dual_vram_pool() const { return dual_vram_pool_; }
    int  vram_slots()    const { return vram_slots_; }
    int  vram_pool_slots(int pool_id) const {
        return (pool_id >= 0 && pool_id < 2) ? vram_pools_[pool_id].n_slots : 0;
    }
    size_t vram_pool_stride(int pool_id) const {
        return (pool_id >= 0 && pool_id < 2) ? vram_pools_[pool_id].stride : 0;
    }
    uint64_t vram_pool_dev_base(int pool_id) const {
        return (pool_id >= 0 && pool_id < 2) ? vram_pools_[pool_id].dev_base : 0;
    }
    const AtlasVramSlotMeta * vram_pool_slot_meta(int pool_id) const {
        if (pool_id < 0 || pool_id >= 2 || vram_pools_[pool_id].slot_meta.empty()) return nullptr;
        return vram_pools_[pool_id].slot_meta.data();
    }
    bool copy_vram_pool_slot_meta(int pool_id, std::vector<AtlasVramSlotMeta> & out, bool only_if_dirty = false) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (pool_id < 0 || pool_id >= 2 || vram_pools_[pool_id].slot_meta.empty()) return false;
        if (only_if_dirty && !vram_pools_[pool_id].meta_dirty) return false;
        const auto & src = vram_pools_[pool_id].slot_meta;
        out.resize(src.size());
        std::memcpy(out.data(), src.data(), src.size() * sizeof(AtlasVramSlotMeta));
        vram_pools_[pool_id].meta_dirty = false;
        return true;
    }
    bool is_vram_meta_dirty(int pool_id) const {
        std::lock_guard<std::mutex> lk(mtx_);
        return (pool_id >= 0 && pool_id < 2) ? vram_pools_[pool_id].meta_dirty : false;
    }
    size_t vram_total_bytes() const { return vram_total_bytes_; }
    int  ram_slots()     const { return ram_slots_; }
    int  vram_used()     const {
        std::lock_guard<std::mutex> lk(mtx_);
        return vram_used_unlocked();
    }
    int  vram_reserved() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return vram_pools_[0].policy.reserved_slots() +
               (dual_vram_pool_ ? vram_pools_[1].policy.reserved_slots() : 0);
    }
    bool is_vram_slot_reserved(int packed_slot) const {
        std::lock_guard<std::mutex> lk(mtx_);
        if (packed_slot < 0) return false;
        const int pid  = unpack_vram_pool(packed_slot);
        const int sidx = unpack_vram_slot(packed_slot);
        if (pid < 0 || pid >= 2 || (!dual_vram_pool_ && pid != 0)) return false;
        return vram_pools_[pid].policy.is_slot_reserved(sidx);
    }
    int  ram_used()      const { return ram_policy_.used_slots(); }
    size_t slot_stride_bytes() const { return slot_stride_bytes_; }
    uint64_t vram_dev_base()   const { return vram_dev_base_; }
    bool is_ram_locked()       const { return ram_locked_; }
    uint64_t vram_hits()   const { return vram_hits_; }
    uint64_t vram_misses() const { return vram_misses_; }
    uint64_t ram_hits()    const { return ram_hits_; }
    uint64_t ram_misses()  const { return ram_misses_; }
    uint64_t h2d_bytes()   const { return h2d_bytes_copied_.load(std::memory_order_relaxed); }
    uint64_t vram_bytes_copied() const { return h2d_bytes_copied_.load(std::memory_order_relaxed); }
    uint64_t h2d_1copy_uploads()  const { return h2d_1copy_uploads_.load(std::memory_order_relaxed); }
    uint64_t h2d_3copy_uploads()  const { return h2d_3copy_uploads_.load(std::memory_order_relaxed); }
    uint64_t h2d_pinned_uploads() const { return h2d_pinned_uploads_.load(std::memory_order_relaxed); }
    void reset_h2d_stats() noexcept {
        h2d_1copy_uploads_.store(0, std::memory_order_relaxed);
        h2d_3copy_uploads_.store(0, std::memory_order_relaxed);
        h2d_pinned_uploads_.store(0, std::memory_order_relaxed);
    }
    uint64_t ram_bytes()   const { return ram_bytes_copied_; }
    uint64_t get_dma_promoted() const { return dma_promoted_.load(std::memory_order_relaxed); }

    MappedRouterMailboxRing & mailbox() { return mailbox_; }
    const int32_t * vram_lut_flat() const {
        static_assert(sizeof(std::atomic<int32_t>) == sizeof(int32_t),
                      "std::atomic<int32_t> must match int32_t size");
        static_assert(sizeof(vram_lut_) == MAX_LAYERS * MAX_EXPERTS * sizeof(int32_t),
                      "vram_lut must be contiguous");
        return reinterpret_cast<const int32_t *>(&vram_lut_[0][0]);
    }

private:
    struct VramPool {
        uint64_t                       dev_base   = 0;
        size_t                         stride     = 0;
        int                            n_slots    = 0;
        ClassLRUPolicy                 policy;
        std::vector<AtlasVramSlotMeta> slot_meta;
        bool                           meta_dirty = false;
    };

    int select_vram_pool_for_bytes(size_t needed_bytes) const noexcept {
        if (needed_bytes == 0) return -1;
        if (vram_pools_[0].n_slots > 0 && vram_pools_[0].dev_base != 0 && needed_bytes <= vram_pools_[0].stride) {
            return 0;
        }
        if (dual_vram_pool_ && vram_pools_[1].n_slots > 0 && vram_pools_[1].dev_base != 0 && needed_bytes <= vram_pools_[1].stride) {
            return 1;
        }
        return -1;
    }

    bool is_reserved_any_pool_unlocked(int layer, int expert) const {
        if (vram_pools_[0].policy.is_reserved_key(layer, expert)) return true;
        if (dual_vram_pool_ && vram_pools_[1].policy.is_reserved_key(layer, expert)) return true;
        return false;
    }

    int vram_free_slots_unlocked() const {
        return vram_pools_[0].policy.free_slots() +
               (dual_vram_pool_ ? vram_pools_[1].policy.free_slots() : 0);
    }

    int vram_used_unlocked() const {
        return vram_pools_[0].policy.used_slots() +
               (dual_vram_pool_ ? vram_pools_[1].policy.used_slots() : 0);
    }

    mutable std::mutex mtx_;
    bool initialized_ = false;
    std::atomic<uint64_t> step_{0};
    std::atomic<bool>     forward_pass_active_{false};
    size_t slot_stride_bytes_ = 0;

    int vram_slots_ = 0;
    size_t vram_total_bytes_ = 0;
    uint64_t vram_dev_base_ = 0;
    bool dual_vram_pool_ = false;
    void * h2d_stream_ = nullptr;
    VramPool vram_pools_[2];

    int ram_slots_ = 0;
    uint8_t * ram_host_base_ = nullptr;
    bool ram_locked_ = false;
    ClassLRUPolicy ram_policy_;

    std::atomic<int32_t> vram_lut_[MAX_LAYERS][MAX_EXPERTS];
    std::atomic<int32_t> ram_lut_[MAX_LAYERS][MAX_EXPERTS];
    uint16_t access_freq_[MAX_LAYERS][MAX_EXPERTS] = {};
    uint32_t step_hits_[MAX_LAYERS][MAX_EXPERTS] = {};
    std::vector<std::pair<int, int>> touched_pairs_;
    LayerMeta layer_meta_[MAX_LAYERS];

    MappedRouterMailboxRing mailbox_;
    SlotEventCallback on_ram_event_;
    SlotEventCallback on_vram_event_;
    ExternalExpertSourceFn  external_expert_source_;
    ExternalExpertLeaseFn   external_expert_lease_;
    ExternalExpertLeaseExFn external_expert_lease_ex_;
    ExternalExpertReleaseFn external_expert_release_;

    uint64_t vram_hits_ = 0;
    uint64_t vram_misses_ = 0;
    uint64_t ram_hits_ = 0;
    uint64_t ram_misses_ = 0;
    std::atomic<uint64_t> h2d_bytes_copied_{0};
    std::atomic<uint64_t> h2d_1copy_uploads_{0};
    std::atomic<uint64_t> h2d_3copy_uploads_{0};
    std::atomic<uint64_t> h2d_pinned_uploads_{0};
    uint64_t ram_bytes_copied_ = 0;
    std::atomic<uint64_t> vram_layer_mask_lo_{~0ULL};
    std::atomic<uint64_t> vram_layer_mask_hi_{~0ULL};
    std::atomic<bool>     lut_dirty_{false};
    std::atomic<uint64_t> dma_promoted_{0};

    struct PendingCandidate {
        int   layer  = 0;
        int   expert = 0;
        float score  = 1.0f;
    };

    static inline size_t align256(size_t x) {
        return (x + 255ULL) & ~size_t(255ULL);
    }

    static inline float layer_importance(int layer) {
        if (layer < 2 || (layer >= 15 && layer <= 30) || layer >= 44) return 1.25f;
        return 1.0f;
    }

    static uint8_t * alloc_locked_ram(size_t bytes, bool & out_locked) {
        out_locked = false;
        if (bytes == 0) return nullptr;
#if defined(_WIN32)
        void * p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p) {
            out_locked = (VirtualLock(p, bytes) != 0);
            return static_cast<uint8_t *>(p);
        }
#else
        const size_t aligned = (bytes + 4095ULL) & ~size_t(4095ULL);
        void * p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED && p != nullptr) {
            madvise(p, aligned, MADV_HUGEPAGE);
            out_locked = (mlock(p, std::min<size_t>(aligned, 512ULL * 1024 * 1024)) == 0);
            return static_cast<uint8_t *>(p);
        }
#endif
        return nullptr;
    }

    static void free_locked_ram(uint8_t * p, size_t bytes) {
        if (!p || bytes == 0) return;
#if defined(_WIN32)
        VirtualUnlock(p, bytes);
        VirtualFree(p, 0, MEM_RELEASE);
#else
        const size_t aligned = (bytes + 4095ULL) & ~size_t(4095ULL);
        munlock(p, std::min<size_t>(aligned, 512ULL * 1024 * 1024));
        munmap(p, aligned);
#endif
    }

    int admit_ram_unlocked(int layer, int expert, float boost,
                           const std::function<bool(int, int)> & is_protected) {
        const LayerMeta & m = layer_meta_[layer];
        const size_t needed = m.slot_bytes();
        if (needed == 0 || needed > slot_stride_bytes_) return -1;

        const uint64_t cur_step = step_.load(std::memory_order_acquire);
        if (ram_policy_.free_slots() == 0) {
            int ev_l = -1, ev_e = -1;
            const int ev = ram_policy_.evict_victim(is_protected, &ev_l, &ev_e, cur_step);
            if (ev >= 0 && ev_l >= 0 && ev_e >= 0) {
                ram_lut_[ev_l][ev_e].store(-1, std::memory_order_release);
                if (on_ram_event_) on_ram_event_(ev_l, ev_e, ev, false);
            }
        }
        const int rslot = ram_policy_.admit(layer, expert, cur_step, boost);
        if (rslot < 0) return -1;

        uint8_t * dst = ram_host_base_ + size_t(rslot) * slot_stride_bytes_;
        size_t off = 0;
        if (m.gate_base && m.gate_expert_bytes > 0) {
            std::memcpy(dst + off, m.gate_base + size_t(expert) * m.gate_expert_bytes, m.gate_expert_bytes);
            off += align256(m.gate_expert_bytes);
        }
        if (m.up_base && m.up_expert_bytes > 0) {
            std::memcpy(dst + off, m.up_base + size_t(expert) * m.up_expert_bytes, m.up_expert_bytes);
            off += align256(m.up_expert_bytes);
        }
        if (m.down_base && m.down_expert_bytes > 0) {
            std::memcpy(dst + off, m.down_base + size_t(expert) * m.down_expert_bytes, m.down_expert_bytes);
            off += align256(m.down_expert_bytes);
        }
        ram_bytes_copied_ += m.gate_expert_bytes + m.up_expert_bytes + m.down_expert_bytes;
        ram_lut_[layer][expert].store(rslot, std::memory_order_release);
        if (on_ram_event_) on_ram_event_(layer, expert, rslot, true);
        return rslot;
    }

    int admit_vram_unlocked(int layer, int expert, int rslot, float boost,
                            const std::function<bool(int, int)> & is_protected,
                            bool sync_now = true,
                            std::vector<int64_t> * deferred_leases = nullptr) {
        if (is_reserved_any_pool_unlocked(layer, expert)) return -1;
        const LayerMeta & m = layer_meta_[layer];

        ExternalExpertInfo info{};
        int64_t lease_tok = -1;
        const bool from_ram_cache = (rslot >= 0 && ram_host_base_ != nullptr);
        const bool use_ext_lease_ex = !from_ram_cache && external_expert_lease_ex_ && external_expert_release_;
        const bool use_ext_lease    = !from_ram_cache && !use_ext_lease_ex && external_expert_lease_ && external_expert_release_;
        const bool use_ext_legacy   = !from_ram_cache && !use_ext_lease_ex && !use_ext_lease && external_expert_source_;
        auto release_lease_now = [&]() {
            if (lease_tok >= 0 && external_expert_release_) {
                external_expert_release_(lease_tok);
                lease_tok = -1;
            }
        };

        if (from_ram_cache) {
            if (m.gate_expert_bytes == 0 || m.up_expert_bytes == 0 || m.down_expert_bytes == 0) return -1;
            const uint8_t * src_ram = ram_host_base_ + size_t(rslot) * slot_stride_bytes_;
            const size_t off1 = align256(m.gate_expert_bytes);
            const size_t off2 = off1 + align256(m.up_expert_bytes);
            info.ptrs[0]     = src_ram;
            info.ptrs[1]     = src_ram + off1;
            info.ptrs[2]     = src_ram + off2;
            info.sizes[0]    = m.gate_expert_bytes;
            info.sizes[1]    = m.up_expert_bytes;
            info.sizes[2]    = m.down_expert_bytes;
            info.types[0]    = m.gate_type;
            info.types[1]    = m.up_type;
            info.types[2]    = m.down_type;
            info.aligned_256 = true;
            info.total_256   = off2 + align256(m.down_expert_bytes);
            info.host_pinned = false;
        } else if (use_ext_lease_ex) {
            lease_tok = external_expert_lease_ex_(layer, expert, info);
            if (lease_tok < 0) {
                return -1; // Zero-mmap & pre-eviction guard: never evict a warm VRAM expert if source is cold
            }
            if (!info.ptrs[0] || !info.ptrs[1] || !info.ptrs[2] ||
                info.sizes[0] == 0 || info.sizes[1] == 0 || info.sizes[2] == 0 ||
                info.types[0] < 0 || info.types[1] < 0 || info.types[2] < 0) {
                release_lease_now();
                return -1;
            }
        } else if (use_ext_lease) {
            lease_tok = external_expert_lease_(layer, expert, info.ptrs, info.sizes);
            if (lease_tok < 0) {
                return -1; // Zero-mmap & pre-eviction guard: never evict a warm VRAM expert if source is cold
            }
            if (!info.ptrs[0] || !info.ptrs[1] || !info.ptrs[2] ||
                (info.sizes[0] != m.gate_expert_bytes) ||
                (info.sizes[1] != m.up_expert_bytes) ||
                (info.sizes[2] != m.down_expert_bytes)) {
                release_lease_now();
                return -1; // Shape/type safety guard against overridden non-2bit layer mismatch
            }
            info.types[0] = m.gate_type;
            info.types[1] = m.up_type;
            info.types[2] = m.down_type;
        } else if (use_ext_legacy) {
            if (!external_expert_source_(layer, expert, info.ptrs, info.sizes)) {
                return -1; // Zero-mmap & pre-eviction guard: never evict a warm VRAM expert if source is cold
            }
            if (!info.ptrs[0] || !info.ptrs[1] || !info.ptrs[2] ||
                (info.sizes[0] != m.gate_expert_bytes) ||
                (info.sizes[1] != m.up_expert_bytes) ||
                (info.sizes[2] != m.down_expert_bytes)) {
                return -1; // Shape/type safety guard against overridden non-2bit layer mismatch
            }
            info.types[0] = m.gate_type;
            info.types[1] = m.up_type;
            info.types[2] = m.down_type;
        } else {
            if (!m.gate_base || !m.up_base || !m.down_base ||
                m.gate_expert_bytes == 0 || m.up_expert_bytes == 0 || m.down_expert_bytes == 0) {
                return -1;
            }
            info.ptrs[0]  = m.gate_base + size_t(expert) * m.gate_expert_bytes;
            info.ptrs[1]  = m.up_base   + size_t(expert) * m.up_expert_bytes;
            info.ptrs[2]  = m.down_base + size_t(expert) * m.down_expert_bytes;
            info.sizes[0] = m.gate_expert_bytes;
            info.sizes[1] = m.up_expert_bytes;
            info.sizes[2] = m.down_expert_bytes;
            info.types[0] = m.gate_type;
            info.types[1] = m.up_type;
            info.types[2] = m.down_type;
        }

        const size_t up_off    = align256(info.sizes[0]);
        const size_t down_off  = up_off + align256(info.sizes[1]);
        const size_t total_256 = down_off + align256(info.sizes[2]);
        const int pool_id = select_vram_pool_for_bytes(total_256);
        if (pool_id < 0) {
            release_lease_now();
            return -1;
        }
        VramPool & vp = vram_pools_[pool_id];

        const uint64_t cur_step = step_.load(std::memory_order_acquire);
        if (vp.policy.free_slots() == 0) {
            int ev_l = -1, ev_e = -1;
            const int ev = vp.policy.evict_victim(is_protected, &ev_l, &ev_e, cur_step);
            if (ev >= 0 && ev_l >= 0 && ev_e >= 0) {
                const int32_t packed_ev = pack_vram_slot(pool_id, ev);
                vram_lut_[ev_l][ev_e].store(-1, std::memory_order_release);
                if (on_vram_event_) on_vram_event_(ev_l, ev_e, packed_ev, false);
            }
        }

        const int slot_idx = vp.policy.admit(layer, expert, cur_step, boost);
        if (slot_idx < 0) {
            release_lease_now();
            return -1;
        }

        const uint64_t dev_dst = vp.dev_base + size_t(slot_idx) * vp.stride;
        const bool can_1copy =
            info.aligned_256 &&
            info.ptrs[0] != nullptr &&
            static_cast<const uint8_t *>(info.ptrs[1]) == static_cast<const uint8_t *>(info.ptrs[0]) + up_off &&
            static_cast<const uint8_t *>(info.ptrs[2]) == static_cast<const uint8_t *>(info.ptrs[0]) + down_off &&
            (info.total_256 == 0 || info.total_256 == total_256) &&
            total_256 <= vp.stride;

        bool copied = false;
        if (can_1copy) {
            copied = CudaDriverMemBridge::copy_h2d_async(dev_dst, info.ptrs[0], total_256, h2d_stream_);
            if (copied) {
                h2d_bytes_copied_.fetch_add(total_256, std::memory_order_relaxed);
                h2d_1copy_uploads_.fetch_add(1, std::memory_order_relaxed);
                if (info.host_pinned) h2d_pinned_uploads_.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            bool ok = true;
            if (info.ptrs[0] && info.sizes[0] > 0) {
                ok &= CudaDriverMemBridge::copy_h2d_async(dev_dst, info.ptrs[0], info.sizes[0], h2d_stream_);
            }
            if (ok && info.ptrs[1] && info.sizes[1] > 0) {
                ok &= CudaDriverMemBridge::copy_h2d_async(dev_dst + up_off, info.ptrs[1], info.sizes[1], h2d_stream_);
            }
            if (ok && info.ptrs[2] && info.sizes[2] > 0) {
                ok &= CudaDriverMemBridge::copy_h2d_async(dev_dst + down_off, info.ptrs[2], info.sizes[2], h2d_stream_);
            }
            copied = ok;
            if (copied) {
                h2d_bytes_copied_.fetch_add(
                    info.sizes[0] + info.sizes[1] + info.sizes[2],
                    std::memory_order_relaxed);
                h2d_3copy_uploads_.fetch_add(1, std::memory_order_relaxed);
                if (info.host_pinned) h2d_pinned_uploads_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!copied) {
            release_lease_now();
            vp.policy.release(slot_idx);
            return -1;
        }
        if (sync_now || (lease_tok >= 0 && deferred_leases == nullptr)) {
            if (h2d_stream_) {
                CudaDriverMemBridge::sync_stream(h2d_stream_);
            }
            release_lease_now();
        } else if (lease_tok >= 0 && deferred_leases != nullptr) {
            deferred_leases->push_back(lease_tok);
            lease_tok = -1;
        }

        if (size_t(slot_idx) < vp.slot_meta.size()) {
            AtlasVramSlotMeta sm{};
            sm.gate_off  = 0u;
            sm.up_off    = uint32_t(up_off);
            sm.down_off  = uint32_t(down_off);
            sm.gate_type = int16_t(info.types[0]);
            sm.up_type   = int16_t(info.types[1]);
            sm.down_type = int16_t(info.types[2]);
            sm.pad       = 0u;
            vp.slot_meta[size_t(slot_idx)] = sm;
            vp.meta_dirty = true;
        }

        const int32_t packed = pack_vram_slot(pool_id, slot_idx);
        vram_lut_[layer][expert].store(packed, std::memory_order_release);
        lut_dirty_.store(true, std::memory_order_release);
        if (on_vram_event_) on_vram_event_(layer, expert, packed, true);
        return packed;
    }

    void shutdown_unlocked() {
        forward_pass_active_.store(false, std::memory_order_release);
        mailbox_.release();
        if (h2d_stream_) {
            CudaDriverMemBridge::destroy_stream(h2d_stream_);
            h2d_stream_ = nullptr;
        }
        if (vram_dev_base_) {
            CudaDriverMemBridge::free_device(vram_dev_base_);
            vram_dev_base_ = 0;
        }
        if (ram_host_base_) {
            free_locked_ram(ram_host_base_, size_t(ram_slots_) * slot_stride_bytes_);
            ram_host_base_ = nullptr;
        }
        vram_pools_[0] = VramPool{};
        vram_pools_[1] = VramPool{};
        dual_vram_pool_ = false;
        vram_total_bytes_ = 0;
        ram_policy_.init(0);
        lut_dirty_.store(false, std::memory_order_release);
        vram_slots_ = 0;
        ram_slots_  = 0;
        ram_locked_ = false;
        initialized_ = false;
    }
};

inline uint64_t compute_concentrated_vram_layer_mask(
        const std::vector<UnifiedTieredExpertCache::LayerMeta> & metas,
        size_t vram_budget_bytes,
        size_t * out_vram_stride) {
    struct LayerCand {
        size_t bytes;
        int layer;
    };
    std::vector<LayerCand> cands;
    const int n_layers = std::min<int>(64, std::min<int>(UnifiedTieredExpertCache::MAX_LAYERS, int(metas.size())));
    cands.reserve(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        const auto & m = metas[size_t(l)];
        const size_t sb = m.slot_bytes();
        const bool types_ok = (m.gate_type >= 0 && m.up_type >= 0 && m.down_type >= 0) ||
                              (m.gate_type < 0 && m.up_type < 0 && m.down_type < 0 && m.n_embd > 0 && m.n_ff > 0);
        if (sb > 0 && types_ok) {
            cands.push_back({sb, l});
        }
    }
    if (cands.empty() || vram_budget_bytes == 0) {
        if (out_vram_stride) *out_vram_stride = 0;
        return 0ULL;
    }
    std::sort(cands.begin(), cands.end(), [](const LayerCand & a, const LayerCand & b) {
        if (a.bytes != b.bytes) return a.bytes < b.bytes;
        return a.layer < b.layer;
    });
    auto align256_fn = [](size_t x) -> size_t { return (x + 255ULL) & ~size_t(255ULL); };
    const int max_n = int(cands.size());
    const int min_n = std::min<int>(6, max_n);
    int best_n = 0;
    size_t best_eff = 0;
    for (int n = max_n; n >= min_n; --n) {
        const size_t stride_n = std::max<size_t>(4096ULL, align256_fn(cands[size_t(n - 1)].bytes));
        const size_t slots_n = vram_budget_bytes / stride_n;
        if (slots_n >= size_t(32) * size_t(n)) {
            const size_t eff = std::min<size_t>(slots_n, size_t(n) * 128ULL);
            if (eff > best_eff) {
                best_eff = eff;
                best_n = n;
            }
        }
    }
    if (best_n == 0) {
        for (int n = min_n; n >= 1; --n) {
            const size_t stride_n = std::max<size_t>(4096ULL, align256_fn(cands[size_t(n - 1)].bytes));
            if (vram_budget_bytes / stride_n >= size_t(std::max(1, n))) {
                best_n = n;
                break;
            }
        }
    }
    if (best_n == 0) {
        if (out_vram_stride) *out_vram_stride = 0;
        return 0ULL;
    }
    uint64_t mask = 0ULL;
    size_t max_b = 0;
    for (int i = 0; i < best_n; ++i) {
        mask |= (1ULL << cands[size_t(i)].layer);
        if (cands[size_t(i)].bytes > max_b) max_b = cands[size_t(i)].bytes;
    }
    if (out_vram_stride) *out_vram_stride = std::max<size_t>(4096ULL, align256_fn(max_b));
    return mask;
}

} // namespace atlas
