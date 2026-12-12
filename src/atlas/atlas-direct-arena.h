#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "atlas-iouring-dma.h"

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#  include <malloc.h>
#  include <sys/stat.h>
#else
#  include <errno.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  if defined(__linux__)
#    include <sys/vfs.h>
#  endif
#  include <unistd.h>
#endif

namespace atlas {

// ---------------------------------------------------------------------------
// Tendou v0.17.0 — Contiguous 4 KiB-Aligned .aexp Direct Managed RAM Arena
//
// Design:
//   - Parses .aexp 64B header + 48B per-(layer, expert) directory entries.
//   - Allocates a 4 KiB-aligned host RAM arena (_aligned_malloc on Windows,
//     posix_memalign + MADV_HUGEPAGE on Linux) with ZERO mmap/mlock page-cache
//     pollution of Shard 1.
//   - Direct unbuffered async NVMe reads straight into final arena slots:
//       * Windows 11: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED (8 workers)
//       * Kubuntu/Linux: O_DIRECT + 8-worker ::pread pool (ext4 & ntfs3 safe)
//   - 2-hit protected SLRU (20% probationary / 80% protected) + 128x512 resident
//     bitset + per-expert single [gate|up|down] fetch shared across gate/up/down.
// ---------------------------------------------------------------------------
class DirectExpertArena {
public:
    static constexpr int MAX_LAYERS  = 128;
    static constexpr int MAX_EXPERTS = 512;
    static constexpr size_t kAlign4K = 4096ULL;
    static constexpr int kWorkers    = 8;

    // Locked .aexp v2 binary contract flags & entry bits
    static constexpr uint32_t AEXP_FLAG_OPT2A      = (1u << 0);
    static constexpr uint32_t AEXP_FLAG_REORDERED  = (1u << 1);
    static constexpr uint32_t AEXP_FLAG_ALIGN_256  = (1u << 2);
    static constexpr uint32_t AEXP_FLAG_MIXED_PREC = (1u << 3);
    static constexpr uint16_t AEXP_ENTRY_HOT       = (1u << 0);

    using RegisterPinnedRangeCb   = std::function<bool(void * ptr, size_t bytes)>;
    using UnregisterPinnedRangeCb = std::function<void(void * ptr)>;

    static inline size_t align256(size_t x) noexcept {
        return (x + 255ULL) & ~size_t(255ULL);
    }

    static size_t compute_bounded_pinned_bytes(size_t pool_bytes, size_t avail_ram_bytes, size_t custom_cap = 0) noexcept {
#if defined(_WIN32)
        constexpr size_t kHardCap = 512ULL * 1024ULL * 1024ULL;
#else
        constexpr size_t kHardCap = 1024ULL * 1024ULL * 1024ULL;
#endif
        size_t cap = kHardCap;
        if (avail_ram_bytes > 0) {
            cap = std::min<size_t>(cap, avail_ram_bytes / size_t(10)); // min(10% MemAvailable, hard cap)
        }
        if (custom_cap > 0) {
            cap = std::min(cap, custom_cap);
        }
        size_t target = std::min(pool_bytes, cap);
        target &= ~size_t(kAlign4K - 1ULL);
        return target;
    }

    // Wire bounded CUDA-pinned staging/hot RAM registration callbacks (via cudaHostRegister).
    void set_pinned_range_callbacks(RegisterPinnedRangeCb reg_cb,
                                    UnregisterPinnedRangeCb unreg_cb,
                                    size_t max_pin_cap_bytes = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        unregister_pinned_range_locked();
        register_pinned_range_cb_   = std::move(reg_cb);
        unregister_pinned_range_cb_ = std::move(unreg_cb);
        pinned_cap_override_bytes_  = max_pin_cap_bytes;
        if (active_.load(std::memory_order_acquire) && pool_ && alloc_bytes_ >= kAlign4K) {
            try_register_pinned_range_locked(query_avail_ram_bytes());
        }
    }

    struct PrefetchStats {
        uint64_t submitted        = 0;
        uint64_t skipped_resident = 0;
        uint64_t skipped_inflight = 0;
        uint64_t hits_used        = 0;
        uint64_t wasted_evicted   = 0;
        uint64_t dedup_waits      = 0;
    };

    static bool is_valid_ggml_type(uint16_t t) noexcept {
        if (t >= 44U) return false; // GGML_TYPE_COUNT = 44
        if (t == 4U || t == 5U) return false;
        if (t >= 31U && t <= 33U) return false;
        if (t >= 36U && t <= 38U) return false;
        return true;
    }

    class ScopedExpertLease {
    public:
        ScopedExpertLease() noexcept = default;
        ScopedExpertLease(DirectExpertArena * arena, int slot,
                          const void * ptr, int32_t type, size_t slice_bytes) noexcept
            : arena_(arena), slot_(slot), ptr_(ptr), type_(type), slice_bytes_(slice_bytes) {}
        ~ScopedExpertLease() { reset(); }

        ScopedExpertLease(const ScopedExpertLease &) = delete;
        ScopedExpertLease & operator=(const ScopedExpertLease &) = delete;

        ScopedExpertLease(ScopedExpertLease && other) noexcept
            : arena_(other.arena_), slot_(other.slot_), ptr_(other.ptr_),
              type_(other.type_), slice_bytes_(other.slice_bytes_) {
            other.arena_       = nullptr;
            other.slot_        = -1;
            other.ptr_         = nullptr;
            other.type_        = -1;
            other.slice_bytes_ = 0;
        }

        ScopedExpertLease & operator=(ScopedExpertLease && other) noexcept {
            if (this != &other) {
                reset();
                arena_       = other.arena_;
                slot_        = other.slot_;
                ptr_         = other.ptr_;
                type_        = other.type_;
                slice_bytes_ = other.slice_bytes_;
                other.arena_       = nullptr;
                other.slot_        = -1;
                other.ptr_         = nullptr;
                other.type_        = -1;
                other.slice_bytes_ = 0;
            }
            return *this;
        }

        void reset() noexcept {
            if (arena_ && slot_ >= 0) {
                arena_->release_slot(slot_);
            }
            arena_       = nullptr;
            slot_        = -1;
            ptr_         = nullptr;
            type_        = -1;
            slice_bytes_ = 0;
        }

        explicit operator bool() const noexcept { return arena_ != nullptr && slot_ >= 0 && ptr_ != nullptr; }
        bool valid() const noexcept { return arena_ != nullptr && slot_ >= 0 && ptr_ != nullptr; }
        const void * ptr() const noexcept { return ptr_; }
        int32_t type() const noexcept { return type_; }
        size_t slice_bytes() const noexcept { return slice_bytes_; }
        int slot() const noexcept { return slot_; }

    private:
        DirectExpertArena * arena_       = nullptr;
        int                 slot_        = -1;
        const void *        ptr_         = nullptr;
        int32_t             type_        = -1;
        size_t              slice_bytes_ = 0;
    };

    struct AexpHeader {
        char     magic[8];
        uint32_t version;
        uint32_t flags_and_off;
        uint32_t n_layers;
        uint32_t n_experts;
        uint64_t fingerprint;
        uint64_t dir_offset;
        uint64_t data_offset;
        uint8_t  reserved[16];
    };
    static_assert(sizeof(AexpHeader) == 64, "AexpHeader must be 64 bytes");

    struct AexpEntry {
        uint64_t file_offset;
        uint32_t span_4k;
        uint32_t gate_off;
        uint32_t gate_len;
        uint32_t up_off;
        uint32_t up_len;
        uint32_t down_off;
        uint32_t down_len;
        uint16_t gate_type;
        uint16_t up_type;
        uint16_t down_type;
        uint16_t reserved_u16;
        uint32_t reserved_u32;
    };
    static_assert(sizeof(AexpEntry) == 48, "AexpEntry must be 48 bytes");

    DirectExpertArena() = default;
    ~DirectExpertArena() { shutdown(); }

    DirectExpertArena(const DirectExpertArena &) = delete;
    DirectExpertArena & operator=(const DirectExpertArena &) = delete;

    static size_t query_avail_ram_bytes() noexcept {
#if defined(_WIN32)
        MEMORYSTATUSEX msx{};
        msx.dwLength = sizeof(msx);
        if (GlobalMemoryStatusEx(&msx)) {
            return size_t(msx.ullAvailPhys);
        }
        return 0;
#elif defined(__linux__)
        FILE * fp = std::fopen("/proc/meminfo", "r");
        if (!fp) return 0;
        char key[64];
        unsigned long long val_kb = 0;
        size_t avail = 0;
        while (std::fscanf(fp, "%63s %llu %*s", key, &val_kb) == 2) {
            if (std::strcmp(key, "MemAvailable:") == 0) {
                avail = size_t(val_kb) * 1024ULL;
                break;
            }
        }
        std::fclose(fp);
        return avail;
#else
        return 0;
#endif
    }

    bool init(const char * aexp_path, size_t ram_budget_mib = 0, int max_slots_override = 0,
              int expected_layers = 0, int expected_experts = 0, uint64_t expected_fingerprint = 0) {
        shutdown();
        if (!aexp_path || aexp_path[0] == '\0') return false;

        FILE * hdr_fp = std::fopen(aexp_path, "rb");
        if (!hdr_fp) {
            std::fprintf(stderr, "[ATLAS-AEXP] Failed to open %s\n", aexp_path);
            return false;
        }
        uint64_t file_size = 0;
#if defined(_WIN32)
        struct __stat64 st{};
        if (_fstat64(_fileno(hdr_fp), &st) != 0 || st.st_size < int64_t(sizeof(AexpHeader))) {
            std::fclose(hdr_fp);
            std::fprintf(stderr, "[ATLAS-AEXP] Failed to stat %s\n", aexp_path);
            return false;
        }
        file_size = uint64_t(st.st_size);
#else
        struct stat st{};
        if (::fstat(::fileno(hdr_fp), &st) != 0 || st.st_size < off_t(sizeof(AexpHeader))) {
            std::fclose(hdr_fp);
            std::fprintf(stderr, "[ATLAS-AEXP] Failed to stat %s\n", aexp_path);
            return false;
        }
        file_size = uint64_t(st.st_size);
#endif
        AexpHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, hdr_fp) != 1 || std::memcmp(hdr.magic, "AEXP0001", 8) != 0) {
            std::fclose(hdr_fp);
            std::fprintf(stderr, "[ATLAS-AEXP] Invalid header in %s\n", aexp_path);
            return false;
        }
        if ((hdr.version != 1 && hdr.version != 2) || hdr.n_layers == 0 || hdr.n_layers > MAX_LAYERS || hdr.n_experts == 0 || hdr.n_experts > MAX_EXPERTS) {
            std::fclose(hdr_fp);
            return false;
        }
        const uint32_t parsed_flags = (hdr.flags_and_off & 0xFFFFU);
        const int parsed_offset = int((hdr.flags_and_off >> 16) & 0xFFFFU);
        if (parsed_offset < 0 || parsed_offset + int(hdr.n_layers) > MAX_LAYERS) {
            std::fclose(hdr_fp);
            std::fprintf(stderr,
                "[ATLAS-AEXP] Invalid layer range (off=%d, n_layers=%u, max=%d) in %s\n",
                parsed_offset, hdr.n_layers, MAX_LAYERS, aexp_path);
            return false;
        }
        if (expected_fingerprint != 0 && hdr.fingerprint != expected_fingerprint) {
            std::fclose(hdr_fp);
            std::fprintf(stderr,
                "[ATLAS-AEXP] Skipping %s: fingerprint mismatch (file=0x%016llx expected=0x%016llx)\n",
                aexp_path, (unsigned long long) hdr.fingerprint, (unsigned long long) expected_fingerprint);
            return false;
        }
        if ((expected_layers > 0 && parsed_offset == 0 && int(hdr.n_layers) != expected_layers) ||
            (expected_experts > 0 && int(hdr.n_experts) != expected_experts)) {
            std::fclose(hdr_fp);
            std::fprintf(stderr,
                "[ATLAS-AEXP] Skipping %s: header (%uL x %uE, off=%d) does not match model (%dL x %dE)\n",
                aexp_path, hdr.n_layers, hdr.n_experts, parsed_offset, expected_layers, expected_experts);
            return false;
        }

        const size_t n_ent = size_t(hdr.n_layers) * size_t(hdr.n_experts);
        const uint64_t dir_bytes = uint64_t(n_ent) * uint64_t(sizeof(AexpEntry));
        if (hdr.dir_offset < sizeof(AexpHeader) ||
            hdr.dir_offset > file_size ||
            dir_bytes > file_size - hdr.dir_offset) {
            std::fclose(hdr_fp);
            std::fprintf(stderr, "[ATLAS-AEXP] Invalid directory bounds in %s\n", aexp_path);
            return false;
        }
        if ((hdr.data_offset % kAlign4K) != 0 ||
            hdr.data_offset < hdr.dir_offset + dir_bytes ||
            hdr.data_offset > file_size) {
            std::fclose(hdr_fp);
            std::fprintf(stderr, "[ATLAS-AEXP] Invalid data_offset (0x%llx) in %s\n",
                (unsigned long long) hdr.data_offset, aexp_path);
            return false;
        }

        version_      = hdr.version;
        flags_        = parsed_flags;
        n_layers_     = int(hdr.n_layers);
        n_experts_    = int(hdr.n_experts);
        layer_offset_ = parsed_offset;
        fingerprint_  = hdr.fingerprint;

        entries_.resize(n_ent);
#if defined(_WIN32)
        const bool seek_ok = (_fseeki64(hdr_fp, int64_t(hdr.dir_offset), SEEK_SET) == 0);
#else
        const bool seek_ok = (::fseeko(hdr_fp, off_t(hdr.dir_offset), SEEK_SET) == 0);
#endif
        if (!seek_ok || std::fread(entries_.data(), sizeof(AexpEntry), n_ent, hdr_fp) != n_ent) {
            std::fclose(hdr_fp);
            entries_.clear();
            return false;
        }
        std::fclose(hdr_fp);

        bool all_aligned_256 = ((flags_ & AEXP_FLAG_ALIGN_256) != 0u);
        for (size_t idx = 0; idx < n_ent; ++idx) {
            const AexpEntry & e = entries_[idx];
            if (e.span_4k == 0 || (uint64_t(e.span_4k) % kAlign4K) != 0 ||
                (e.file_offset % kAlign4K) != 0 ||
                e.file_offset < hdr.data_offset ||
                e.file_offset > file_size ||
                uint64_t(e.span_4k) > file_size - e.file_offset) {
                std::fprintf(stderr, "[ATLAS-AEXP] Invalid entry %zu offset/span in %s\n", idx, aexp_path);
                entries_.clear();
                return false;
            }
            const uint64_t sp = uint64_t(e.span_4k);
            if (e.up_len == 0 || e.down_len == 0 ||
                uint64_t(e.gate_off) + uint64_t(e.gate_len) > sp ||
                uint64_t(e.up_off)   + uint64_t(e.up_len)   > sp ||
                uint64_t(e.down_off) + uint64_t(e.down_len) > sp) {
                std::fprintf(stderr, "[ATLAS-AEXP] Out-of-bounds slice at entry %zu in %s\n", idx, aexp_path);
                entries_.clear();
                return false;
            }
            if (!is_valid_ggml_type(e.gate_type) ||
                !is_valid_ggml_type(e.up_type) ||
                !is_valid_ggml_type(e.down_type)) {
                std::fprintf(stderr, "[ATLAS-AEXP] Invalid ggml_type (%u/%u/%u) at entry %zu in %s\n",
                    e.gate_type, e.up_type, e.down_type, idx, aexp_path);
                entries_.clear();
                return false;
            }
            if (all_aligned_256) {
                const uint64_t exp_up   = align256(e.gate_len);
                const uint64_t exp_down = align256(exp_up + e.up_len);
                const uint64_t tot_256  = align256(exp_down + e.down_len);
                if (e.gate_off != 0u || uint64_t(e.up_off) != exp_up ||
                    uint64_t(e.down_off) != exp_down || tot_256 > sp) {
                    all_aligned_256 = false;
                }
            }
        }
        aligned_256_ = all_aligned_256;
        bool any_intra_mixed = false;
        for (int l = 0; l < n_layers_ && !any_intra_mixed; ++l) {
            const size_t base = size_t(l) * size_t(n_experts_);
            const AexpEntry & e0 = entries_[base];
            for (int e = 0; e < n_experts_; ++e) {
                const AexpEntry & cur = entries_[base + size_t(e)];
                if (cur.gate_type != e0.gate_type || cur.up_type != e0.up_type ||
                    cur.down_type != e0.down_type || (cur.reserved_u16 & AEXP_ENTRY_HOT) != 0u) {
                    any_intra_mixed = true;
                    break;
                }
            }
        }
        has_intra_layer_mixed_ = any_intra_mixed;

        for (int i = 0; i < 128; ++i) {
            layer_to_loc_[i] = -1;
        }

        auto align_4k = [](size_t v) noexcept -> size_t {
            return (v + kAlign4K - 1ULL) & ~(kAlign4K - 1ULL);
        };
        size_t max_span = kAlign4K;
        size_t total_payload = 0;
        std::vector<size_t> spans;
        spans.reserve(n_ent);
        for (const auto & e : entries_) {
            const size_t sp = size_t(e.span_4k);
            if (sp > max_span) max_span = sp;
            if (sp > 0) spans.push_back(sp);
            total_payload += sp;
        }
        const size_t max_stride = align_4k(max_span);
        size_t small_stride = max_stride;
        if (!spans.empty()) {
            std::sort(spans.begin(), spans.end());
            small_stride = align_4k(spans[spans.size() / 2]);
            if (small_stride == 0) small_stride = kAlign4K;
        }
        slot_stride_ = max_stride;

        // Determine RAM pool size (auto: fit inside available RAM minus 2.0 GiB OS safety floor, capped at total needed)
        const size_t avail_ram_snap = query_avail_ram_bytes();
        size_t target_bytes = 0;
        if (max_slots_override > 0) {
            dual_pool_ = false;
            n_slots_ = std::min<int>(int(n_ent), std::max<int>(4, max_slots_override));
            pools_[0] = PoolClass{};
            pools_[1] = PoolClass{};
            pools_[0].stride = max_stride;
            pools_[0].byte_offset = 0;
            pools_[0].slot_begin = 0;
            pools_[0].n_slots = n_slots_;
        } else {
            if (ram_budget_mib > 0) {
                target_bytes = ram_budget_mib * 1024ULL * 1024ULL;
            } else {
#if defined(_WIN32)
                // Windows has a dynamic pagefile and GlobalMemoryStatusEx().ullAvailPhys already excludes
                // active working sets; on 16 GiB Windows 11 (avail ~5.5-6.5 GiB), a 2.0 GiB guard shrinks
                // the arena to ~4.1 GiB and causes heavy NVMe thrashing. Keep a 1.0 GiB floor when avail < 8 GiB.
                const size_t os_guard = (avail_ram_snap < (size_t(8192ULL) * 1024ULL * 1024ULL))
                    ? (size_t(1024ULL) * 1024ULL * 1024ULL)
                    : (size_t(1536ULL) * 1024ULL * 1024ULL);
#else
                const size_t os_guard = size_t(2048ULL) * 1024ULL * 1024ULL;
#endif
                const size_t cap_auto = size_t(9600ULL) * 1024ULL * 1024ULL;
                if (avail_ram_snap > os_guard + size_t(512ULL) * 1024ULL * 1024ULL) {
                    target_bytes = std::min(cap_auto, avail_ram_snap - os_guard);
                } else {
                    target_bytes = size_t(512ULL) * 1024ULL * 1024ULL;
                }
            }

            size_t n_small_ent = 0;
            size_t n_large_ent = 0;
            for (const auto & e : entries_) {
                if (size_t(e.span_4k) <= small_stride) n_small_ent++;
                else n_large_ent++;
            }

            const bool use_dual = (n_small_ent > 0 && n_large_ent > 0 && max_stride > small_stride + (small_stride / 6));
            pools_[0] = PoolClass{};
            pools_[1] = PoolClass{};
            if (use_dual) {
                dual_pool_ = true;
                const size_t small_needed = n_small_ent * small_stride;
                const size_t large_needed = n_large_ent * max_stride;
                const size_t total_needed = small_needed + large_needed;
                if (target_bytes > total_needed) target_bytes = total_needed;

                int small_slots = 0;
                int large_slots = 0;
                if (target_bytes >= total_needed) {
                    small_slots = int(n_small_ent);
                    large_slots = int(n_large_ent);
                } else {
                    const size_t denom = std::max<size_t>(size_t(1), total_needed);
#if defined(__SIZEOF_INT128__)
                    size_t large_budget = size_t(
                        (static_cast<__uint128_t>(target_bytes) * static_cast<__uint128_t>(large_needed)) /
                        static_cast<__uint128_t>(denom));
#else
                    size_t large_budget = size_t(
                        (static_cast<double>(target_bytes) * static_cast<double>(large_needed)) /
                        static_cast<double>(denom));
#endif
                    const bool mixed_v2 = has_intra_layer_mixed_;
                    const size_t min_large_cnt = std::min<size_t>(n_large_ent, std::max<size_t>(16ULL, n_large_ent / 4));
                    const size_t min_large_b = min_large_cnt * max_stride;
                    const size_t max_large_b = mixed_v2
                        ? std::min<size_t>(large_needed, std::max<size_t>(max_stride * size_t(4), (target_bytes * 4ULL) / 5ULL))
                        : std::min<size_t>(large_needed, std::max<size_t>(max_stride * size_t(4), target_bytes / 3ULL));
                    if (mixed_v2) {
                        large_budget = std::min<size_t>(max_large_b, std::max<size_t>(large_budget, (target_bytes * 3ULL) / 4ULL));
                    }
                    if (large_budget < min_large_b) large_budget = min_large_b;
                    if (large_budget > max_large_b) large_budget = max_large_b;
                    large_slots = int(std::min<size_t>(n_large_ent, large_budget / max_stride));
                    if (large_slots < 8 && n_large_ent >= 8 && target_bytes > 16ULL * max_stride) {
                        large_slots = 8;
                    }
                    const size_t rem_bytes = (target_bytes > size_t(large_slots) * max_stride)
                        ? (target_bytes - size_t(large_slots) * max_stride) : 0ULL;
                    small_slots = int(std::min<size_t>(n_small_ent, rem_bytes / small_stride));
                    if (small_slots < 32 && n_small_ent >= 32) {
                        small_slots = 32;
                    }
                    // Zero-waste leftover reinvestment: if Pool 0 capped at n_small_ent (or left slack),
                    // reinvest remaining RAM budget into Pool 1 up to n_large_ent.
                    const size_t used_b = size_t(small_slots) * small_stride + size_t(large_slots) * max_stride;
                    if (target_bytes > used_b && size_t(large_slots) < n_large_ent) {
                        const size_t extra_large = std::min<size_t>(
                            n_large_ent - size_t(large_slots),
                            (target_bytes - used_b) / max_stride);
                        large_slots += int(extra_large);
                    }
                }
                pools_[0].stride      = small_stride;
                pools_[0].byte_offset = 0;
                pools_[0].slot_begin  = 0;
                pools_[0].n_slots     = small_slots;

                pools_[1].stride      = max_stride;
                pools_[1].byte_offset = size_t(small_slots) * small_stride;
                pools_[1].slot_begin  = small_slots;
                pools_[1].n_slots     = large_slots;
                n_slots_              = small_slots + large_slots;
            } else {
                dual_pool_ = false;
                const size_t needed_bytes = n_ent * max_stride;
                if (target_bytes > needed_bytes) target_bytes = needed_bytes;

                n_slots_ = int(target_bytes / max_stride);
                if (n_slots_ < 64) {
                    n_slots_ = std::min<int>(int(n_ent), 64);
                }
                pools_[0].stride      = max_stride;
                pools_[0].byte_offset = 0;
                pools_[0].slot_begin  = 0;
                pools_[0].n_slots     = n_slots_;
            }
        }
        const size_t alloc_bytes = pools_[0].n_slots * pools_[0].stride + pools_[1].n_slots * pools_[1].stride;
        alloc_bytes_ = alloc_bytes;

#if defined(_WIN32)
        pool_ = static_cast<uint8_t *>(_aligned_malloc(alloc_bytes, kAlign4K));
#elif defined(__linux__)
        void * mem_p = nullptr;
        if (posix_memalign(&mem_p, kAlign4K, alloc_bytes) == 0 && mem_p) {
            pool_ = static_cast<uint8_t *>(mem_p);
            (void) madvise(pool_, alloc_bytes, MADV_HUGEPAGE);
        }
#else
        pool_ = static_cast<uint8_t *>(std::malloc(alloc_bytes));
#endif
        if (!pool_) {
            entries_.clear();
            return false;
        }
        std::memset(pool_, 0, std::min<size_t>(alloc_bytes, 4096));
        {
            std::lock_guard<std::mutex> plk(mtx_);
            try_register_pinned_range_locked(avail_ram_snap);
        }

#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, aexp_path, -1, nullptr, 0);
        std::wstring wpath(size_t(std::max(1, wlen)), L'\0');
        if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, aexp_path, -1, wpath.data(), wlen);
        h_file_ = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) {
            h_file_ = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            unbuffered_.store(false, std::memory_order_relaxed);
        } else {
            unbuffered_.store(true, std::memory_order_relaxed);
        }
        if (h_file_ == INVALID_HANDLE_VALUE) {
            {
                std::lock_guard<std::mutex> plk(mtx_);
                unregister_pinned_range_locked();
            }
            free_pool();
            entries_.clear();
            return false;
        }
#elif defined(__linux__)
        fd_buffered_.store(-1, std::memory_order_relaxed);
        fd_ = ::open(aexp_path, O_RDONLY | O_DIRECT);
        if (fd_ >= 0) {
            unbuffered_.store(true, std::memory_order_relaxed);
        } else {
            fd_ = ::open(aexp_path, O_RDONLY);
            unbuffered_.store(false, std::memory_order_relaxed);
        }
        if (fd_ < 0) {
            {
                std::lock_guard<std::mutex> plk(mtx_);
                unregister_pinned_range_locked();
            }
            free_pool();
            entries_.clear();
            return false;
        }
        bool allow_sqpoll = true;
        {
            struct statfs st{};
            if (::fstatfs(fd_, &st) == 0) {
                const unsigned long fstype = static_cast<unsigned long>(st.f_type);
                // Disable single-threaded SQPOLL on ntfs3 / NTFS / FUSE so Linux io-wq parallelizes NVMe queues
                if (fstype == 0x7366746eUL || fstype == 0x5346544eUL || fstype == 0x65735546UL) {
                    allow_sqpoll = false;
                }
            }
        }
        (void) uring_pool_.init(allow_sqpoll);
#endif

        slots_ = std::vector<SlotMeta>(size_t(n_slots_));
        for (int p = 0; p < (dual_pool_ ? 2 : 1); ++p) {
            PoolClass & pc = pools_[p];
            pc.free_stack.clear();
            pc.free_stack.reserve(size_t(pc.n_slots));
            for (int s = pc.n_slots - 1; s >= 0; --s) {
                pc.free_stack.push_back(pc.slot_begin + s);
            }
            pc.prob_cap = std::max(2, pc.n_slots / 5);
            pc.prot_cap = std::max(2, pc.n_slots - pc.prob_cap);
            pc.prob_queue.clear();
            pc.prot_queue.clear();
        }
        for (auto & b : active_batch_bits_) b.store(0ULL, std::memory_order_relaxed);
        active_batch_layer_.store(-1, std::memory_order_relaxed);
        batch_epoch_.store(1, std::memory_order_relaxed);
        for (int l = 0; l < MAX_LAYERS; ++l) {
            for (int w = 0; w < MAX_EXPERTS / 64; ++w) {
                resident_bits_[l][w].store(0ULL, std::memory_order_relaxed);
            }
            for (int e = 0; e < MAX_EXPERTS; ++e) {
                lut_[l][e].store(-1, std::memory_order_relaxed);
            }
        }
        cur_decode_layer_.store(-1, std::memory_order_relaxed);
        active_pins_total_.store(0, std::memory_order_relaxed);
        shutting_down_.store(false, std::memory_order_relaxed);
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        bytes_read_.store(0, std::memory_order_relaxed);
        io_uring_reads_.store(0, std::memory_order_relaxed);
        coalesced_reads_.store(0, std::memory_order_relaxed);
        pf_submitted_.store(0, std::memory_order_relaxed);
        pf_skipped_resident_.store(0, std::memory_order_relaxed);
        pf_skipped_inflight_.store(0, std::memory_order_relaxed);
        pf_hits_used_.store(0, std::memory_order_relaxed);
        pf_wasted_evicted_.store(0, std::memory_order_relaxed);
        pf_dedup_waits_.store(0, std::memory_order_relaxed);
        pf_pilot_calls_.store(0, std::memory_order_relaxed);

        // Start persistent parallel I/O worker pool
        stop_workers_.store(false, std::memory_order_release);
        for (int w = 0; w < kWorkers; ++w) {
#if defined(_WIN32)
            win_events_[w] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }

        path_ = aexp_path;
        active_.store(true, std::memory_order_release);
        const double pinned_mib = double(pinned_range_bytes_.load(std::memory_order_acquire)) / (1024.0 * 1024.0);
        if (dual_pool_) {
            std::printf(
                "[ATLAS-AEXP] Direct Managed RAM Arena active (v%u dual-pool): %s (%d+%d=%d slots = %.2f GiB / %.2f GiB total, avail=%.2f GiB, strides=%zu/%zu B, unbuffered=%s, io_uring=%s%s, align256=%s, reordered=%s, intra_mixed=%s, pinned=%.1f MiB)\n",
                version_, aexp_path, pools_[0].n_slots, pools_[1].n_slots, n_slots_,
                double(alloc_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(total_payload) / (1024.0 * 1024.0 * 1024.0),
                double(avail_ram_snap) / (1024.0 * 1024.0 * 1024.0),
                pools_[0].stride, pools_[1].stride, unbuffered_.load(std::memory_order_relaxed) ? "yes" : "no",
                uring_pool_.is_active() ? (uring_pool_.is_sqpoll() ? "sqpoll" : "yes") : "pread",
                uring_pool_.has_fixed_buffers() ? "+fixed32M" : "",
                aligned_256_ ? "yes" : "no", is_reordered() ? "yes" : "no", has_intra_layer_mixed_ ? "yes" : "no", pinned_mib);
        } else {
            std::printf(
                "[ATLAS-AEXP] Direct Managed RAM Arena active (v%u): %s (%d slots = %.2f GiB / %.2f GiB total, avail=%.2f GiB, stride=%zu B, unbuffered=%s, io_uring=%s%s, align256=%s, reordered=%s, intra_mixed=%s, pinned=%.1f MiB)\n",
                version_, aexp_path, n_slots_, double(alloc_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(total_payload) / (1024.0 * 1024.0 * 1024.0),
                double(avail_ram_snap) / (1024.0 * 1024.0 * 1024.0),
                slot_stride_, unbuffered_.load(std::memory_order_relaxed) ? "yes" : "no",
                uring_pool_.is_active() ? (uring_pool_.is_sqpoll() ? "sqpoll" : "yes") : "pread",
                uring_pool_.has_fixed_buffers() ? "+fixed32M" : "",
                aligned_256_ ? "yes" : "no", is_reordered() ? "yes" : "no", has_intra_layer_mixed_ ? "yes" : "no", pinned_mib);
        }
        return true;
    }

    void release_uring_pool() noexcept { uring_pool_.shutdown(); }

    void shutdown() {
        active_.store(false, std::memory_order_release);
        shutting_down_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_workers_.store(true, std::memory_order_release);
            clear_jobs_locked();
        }
        job_cv_.notify_all();
        ready_cv_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        // Wait for all active slot pins (ScopedExpertLease holders & inline loads) to drain
        {
            std::unique_lock<std::mutex> lk(mtx_);
            auto all_pins_drained = [this]() noexcept -> bool {
                if (active_pins_total_.load(std::memory_order_acquire) != 0) return false;
                for (const auto & sm : slots_) {
                    if (sm.pin_count.load(std::memory_order_acquire) != 0) return false;
                }
                return true;
            };
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
            while (!all_pins_drained()) {
                if (pin_cv_.wait_until(lk, deadline, all_pins_drained)) break;
                if (std::chrono::steady_clock::now() >= deadline) {
                    std::fprintf(stderr,
                        "[ATLAS-AEXP] Warning: shutdown timed out waiting for %u pinned slot(s) to drain\n",
                        active_pins_total_.load(std::memory_order_relaxed));
                    break;
                }
            }
        }
#if defined(_WIN32)
        for (int w = 0; w < kWorkers; ++w) {
            if (win_events_[w]) {
                CloseHandle(win_events_[w]);
                win_events_[w] = nullptr;
            }
        }
        if (h_file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file_);
            h_file_ = INVALID_HANDLE_VALUE;
        }
#elif defined(__linux__)
        uring_pool_.shutdown();
        {
            const int bfd = fd_buffered_.exchange(-1, std::memory_order_acq_rel);
            if (bfd >= 0) {
                ::close(bfd);
            }
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        {
            std::lock_guard<std::mutex> plk(mtx_);
            unregister_pinned_range_locked();
        }
        free_pool();
        slots_.clear();
        entries_.clear();
        pools_[0] = PoolClass{};
        pools_[1] = PoolClass{};
        dual_pool_ = false;
        n_slots_ = 0;
        alloc_bytes_ = 0;
        fingerprint_ = 0;
        version_ = 0;
        flags_ = 0;
        aligned_256_ = false;
        has_intra_layer_mixed_ = false;
        active_pins_total_.store(0, std::memory_order_relaxed);
        shutting_down_.store(false, std::memory_order_release);
    }

    bool is_active() const noexcept { return active_.load(std::memory_order_acquire); }

    bool contains_layer(int layer) const noexcept {
        return active_.load(std::memory_order_acquire) &&
               layer >= layer_offset_ && layer < layer_offset_ + n_layers_;
    }

    size_t protected_capacity() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!active_.load(std::memory_order_acquire)) return 0;
        return size_t(pools_[0].prot_cap) + (dual_pool_ ? size_t(pools_[1].prot_cap) : 0);
    }

    // Phase 1 Hydration: load top warm experts directly into Protected (tier=1) SLRU slots at startup.
    // Bounded by min(max_budget_slots, 60% of total protected capacity) and max_time_ms wall-clock budget.
    size_t hydrate_from_atlas(const std::vector<std::pair<int, int>> & ranked_experts,
                              size_t max_budget_slots = 0,
                              double max_time_ms = 2500.0) {
        if (!active_.load(std::memory_order_acquire) || stop_workers_.load(std::memory_order_acquire)) return 0;
        if (ranked_experts.empty() || max_time_ms <= 0.0) return 0;

        size_t total_prot_cap = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            total_prot_cap = size_t(pools_[0].prot_cap) + (dual_pool_ ? size_t(pools_[1].prot_cap) : 0);
        }
        size_t budget = (total_prot_cap * 60ULL) / 100ULL;
        if (max_budget_slots > 0) {
            budget = std::min(budget, max_budget_slots);
        }
        if (budget == 0) return 0;

        const auto t_start = std::chrono::steady_clock::now();
        size_t loaded_count = 0;
        size_t idx = 0;
        while (idx < ranked_experts.size() && loaded_count < budget) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            if (elapsed_ms >= max_time_ms) break;

            std::vector<Job> wave;
            constexpr size_t kHydrateWaveMax = 32;
            wave.reserve(kHydrateWaveMax);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!active_.load(std::memory_order_acquire) || stop_workers_.load(std::memory_order_acquire)) {
                    break;
                }
                const size_t wave_cap = std::min<size_t>(kHydrateWaveMax, budget - loaded_count);
                size_t pending_prot[2] = {0, 0};
                while (idx < ranked_experts.size() && wave.size() < wave_cap) {
                    const int layer  = ranked_experts[idx].first;
                    const int expert = ranked_experts[idx].second;
                    ++idx;
                    const int loc_l = resolve_loc_layer(layer);
                    if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) continue;
                    if (lut_[loc_l][expert].load(std::memory_order_relaxed) >= 0) continue;

                    const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
                    const int p_idx = pool_index_for_entry(ent);
                    const PoolClass & pc = pools_[p_idx];
                    if (int(pc.prot_queue.size() + pending_prot[p_idx]) >= pc.prot_cap) {
                        continue;
                    }
                    const int slot = reserve_slot_for_load_locked(layer, loc_l, expert, false);
                    if (slot < 0) continue;
                    slots_[size_t(slot)].prefetched_unconsumed.store(0, std::memory_order_relaxed);
                    ++pending_prot[p_idx];
                    wave.push_back(Job{slot, layer, loc_l, expert, true});
                }
            }
            if (wave.empty()) continue;

            // Execute the entire wave via contiguous-run coalescing + native io_uring fixed bounce pool
            std::vector<bool> ok_flags;
            load_slots_batch_coalesced(wave, ok_flags, -1);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                for (size_t wi = 0; wi < wave.size(); ++wi) {
                    const Job & j = wave[wi];
                    const bool ok = (wi < ok_flags.size()) ? ok_flags[wi] : false;
                    if (ok && lut_[j.loc_l][j.expert].load(std::memory_order_relaxed) == j.slot &&
                        slots_[size_t(j.slot)].state.load(std::memory_order_relaxed) == 1) {
                        promote_hydrated_slot_locked(j.slot, j.loc_l, j.expert);
                        ++loaded_count;
                    } else if (lut_[j.loc_l][j.expert].load(std::memory_order_relaxed) == j.slot) {
                        evict_specific_slot_locked(j.slot);
                    }
                }
            }
            ready_cv_.notify_all();
        }
        return loaded_count;
    }

    // Phase 2 PILOT-Next deduplicated non-blocking prefetch with SLRU pollution guard and auto-throttle.
    bool prefetch_layer_experts_pilot(int layer, const int32_t * expert_ids, int n_ids, bool auto_throttle = true) {
        if (!active_.load(std::memory_order_acquire) || !expert_ids || n_ids <= 0) return false;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_) return false;

        int eff_n = std::min(n_ids, std::max(1, n_slots_));
        if (auto_throttle) {
            const uint64_t call_idx = pf_pilot_calls_.fetch_add(1, std::memory_order_relaxed) + 1;
            const uint64_t used   = pf_hits_used_.load(std::memory_order_relaxed);
            const uint64_t wasted = pf_wasted_evicted_.load(std::memory_order_relaxed);
            const uint64_t total  = used + wasted;
            if (total >= 256ULL) {
                const double hit_rate = double(used) / double(total);
                if (hit_rate < 0.45 && (call_idx % 32ULL) != 0ULL) {
                    eff_n = std::min(eff_n, 2);
                }
            }
        }

        int n_enqueued = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!active_.load(std::memory_order_acquire) || stop_workers_.load(std::memory_order_acquire)) {
                return false;
            }
            for (int i = 0; i < eff_n; ++i) {
                const int e = expert_ids[i];
                if (e < 0 || e >= n_experts_) continue;
                const int32_t existing = lut_[loc_l][e].load(std::memory_order_relaxed);
                if (existing >= 0 && existing < n_slots_) {
                    const uint8_t st = slots_[size_t(existing)].state.load(std::memory_order_acquire);
                    if (st == 2) {
                        pf_skipped_resident_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (st == 1) {
                        pf_skipped_inflight_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                }
                const int slot = reserve_slot_for_load_locked(layer, loc_l, e, /*prefetch_guard=*/true);
                if (slot >= 0) {
                    slots_[size_t(slot)].prefetched_unconsumed.store(1, std::memory_order_release);
                    if (push_job_locked({slot, layer, loc_l, e, false})) {
                        pf_submitted_.fetch_add(1, std::memory_order_relaxed);
                        ++n_enqueued;
                    } else {
                        slots_[size_t(slot)].prefetched_unconsumed.store(0, std::memory_order_relaxed);
                        evict_specific_slot_locked(slot);
                    }
                }
            }
        }
        const int wake_n = std::min(n_enqueued, kWorkers);
        for (int w = 0; w < wake_n; ++w) {
            job_cv_.notify_one();
        }
        return n_enqueued > 0;
    }

    // Async batch prefetch for all missing active experts of a layer
    void prefetch_layer_experts(int layer, const int32_t * expert_ids, int n_ids) {
        if (!active_.load(std::memory_order_acquire) || !expert_ids || n_ids <= 0) return;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_) return;

        std::lock_guard<std::mutex> lk(mtx_);
        if (!active_.load(std::memory_order_acquire) || stop_workers_.load(std::memory_order_acquire)) return;
        cur_decode_layer_.store(layer, std::memory_order_relaxed);
        active_batch_layer_.store(layer, std::memory_order_release);
        batch_epoch_.fetch_add(1, std::memory_order_relaxed);
        for (auto & b : active_batch_bits_) b.store(0ULL, std::memory_order_relaxed);
        const int n_pf = std::min(n_ids, std::max(1, n_slots_));
        for (int i = 0; i < n_pf; ++i) {
            const int e = expert_ids[i];
            if (e >= 0 && e < n_experts_) {
                active_batch_bits_[size_t(e >> 6)].fetch_or(1ULL << (e & 63), std::memory_order_release);
            }
        }
        int n_enqueued = 0;
        for (int i = 0; i < n_pf; ++i) {
            const int e = expert_ids[i];
            if (e < 0 || e >= n_experts_) continue;
            if (lut_[loc_l][e].load(std::memory_order_relaxed) >= 0) continue;
            const int slot = reserve_slot_for_load_locked(layer, loc_l, e, false);
            if (slot >= 0) {
                slots_[size_t(slot)].prefetched_unconsumed.store(1, std::memory_order_release);
                if (push_job_locked({slot, layer, loc_l, e, false})) {
                    pf_submitted_.fetch_add(1, std::memory_order_relaxed);
                    ++n_enqueued;
                } else {
                    slots_[size_t(slot)].prefetched_unconsumed.store(0, std::memory_order_relaxed);
                    evict_specific_slot_locked(slot);
                }
            }
        }
        const int wake_n = std::min(n_enqueued, kWorkers);
        for (int w = 0; w < wake_n; ++w) {
            job_cv_.notify_one();
        }
    }

    // Release a slot pin previously acquired via acquire_expert_lease().
    void release_slot(int slot) noexcept {
        if (slot < 0) return;
        if (size_t(slot) >= slots_.size()) return;
        const uint32_t prev_slot = slots_[size_t(slot)].pin_count.fetch_sub(1, std::memory_order_acq_rel);
        const uint32_t prev_tot  = active_pins_total_.fetch_sub(1, std::memory_order_acq_rel);
        if ((prev_slot == 1 || prev_tot == 1) && shutting_down_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mtx_);
            pin_cv_.notify_all();
        }
    }

    // RAII lease API: acquires a resident expert tensor slice while holding a per-slot atomic pin
    // so the slot cannot be evicted or freed until the ScopedExpertLease is destroyed/reset.
    ScopedExpertLease acquire_expert_lease(int kind, int layer, int expert) {
        const void * ptr = nullptr;
        int32_t type = -1;
        size_t slice_bytes = 0;
        int pinned_slot = -1;
        if (!acquire_expert_internal(kind, layer, expert, false, &ptr, &type, &slice_bytes, &pinned_slot)) {
            return ScopedExpertLease{};
        }
        return ScopedExpertLease(this, pinned_slot, ptr, type, slice_bytes);
    }

    // Acquire resident expert tensor slice (kind: 0=gate, 1=up, 2=down).
    // Fetches entire [gate|up|down] 4 KiB-aligned payload ONCE if missing.
    // Returns raw slice byte size in *out_slice_bytes so caller computes exact row bytes from eff_type.
    bool acquire_expert(int kind, int layer, int expert, bool prefetch_only,
                        const void ** out_ptr, int32_t * out_type, size_t * out_slice_bytes) {
        return acquire_expert_internal(kind, layer, expert, prefetch_only, out_ptr, out_type, out_slice_bytes, nullptr);
    }

    bool get_resident_ptrs(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3]) const {
        if (!active_.load(std::memory_order_acquire)) return false;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        const int32_t slot = lut_[loc_l][expert].load(std::memory_order_acquire);
        if (slot < 0 || slot >= n_slots_) return false;
        const SlotMeta & sm = slots_[size_t(slot)];
        if (sm.state.load(std::memory_order_acquire) != 2 || sm.layer != layer || sm.expert != expert) return false;
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        const uint8_t * base = slot_ptr(slot);
        out_ptrs[0] = base + ent.gate_off; out_sizes[0] = size_t(ent.gate_len);
        out_ptrs[1] = base + ent.up_off;   out_sizes[1] = size_t(ent.up_len);
        out_ptrs[2] = base + ent.down_off; out_sizes[2] = size_t(ent.down_len);
        return true;
    }

    // Pinned resident lease API: pins slot (pin_count > 0) before re-validating residency
    // so concurrent SLRU workers cannot evict or overwrite the payload during async DMA.
    // Returns slot (>= 0) on success; caller MUST invoke release_slot(slot) after DMA completes.
    int acquire_resident_lease(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3]) {
        if (!active_.load(std::memory_order_acquire) || shutting_down_.load(std::memory_order_acquire)) return -1;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return -1;
        const int32_t slot = lut_[loc_l][expert].load(std::memory_order_acquire);
        if (slot < 0 || slot >= n_slots_) return -1;
        SlotMeta & sm = slots_[size_t(slot)];
        sm.pin_count.fetch_add(1, std::memory_order_acq_rel);
        active_pins_total_.fetch_add(1, std::memory_order_acq_rel);
        const bool valid = active_.load(std::memory_order_acquire) &&
                           !shutting_down_.load(std::memory_order_acquire) &&
                           lut_[loc_l][expert].load(std::memory_order_acquire) == slot &&
                           sm.state.load(std::memory_order_acquire) == 2 &&
                           sm.layer == layer &&
                           sm.expert == expert;
        if (!valid) {
            release_slot(slot);
            return -1;
        }
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        const uint8_t * base = slot_ptr(slot);
        out_ptrs[0] = base + ent.gate_off; out_sizes[0] = size_t(ent.gate_len);
        out_ptrs[1] = base + ent.up_off;   out_sizes[1] = size_t(ent.up_len);
        out_ptrs[2] = base + ent.down_off; out_sizes[2] = size_t(ent.down_len);
        return slot;
    }

    // Extended v2 pinned resident lease: also returns per-expert quant types, 256B alignment info,
    // and whether the slot's host memory resides inside the CUDA-pinned staging/hot RAM range.
    int acquire_resident_lease_ex(int layer, int expert,
                                  const void * out_ptrs[3],
                                  size_t out_sizes[3],
                                  int32_t out_types[3],
                                  bool * out_aligned_256,
                                  size_t * out_total_256,
                                  bool * out_host_pinned) {
        if (out_aligned_256) *out_aligned_256 = false;
        if (out_total_256)   *out_total_256   = 0;
        if (out_host_pinned) *out_host_pinned = false;
        const int slot = acquire_resident_lease(layer, expert, out_ptrs, out_sizes);
        if (slot < 0) return -1;
        const int loc_l = resolve_loc_layer(layer);
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        if (out_types) {
            out_types[0] = int32_t(ent.gate_type);
            out_types[1] = int32_t(ent.up_type);
            out_types[2] = int32_t(ent.down_type);
        }
        const size_t up_off   = align256(size_t(ent.gate_len));
        const size_t down_off = up_off + align256(size_t(ent.up_len));
        const size_t tot_256  = down_off + align256(size_t(ent.down_len));
        const bool is_a256 = aligned_256_ &&
                             ent.gate_off == 0u &&
                             size_t(ent.up_off) == up_off &&
                             size_t(ent.down_off) == down_off &&
                             tot_256 <= size_t(ent.span_4k);
        if (out_aligned_256) *out_aligned_256 = is_a256;
        if (out_total_256)   *out_total_256   = tot_256;
        if (out_host_pinned) {
            const uint8_t * base = slot_ptr(slot);
            *out_host_pinned = is_ptr_in_pinned_range(base, is_a256 ? tot_256 : size_t(ent.span_4k));
        }
        return slot;
    }

    bool is_ptr_in_pinned_range(const void * ptr, size_t len = 1) const noexcept {
        if (!ptr || len == 0) return false;
        const uintptr_t base = pinned_range_base_.load(std::memory_order_acquire);
        const size_t    size = pinned_range_bytes_.load(std::memory_order_acquire);
        if (base == 0 || size == 0 || len > size) return false;
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        return (p >= base) && ((p - base) <= (size - len));
    }

    bool get_expert_types_and_sizes(int layer, int expert, int32_t out_types[3], size_t out_sizes[3]) const noexcept {
        if (!active_.load(std::memory_order_acquire) || n_experts_ <= 0) return false;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        if (ent.up_len == 0 || ent.down_len == 0) return false;
        out_types[0] = int32_t(ent.gate_type); out_sizes[0] = size_t(ent.gate_len);
        out_types[1] = int32_t(ent.up_type);   out_sizes[1] = size_t(ent.up_len);
        out_types[2] = int32_t(ent.down_type); out_sizes[2] = size_t(ent.down_len);
        return true;
    }

    bool get_layer_types_and_sizes(int layer, int32_t out_types[3], size_t out_sizes[3]) const noexcept {
        return get_expert_types_and_sizes(layer, 0, out_types, out_sizes);
    }

    // Representative (median 256B-aligned total size) expert slice sizes for a layer,
    // used by compute_concentrated_vram_layer_mask on MIXED_PREC (.aexp v2) files so a
    // few large hot experts do not halve cuda_layers.
    bool get_layer_median_sizes(int layer, size_t out_sizes[3]) const noexcept {
        if (!active_.load(std::memory_order_acquire) || n_experts_ <= 0) return false;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_) return false;
        const size_t base_idx = size_t(loc_l) * size_t(n_experts_);
        std::vector<std::pair<size_t, int>> ranked;
        ranked.reserve(size_t(n_experts_));
        for (int e = 0; e < n_experts_; ++e) {
            const AexpEntry & ent = entries_[base_idx + size_t(e)];
            if (ent.gate_len == 0 || ent.up_len == 0 || ent.down_len == 0) continue;
            const size_t s256 = align256(size_t(ent.gate_len)) +
                                align256(size_t(ent.up_len)) +
                                align256(size_t(ent.down_len));
            ranked.push_back({s256, e});
        }
        if (ranked.empty()) return false;
        const size_t mid = ranked.size() / 2;
        std::nth_element(ranked.begin(), ranked.begin() + mid, ranked.end(),
            [](const std::pair<size_t, int> & a, const std::pair<size_t, int> & b) {
                return a.first < b.first;
            });
        const AexpEntry & med = entries_[base_idx + size_t(ranked[mid].second)];
        out_sizes[0] = size_t(med.gate_len);
        out_sizes[1] = size_t(med.up_len);
        out_sizes[2] = size_t(med.down_len);
        return true;
    }

    // Compute 256B-aligned VRAM slab size distribution across masked layers (for Dual-Pool Tier-0 VRAM).
    // Only entries whose global layer l = layer_offset_ + loc_l is enabled in (layer_mask_lo, layer_mask_hi)
    // are included so unmasked edge layers cannot inflate Tier-0 VRAM strides.
    // On MIXED_PREC (.aexp v2), out_small_frac is hot-weighted by AEXP_ENTRY_HOT so Tier-0 VRAM
    // prioritizes whichever pool holds the hot experts (Pool 1 on 36B-v2, Pool 0 on 38B-v2).
    bool get_expert_size_distribution(size_t * out_small_stride_256,
                                      size_t * out_large_stride_256,
                                      double * out_small_frac,
                                      uint64_t layer_mask_lo = ~0ULL,
                                      uint64_t layer_mask_hi = ~0ULL) const noexcept {
        if (!active_.load(std::memory_order_acquire) || entries_.empty() || n_layers_ <= 0 || n_experts_ <= 0) {
            return false;
        }
        auto layer_enabled = [layer_mask_lo, layer_mask_hi](int g_layer) -> bool {
            if (g_layer < 0 || g_layer >= 128) return false;
            if (g_layer < 64) return ((layer_mask_lo >> g_layer) & 1ULL) != 0ULL;
            return ((layer_mask_hi >> (g_layer - 64)) & 1ULL) != 0ULL;
        };
        std::vector<size_t> sizes;
        sizes.reserve(entries_.size());
        std::vector<std::pair<size_t, bool>> tagged;
        const bool mixed_v2 = has_intra_layer_mixed_;
        if (mixed_v2) tagged.reserve(entries_.size());
        for (int loc_l = 0; loc_l < n_layers_; ++loc_l) {
            const int g_layer = layer_offset_ + loc_l;
            if (!layer_enabled(g_layer)) continue;
            const size_t base_idx = size_t(loc_l) * size_t(n_experts_);
            for (int e = 0; e < n_experts_; ++e) {
                const AexpEntry & ent = entries_[base_idx + size_t(e)];
                const size_t s256 = align256(size_t(ent.gate_len)) +
                                    align256(size_t(ent.up_len)) +
                                    align256(size_t(ent.down_len));
                if (s256 > 0) {
                    sizes.push_back(s256);
                    if (mixed_v2) {
                        tagged.push_back({s256, (ent.reserved_u16 & AEXP_ENTRY_HOT) != 0u});
                    }
                }
            }
        }
        if (sizes.empty()) return false;
        std::sort(sizes.begin(), sizes.end());
        const size_t small_s = align256(std::max<size_t>(4096, sizes[sizes.size() / 2]));
        const size_t large_s = align256(std::max<size_t>(4096, sizes.back()));
        size_t n_small = 0;
        for (size_t s : sizes) {
            if (s <= small_s) ++n_small;
        }
        double s_frac = double(n_small) / double(sizes.size());
        if (mixed_v2 && !tagged.empty()) {
            size_t n_hot = 0;
            size_t n_hot_small = 0;
            for (const auto & pr : tagged) {
                if (pr.second) {
                    ++n_hot;
                    if (pr.first <= small_s) ++n_hot_small;
                }
            }
            if (n_hot > 0) {
                const double hot_small_frac = double(n_hot_small) / double(n_hot);
                s_frac = 0.85 * hot_small_frac + 0.15 * s_frac;
            } else {
                s_frac = 0.12;
            }
        }
        if (out_small_stride_256) *out_small_stride_256 = small_s;
        if (out_large_stride_256) *out_large_stride_256 = large_s;
        if (out_small_frac)       *out_small_frac       = s_frac;
        return true;
    }

    bool is_expert_hot(int layer, int expert) const noexcept {
        if (!active_.load(std::memory_order_acquire)) return false;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        return (entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)].reserved_u16 & AEXP_ENTRY_HOT) != 0u;
    }

    const uint64_t * resident_bits_flat() const noexcept {
        static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t),
                      "std::atomic<uint64_t> must match uint64_t size");
        static_assert(sizeof(resident_bits_) == MAX_LAYERS * (MAX_EXPERTS / 64) * sizeof(uint64_t),
                      "resident_bits must be contiguous");
        return reinterpret_cast<const uint64_t *>(&resident_bits_[0][0]);
    }

    bool is_resident_fast(int layer, int expert) const noexcept {
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        const int32_t s = lut_[loc_l][expert].load(std::memory_order_acquire);
        return s >= 0 && slots_[size_t(s)].state.load(std::memory_order_acquire) == 2;
    }

    uint64_t hits()            const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses()          const noexcept { return misses_.load(std::memory_order_relaxed); }
    uint64_t bytes_read()      const noexcept { return bytes_read_.load(std::memory_order_relaxed); }
    uint64_t io_uring_reads()  const noexcept { return io_uring_reads_.load(std::memory_order_relaxed); }
    uint64_t coalesced_reads() const noexcept { return coalesced_reads_.load(std::memory_order_relaxed); }
    bool     is_io_uring_active()         const noexcept { return uring_pool_.is_active(); }
    bool     is_io_uring_sqpoll()         const noexcept { return uring_pool_.is_sqpoll(); }
    bool     has_io_uring_fixed_buffers() const noexcept { return uring_pool_.has_fixed_buffers(); }
    size_t   pinned_range_bytes()         const noexcept { return pinned_range_bytes_.load(std::memory_order_acquire); }
    const void * pinned_range_base()      const noexcept {
        return reinterpret_cast<const void *>(pinned_range_base_.load(std::memory_order_acquire));
    }
    uint32_t version()        const noexcept { return version_; }
    uint32_t flags()          const noexcept { return flags_; }
    bool     is_aligned_256() const noexcept { return aligned_256_; }
    bool     is_mixed_prec()  const noexcept { return (flags_ & AEXP_FLAG_MIXED_PREC) != 0u; }
    bool     has_intra_layer_mixed() const noexcept { return has_intra_layer_mixed_; }
    bool     is_reordered()   const noexcept { return (flags_ & AEXP_FLAG_REORDERED) != 0u; }
    int      n_experts()      const noexcept { return n_experts_; }
    PrefetchStats get_prefetch_stats() const noexcept {
        PrefetchStats s;
        s.submitted        = pf_submitted_.load(std::memory_order_relaxed);
        s.skipped_resident = pf_skipped_resident_.load(std::memory_order_relaxed);
        s.skipped_inflight = pf_skipped_inflight_.load(std::memory_order_relaxed);
        s.hits_used        = pf_hits_used_.load(std::memory_order_relaxed);
        s.wasted_evicted   = pf_wasted_evicted_.load(std::memory_order_relaxed);
        s.dedup_waits      = pf_dedup_waits_.load(std::memory_order_relaxed);
        return s;
    }
    uint64_t fingerprint() const noexcept { return fingerprint_; }
    size_t   alloc_bytes() const noexcept { return alloc_bytes_; }
    int      n_slots()      const noexcept { return n_slots_; }
    size_t   slot_stride()  const noexcept { return slot_stride_; }
    int      layer_offset() const noexcept { return layer_offset_; }
    int      n_layers()     const noexcept { return n_layers_; }
    void     set_sparse_layer_map(const std::vector<int> & moe_layers) noexcept {
        for (int i = 0; i < 128; ++i) layer_to_loc_[i] = -1;
        if (int(moe_layers.size()) == n_layers_) {
            for (int loc = 0; loc < n_layers_; ++loc) {
                const int l = moe_layers[size_t(loc)];
                if (l >= 0 && l < 128) layer_to_loc_[l] = loc;
            }
        }
    }
    bool     is_unbuffered() const noexcept { return unbuffered_.load(std::memory_order_acquire); }
    bool     is_dual_pool() const noexcept { return dual_pool_; }
    int      small_slots()  const noexcept { return pools_[0].n_slots; }
    int      large_slots()  const noexcept { return pools_[1].n_slots; }

private:
    struct PoolClass {
        size_t           stride      = 0;
        size_t           byte_offset = 0;
        int              slot_begin  = 0;
        int              n_slots     = 0;
        int              prob_cap    = 0;
        int              prot_cap    = 0;
        std::vector<int> free_stack;
        std::deque<int>  prob_queue;
        std::deque<int>  prot_queue;
    };

    int pool_index_for_entry(const AexpEntry & ent) const noexcept {
        return (dual_pool_ && size_t(ent.span_4k) > pools_[0].stride) ? 1 : 0;
    }

    int pool_index_for_slot(int slot) const noexcept {
        return (dual_pool_ && slot >= pools_[1].slot_begin) ? 1 : 0;
    }

    int resolve_loc_layer(int layer) const noexcept {
        if (layer >= 0 && layer < 128 && layer_to_loc_[layer] >= 0) {
            return layer_to_loc_[layer];
        }
        return layer - layer_offset_;
    }

    int32_t layer_to_loc_[128] = {};

    uint8_t * slot_ptr(int slot) const noexcept {
        const PoolClass & pc = pools_[pool_index_for_slot(slot)];
        return pool_ + pc.byte_offset + size_t(slot - pc.slot_begin) * pc.stride;
    }

    struct SlotMeta {
        int32_t               layer          = -1;
        int32_t               loc_layer      = -1;
        int32_t               expert         = -1;
        std::atomic<uint8_t>  state{0};     // 0=free, 1=loading, 2=ready
        std::atomic<uint32_t> pin_count{0}; // active lease / inline-load pins (never evict while > 0)
        uint8_t               hit_count      = 0;
        std::atomic<uint8_t>  tier{0};      // 0=probationary, 1=protected
        std::atomic<uint8_t>  prefetched_unconsumed{0}; // 1=loaded via prefetch, cleared on real acquire hit
        std::atomic<uint64_t> clock{0};
        std::atomic<uint64_t> last_hit_epoch{0};

        SlotMeta() = default;
        SlotMeta(SlotMeta && other) noexcept
            : layer(other.layer), loc_layer(other.loc_layer), expert(other.expert),
              state(other.state.load(std::memory_order_relaxed)),
              pin_count(other.pin_count.load(std::memory_order_relaxed)),
              hit_count(other.hit_count),
              tier(other.tier.load(std::memory_order_relaxed)),
              prefetched_unconsumed(other.prefetched_unconsumed.load(std::memory_order_relaxed)),
              clock(other.clock.load(std::memory_order_relaxed)),
              last_hit_epoch(other.last_hit_epoch.load(std::memory_order_relaxed)) {}
        SlotMeta & operator=(SlotMeta && other) noexcept {
            layer          = other.layer;
            loc_layer      = other.loc_layer;
            expert         = other.expert;
            state.store(other.state.load(std::memory_order_relaxed), std::memory_order_relaxed);
            pin_count.store(other.pin_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
            hit_count      = other.hit_count;
            tier.store(other.tier.load(std::memory_order_relaxed), std::memory_order_relaxed);
            prefetched_unconsumed.store(other.prefetched_unconsumed.load(std::memory_order_relaxed), std::memory_order_relaxed);
            clock.store(other.clock.load(std::memory_order_relaxed), std::memory_order_relaxed);
            last_hit_epoch.store(other.last_hit_epoch.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };

    struct Job {
        int  slot;
        int  layer;
        int  loc_l;
        int  expert;
        bool hydrate_protected = false;
    };

    bool acquire_expert_internal(int kind, int layer, int expert, bool prefetch_only,
                                 const void ** out_ptr, int32_t * out_type, size_t * out_slice_bytes,
                                 int * out_pinned_slot) {
        if (out_pinned_slot) *out_pinned_slot = -1;
        if (!active_.load(std::memory_order_acquire)) return false;
        const int loc_l = resolve_loc_layer(layer);
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        if (kind < 0 || kind > 2) return false;

        // Lock-free atomic fast hit path for already-protected resident slots in the active layer
        if (!prefetch_only && !shutting_down_.load(std::memory_order_acquire) &&
            active_batch_layer_.load(std::memory_order_acquire) == layer) {
            active_batch_bits_[size_t(expert >> 6)].fetch_or(1ULL << (expert & 63), std::memory_order_acq_rel);
            if (active_batch_layer_.load(std::memory_order_acquire) == layer) {
                const int32_t fast_slot = lut_[loc_l][expert].load(std::memory_order_acquire);
                if (fast_slot >= 0 && fast_slot < n_slots_) {
                    SlotMeta & sm = slots_[size_t(fast_slot)];
                    if (sm.state.load(std::memory_order_acquire) == 2 &&
                        sm.tier.load(std::memory_order_acquire) == 1) {
                        bool fast_ok = false;
                        if (out_pinned_slot) {
                            sm.pin_count.fetch_add(1, std::memory_order_acq_rel);
                            active_pins_total_.fetch_add(1, std::memory_order_acq_rel);
                            if (active_.load(std::memory_order_acquire) &&
                                !shutting_down_.load(std::memory_order_acquire) &&
                                lut_[loc_l][expert].load(std::memory_order_acquire) == fast_slot &&
                                sm.state.load(std::memory_order_acquire) == 2) {
                                *out_pinned_slot = fast_slot;
                                fast_ok = true;
                            } else {
                                release_slot(fast_slot);
                            }
                        } else if (active_.load(std::memory_order_acquire) &&
                                   !shutting_down_.load(std::memory_order_acquire) &&
                                   lut_[loc_l][expert].load(std::memory_order_acquire) == fast_slot &&
                                   sm.state.load(std::memory_order_acquire) == 2) {
                            fast_ok = true;
                        }
                        if (fast_ok) {
                            cur_decode_layer_.store(layer, std::memory_order_relaxed);
                            if (sm.prefetched_unconsumed.load(std::memory_order_relaxed) == 1 &&
                                sm.prefetched_unconsumed.exchange(0, std::memory_order_acq_rel) == 1) {
                                pf_hits_used_.fetch_add(1, std::memory_order_relaxed);
                            }
                            if (kind == 0) {
                                const uint64_t ep = batch_epoch_.load(std::memory_order_relaxed);
                                if (sm.last_hit_epoch.exchange(ep, std::memory_order_relaxed) != ep) {
                                    sm.clock.store(slru_clock_.fetch_add(1, std::memory_order_relaxed) + 1,
                                                   std::memory_order_relaxed);
                                    hits_.fetch_add(1, std::memory_order_relaxed);
                                }
                            } else if (kind == 2) {
                                sm.last_hit_epoch.store(0, std::memory_order_relaxed);
                            }
                            const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
                            const uint8_t * base = slot_ptr(fast_slot);
                            if (kind == 0) {
                                if (out_ptr)         *out_ptr         = base + ent.gate_off;
                                if (out_type)        *out_type        = int32_t(ent.gate_type);
                                if (out_slice_bytes) *out_slice_bytes = size_t(ent.gate_len);
                            } else if (kind == 1) {
                                if (out_ptr)         *out_ptr         = base + ent.up_off;
                                if (out_type)        *out_type        = int32_t(ent.up_type);
                                if (out_slice_bytes) *out_slice_bytes = size_t(ent.up_len);
                            } else {
                                if (out_ptr)         *out_ptr         = base + ent.down_off;
                                if (out_type)        *out_type        = int32_t(ent.down_type);
                                if (out_slice_bytes) *out_slice_bytes = size_t(ent.down_len);
                            }
                            return true;
                        }
                    }
                }
            }
        }

        int slot = -1;
        bool must_load_inline = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (!active_.load(std::memory_order_acquire) || stop_workers_.load(std::memory_order_acquire)) {
                return false;
            }
            cur_decode_layer_.store(layer, std::memory_order_relaxed);
            if (active_batch_layer_.load(std::memory_order_relaxed) != layer) {
                active_batch_layer_.store(layer, std::memory_order_release);
                batch_epoch_.fetch_add(1, std::memory_order_relaxed);
                for (auto & b : active_batch_bits_) b.store(0ULL, std::memory_order_relaxed);
            }
            active_batch_bits_[size_t(expert >> 6)].fetch_or(1ULL << (expert & 63), std::memory_order_release);
            const uint64_t cur_epoch = batch_epoch_.load(std::memory_order_relaxed);

            slot = lut_[loc_l][expert].load(std::memory_order_relaxed);
            if (slot >= 0) {
                if (slots_[size_t(slot)].state.load(std::memory_order_relaxed) == 2) {
                    if (prefetch_only) {
                        return true;
                    }
                    SlotMeta & sm = slots_[size_t(slot)];
                    if (sm.prefetched_unconsumed.load(std::memory_order_relaxed) == 1 &&
                        sm.prefetched_unconsumed.exchange(0, std::memory_order_acq_rel) == 1) {
                        pf_hits_used_.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (kind == 0) {
                        if (sm.last_hit_epoch.exchange(cur_epoch, std::memory_order_relaxed) != cur_epoch) {
                            touch_slru_locked(slot);
                            hits_.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (kind == 2) {
                        // Reset per-batch hit dedup once the down-proj completes so single-layer loops count again
                        sm.last_hit_epoch.store(0, std::memory_order_relaxed);
                    }
                    if (out_pinned_slot) {
                        sm.pin_count.fetch_add(1, std::memory_order_acq_rel);
                        active_pins_total_.fetch_add(1, std::memory_order_acq_rel);
                        *out_pinned_slot = slot;
                    }
                } else if (prefetch_only) {
                    return true;
                } else {
                    pf_dedup_waits_.fetch_add(1, std::memory_order_relaxed);
                    ready_cv_.wait(lk, [this, slot, loc_l, expert]() {
                        return stop_workers_.load(std::memory_order_acquire) ||
                               lut_[loc_l][expert].load(std::memory_order_relaxed) != slot ||
                               slots_[size_t(slot)].state.load(std::memory_order_acquire) != 1;
                    });
                    if (!active_.load(std::memory_order_acquire) || stop_workers_.load(std::memory_order_acquire)) {
                        return false;
                    }
                    slot = lut_[loc_l][expert].load(std::memory_order_relaxed);
                    if (slot < 0 || slots_[size_t(slot)].state.load(std::memory_order_acquire) != 2) return false;
                    SlotMeta & sm = slots_[size_t(slot)];
                    if (sm.prefetched_unconsumed.load(std::memory_order_relaxed) == 1 &&
                        sm.prefetched_unconsumed.exchange(0, std::memory_order_acq_rel) == 1) {
                        pf_hits_used_.fetch_add(1, std::memory_order_relaxed);
                    }
                    const uint64_t ep_after = batch_epoch_.load(std::memory_order_relaxed);
                    if (kind == 0) {
                        if (sm.last_hit_epoch.exchange(ep_after, std::memory_order_relaxed) != ep_after) {
                            touch_slru_locked(slot);
                        }
                    } else if (kind == 2) {
                        sm.last_hit_epoch.store(0, std::memory_order_relaxed);
                    }
                    if (out_pinned_slot) {
                        sm.pin_count.fetch_add(1, std::memory_order_acq_rel);
                        active_pins_total_.fetch_add(1, std::memory_order_acq_rel);
                        *out_pinned_slot = slot;
                    }
                }
            } else {
                misses_.fetch_add(1, std::memory_order_relaxed);
                slot = reserve_slot_for_load_locked(layer, loc_l, expert, false);
                if (slot < 0) return false;
                if (prefetch_only) {
                    slots_[size_t(slot)].prefetched_unconsumed.store(1, std::memory_order_release);
                    if (push_job_locked({slot, layer, loc_l, expert, false})) {
                        pf_submitted_.fetch_add(1, std::memory_order_relaxed);
                        lk.unlock();
                        job_cv_.notify_one();
                        return true;
                    }
                    slots_[size_t(slot)].prefetched_unconsumed.store(0, std::memory_order_relaxed);
                    evict_specific_slot_locked(slot);
                    return false;
                }
                slots_[size_t(slot)].prefetched_unconsumed.store(0, std::memory_order_relaxed);
                // Pin during inline I/O so shutdown() drains before closing fd/freeing pool
                slots_[size_t(slot)].pin_count.fetch_add(1, std::memory_order_acq_rel);
                active_pins_total_.fetch_add(1, std::memory_order_acq_rel);
                must_load_inline = true;
            }
        }

        if (must_load_inline) {
            const bool ok = load_slot_sync(slot, loc_l, expert, -1);
            std::lock_guard<std::mutex> lk(mtx_);
            if (ok && !stop_workers_.load(std::memory_order_acquire)) {
                SlotMeta & sm = slots_[size_t(slot)];
                if (kind == 0) {
                    sm.last_hit_epoch.store(batch_epoch_.load(std::memory_order_relaxed), std::memory_order_relaxed);
                }
                sm.state.store(2, std::memory_order_release);
                resident_bits_[loc_l][size_t(expert >> 6)].fetch_or(1ULL << (expert & 63), std::memory_order_release);
                if (out_pinned_slot) {
                    *out_pinned_slot = slot; // Transfer inline-load pin to caller lease
                } else {
                    const uint32_t prev_slot = sm.pin_count.fetch_sub(1, std::memory_order_acq_rel);
                    const uint32_t prev_tot  = active_pins_total_.fetch_sub(1, std::memory_order_acq_rel);
                    if ((prev_slot == 1 || prev_tot == 1) && shutting_down_.load(std::memory_order_acquire)) {
                        pin_cv_.notify_all();
                    }
                }
            } else {
                const uint32_t prev_slot = slots_[size_t(slot)].pin_count.fetch_sub(1, std::memory_order_acq_rel);
                const uint32_t prev_tot  = active_pins_total_.fetch_sub(1, std::memory_order_acq_rel);
                evict_specific_slot_locked(slot);
                ready_cv_.notify_all();
                if ((prev_slot == 1 || prev_tot == 1) && shutting_down_.load(std::memory_order_acquire)) {
                    pin_cv_.notify_all();
                }
                return false;
            }
            ready_cv_.notify_all();
        }

        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        const uint8_t * base = slot_ptr(slot);
        if (kind == 0) {
            if (out_ptr)         *out_ptr         = base + ent.gate_off;
            if (out_type)        *out_type        = int32_t(ent.gate_type);
            if (out_slice_bytes) *out_slice_bytes = size_t(ent.gate_len);
        } else if (kind == 1) {
            if (out_ptr)         *out_ptr         = base + ent.up_off;
            if (out_type)        *out_type        = int32_t(ent.up_type);
            if (out_slice_bytes) *out_slice_bytes = size_t(ent.up_len);
        } else {
            if (out_ptr)         *out_ptr         = base + ent.down_off;
            if (out_type)        *out_type        = int32_t(ent.down_type);
            if (out_slice_bytes) *out_slice_bytes = size_t(ent.down_len);
        }
        return true;
    }

    void free_pool() noexcept {
        if (!pool_) return;
#if defined(_WIN32)
        _aligned_free(pool_);
#else
        std::free(pool_);
#endif
        pool_ = nullptr;
    }

    bool is_active_pinned_locked(int layer, int expert) const noexcept {
        if (layer != active_batch_layer_.load(std::memory_order_acquire) || expert < 0 || expert >= MAX_EXPERTS) return false;
        return ((active_batch_bits_[size_t(expert >> 6)].load(std::memory_order_acquire) >> (expert & 63)) & 1ULL) != 0ULL;
    }

    void touch_slru_locked(int slot) noexcept {
        SlotMeta & sm = slots_[size_t(slot)];
        PoolClass & pc = pools_[pool_index_for_slot(slot)];
        sm.clock.store(slru_clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        if (sm.hit_count < 255) sm.hit_count++;
        if (sm.tier.load(std::memory_order_relaxed) == 0 && sm.hit_count >= 2) {
            sm.tier.store(1, std::memory_order_release);
            pc.prot_queue.push_back(slot);
            while (int(pc.prot_queue.size()) > pc.prot_cap) {
                const int dslot = pc.prot_queue.front();
                pc.prot_queue.pop_front();
                if (dslot >= 0 && dslot < n_slots_ &&
                    slots_[size_t(dslot)].state.load(std::memory_order_relaxed) == 2 &&
                    slots_[size_t(dslot)].tier.load(std::memory_order_relaxed) == 1) {
                    slots_[size_t(dslot)].tier.store(0, std::memory_order_release);
                    slots_[size_t(dslot)].hit_count = 1;
                    pc.prob_queue.push_back(dslot);
                    break;
                }
            }
        } else if (sm.tier.load(std::memory_order_relaxed) == 1) {
            // True LRU for Protected tier: move touched slot to MRU back of prot_queue
            if (pc.prot_queue.empty() || pc.prot_queue.back() != slot) {
                auto it = std::find(pc.prot_queue.begin(), pc.prot_queue.end(), slot);
                if (it != pc.prot_queue.end()) {
                    pc.prot_queue.erase(it);
                }
                pc.prot_queue.push_back(slot);
            }
        }
    }

    void promote_hydrated_slot_locked(int slot, int loc_l, int expert) noexcept {
        SlotMeta & sm = slots_[size_t(slot)];
        PoolClass & pc = pools_[pool_index_for_slot(slot)];
        if (int(pc.prot_queue.size()) < pc.prot_cap) {
            auto it = std::find(pc.prob_queue.begin(), pc.prob_queue.end(), slot);
            if (it != pc.prob_queue.end()) {
                pc.prob_queue.erase(it);
            }
            sm.hit_count = 2;
            sm.tier.store(1, std::memory_order_release);
            pc.prot_queue.push_back(slot);
        } else {
            sm.hit_count = 1;
            sm.tier.store(0, std::memory_order_release);
        }
        sm.prefetched_unconsumed.store(0, std::memory_order_relaxed);
        sm.clock.store(slru_clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        sm.state.store(2, std::memory_order_release);
        resident_bits_[loc_l][size_t(expert >> 6)].fetch_or(
            1ULL << (expert & 63), std::memory_order_release);
    }

    int reserve_slot_for_load_locked(int layer, int loc_l, int expert, bool prefetch_guard = false) {
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        PoolClass & pc = pools_[pool_index_for_entry(ent)];
        int slot = -1;
        if (!pc.free_stack.empty()) {
            slot = pc.free_stack.back();
            pc.free_stack.pop_back();
        } else {
            auto try_evict = [&](std::deque<int> & q, uint8_t target_tier, bool respect_pin) -> int {
                const size_t n = q.size();
                for (size_t i = 0; i < n; ++i) {
                    const int cand = q.front();
                    q.pop_front();
                    if (cand < 0 || cand >= n_slots_) continue;
                    const SlotMeta & m = slots_[size_t(cand)];
                    const uint8_t st = m.state.load(std::memory_order_relaxed);
                    const uint8_t tr = m.tier.load(std::memory_order_relaxed);
                    if (tr != target_tier || st == 0) {
                        continue; // Discard stale queue entry permanently
                    }
                    if (st == 1) {
                        // In-flight load: preserve in queue so it stays evictable after reaching state==2
                        q.push_back(cand);
                        continue;
                    }
                    if (st != 2) {
                        continue;
                    }
                    // NEVER evict a leased slot (pin_count > 0) or active batch slot, even when respect_pin == false
                    if (m.pin_count.load(std::memory_order_acquire) > 0 ||
                        is_active_pinned_locked(m.layer, m.expert)) {
                        q.push_back(cand);
                        continue;
                    }
                    if (respect_pin && m.layer == cur_decode_layer_.load(std::memory_order_relaxed)) {
                        q.push_back(cand);
                        continue;
                    }
                    return cand;
                }
                return -1;
            };
            slot = try_evict(pc.prob_queue, 0, true);
            if (!prefetch_guard && slot < 0) slot = try_evict(pc.prot_queue, 1, true);
            if (slot < 0) slot = try_evict(pc.prob_queue, 0, false);
            if (!prefetch_guard && slot < 0) slot = try_evict(pc.prot_queue, 1, false);
            if (slot >= 0) {
                SlotMeta & old = slots_[size_t(slot)];
                if (old.state.load(std::memory_order_relaxed) == 2 &&
                    old.prefetched_unconsumed.exchange(0, std::memory_order_acq_rel) == 1) {
                    pf_wasted_evicted_.fetch_add(1, std::memory_order_relaxed);
                }
                if (old.loc_layer >= 0 && old.loc_layer < MAX_LAYERS && old.expert >= 0 && old.expert < MAX_EXPERTS) {
                    lut_[old.loc_layer][old.expert].store(-1, std::memory_order_relaxed);
                    resident_bits_[old.loc_layer][size_t(old.expert >> 6)].fetch_and(
                        ~(1ULL << (old.expert & 63)), std::memory_order_release);
                }
            }
        }
        if (slot < 0) return -1;
        SlotMeta & sm = slots_[size_t(slot)];
        sm.layer          = layer;
        sm.loc_layer      = loc_l;
        sm.expert         = expert;
        sm.state.store(1, std::memory_order_relaxed);
        sm.hit_count      = 1;
        sm.tier.store(0, std::memory_order_relaxed);
        sm.prefetched_unconsumed.store(0, std::memory_order_relaxed);
        sm.clock.store(slru_clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        sm.last_hit_epoch.store(0, std::memory_order_relaxed);
        lut_[loc_l][expert].store(slot, std::memory_order_release);
        pc.prob_queue.push_back(slot);
        return slot;
    }

    void evict_specific_slot_locked(int slot) noexcept {
        if (slot < 0 || slot >= n_slots_) return;
        SlotMeta & sm = slots_[size_t(slot)];
        if (sm.pin_count.load(std::memory_order_acquire) != 0) return;
        if (sm.state.load(std::memory_order_relaxed) == 2 &&
            sm.prefetched_unconsumed.exchange(0, std::memory_order_acq_rel) == 1) {
            pf_wasted_evicted_.fetch_add(1, std::memory_order_relaxed);
        } else {
            sm.prefetched_unconsumed.store(0, std::memory_order_relaxed);
        }
        if (sm.loc_layer >= 0 && sm.loc_layer < MAX_LAYERS && sm.expert >= 0 && sm.expert < MAX_EXPERTS) {
            if (lut_[sm.loc_layer][sm.expert].load(std::memory_order_relaxed) == slot) {
                lut_[sm.loc_layer][sm.expert].store(-1, std::memory_order_relaxed);
            }
            resident_bits_[sm.loc_layer][size_t(sm.expert >> 6)].fetch_and(
                ~(1ULL << (sm.expert & 63)), std::memory_order_release);
        }
        sm.layer          = -1;
        sm.loc_layer      = -1;
        sm.expert         = -1;
        sm.state.store(0, std::memory_order_relaxed);
        sm.hit_count      = 0;
        sm.tier.store(0, std::memory_order_relaxed);
        sm.clock.store(0, std::memory_order_relaxed);
        sm.last_hit_epoch.store(0, std::memory_order_relaxed);
        pools_[pool_index_for_slot(slot)].free_stack.push_back(slot);
    }

#if defined(__linux__)
    int ensure_buffered_fd_linux() {
        int bfd = fd_buffered_.load(std::memory_order_acquire);
        if (bfd >= 0) return bfd;
        std::lock_guard<std::mutex> lk(fd_fallback_mtx_);
        bfd = fd_buffered_.load(std::memory_order_acquire);
        if (bfd >= 0) return bfd;
        if (!path_.empty()) {
            bfd = ::open(path_.c_str(), O_RDONLY);
            if (bfd >= 0) {
                fd_buffered_.store(bfd, std::memory_order_release);
                unbuffered_.store(false, std::memory_order_release);
                std::fprintf(stderr,
                    "[ATLAS-AEXP] O_DIRECT pread returned EINVAL; switching to buffered fallback for %s\n",
                    path_.c_str());
                return bfd;
            }
        }
        if (fd_ >= 0) {
            const int flags = ::fcntl(fd_, F_GETFL);
            if (flags >= 0 && ::fcntl(fd_, F_SETFL, flags & ~O_DIRECT) == 0) {
                unbuffered_.store(false, std::memory_order_release);
                std::fprintf(stderr,
                    "[ATLAS-AEXP] O_DIRECT pread returned EINVAL; cleared O_DIRECT via fcntl for %s\n",
                    path_.c_str());
                return fd_;
            }
        }
        return -1;
    }
#endif

    void try_register_pinned_range_locked(size_t avail_ram_bytes) noexcept {
        if (!pool_ || alloc_bytes_ < kAlign4K || !register_pinned_range_cb_) return;
        const size_t pin_bytes = compute_bounded_pinned_bytes(alloc_bytes_, avail_ram_bytes, pinned_cap_override_bytes_);
        if (pin_bytes < kAlign4K) return;
        if (register_pinned_range_cb_(pool_, pin_bytes)) {
            pinned_range_base_.store(reinterpret_cast<uintptr_t>(pool_), std::memory_order_release);
            pinned_range_bytes_.store(pin_bytes, std::memory_order_release);
        }
    }

    void unregister_pinned_range_locked() noexcept {
        const uintptr_t base = pinned_range_base_.exchange(0, std::memory_order_acq_rel);
        pinned_range_bytes_.store(0, std::memory_order_release);
        if (base != 0 && unregister_pinned_range_cb_) {
            unregister_pinned_range_cb_(reinterpret_cast<void *>(base));
        }
    }

    void load_slots_batch_coalesced(const std::vector<Job> & jobs, std::vector<bool> & out_ok, int worker_idx) {
        out_ok.assign(jobs.size(), false);
        if (jobs.empty()) return;

#if defined(__linux__)
        if (jobs.size() == 1) {
            out_ok[0] = load_slot_sync(jobs[0].slot, jobs[0].loc_l, jobs[0].expert, worker_idx);
            return;
        }
        int active_fd = fd_;
        bool is_unbuf = unbuffered_.load(std::memory_order_acquire);
        if (!is_unbuf) {
            const int bfd = fd_buffered_.load(std::memory_order_acquire);
            if (bfd >= 0) active_fd = bfd;
        }
        if (active_fd < 0) return;

        std::vector<ArenaReadReq> reqs;
        reqs.resize(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            const Job & j = jobs[i];
            const AexpEntry & ent = entries_[size_t(j.loc_l) * size_t(n_experts_) + size_t(j.expert)];
            reqs[i].file_offset = ent.file_offset;
            reqs[i].dst         = slot_ptr(j.slot);
            reqs[i].len         = size_t(ent.span_4k);
            reqs[i].ok          = false;
        }

        uint64_t bytes_done = 0;
        uint64_t uring_done = 0;
        uint64_t coal_done  = 0;
        uring_pool_.read_batch_linux(
            active_fd,
            is_unbuf,
            [this]() -> int { return ensure_buffered_fd_linux(); },
            reqs,
            bytes_done,
            uring_done,
            coal_done);
        if (bytes_done > 0) bytes_read_.fetch_add(bytes_done, std::memory_order_relaxed);
        if (uring_done > 0) io_uring_reads_.fetch_add(uring_done, std::memory_order_relaxed);
        if (coal_done  > 0) coalesced_reads_.fetch_add(coal_done, std::memory_order_relaxed);
        for (size_t i = 0; i < jobs.size(); ++i) {
            out_ok[i] = reqs[i].ok;
        }
        (void) worker_idx;
#elif defined(_WIN32)
        if (jobs.size() == 1) {
            out_ok[0] = load_slot_sync(jobs[0].slot, jobs[0].loc_l, jobs[0].expert, worker_idx);
            return;
        }
        std::vector<ArenaReadReq> reqs(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            const Job & j = jobs[i];
            const AexpEntry & ent = entries_[size_t(j.loc_l) * size_t(n_experts_) + size_t(j.expert)];
            reqs[i].file_offset = ent.file_offset;
            reqs[i].dst         = slot_ptr(j.slot);
            reqs[i].len         = size_t(ent.span_4k);
            reqs[i].ok          = false;
        }
        std::vector<ArenaCoalescedRun> runs;
        build_arena_coalesced_runs(reqs, runs, ArenaIoUringPool::kMaxCoalesceGap, ArenaIoUringPool::kBounceChunkBytes);
        uint8_t * tmp_buf = nullptr;
        size_t tmp_cap = 0;
        for (const auto & run : runs) {
            if (run.req_indices.size() >= 2) {
                coalesced_reads_.fetch_add(1, std::memory_order_relaxed);
                if (run.len > tmp_cap) {
                    if (tmp_buf) _aligned_free(tmp_buf);
                    tmp_buf = static_cast<uint8_t *>(_aligned_malloc(run.len, kAlign4K));
                    tmp_cap = tmp_buf ? run.len : 0;
                }
                if (tmp_buf && read_win32_aligned(run.file_offset, tmp_buf, run.len, worker_idx)) {
                    for (size_t ridx : run.req_indices) {
                        const size_t rel = size_t(reqs[ridx].file_offset - run.file_offset);
                        std::memcpy(reqs[ridx].dst, tmp_buf + rel, reqs[ridx].len);
                        out_ok[ridx] = true;
                        bytes_read_.fetch_add(reqs[ridx].len, std::memory_order_relaxed);
                    }
                    continue;
                }
            }
            for (size_t ridx : run.req_indices) {
                const Job & j = jobs[ridx];
                out_ok[ridx] = load_slot_sync(j.slot, j.loc_l, j.expert, worker_idx);
            }
        }
        if (tmp_buf) _aligned_free(tmp_buf);
#else
        for (size_t i = 0; i < jobs.size(); ++i) {
            out_ok[i] = load_slot_sync(jobs[i].slot, jobs[i].loc_l, jobs[i].expert, worker_idx);
        }
#endif
    }

#if defined(_WIN32)
    bool read_win32_aligned(uint64_t file_offset, uint8_t * dst, size_t len, int worker_idx) {
        struct WinTlsEvent {
            HANDLE ev = nullptr;
            WinTlsEvent() { ev = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
            ~WinTlsEvent() { if (ev) CloseHandle(ev); }
            WinTlsEvent(const WinTlsEvent &) = delete;
            WinTlsEvent & operator=(const WinTlsEvent &) = delete;
        };
        OVERLAPPED ov{};
        ov.Offset     = DWORD(file_offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = DWORD(file_offset >> 32);
        HANDLE ev = nullptr;
        if (worker_idx >= 0 && worker_idx < kWorkers && win_events_[worker_idx]) {
            ev = win_events_[worker_idx];
        } else {
            thread_local WinTlsEvent tls_ev;
            ev = tls_ev.ev;
        }
        if (ev) ResetEvent(ev);
        ov.hEvent = ev;
        DWORD got = 0;
        BOOL ok = ReadFile(h_file_, dst, DWORD(len), &got, &ov);
        if (!ok && GetLastError() == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(h_file_, &ov, &got, TRUE);
        }
        return ok && got >= len;
    }
#endif

    bool load_slot_sync(int slot, int loc_l, int expert, int worker_idx) {
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        uint8_t * dst = slot_ptr(slot);
        const size_t len = size_t(ent.span_4k);
#if defined(_WIN32)
        if (!read_win32_aligned(ent.file_offset, dst, len, worker_idx)) return false;
        bytes_read_.fetch_add(len, std::memory_order_relaxed);
        return true;
#elif defined(__linux__)
        // Lock-free direct ::pread path for single-expert demand misses & 1-job prefetch:
        // zero global mutex contention, zero heap allocation, zero bounce memcpy.
        int active_fd = fd_;
        bool is_unbuf = unbuffered_.load(std::memory_order_acquire);
        if (!is_unbuf) {
            const int bfd = fd_buffered_.load(std::memory_order_acquire);
            if (bfd >= 0) active_fd = bfd;
        }
        if (active_fd < 0) return false;

        size_t total = 0;
        bool tried_fallback = false;
        while (total < len) {
            const ssize_t r = ::pread(
                active_fd,
                dst + total,
                len - total,
                static_cast<off_t>(ent.file_offset + total));
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL && !tried_fallback && is_unbuf) {
                    tried_fallback = true;
                    const int bfd = ensure_buffered_fd_linux();
                    if (bfd >= 0) {
                        active_fd = bfd;
                        is_unbuf  = false;
                        total     = 0;
                        continue;
                    }
                }
                return false;
            }
            if (r == 0) break;
            total += size_t(r);
        }
        if (total < len) return false;
        bytes_read_.fetch_add(len, std::memory_order_relaxed);
        (void) worker_idx;
        return true;
#else
        (void)worker_idx; (void)dst; (void)len;
        return false;
#endif
    }

    static constexpr size_t kJobRingCap  = 1024;
    static constexpr size_t kJobRingMask = kJobRingCap - 1;

    bool push_job_locked(const Job & j) noexcept {
        if (job_count_ >= kJobRingCap) return false;
        job_ring_[job_tail_] = j;
        job_tail_ = (job_tail_ + 1) & kJobRingMask;
        ++job_count_;
        return true;
    }

    bool peek_job_locked(Job & out) const noexcept {
        if (job_count_ == 0) return false;
        out = job_ring_[job_head_];
        return true;
    }

    bool pop_job_locked(Job & out) noexcept {
        if (job_count_ == 0) return false;
        out = job_ring_[job_head_];
        job_head_ = (job_head_ + 1) & kJobRingMask;
        --job_count_;
        return true;
    }

    void clear_jobs_locked() noexcept {
        job_head_ = 0;
        job_tail_ = 0;
        job_count_ = 0;
    }

    void worker_loop(int w) {
        while (true) {
            Job job{};
            bool has_job = false;
            bool more_jobs = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                job_cv_.wait(lk, [this]() {
                    return stop_workers_.load(std::memory_order_acquire) || job_count_ > 0;
                });
                if (stop_workers_.load(std::memory_order_acquire) && job_count_ == 0) return;
                has_job = pop_job_locked(job);
                more_jobs = (job_count_ > 0);
            }
            if (more_jobs) {
                job_cv_.notify_one();
            }
            if (!has_job) continue;
            // Lock-free parallel ::pread per worker (avoids global io_uring mutex contention on ntfs3);
            // coalesced io_uring batch reads remain active in hydrate_from_atlas().
            const bool ok = load_slot_sync(job.slot, job.loc_l, job.expert, w);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (ok && lut_[job.loc_l][job.expert].load(std::memory_order_relaxed) == job.slot &&
                    slots_[size_t(job.slot)].state.load(std::memory_order_relaxed) == 1) {
                    if (job.hydrate_protected) {
                        promote_hydrated_slot_locked(job.slot, job.loc_l, job.expert);
                    } else {
                        slots_[size_t(job.slot)].state.store(2, std::memory_order_release);
                        resident_bits_[job.loc_l][size_t(job.expert >> 6)].fetch_or(
                            1ULL << (job.expert & 63), std::memory_order_release);
                    }
                } else if (!ok && lut_[job.loc_l][job.expert].load(std::memory_order_relaxed) == job.slot) {
                    slots_[size_t(job.slot)].prefetched_unconsumed.store(0, std::memory_order_relaxed);
                    evict_specific_slot_locked(job.slot);
                }
            }
            ready_cv_.notify_all();
        }
    }

    std::string path_;
    uint32_t version_     = 0;
    uint32_t flags_       = 0;
    bool     aligned_256_ = false;
    bool     has_intra_layer_mixed_ = false;
    int n_layers_     = 0;
    int n_experts_    = 0;
    int layer_offset_ = 0;
    uint64_t fingerprint_ = 0;
    size_t slot_stride_ = 0;
    int n_slots_      = 0;
    bool dual_pool_   = false;
    std::atomic<uint64_t> slru_clock_{0};
    std::atomic<uint64_t> batch_epoch_{1};

    uint8_t * pool_ = nullptr;
    size_t alloc_bytes_ = 0;
    RegisterPinnedRangeCb   register_pinned_range_cb_;
    UnregisterPinnedRangeCb unregister_pinned_range_cb_;
    size_t                  pinned_cap_override_bytes_ = 0;
    std::atomic<uintptr_t>  pinned_range_base_{0};
    std::atomic<size_t>     pinned_range_bytes_{0};
    std::atomic<bool> unbuffered_{false};
    ArenaIoUringPool  uring_pool_;
#if defined(_WIN32)
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE win_events_[kWorkers] = {};
#elif defined(__linux__)
    int fd_ = -1;
    std::atomic<int> fd_buffered_{-1};
    std::mutex fd_fallback_mtx_;
#endif

    std::vector<AexpEntry> entries_;
    std::vector<SlotMeta>  slots_;
    PoolClass              pools_[2];
    std::atomic<int>       active_batch_layer_{-1};
    std::array<std::atomic<uint64_t>, MAX_EXPERTS / 64> active_batch_bits_{};
    std::atomic<int32_t>   lut_[MAX_LAYERS][MAX_EXPERTS] = {};
    std::atomic<uint64_t>  resident_bits_[MAX_LAYERS][MAX_EXPERTS / 64] = {};

    mutable std::mutex      mtx_;
    std::condition_variable job_cv_;
    std::condition_variable ready_cv_;
    std::condition_variable pin_cv_;
    Job                     job_ring_[kJobRingCap] = {};
    size_t                  job_head_  = 0;
    size_t                  job_tail_  = 0;
    size_t                  job_count_ = 0;
    std::vector<std::thread> workers_;
    std::atomic<bool>       stop_workers_{false};
    std::atomic<bool>       shutting_down_{false};
    std::atomic<bool>       active_{false};
    std::atomic<int>        cur_decode_layer_{-1};
    std::atomic<uint32_t>   active_pins_total_{0};

    std::atomic<uint64_t>   hits_{0};
    std::atomic<uint64_t>   misses_{0};
    std::atomic<uint64_t>   bytes_read_{0};
    std::atomic<uint64_t>   io_uring_reads_{0};
    std::atomic<uint64_t>   coalesced_reads_{0};
    std::atomic<uint64_t>   pf_submitted_{0};
    std::atomic<uint64_t>   pf_skipped_resident_{0};
    std::atomic<uint64_t>   pf_skipped_inflight_{0};
    std::atomic<uint64_t>   pf_hits_used_{0};
    std::atomic<uint64_t>   pf_wasted_evicted_{0};
    std::atomic<uint64_t>   pf_dedup_waits_{0};
    std::atomic<uint64_t>   pf_pilot_calls_{0};
};

} // namespace atlas
