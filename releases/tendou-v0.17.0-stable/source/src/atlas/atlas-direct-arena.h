#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <malloc.h>
#else
#  include <errno.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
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
//   - 2-hit protected SLRU (20% probationary / 80% protected) + 64x512 resident
//     bitset + per-expert single [gate|up|down] fetch shared across gate/up/down.
// ---------------------------------------------------------------------------
class DirectExpertArena {
public:
    static constexpr int MAX_LAYERS  = 64;
    static constexpr int MAX_EXPERTS = 512;
    static constexpr size_t kAlign4K = 4096ULL;
    static constexpr int kWorkers    = 8;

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

    bool init(const char * aexp_path, size_t ram_budget_mib = 0, int max_slots_override = 0) {
        shutdown();
        if (!aexp_path || aexp_path[0] == '\0') return false;

        FILE * hdr_fp = std::fopen(aexp_path, "rb");
        if (!hdr_fp) {
            std::fprintf(stderr, "[ATLAS-AEXP] Failed to open %s\n", aexp_path);
            return false;
        }
        AexpHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, hdr_fp) != 1 || std::memcmp(hdr.magic, "AEXP0001", 8) != 0) {
            std::fclose(hdr_fp);
            std::fprintf(stderr, "[ATLAS-AEXP] Invalid header in %s\n", aexp_path);
            return false;
        }
        if (hdr.version != 1 || hdr.n_layers == 0 || hdr.n_layers > MAX_LAYERS || hdr.n_experts == 0 || hdr.n_experts > MAX_EXPERTS) {
            std::fclose(hdr_fp);
            return false;
        }
        n_layers_     = int(hdr.n_layers);
        n_experts_    = int(hdr.n_experts);
        layer_offset_ = int((hdr.flags_and_off >> 16) & 0xFFFFU);

        const size_t n_ent = size_t(n_layers_) * size_t(n_experts_);
        entries_.resize(n_ent);
#if defined(_WIN32)
        _fseeki64(hdr_fp, int64_t(hdr.dir_offset), SEEK_SET);
#else
        std::fseek(hdr_fp, long(hdr.dir_offset), SEEK_SET);
#endif
        if (std::fread(entries_.data(), sizeof(AexpEntry), n_ent, hdr_fp) != n_ent) {
            std::fclose(hdr_fp);
            entries_.clear();
            return false;
        }
        std::fclose(hdr_fp);

        size_t max_span = kAlign4K;
        size_t total_payload = 0;
        for (const auto & e : entries_) {
            if (e.span_4k > max_span) max_span = size_t(e.span_4k);
            total_payload += size_t(e.span_4k);
        }
        slot_stride_ = (max_span + kAlign4K - 1ULL) & ~(kAlign4K - 1ULL);

        // Determine RAM pool size (auto: fit inside available RAM minus 2.0 GiB OS safety floor, capped at total needed)
        const size_t avail_ram_snap = query_avail_ram_bytes();
        size_t target_bytes = 0;
        if (max_slots_override > 0) {
            n_slots_ = std::min<int>(int(n_ent), std::max<int>(4, max_slots_override));
        } else {
            if (ram_budget_mib > 0) {
                target_bytes = ram_budget_mib * 1024ULL * 1024ULL;
            } else {
                const size_t os_guard = size_t(2048ULL) * 1024ULL * 1024ULL;
                const size_t cap_auto = size_t(9600ULL) * 1024ULL * 1024ULL;
                if (avail_ram_snap > os_guard + size_t(512ULL) * 1024ULL * 1024ULL) {
                    target_bytes = std::min(cap_auto, avail_ram_snap - os_guard);
                } else {
                    target_bytes = size_t(512ULL) * 1024ULL * 1024ULL;
                }
            }
            const size_t needed_bytes = n_ent * slot_stride_;
            if (target_bytes > needed_bytes) target_bytes = needed_bytes;

            n_slots_ = int(target_bytes / slot_stride_);
            if (n_slots_ < 64) {
                n_slots_ = std::min<int>(int(n_ent), 64);
            }
        }
        const size_t alloc_bytes = size_t(n_slots_) * slot_stride_;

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
            unbuffered_ = false;
        } else {
            unbuffered_ = true;
        }
        if (h_file_ == INVALID_HANDLE_VALUE) {
            free_pool();
            entries_.clear();
            return false;
        }
#elif defined(__linux__)
        fd_ = ::open(aexp_path, O_RDONLY | O_DIRECT);
        if (fd_ >= 0) {
            unbuffered_ = true;
        } else {
            fd_ = ::open(aexp_path, O_RDONLY);
            unbuffered_ = false;
        }
        if (fd_ < 0) {
            free_pool();
            entries_.clear();
            return false;
        }
#endif

        slots_ = std::vector<SlotMeta>(size_t(n_slots_));
        free_stack_.reserve(size_t(n_slots_));
        for (int s = n_slots_ - 1; s >= 0; --s) {
            free_stack_.push_back(s);
        }
        prob_cap_ = std::max(2, n_slots_ / 5);
        prot_cap_ = std::max(2, n_slots_ - prob_cap_);
        prob_queue_.clear();
        prot_queue_.clear();
        active_batch_bits_.fill(0ULL);
        active_batch_layer_ = -1;
        for (int l = 0; l < MAX_LAYERS; ++l) {
            resident_bits_[l].fill(0ULL);
            for (int e = 0; e < MAX_EXPERTS; ++e) {
                lut_[l][e].store(-1, std::memory_order_relaxed);
            }
        }
        cur_decode_layer_.store(-1, std::memory_order_relaxed);
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        bytes_read_.store(0, std::memory_order_relaxed);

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
        std::printf(
            "[ATLAS-AEXP] Direct Managed RAM Arena active: %s (%d slots = %.2f GiB / %.2f GiB total, avail=%.2f GiB, stride=%zu B, unbuffered=%s)\n",
            aexp_path, n_slots_, double(alloc_bytes) / (1024.0 * 1024.0 * 1024.0),
            double(total_payload) / (1024.0 * 1024.0 * 1024.0),
            double(avail_ram_snap) / (1024.0 * 1024.0 * 1024.0),
            slot_stride_, unbuffered_ ? "yes" : "no");
        return true;
    }

    void shutdown() {
        active_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_workers_.store(true, std::memory_order_release);
            job_queue_.clear();
        }
        job_cv_.notify_all();
        ready_cv_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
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
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        free_pool();
        slots_.clear();
        entries_.clear();
        prob_queue_.clear();
        prot_queue_.clear();
        free_stack_.clear();
    }

    bool is_active() const noexcept { return active_.load(std::memory_order_acquire); }

    bool contains_layer(int layer) const noexcept {
        return active_.load(std::memory_order_acquire) &&
               layer >= layer_offset_ && layer < layer_offset_ + n_layers_;
    }

    // Async batch prefetch for all missing active experts of a layer
    void prefetch_layer_experts(int layer, const int32_t * expert_ids, int n_ids) {
        if (!active_.load(std::memory_order_acquire) || !expert_ids || n_ids <= 0) return;
        const int loc_l = layer - layer_offset_;
        if (loc_l < 0 || loc_l >= n_layers_) return;

        std::lock_guard<std::mutex> lk(mtx_);
        cur_decode_layer_.store(layer, std::memory_order_relaxed);
        active_batch_layer_ = layer;
        active_batch_bits_.fill(0ULL);
        const int n_pf = std::min(n_ids, std::max(1, n_slots_));
        for (int i = 0; i < n_pf; ++i) {
            const int e = expert_ids[i];
            if (e >= 0 && e < n_experts_) {
                active_batch_bits_[size_t(e >> 6)] |= (1ULL << (e & 63));
            }
        }
        bool enqueued = false;
        for (int i = 0; i < n_pf; ++i) {
            const int e = expert_ids[i];
            if (e < 0 || e >= n_experts_) continue;
            if (lut_[loc_l][e].load(std::memory_order_relaxed) >= 0) continue;
            const int slot = reserve_slot_for_load_locked(layer, loc_l, e);
            if (slot >= 0) {
                job_queue_.push_back({slot, layer, loc_l, e});
                enqueued = true;
            }
        }
        if (enqueued) {
            job_cv_.notify_all();
        }
    }

    // Acquire resident expert tensor slice (kind: 0=gate, 1=up, 2=down).
    // Fetches entire [gate|up|down] 4 KiB-aligned payload ONCE if missing.
    // Returns raw slice byte size in *out_slice_bytes so caller computes exact row bytes from eff_type.
    bool acquire_expert(int kind, int layer, int expert, bool prefetch_only,
                        const void ** out_ptr, int32_t * out_type, size_t * out_slice_bytes) {
        if (!active_.load(std::memory_order_acquire)) return false;
        const int loc_l = layer - layer_offset_;
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        if (kind < 0 || kind > 2) return false;

        int slot = -1;
        bool must_load_inline = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cur_decode_layer_.store(layer, std::memory_order_relaxed);
            if (active_batch_layer_ != layer) {
                active_batch_layer_ = layer;
                active_batch_bits_.fill(0ULL);
            }
            active_batch_bits_[size_t(expert >> 6)] |= (1ULL << (expert & 63));

            slot = lut_[loc_l][expert].load(std::memory_order_relaxed);
            if (slot >= 0) {
                if (slots_[size_t(slot)].state.load(std::memory_order_relaxed) == 2) {
                    if (kind == 0) {
                        touch_slru_locked(slot);
                    }
                    hits_.fetch_add(1, std::memory_order_relaxed);
                } else if (prefetch_only) {
                    return true;
                } else {
                    ready_cv_.wait(lk, [this, slot, loc_l, expert]() {
                        return stop_workers_.load(std::memory_order_acquire) ||
                               lut_[loc_l][expert].load(std::memory_order_relaxed) != slot ||
                               slots_[size_t(slot)].state.load(std::memory_order_acquire) != 1;
                    });
                    slot = lut_[loc_l][expert].load(std::memory_order_relaxed);
                    if (slot < 0 || slots_[size_t(slot)].state.load(std::memory_order_acquire) != 2) return false;
                    if (kind == 0) {
                        touch_slru_locked(slot);
                    }
                }
            } else {
                misses_.fetch_add(1, std::memory_order_relaxed);
                slot = reserve_slot_for_load_locked(layer, loc_l, expert);
                if (slot < 0) return false;
                if (prefetch_only) {
                    job_queue_.push_back({slot, layer, loc_l, expert});
                    lk.unlock();
                    job_cv_.notify_one();
                    return true;
                }
                must_load_inline = true;
            }
        }

        if (must_load_inline) {
            const bool ok = load_slot_sync(slot, loc_l, expert, -1);
            std::lock_guard<std::mutex> lk(mtx_);
            if (ok) {
                slots_[size_t(slot)].state.store(2, std::memory_order_release);
                resident_bits_[loc_l][size_t(expert >> 6)] |= (1ULL << (expert & 63));
            } else {
                evict_specific_slot_locked(slot);
                ready_cv_.notify_all();
                return false;
            }
            ready_cv_.notify_all();
        }

        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        const uint8_t * base = pool_ + size_t(slot) * slot_stride_;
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

    bool get_resident_ptrs(int layer, int expert, const void * out_ptrs[3], size_t out_sizes[3]) const {
        if (!active_.load(std::memory_order_acquire)) return false;
        const int loc_l = layer - layer_offset_;
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        const int32_t slot = lut_[loc_l][expert].load(std::memory_order_acquire);
        if (slot < 0 || slot >= n_slots_) return false;
        const SlotMeta & sm = slots_[size_t(slot)];
        if (sm.state.load(std::memory_order_acquire) != 2 || sm.layer != layer || sm.expert != expert) return false;
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        const uint8_t * base = pool_ + size_t(slot) * slot_stride_;
        out_ptrs[0] = base + ent.gate_off; out_sizes[0] = size_t(ent.gate_len);
        out_ptrs[1] = base + ent.up_off;   out_sizes[1] = size_t(ent.up_len);
        out_ptrs[2] = base + ent.down_off; out_sizes[2] = size_t(ent.down_len);
        return true;
    }

    bool get_layer_types_and_sizes(int layer, int32_t out_types[3], size_t out_sizes[3]) const noexcept {
        if (!active_.load(std::memory_order_acquire) || n_experts_ <= 0) return false;
        const int loc_l = layer - layer_offset_;
        if (loc_l < 0 || loc_l >= n_layers_) return false;
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_)];
        if (ent.gate_len == 0 || ent.up_len == 0 || ent.down_len == 0) return false;
        out_types[0] = int32_t(ent.gate_type); out_sizes[0] = size_t(ent.gate_len);
        out_types[1] = int32_t(ent.up_type);   out_sizes[1] = size_t(ent.up_len);
        out_types[2] = int32_t(ent.down_type); out_sizes[2] = size_t(ent.down_len);
        return true;
    }

    const uint64_t * resident_bits_flat() const noexcept {
        static_assert(sizeof(resident_bits_) == MAX_LAYERS * (MAX_EXPERTS / 64) * sizeof(uint64_t), "resident_bits must be contiguous");
        return &resident_bits_[0][0];
    }

    bool is_resident_fast(int layer, int expert) const noexcept {
        const int loc_l = layer - layer_offset_;
        if (loc_l < 0 || loc_l >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
        const int32_t s = lut_[loc_l][expert].load(std::memory_order_acquire);
        return s >= 0 && slots_[size_t(s)].state.load(std::memory_order_acquire) == 2;
    }

    uint64_t hits()       const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses()     const noexcept { return misses_.load(std::memory_order_relaxed); }
    uint64_t bytes_read() const noexcept { return bytes_read_.load(std::memory_order_relaxed); }
    int      n_slots()      const noexcept { return n_slots_; }
    size_t   slot_stride()  const noexcept { return slot_stride_; }
    int      layer_offset() const noexcept { return layer_offset_; }
    bool     is_unbuffered() const noexcept { return unbuffered_; }

private:
    struct SlotMeta {
        int32_t              layer      = -1;
        int32_t              loc_layer  = -1;
        int32_t              expert     = -1;
        std::atomic<uint8_t> state{0};     // 0=free, 1=loading, 2=ready
        uint8_t              hit_count  = 0;
        uint8_t              tier       = 0;   // 0=probationary, 1=protected
        uint64_t             clock      = 0;

        SlotMeta() = default;
        SlotMeta(SlotMeta && other) noexcept
            : layer(other.layer), loc_layer(other.loc_layer), expert(other.expert),
              state(other.state.load(std::memory_order_relaxed)),
              hit_count(other.hit_count), tier(other.tier), clock(other.clock) {}
        SlotMeta & operator=(SlotMeta && other) noexcept {
            layer     = other.layer;
            loc_layer = other.loc_layer;
            expert    = other.expert;
            state.store(other.state.load(std::memory_order_relaxed), std::memory_order_relaxed);
            hit_count = other.hit_count;
            tier      = other.tier;
            clock     = other.clock;
            return *this;
        }
    };

    struct Job {
        int slot;
        int layer;
        int loc_l;
        int expert;
    };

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
        if (layer != active_batch_layer_ || expert < 0 || expert >= MAX_EXPERTS) return false;
        return ((active_batch_bits_[size_t(expert >> 6)] >> (expert & 63)) & 1ULL) != 0ULL;
    }

    void touch_slru_locked(int slot) noexcept {
        SlotMeta & sm = slots_[size_t(slot)];
        sm.clock = ++slru_clock_;
        if (sm.hit_count < 255) sm.hit_count++;
        if (sm.tier == 0 && sm.hit_count >= 2) {
            sm.tier = 1;
            prot_queue_.push_back(slot);
            while (int(prot_queue_.size()) > prot_cap_) {
                const int dslot = prot_queue_.front();
                prot_queue_.pop_front();
                if (dslot >= 0 && dslot < n_slots_ &&
                    slots_[size_t(dslot)].state.load(std::memory_order_relaxed) == 2 &&
                    slots_[size_t(dslot)].tier == 1) {
                    slots_[size_t(dslot)].tier = 0;
                    slots_[size_t(dslot)].hit_count = 1;
                    prob_queue_.push_back(dslot);
                    break;
                }
            }
        }
    }

    int reserve_slot_for_load_locked(int layer, int loc_l, int expert) {
        int slot = -1;
        if (!free_stack_.empty()) {
            slot = free_stack_.back();
            free_stack_.pop_back();
        } else {
            auto try_evict = [&](std::deque<int> & q, uint8_t target_tier, bool respect_pin) -> int {
                const size_t n = q.size();
                for (size_t i = 0; i < n; ++i) {
                    const int cand = q.front();
                    q.pop_front();
                    if (cand < 0 || cand >= n_slots_) continue;
                    const SlotMeta & m = slots_[size_t(cand)];
                    if (m.state.load(std::memory_order_relaxed) != 2 || m.tier != target_tier) {
                        continue; // Discard stale queue entry permanently
                    }
                    if (respect_pin && is_active_pinned_locked(m.layer, m.expert)) {
                        q.push_back(cand);
                        continue;
                    }
                    return cand;
                }
                return -1;
            };
            slot = try_evict(prob_queue_, 0, true);
            if (slot < 0) slot = try_evict(prot_queue_, 1, true);
            if (slot < 0) slot = try_evict(prob_queue_, 0, false);
            if (slot < 0) slot = try_evict(prot_queue_, 1, false);
            if (slot >= 0) {
                const SlotMeta & old = slots_[size_t(slot)];
                if (old.loc_layer >= 0 && old.loc_layer < MAX_LAYERS && old.expert >= 0 && old.expert < MAX_EXPERTS) {
                    lut_[old.loc_layer][old.expert].store(-1, std::memory_order_relaxed);
                    resident_bits_[old.loc_layer][size_t(old.expert >> 6)] &= ~(1ULL << (old.expert & 63));
                }
            }
        }
        if (slot < 0) return -1;
        SlotMeta & sm = slots_[size_t(slot)];
        sm.layer     = layer;
        sm.loc_layer = loc_l;
        sm.expert    = expert;
        sm.state.store(1, std::memory_order_relaxed);
        sm.hit_count = 1;
        sm.tier      = 0;
        sm.clock     = ++slru_clock_;
        lut_[loc_l][expert].store(slot, std::memory_order_release);
        prob_queue_.push_back(slot);
        return slot;
    }

    void evict_specific_slot_locked(int slot) noexcept {
        if (slot < 0 || slot >= n_slots_) return;
        SlotMeta & sm = slots_[size_t(slot)];
        if (sm.loc_layer >= 0 && sm.loc_layer < MAX_LAYERS && sm.expert >= 0 && sm.expert < MAX_EXPERTS) {
            if (lut_[sm.loc_layer][sm.expert].load(std::memory_order_relaxed) == slot) {
                lut_[sm.loc_layer][sm.expert].store(-1, std::memory_order_relaxed);
            }
            resident_bits_[sm.loc_layer][size_t(sm.expert >> 6)] &= ~(1ULL << (sm.expert & 63));
        }
        sm.layer = -1;
        sm.loc_layer = -1;
        sm.expert = -1;
        sm.state.store(0, std::memory_order_relaxed);
        sm.hit_count = 0;
        sm.tier = 0;
        sm.clock = 0;
        free_stack_.push_back(slot);
    }

    bool load_slot_sync(int slot, int loc_l, int expert, int worker_idx) {
        const AexpEntry & ent = entries_[size_t(loc_l) * size_t(n_experts_) + size_t(expert)];
        uint8_t * dst = pool_ + size_t(slot) * slot_stride_;
        const size_t len = size_t(ent.span_4k);
#if defined(_WIN32)
        OVERLAPPED ov{};
        ov.Offset     = DWORD(ent.file_offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = DWORD(ent.file_offset >> 32);
        HANDLE ev = (worker_idx >= 0 && worker_idx < kWorkers && win_events_[worker_idx])
            ? win_events_[worker_idx]
            : CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (ev) ResetEvent(ev);
        ov.hEvent = ev;
        DWORD got = 0;
        BOOL ok = ReadFile(h_file_, dst, DWORD(len), &got, &ov);
        if (!ok && GetLastError() == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(h_file_, &ov, &got, TRUE);
        }
        if (ev && (worker_idx < 0 || worker_idx >= kWorkers || ev != win_events_[worker_idx])) {
            CloseHandle(ev);
        }
        if (!ok || got < len) return false;
        bytes_read_.fetch_add(got, std::memory_order_relaxed);
        return true;
#elif defined(__linux__)
        size_t total = 0;
        while (total < len) {
            const ssize_t r = ::pread(fd_, dst + total, len - total, off_t(ent.file_offset + total));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) break;
            total += size_t(r);
        }
        if (total < len) return false;
        bytes_read_.fetch_add(total, std::memory_order_relaxed);
        return true;
#else
        (void)worker_idx; (void)dst; (void)len;
        return false;
#endif
    }

    void worker_loop(int w) {
        while (true) {
            Job job{};
            {
                std::unique_lock<std::mutex> lk(mtx_);
                job_cv_.wait(lk, [this]() {
                    return stop_workers_.load(std::memory_order_acquire) || !job_queue_.empty();
                });
                if (stop_workers_.load(std::memory_order_acquire) && job_queue_.empty()) return;
                job = job_queue_.front();
                job_queue_.erase(job_queue_.begin());
            }
            const bool ok = load_slot_sync(job.slot, job.loc_l, job.expert, w);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (ok && lut_[job.loc_l][job.expert].load(std::memory_order_relaxed) == job.slot &&
                    slots_[size_t(job.slot)].state.load(std::memory_order_relaxed) == 1) {
                    slots_[size_t(job.slot)].state.store(2, std::memory_order_release);
                    resident_bits_[job.loc_l][size_t(job.expert >> 6)] |= (1ULL << (job.expert & 63));
                } else if (!ok && lut_[job.loc_l][job.expert].load(std::memory_order_relaxed) == job.slot) {
                    evict_specific_slot_locked(job.slot);
                }
            }
            ready_cv_.notify_all();
        }
    }

    std::string path_;
    int n_layers_     = 0;
    int n_experts_    = 0;
    int layer_offset_ = 0;
    size_t slot_stride_ = 0;
    int n_slots_      = 0;
    int prob_cap_     = 0;
    int prot_cap_     = 0;
    uint64_t slru_clock_ = 0;

    uint8_t * pool_ = nullptr;
    bool unbuffered_ = false;
#if defined(_WIN32)
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE win_events_[kWorkers] = {};
#elif defined(__linux__)
    int fd_ = -1;
#endif

    std::vector<AexpEntry> entries_;
    std::vector<SlotMeta>  slots_;
    std::vector<int>       free_stack_;
    std::deque<int>        prob_queue_;
    std::deque<int>        prot_queue_;
    int                    active_batch_layer_ = -1;
    std::array<uint64_t, MAX_EXPERTS / 64> active_batch_bits_{};
    std::atomic<int32_t>   lut_[MAX_LAYERS][MAX_EXPERTS] = {};
    std::array<uint64_t, MAX_EXPERTS / 64> resident_bits_[MAX_LAYERS] = {};

    std::mutex              mtx_;
    std::condition_variable job_cv_;
    std::condition_variable ready_cv_;
    std::vector<Job>        job_queue_;
    std::vector<std::thread> workers_;
    std::atomic<bool>       stop_workers_{false};
    std::atomic<bool>       active_{false};
    std::atomic<int>        cur_decode_layer_{-1};

    std::atomic<uint64_t>   hits_{0};
    std::atomic<uint64_t>   misses_{0};
    std::atomic<uint64_t>   bytes_read_{0};
};

} // namespace atlas
