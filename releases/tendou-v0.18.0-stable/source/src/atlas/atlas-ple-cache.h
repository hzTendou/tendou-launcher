#pragma once

/**
 * Tendou Launcher v0.17.0 — 32 MiB PLE (Per-Layer Token Embedding) LRU Cache
 * + Layer-0 Async Direct-I/O Overlap Reader (Linux O_DIRECT/pread + Windows OVERLAPPED).
 *
 * Eliminates the ~2.9 ms/tok serial (n_tasks=1) random 4 KiB page-fault stall on
 * Qwen3.8 Shard 2 (per_layer_token_embd.weight, 28.8 GB, 160 dim IQ4_NL = 90 B/row):
 *   1. A 4-way set-associative RAM LRU cache (~32 MiB -> ~300,000 raw 90B rows)
 *      absorbs ~72-80% of bigram/trigram lookups with 0 I/O and 0 quality loss.
 *   2. Before Layer 0 runs on GPU (in llm_graph_input_ple::set_input), cold misses
 *      are dispatched concurrently in a single async batch (QD=8..16, unbuffered
 *      4 KiB-aligned reads) so they complete behind Layer 0 GPU compute (~0.35 ms).
 *   3. GGML_OP_GET_ROWS resolves rows in O(1) directly from the RAM LRU cache or
 *      completed staging slots, avoiding mmap page faults and OS page-cache thrashing.
 */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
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
#elif defined(__linux__)
#  include <errno.h>
#  include <fcntl.h>
#  include <unistd.h>
#  include <sys/types.h>
#endif

namespace atlas {

class PleLruCache {
public:
    static constexpr size_t kMaxRowBytes  = 128; // IQ4_NL 160 elems = 90 B (fits comfortably <= 128 B)
    static constexpr size_t kSectorBytes  = 4096;
    static constexpr size_t kReadSpan     = 8192; // Handles 90B row straddling a 4 KiB sector boundary
    static constexpr size_t kMaxBatchRows = 256;
    static constexpr int    kWorkers      = 8;

    PleLruCache() = default;
    ~PleLruCache() { shutdown(); }

    PleLruCache(const PleLruCache &) = delete;
    PleLruCache & operator=(const PleLruCache &) = delete;

    bool init(const char * file_path,
              uint64_t tensor_file_offset,
              size_t row_bytes,
              int64_t n_rows,
              const void * tensor_mmap_ptr,
              size_t cache_mb = 32) {
        shutdown();
        if (!file_path || row_bytes == 0 || row_bytes > kMaxRowBytes || n_rows <= 0) {
            return false;
        }
        if (cache_mb == 0) {
            return false;
        }

        file_path_   = file_path;
        file_offset_ = tensor_file_offset;
        row_bytes_   = row_bytes;
        n_rows_      = n_rows;
        tensor_ptr_  = tensor_mmap_ptr;
        lru_clock_.store(0, std::memory_order_relaxed);

        // 4-way set-associative compact SoA cache:
        // SlotTag (~24 B) separated from packed data_pool_ (exact row_bytes_ stride) -> ~2x-2.5x capacity vs 192B AoS
        const size_t target_bytes   = cache_mb * 1024ULL * 1024ULL;
        const size_t bytes_per_slot = sizeof(SlotTag) + row_bytes_;
        const size_t total_slots    = std::max<size_t>(4096, target_bytes / std::max<size_t>(1, bytes_per_slot));
        size_t sets = 1;
        while (sets * 4ULL * 2ULL <= total_slots) {
            sets <<= 1;
        }
        n_sets_    = sets;
        set_mask_  = sets - 1;
        {
            std::unique_lock<std::shared_mutex> ulk(cache_mtx_);
            tags_.resize(sets * 4ULL);
            for (auto & t : tags_) {
                t.row = -1;
                t.stamp.store(0, std::memory_order_relaxed);
                t.valid = 0;
            }
            data_pool_.assign(sets * 4ULL * row_bytes_, 0);
        }

#if defined(_WIN32)
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, file_path, -1, nullptr, 0);
        std::wstring wpath(size_t(std::max(1, wlen)), L'\0');
        if (wlen > 0) {
            MultiByteToWideChar(CP_UTF8, 0, file_path, -1, wpath.data(), wlen);
        }
        // Unbuffered random handle for concurrent OVERLAPPED QD=8 reads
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
                FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            unbuffered_.store(false, std::memory_order_relaxed);
        } else {
            unbuffered_.store(true, std::memory_order_relaxed);
        }
        if (h_file_ == INVALID_HANDLE_VALUE) {
            std::unique_lock<std::shared_mutex> ulk(cache_mtx_);
            tags_.clear();
            data_pool_.clear();
            return false;
        }
        for (int i = 0; i < kWorkers; ++i) {
            io_bufs_[i] = static_cast<uint8_t *>(_aligned_malloc(kReadSpan, kSectorBytes));
            events_[i]  = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            win_pending_[i] = false;
        }
#elif defined(__linux__)
        fd_buffered_.store(-1, std::memory_order_relaxed);
        fd_ = ::open(file_path, O_RDONLY | O_DIRECT);
        if (fd_ >= 0) {
            unbuffered_.store(true, std::memory_order_relaxed);
        } else {
            fd_ = ::open(file_path, O_RDONLY);
            unbuffered_.store(false, std::memory_order_relaxed);
        }
        if (fd_ < 0) {
            std::unique_lock<std::shared_mutex> ulk(cache_mtx_);
            tags_.clear();
            data_pool_.clear();
            return false;
        }
        // Spawn tiny worker pool for parallel pread (safe across ext4 & ntfs3)
        stop_workers_.store(false, std::memory_order_release);
        for (int i = 0; i < kWorkers; ++i) {
            void * p = nullptr;
            if (posix_memalign(&p, kSectorBytes, kReadSpan) == 0) {
                io_bufs_[i] = static_cast<uint8_t *>(p);
            }
            workers_.emplace_back([this, i]() { linux_worker_loop(i); });
        }
#endif

        staging_.assign(kMaxBatchRows, StageEntry{});
        active_.store(true, std::memory_order_release);
        return true;
    }

    void shutdown() {
        active_.store(false, std::memory_order_release);
#if defined(__linux__)
        // Wake any waiter inside wait_inflight_locked() before acquiring wait_mtx_
        {
            std::lock_guard<std::mutex> qlk(q_mtx_);
            stop_workers_.store(true, std::memory_order_release);
        }
        q_cv_.notify_all();
        done_cv_.notify_all();
#endif
        std::lock_guard<std::mutex> wlk(wait_mtx_);
#if defined(_WIN32)
        if (h_file_ != INVALID_HANDLE_VALUE) {
            bool any_pending = has_inflight_.load(std::memory_order_acquire) || (win_inflight_ > 0);
            for (int i = 0; i < kWorkers; ++i) {
                if (win_pending_[i]) any_pending = true;
            }
            if (any_pending) {
                CancelIoEx(h_file_, nullptr);
                for (int i = 0; i < kWorkers; ++i) {
                    if (win_pending_[i]) {
                        DWORD drained = 0;
                        GetOverlappedResult(h_file_, &ov_[i], &drained, TRUE);
                        win_pending_[i] = false;
                    }
                }
                win_inflight_ = 0;
                has_inflight_.store(false, std::memory_order_release);
            }
            CloseHandle(h_file_);
            h_file_ = INVALID_HANDLE_VALUE;
        }
        for (int i = 0; i < kWorkers; ++i) {
            if (events_[i]) {
                CloseHandle(events_[i]);
                events_[i] = nullptr;
            }
            if (io_bufs_[i]) {
                _aligned_free(io_bufs_[i]);
                io_bufs_[i] = nullptr;
            }
        }
#elif defined(__linux__)
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        has_inflight_.store(false, std::memory_order_release);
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
        for (int i = 0; i < kWorkers; ++i) {
            if (io_bufs_[i]) {
                std::free(io_bufs_[i]);
                io_bufs_[i] = nullptr;
            }
        }
#endif
        {
            std::unique_lock<std::shared_mutex> ulk(cache_mtx_);
            tags_.clear();
            data_pool_.clear();
        }
        staging_.clear();
        file_path_.clear();
        tensor_ptr_ = nullptr;
    }

    bool matches_tensor(const void * ptr) const noexcept {
        return active_.load(std::memory_order_acquire) && ptr != nullptr && ptr == tensor_ptr_;
    }

    // Dispatches non-blocking async batch reads for all cache misses BEFORE Layer 0 starts.
    void prefetch_batch_async(const int32_t * row_ids, int n_ids) {
        if (!active_.load(std::memory_order_acquire) || !row_ids || n_ids <= 0) {
            return;
        }
        std::lock_guard<std::mutex> lk(wait_mtx_);
        if (!active_.load(std::memory_order_acquire)) {
            return;
        }
        // Finish any prior un-waited batch safely
        wait_inflight_locked();

        const uint64_t epoch = ++epoch_;
        n_staged_ = 0;

        for (int i = 0; i < n_ids && n_staged_ < int(kMaxBatchRows); ++i) {
            const int64_t r = row_ids[i];
            if (r < 0 || r >= n_rows_) continue;
            if (lookup_locked(r, nullptr)) {
                hits_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            // Deduplicate within the same batch
            bool dup = false;
            for (int s = 0; s < n_staged_; ++s) {
                if (staging_[size_t(s)].row == r) { dup = true; break; }
            }
            if (dup) continue;
            misses_.fetch_add(1, std::memory_order_relaxed);
            staging_[size_t(n_staged_)].row   = r;
            staging_[size_t(n_staged_)].ready = false;
            staging_[size_t(n_staged_)].epoch = epoch;
            ++n_staged_;
        }
        if (n_staged_ == 0) return;

#if defined(_WIN32)
        if (unbuffered_.load(std::memory_order_acquire)) {
            // Submit up to kWorkers concurrent OVERLAPPED ReadFile requests immediately!
            win_inflight_ = std::min(n_staged_, kWorkers);
            for (int w = 0; w < win_inflight_; ++w) {
                submit_win_overlapped(w, staging_[size_t(w)].row, w);
            }
            has_inflight_.store(true, std::memory_order_release);
            return;
        }
#elif defined(__linux__)
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            batch_cursor_.store(0, std::memory_order_relaxed);
            batch_done_.store(0, std::memory_order_relaxed);
            batch_target_ = n_staged_;
            ++batch_gen_;
            has_inflight_.store(true, std::memory_order_release);
        }
        q_cv_.notify_all();
        return;
#endif
        // Buffered Windows fallback: read synchronously in prefetch or defer
        for (int s = 0; s < n_staged_; ++s) {
            read_row_direct_sync(staging_[size_t(s)].row, staging_[size_t(s)].data);
            staging_[size_t(s)].ready = true;
            insert_slot(staging_[size_t(s)].row, staging_[size_t(s)].data);
        }
        has_inflight_.store(false, std::memory_order_release);
    }

    // Waits for any async batch dispatched in set_input and promotes rows into LRU.
    void wait_inflight() {
        if (!has_inflight_.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(wait_mtx_);
        if (!active_.load(std::memory_order_acquire)) {
            return;
        }
        wait_inflight_locked();
    }

    // Copies exact raw quantized row bytes into out_raw (returns false only on I/O failure).
    bool get_row_raw(int64_t row, void * out_raw) {
        if (!active_.load(std::memory_order_acquire) || row < 0 || row >= n_rows_ || !out_raw) {
            return false;
        }
        // Fast shared-lock hit path when no async prefetch batch is in flight (zero exclusive contention)
        if (!has_inflight_.load(std::memory_order_acquire)) {
            std::shared_lock<std::shared_mutex> slk(cache_mtx_);
            if (active_.load(std::memory_order_acquire) && lookup_shared(row, out_raw)) {
                return true;
            }
        }
        std::lock_guard<std::mutex> lk(wait_mtx_);
        if (!active_.load(std::memory_order_acquire)) {
            return false;
        }
        wait_inflight_locked();
        {
            std::shared_lock<std::shared_mutex> slk(cache_mtx_);
            if (lookup_shared(row, out_raw)) {
                return true;
            }
        }
        // Cache miss outside prefetch (e.g. direct unit test or eviction inside huge batch)
        uint8_t tmp[kMaxRowBytes];
        if (!read_row_direct_sync(row, tmp)) {
            return false;
        }
        insert_slot(row, tmp);
        std::memcpy(out_raw, tmp, row_bytes_);
        return true;
    }

    uint64_t hits()   const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }

private:
    struct SlotTag {
        int64_t               row = -1;
        std::atomic<uint64_t> stamp{0};
        uint8_t               valid = 0;

        SlotTag() = default;
        SlotTag(const SlotTag & o) noexcept
            : row(o.row), stamp(o.stamp.load(std::memory_order_relaxed)), valid(o.valid) {}
        SlotTag & operator=(const SlotTag & o) noexcept {
            row = o.row;
            stamp.store(o.stamp.load(std::memory_order_relaxed), std::memory_order_relaxed);
            valid = o.valid;
            return *this;
        }
    };

    void wait_inflight_locked() {
        if (!has_inflight_.load(std::memory_order_acquire)) {
            return;
        }
#if defined(_WIN32)
        if (unbuffered_.load(std::memory_order_acquire) && win_inflight_ > 0) {
            int next_idx = win_inflight_;
            int active_mask = (1 << win_inflight_) - 1;
            while (active_mask != 0) {
                for (int w = 0; w < win_inflight_; ++w) {
                    if (((active_mask >> w) & 1) == 0) continue;
                    const int s_idx = win_slot_idx_[w];
                    const int64_t row = staging_[size_t(s_idx)].row;
                    const size_t off_in_sec = win_sec_off_[w];
                    DWORD bytes = 0;
                    if (win_pending_[w] && GetOverlappedResult(h_file_, &ov_[w], &bytes, TRUE)) {
                        if (bytes >= off_in_sec + row_bytes_) {
                            std::memcpy(staging_[size_t(s_idx)].data, io_bufs_[w] + off_in_sec, row_bytes_);
                            staging_[size_t(s_idx)].ready = true;
                            insert_slot(row, staging_[size_t(s_idx)].data);
                        }
                    } else if (!win_pending_[w]) {
                        // Fallback if overlapped submit failed synchronously
                        if (read_row_direct_sync(row, staging_[size_t(s_idx)].data)) {
                            staging_[size_t(s_idx)].ready = true;
                            insert_slot(row, staging_[size_t(s_idx)].data);
                        }
                    }
                    win_pending_[w] = false;
                    if (next_idx < n_staged_) {
                        submit_win_overlapped(w, staging_[size_t(next_idx)].row, next_idx);
                        ++next_idx;
                    } else {
                        active_mask &= ~(1 << w);
                    }
                }
            }
            win_inflight_ = 0;
        }
#elif defined(__linux__)
        {
            std::unique_lock<std::mutex> qlk(q_mtx_);
            done_cv_.wait(qlk, [this]() {
                return batch_done_.load(std::memory_order_acquire) >= batch_target_ ||
                       stop_workers_.load(std::memory_order_acquire);
            });
        }
        for (int s = 0; s < n_staged_; ++s) {
            if (staging_[size_t(s)].ready) {
                insert_slot(staging_[size_t(s)].row, staging_[size_t(s)].data);
            }
        }
#endif
        has_inflight_.store(false, std::memory_order_release);
    }

    struct StageEntry {
        int64_t  row   = -1;
        uint64_t epoch = 0;
        bool     ready = false;
        uint8_t  data[kMaxRowBytes] = {};
    };

    static inline uint64_t mix64(uint64_t x) noexcept {
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    bool lookup_shared(int64_t row, void * out_raw) noexcept {
        if (tags_.empty()) return false;
        const size_t set_idx = size_t(mix64(uint64_t(row))) & set_mask_;
        const size_t base_idx = set_idx * 4ULL;
        for (size_t w = 0; w < 4; ++w) {
            SlotTag & tag = tags_[base_idx + w];
            if (tag.valid && tag.row == row) {
                tag.stamp.store(lru_clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                if (out_raw) {
                    std::memcpy(out_raw, data_pool_.data() + (base_idx + w) * row_bytes_, row_bytes_);
                }
                return true;
            }
        }
        return false;
    }

    bool lookup_locked(int64_t row, void * out_raw) noexcept {
        std::shared_lock<std::shared_mutex> slk(cache_mtx_);
        return lookup_shared(row, out_raw);
    }

    void insert_slot(int64_t row, const void * raw) noexcept {
        std::unique_lock<std::shared_mutex> ulk(cache_mtx_);
        if (tags_.empty()) return;
        const size_t set_idx = size_t(mix64(uint64_t(row))) & set_mask_;
        const size_t base_idx = set_idx * 4ULL;
        size_t victim = 0;
        uint64_t min_stamp = UINT64_MAX;
        for (size_t w = 0; w < 4; ++w) {
            SlotTag & tag = tags_[base_idx + w];
            if (tag.valid && tag.row == row) {
                tag.stamp.store(lru_clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                return;
            }
            if (!tag.valid) {
                victim = w;
                break;
            }
            const uint64_t st = tag.stamp.load(std::memory_order_relaxed);
            if (st < min_stamp) {
                min_stamp = st;
                victim = w;
            }
        }
        SlotTag & dst = tags_[base_idx + victim];
        dst.row   = row;
        dst.valid = 1;
        dst.stamp.store(lru_clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        std::memcpy(data_pool_.data() + (base_idx + victim) * row_bytes_, raw, row_bytes_);
    }

    bool read_row_direct_sync(int64_t row, void * dst_raw) {
        const uint64_t abs_off = file_offset_ + uint64_t(row) * uint64_t(row_bytes_);
#if defined(_WIN32)
        if (unbuffered_.load(std::memory_order_acquire)) {
            const uint64_t sec_off  = abs_off & ~uint64_t(kSectorBytes - 1);
            const size_t   in_sec   = size_t(abs_off - sec_off);
            const size_t   read_len = ((in_sec + row_bytes_ + kSectorBytes - 1) & ~(kSectorBytes - 1));
            OVERLAPPED ov{};
            ov.Offset     = DWORD(sec_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = DWORD(sec_off >> 32);
            HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ov.hEvent = ev;
            uint8_t * tmp = io_bufs_[0];
            DWORD got = 0;
            BOOL ok = ReadFile(h_file_, tmp, DWORD(read_len), &got, &ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(h_file_, &ov, &got, TRUE);
            }
            if (ev) CloseHandle(ev);
            if (!ok || got < in_sec + row_bytes_) return false;
            std::memcpy(dst_raw, tmp + in_sec, row_bytes_);
            return true;
        } else {
            OVERLAPPED ov{};
            ov.Offset     = DWORD(abs_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = DWORD(abs_off >> 32);
            DWORD got = 0;
            if (!ReadFile(h_file_, dst_raw, DWORD(row_bytes_), &got, &ov) && GetLastError() == ERROR_IO_PENDING) {
                GetOverlappedResult(h_file_, &ov, &got, TRUE);
            }
            return got == row_bytes_;
        }
#elif defined(__linux__)
        return read_row_linux(0, abs_off, dst_raw);
#else
        (void)abs_off; (void)dst_raw;
        return false;
#endif
    }

#if defined(_WIN32)
    void submit_win_overlapped(int worker_slot, int64_t row, int stage_idx = -1) {
        if (stage_idx < 0) stage_idx = worker_slot;
        const uint64_t abs_off  = file_offset_ + uint64_t(row) * uint64_t(row_bytes_);
        const uint64_t sec_off  = abs_off & ~uint64_t(kSectorBytes - 1);
        const size_t   in_sec   = size_t(abs_off - sec_off);
        const size_t   read_len = ((in_sec + row_bytes_ + kSectorBytes - 1) & ~(kSectorBytes - 1));
        win_slot_idx_[worker_slot] = stage_idx;
        win_sec_off_[worker_slot]  = in_sec;
        ResetEvent(events_[worker_slot]);
        std::memset(&ov_[worker_slot], 0, sizeof(OVERLAPPED));
        ov_[worker_slot].Offset     = DWORD(sec_off & 0xFFFFFFFFULL);
        ov_[worker_slot].OffsetHigh = DWORD(sec_off >> 32);
        ov_[worker_slot].hEvent     = events_[worker_slot];
        DWORD got = 0;
        BOOL ok = ReadFile(h_file_, io_bufs_[worker_slot], DWORD(read_len), &got, &ov_[worker_slot]);
        if (ok) {
            win_pending_[worker_slot] = true;
            SetEvent(events_[worker_slot]);
        } else {
            win_pending_[worker_slot] = (GetLastError() == ERROR_IO_PENDING);
        }
    }

    HANDLE     h_file_ = INVALID_HANDLE_VALUE;
    OVERLAPPED ov_[kWorkers] = {};
    HANDLE     events_[kWorkers] = {};
    int        win_slot_idx_[kWorkers] = {};
    size_t     win_sec_off_[kWorkers]  = {};
    bool       win_pending_[kWorkers]  = {};
    int        win_inflight_ = 0;
#elif defined(__linux__)
    int ensure_buffered_fd_linux() {
        int bfd = fd_buffered_.load(std::memory_order_acquire);
        if (bfd >= 0) return bfd;
        std::lock_guard<std::mutex> lk(fd_fallback_mtx_);
        bfd = fd_buffered_.load(std::memory_order_acquire);
        if (bfd >= 0) return bfd;
        if (!file_path_.empty()) {
            bfd = ::open(file_path_.c_str(), O_RDONLY);
            if (bfd >= 0) {
                fd_buffered_.store(bfd, std::memory_order_release);
                unbuffered_.store(false, std::memory_order_release);
                std::fprintf(stderr,
                    "[ATLAS-PLE] O_DIRECT pread returned EINVAL; switching to buffered fallback for %s\n",
                    file_path_.c_str());
                return bfd;
            }
        }
        if (fd_ >= 0) {
            const int flags = ::fcntl(fd_, F_GETFL);
            if (flags >= 0 && ::fcntl(fd_, F_SETFL, flags & ~O_DIRECT) == 0) {
                unbuffered_.store(false, std::memory_order_release);
                std::fprintf(stderr,
                    "[ATLAS-PLE] O_DIRECT pread returned EINVAL; cleared O_DIRECT via fcntl for %s\n",
                    file_path_.c_str());
                return fd_;
            }
        }
        return -1;
    }

    bool pread_exact_linux(int fd, void * dst, size_t len, uint64_t off) const noexcept {
        uint8_t * p = static_cast<uint8_t *>(dst);
        size_t total = 0;
        while (total < len) {
            const ssize_t r = ::pread(fd, p + total, len - total, off_t(off + total));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            total += size_t(r);
        }
        return true;
    }

    bool read_row_linux(int worker_id, uint64_t abs_off, void * dst_raw) {
        if (unbuffered_.load(std::memory_order_acquire) &&
            worker_id >= 0 && worker_id < kWorkers && io_bufs_[worker_id]) {
            const uint64_t sec_off  = abs_off & ~uint64_t(kSectorBytes - 1);
            const size_t   in_sec   = size_t(abs_off - sec_off);
            const size_t   read_len = ((in_sec + row_bytes_ + kSectorBytes - 1) & ~(kSectorBytes - 1));
            size_t total = 0;
            bool need_fallback = false;
            int err = 0;
            while (total < read_len) {
                const ssize_t r = ::pread(fd_, io_bufs_[worker_id] + total, read_len - total, off_t(sec_off + total));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    err = errno;
                    if (err == EINVAL) {
                        need_fallback = true;
                    }
                    break;
                }
                if (r == 0) break;
                total += size_t(r);
            }
            if (!need_fallback && err == 0 && total >= in_sec + row_bytes_) {
                std::memcpy(dst_raw, io_bufs_[worker_id] + in_sec, row_bytes_);
                return true;
            }
            if (!need_fallback) {
                return false;
            }
            const int bfd = ensure_buffered_fd_linux();
            if (bfd < 0) return false;
            return pread_exact_linux(bfd, dst_raw, row_bytes_, abs_off);
        }
        int active_fd = fd_buffered_.load(std::memory_order_acquire);
        if (active_fd < 0) active_fd = fd_;
        if (active_fd < 0) return false;
        return pread_exact_linux(active_fd, dst_raw, row_bytes_, abs_off);
    }

    void linux_worker_loop(int worker_id) {
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                q_cv_.wait(lk, [this, seen_gen]() {
                    return stop_workers_.load(std::memory_order_acquire) || batch_gen_ != seen_gen;
                });
                if (stop_workers_.load(std::memory_order_acquire)) return;
                seen_gen = batch_gen_;
            }
            while (true) {
                const int idx = batch_cursor_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= batch_target_) break;
                const int64_t row = staging_[size_t(idx)].row;
                const uint64_t abs_off = file_offset_ + uint64_t(row) * uint64_t(row_bytes_);
                const bool ok = read_row_linux(worker_id, abs_off, staging_[size_t(idx)].data);
                staging_[size_t(idx)].ready = ok;
                if (batch_done_.fetch_add(1, std::memory_order_acq_rel) + 1 >= batch_target_) {
                    std::lock_guard<std::mutex> lk(q_mtx_);
                    done_cv_.notify_all();
                }
            }
        }
    }

    int                     fd_ = -1;
    std::atomic<int>        fd_buffered_{-1};
    std::mutex              fd_fallback_mtx_;
    std::vector<std::thread> workers_;
    std::mutex              q_mtx_;
    std::condition_variable q_cv_;
    std::condition_variable done_cv_;
    std::atomic<bool>       stop_workers_{false};
    uint64_t                batch_gen_ = 0;
    std::atomic<int>        batch_cursor_{0};
    std::atomic<int>        batch_done_{0};
    int                     batch_target_ = 0;
#endif

    uint8_t *         io_bufs_[kWorkers] = {};
    std::atomic<bool> unbuffered_{false};
    std::string       file_path_;
    uint64_t          file_offset_ = 0;
    size_t            row_bytes_   = 0;
    int64_t           n_rows_      = 0;
    const void *      tensor_ptr_  = nullptr;

    std::vector<SlotTag>    tags_;
    std::vector<uint8_t>    data_pool_;
    size_t                  n_sets_    = 0;
    size_t                  set_mask_  = 0;
    std::atomic<uint64_t>   lru_clock_{0};
    mutable std::shared_mutex cache_mtx_;

    std::vector<StageEntry> staging_;
    int                     n_staged_  = 0;
    uint64_t                epoch_     = 0;
    std::atomic<bool>       active_{false};
    std::atomic<bool>       has_inflight_{false};
    std::mutex              wait_mtx_;

    std::atomic<uint64_t>   hits_{0};
    std::atomic<uint64_t>   misses_{0};
};

} // namespace atlas
