#pragma once

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>
#include <mutex>
#include <atomic>
#include <memory>
#include <functional>

#if defined(_WIN32)
#include <malloc.h>
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <linux/io_uring.h>
#endif

namespace atlas {

// ---------------------------------------------------------------------------
// Dynamic liburing bindings & fallback structures for Linux io_uring
// ---------------------------------------------------------------------------
#if defined(__linux__)

struct AppIoUringSq {
    unsigned * khead;
    unsigned * ktail;
    unsigned * kring_mask;
    unsigned * kring_entries;
    unsigned * kflags;
    unsigned * kdropped;
    unsigned * array;
    struct io_uring_sqe * sqes;
    unsigned sqe_head;
    unsigned sqe_tail;
    size_t ring_sz;
    void * ring_ptr;
    unsigned ring_mask;
    unsigned ring_entries;
    unsigned pad[2];
};

struct AppIoUringCq {
    unsigned * khead;
    unsigned * ktail;
    unsigned * kring_mask;
    unsigned * kring_entries;
    unsigned * kflags;
    unsigned * koverflow;
    struct io_uring_cqe * cqes;
    size_t ring_sz;
    void * ring_ptr;
    unsigned ring_mask;
    unsigned ring_entries;
    unsigned pad[2];
};

struct AppIoUring {
    struct AppIoUringSq sq;
    struct AppIoUringCq cq;
    unsigned flags;
    int ring_fd;
    unsigned features;
    int enter_ring_fd;
    __u8 int_flags;
    __u8 pad[3];
    unsigned pad2;
    uint64_t abi_tail_pad[32]; // Guard against larger struct io_uring in newer liburing.so.2 ABI
};

typedef int (*fn_io_uring_queue_init_params)(unsigned entries, struct AppIoUring * ring, struct io_uring_params * p);
typedef int (*fn_io_uring_queue_init)(unsigned entries, struct AppIoUring * ring, unsigned flags);
typedef void (*fn_io_uring_queue_exit)(struct AppIoUring * ring);
typedef struct io_uring_sqe * (*fn_io_uring_get_sqe)(struct AppIoUring * ring);
typedef int (*fn_io_uring_submit)(struct AppIoUring * ring);
typedef int (*fn_io_uring_wait_cqes)(struct AppIoUring * ring, struct io_uring_cqe ** cqe_ptr, unsigned wait_nr, void * ts, void * sig);
typedef int (*fn_io_uring_register_buffers)(struct AppIoUring * ring, const struct iovec * iovecs, unsigned nr_iovecs);
typedef int (*fn_io_uring_unregister_buffers)(struct AppIoUring * ring);

#endif // __linux__

// Function prototypes from atlas-engine.h
void * atlas_get_libcuda_handle();
bool atlas_cuda_host_register(void * ptr, size_t size);
void atlas_cuda_host_unregister(void * ptr);

struct DmaSlot {
    uint8_t * host_pinned_ptr = nullptr;
    void    * dev_vram_ptr     = nullptr;
    size_t    size_bytes       = 0;
    size_t    payload_offset   = 0;
    size_t    aligned_bytes    = 0;
    uint64_t  aligned_offset   = 0;
    int       active_fd        = -1;
    int       layer            = -1;
    int       expert_id        = -1;
    uint64_t  file_offset      = 0;
    bool      in_flight        = false;
    bool      is_completed     = false;
    bool      reserved_by_job  = false;
    uint64_t  request_id       = 0;
};

// Phase 18 WP3: Asynchronous 3-tensor (gate/up/down) NVMe -> Tier-0 VRAM DMA job handle
struct ExpertDmaJob {
    int    layer          = -1;
    int    expert         = -1;
    int    vram_slot      = -1;
    int    dma_slots[3]   = {-1, -1, -1};
    int    n_chunks       = 0;
    void * cuda_event     = nullptr;
    bool   completed_sync = false;
    bool   valid          = false;
};

// ===========================================================================
// DirectStorageIoUringDMA: High-performance O_DIRECT + io_uring NVMe DMA Engine
// Bypasses Linux page cache, VFS buffers, and FUSE to stream weights directly
// from NVMe SSD into Pinned Host Ring and asynchronously DMA to GPU GDDR6 VRAM.
// ===========================================================================
class DirectStorageIoUringDMA {
public:
    static constexpr size_t SECTOR_ALIGNMENT = 4096;
    static constexpr size_t NUM_SLOTS        = 4;
    static constexpr size_t SLOT_SIZE        = 32 * 1024 * 1024; // 32 MiB circular staging slot (total 128 MiB)
    static constexpr size_t MAX_SLICE_BYTES  = SLOT_SIZE - SECTOR_ALIGNMENT; // Guaranteed aligned fit for any offset
    static constexpr size_t RING_ENTRIES     = 64;
    using ExpertDmaJob = atlas::ExpertDmaJob;

    explicit DirectStorageIoUringDMA(int model_fd = -1, void * cuda_dma_stream = nullptr)
        : fd_(model_fd), stream_(cuda_dma_stream) {
        fds_[0] = model_fd;
        allocate_pinned_ring();
        init_uring();
    }

    ~DirectStorageIoUringDMA() {
        shutdown_uring();
        free_pinned_ring();
        // Close each unique owned fd at most once (avoid double-close when fd_ aliases fds_[0] or shards share fd)
        int closed[4] = {-1, -1, -1, -1};
        int n_closed = 0;
        auto close_once = [&](int f) {
            if (f < 0) return;
            for (int k = 0; k < n_closed; ++k) {
                if (closed[k] == f) return;
            }
            closed[n_closed++] = f;
#if defined(__linux__)
            close(f);
#elif defined(_WIN32)
            _close(f);
#endif
        };
        for (int i = 0; i < 3; ++i) {
            close_once(fds_[i]);
            fds_[i] = -1;
        }
        close_once(fd_);
        fd_ = -1;
    }

    // Non-copyable, movable
    DirectStorageIoUringDMA(const DirectStorageIoUringDMA &) = delete;
    DirectStorageIoUringDMA & operator=(const DirectStorageIoUringDMA &) = delete;

    void set_blob_fd(int blob_idx, int fd) {
        if (blob_idx >= 0 && blob_idx < 3) {
            const int old_fd = fds_[blob_idx];
            if (old_fd >= 0 && old_fd != fd) {
                bool aliased = (blob_idx != 0 && old_fd == fd_);
                for (int i = 0; i < 3; ++i) {
                    if (i != blob_idx && fds_[i] == old_fd) aliased = true;
                }
                if (!aliased) {
#if defined(__linux__)
                    close(old_fd);
#elif defined(_WIN32)
                    _close(old_fd);
#endif
                }
            }
            fds_[blob_idx] = fd;
            if (blob_idx == 0) fd_ = fd;
        }
    }

    int get_blob_fd(int blob_idx) const {
        if (blob_idx >= 0 && blob_idx < 3) return fds_[blob_idx];
        return -1;
    }

    bool is_active() const { return ring_initialized_ || fd_ >= 0; }
    bool is_sqpoll() const { return is_sqpoll_; }
    bool is_cuda_pinned() const { return is_cuda_pinned_; }
    bool is_fixed_buffers_registered() const { return fixed_buffers_registered_; }
    size_t slot_capacity() const { return SLOT_SIZE; }
    size_t num_slots() const { return NUM_SLOTS; }
    void set_cuda_stream(void * cuda_dma_stream) { stream_ = cuda_dma_stream; }
    void * get_cuda_stream() const { return stream_; }

    // Optional Linux io_uring fixed-buffer registration (IORING_REGISTER_BUFFERS).
    // Returns true if staging slots are registered for IORING_OP_READ_FIXED;
    // falls back cleanly to standard IORING_OP_READ on -ENOMEM / -EPERM or non-Linux.
    bool register_fixed_buffers() {
#ifdef __linux__
        std::lock_guard<std::mutex> lock(mtx_);
        if (!ring_initialized_) return false;
        if (fixed_buffers_registered_) return true;

        struct iovec iovs[NUM_SLOTS];
        for (size_t i = 0; i < NUM_SLOTS; ++i) {
            if (!slots_[i].host_pinned_ptr) return false;
            iovs[i].iov_base = slots_[i].host_pinned_ptr;
            iovs[i].iov_len  = SLOT_SIZE;
        }

        int ret = -ENOSYS;
        if (fn_register_buffers_) {
            ret = fn_register_buffers_(&ring_, iovs, static_cast<unsigned>(NUM_SLOTS));
        } else if (ring_.ring_fd >= 0) {
#ifdef __NR_io_uring_register
            const long sret = ::syscall(__NR_io_uring_register, ring_.ring_fd,
                                        IORING_REGISTER_BUFFERS, iovs, static_cast<unsigned>(NUM_SLOTS));
            ret = (sret == 0) ? 0 : -errno;
#endif
        }

        if (ret == 0) {
            fixed_buffers_registered_ = true;
            return true;
        }
        if (ret == -ENOMEM || ret == -EPERM) {
            fixed_buffers_registered_ = false;
            return false;
        }
        fixed_buffers_registered_ = false;
        return false;
#else
        return false;
#endif
    }

    // Phase 18 WP3: Thread-safe slot reservation so concurrent DMA jobs never collide
    int acquire_free_slot() {
        std::lock_guard<std::mutex> lock(mtx_);
        for (int i = 0; i < (int)NUM_SLOTS; ++i) {
            DmaSlot & s = slots_[i];
            if (!s.in_flight && !s.reserved_by_job && s.host_pinned_ptr != nullptr) {
                s.reserved_by_job = true;
                s.is_completed    = false;
                return i;
            }
        }
        return -1;
    }

    void release_slot(int slot_idx) {
        if (slot_idx < 0 || slot_idx >= (int)NUM_SLOTS) return;
        std::lock_guard<std::mutex> lock(mtx_);
        DmaSlot & s = slots_[slot_idx];
        s.in_flight       = false;
        s.is_completed    = false;
        s.reserved_by_job = false;
    }

    // Enqueue an asynchronous O_DIRECT sector-aligned read from NVMe SSD
    bool enqueue_ssd_read(int slot_idx, uint64_t file_offset, size_t bytes, int layer, int expert, int blob_idx = 0) {
        if (slot_idx < 0 || slot_idx >= (int)NUM_SLOTS) return false;
        if (bytes == 0 || bytes > SLOT_SIZE) return false;
        int active_fd = (blob_idx >= 0 && blob_idx < 3 && fds_[blob_idx] >= 0) ? fds_[blob_idx] : fd_;
        if (active_fd < 0) return false;

        std::lock_guard<std::mutex> lock(mtx_);
        DmaSlot & s = slots_[slot_idx];
        if (!s.host_pinned_ptr) return false;

        // Ensure 4096-byte alignment for O_DIRECT
        uint64_t aligned_offset = (file_offset / SECTOR_ALIGNMENT) * SECTOR_ALIGNMENT;
        size_t offset_diff = file_offset - aligned_offset;
        if (bytes + offset_diff > SLOT_SIZE) return false;
        size_t aligned_bytes = ((bytes + offset_diff + SECTOR_ALIGNMENT - 1) / SECTOR_ALIGNMENT) * SECTOR_ALIGNMENT;
        if (aligned_bytes > SLOT_SIZE) aligned_bytes = SLOT_SIZE;

        s.layer = layer;
        s.expert_id = expert;
        s.file_offset = file_offset;
        s.payload_offset = offset_diff;
        s.aligned_offset = aligned_offset;
        s.aligned_bytes = aligned_bytes;
        s.active_fd = active_fd;
        s.size_bytes = bytes;
        s.in_flight = true;
        s.is_completed = false;
        s.request_id = ++submitted_requests_;

#if defined(__linux__)
        if (ring_initialized_ && fn_get_sqe_ && fn_submit_) {
            struct io_uring_sqe * sqe = fn_get_sqe_(&ring_);
            if (sqe) {
                std::memset(sqe, 0, sizeof(*sqe));
                if (fixed_buffers_registered_) {
                    sqe->opcode    = IORING_OP_READ_FIXED;
                    sqe->buf_index = static_cast<__u16>(slot_idx);
                } else {
                    sqe->opcode    = IORING_OP_READ;
                }
                sqe->fd        = active_fd;
                sqe->off       = aligned_offset;
                sqe->addr      = (uint64_t)s.host_pinned_ptr;
                sqe->len       = aligned_bytes;
                sqe->user_data = (uint64_t)&s;
                int ret = 0;
                do {
                    ret = fn_submit_(&ring_);
                } while (ret == -EINTR);
                if (ret >= 0) {
                    return true;
                }
            }
        }

        // Fallback: synchronous aligned pread with EINTR + short-read completion
        if (pread_exact_linux(active_fd, s.host_pinned_ptr, aligned_bytes, aligned_offset, offset_diff + bytes)) {
            s.in_flight = false;
            s.is_completed = true;
            completed_requests_++;
            bytes_streamed_ += bytes;
            return true;
        }
#elif defined(_WIN32)
        HANDLE hFile = (HANDLE)_get_osfhandle(active_fd);
        if (hFile != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(aligned_offset & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>((aligned_offset >> 32) & 0xFFFFFFFFULL);
            DWORD bytes_read = 0;
            BOOL ok = ReadFile(hFile, s.host_pinned_ptr, static_cast<DWORD>(aligned_bytes), &bytes_read, &ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(hFile, &ov, &bytes_read, TRUE);
                } else if (err == ERROR_HANDLE_EOF) {
                    ok = TRUE;
                }
            }
            if (ok) {
                s.in_flight = false;
                s.is_completed = true;
                completed_requests_++;
                bytes_streamed_ += bytes;
                return true;
            }
        }
#endif
        s.in_flight = false;
        return false;
    }

    // Wait for in-flight NVMe read completion on given slot (mutex-protected, multi-CQE safe)
    bool wait_slot_completed(int slot_idx) {
        if (slot_idx < 0 || slot_idx >= (int)NUM_SLOTS) return false;
        std::lock_guard<std::mutex> lock(mtx_);
        DmaSlot & s = slots_[slot_idx];
        if (s.is_completed) return true;
        if (!s.in_flight) return false;

#if defined(__linux__)
        if (ring_initialized_ && fn_wait_cqes_) {
            int max_drain = (int)RING_ENTRIES;
            while (!s.is_completed && s.in_flight && max_drain-- > 0) {
                struct io_uring_cqe * cqe = nullptr;
                int ret = fn_wait_cqes_(&ring_, &cqe, 1, nullptr, nullptr);
                if (ret == 0 && cqe) {
                    DmaSlot * completed_slot = (DmaSlot *)cqe->user_data;
                    const int res = cqe->res;
                    if (ring_.cq.khead) {
                        __atomic_store_n(ring_.cq.khead, *ring_.cq.khead + 1, __ATOMIC_RELEASE);
                    }
                    if (completed_slot) {
                        bool ok = false;
                        const size_t min_needed = completed_slot->payload_offset + completed_slot->size_bytes;
                        if (res >= 0) {
                            const size_t got = size_t(res);
                            if (got >= min_needed) {
                                ok = true;
                            } else if (completed_slot->active_fd >= 0 && completed_slot->host_pinned_ptr != nullptr &&
                                       got < completed_slot->aligned_bytes) {
                                // Handle short io_uring read by reading the remaining tail safely
                                ok = pread_exact_linux(
                                    completed_slot->active_fd,
                                    completed_slot->host_pinned_ptr + got,
                                    completed_slot->aligned_bytes - got,
                                    completed_slot->aligned_offset + got,
                                    min_needed - got);
                            }
                        } else if (res == -EINTR || res == -EAGAIN) {
                            if (completed_slot->active_fd >= 0 && completed_slot->host_pinned_ptr != nullptr) {
                                ok = pread_exact_linux(
                                    completed_slot->active_fd,
                                    completed_slot->host_pinned_ptr,
                                    completed_slot->aligned_bytes,
                                    completed_slot->aligned_offset,
                                    min_needed);
                            }
                        }
                        completed_slot->in_flight = false;
                        completed_slot->is_completed = ok;
                        if (ok) {
                            completed_requests_++;
                            bytes_streamed_ += completed_slot->size_bytes;
                        }
                    }
                } else {
                    if (ret == -EINTR) {
                        continue;
                    }
                    s.in_flight = false;
                    s.is_completed = false;
                    break;
                }
            }
            return s.is_completed;
        }
#endif
        return s.is_completed;
    }

    // Transfer completed slot to GPU VRAM Slab Arena via PCIe Gen4 DMA
    // Safely skips alignment offset padding so tensor payload lands at exact VRAM destination.
    bool dispatch_to_vram_async(int slot_idx, void * d_dest_vram, size_t bytes) {
        if (slot_idx < 0 || slot_idx >= (int)NUM_SLOTS || !d_dest_vram || bytes == 0) return false;
        uint8_t * host_base = nullptr;
        bool completed = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            host_base = slots_[slot_idx].host_pinned_ptr;
            completed = slots_[slot_idx].is_completed;
        }
        if (!host_base) return false;
        if (!completed) {
            if (!wait_slot_completed(slot_idx)) return false;
        }
        size_t payload_off = 0;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            payload_off = slots_[slot_idx].payload_offset;
        }
        if (payload_off + bytes > SLOT_SIZE) return false;

#if defined(__linux__) || defined(_WIN32)
        // High-priority asynchronous CUDA memory copy: host pinned staging -> device VRAM
        const CudaDmaApi & api = get_cuda_api();
        if (ensure_cuda_ctx(api) && api.fnMemcpyHtoD) {
            const uint8_t * src_payload = host_base + payload_off;
            int res = api.fnMemcpyHtoD(d_dest_vram, src_payload, bytes, stream_);
            if (res == 0) {
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    slots_[slot_idx].dev_vram_ptr = d_dest_vram;
                }
                dma_transfers_++;
                return true;
            }
        }
#endif
        return false;
    }

    // Phase 18 WP3: Race-free 3-tensor async NVMe -> Tier-0 VRAM transfer with large-tensor chunking
    // and non-blocking CUevent completion tracking.
    bool enqueue_expert_3tensor_read(int layer,
                                     int expert,
                                     int vram_slot,
                                     const int blob_idxs[3],
                                     const uint64_t file_offsets[3],
                                     const size_t byte_sizes[3],
                                     const uint64_t vram_dev_ptrs[3],
                                     int n_chunks,
                                     ExpertDmaJob & out_job) {
        out_job = ExpertDmaJob{};
        if (n_chunks <= 0 || n_chunks > 3) return false;
        if (!blob_idxs || !file_offsets || !byte_sizes || !vram_dev_ptrs) return false;

        int non_zero_chunks = 0;
        bool all_single_slice = true;
        for (int c = 0; c < n_chunks; ++c) {
            if (byte_sizes[c] == 0) continue;
            if (vram_dev_ptrs[c] == 0) return false;
            non_zero_chunks++;
            if (byte_sizes[c] > MAX_SLICE_BYTES) {
                all_single_slice = false;
            }
        }
        if (non_zero_chunks == 0) return false;

        int acquired[3] = {-1, -1, -1};
        for (int c = 0; c < n_chunks; ++c) {
            if (byte_sizes[c] == 0) continue;
            acquired[c] = acquire_free_slot();
            if (acquired[c] < 0) {
                for (int k = 0; k < c; ++k) {
                    if (acquired[k] >= 0) release_slot(acquired[k]);
                }
                return false;
            }
        }

        auto cleanup_failed = [&](bool drain_h2d) {
            if (drain_h2d) {
                cuda_sync_stream();
            }
            for (int k = 0; k < n_chunks; ++k) {
                if (acquired[k] >= 0) release_slot(acquired[k]);
            }
        };

        bool any_h2d_launched = false;
        if (all_single_slice) {
            // Fast path: submit all NVMe reads concurrently (QD=n_chunks) then dispatch async H2D
            int submitted_upto = 0;
            for (int c = 0; c < n_chunks; ++c) {
                if (acquired[c] < 0) continue;
                if (!enqueue_ssd_read(acquired[c], file_offsets[c], byte_sizes[c], layer, expert, blob_idxs[c])) {
                    for (int k = 0; k < submitted_upto; ++k) {
                        if (acquired[k] >= 0) wait_slot_completed(acquired[k]);
                    }
                    cleanup_failed(false);
                    return false;
                }
                submitted_upto = c + 1;
            }

            for (int c = 0; c < n_chunks; ++c) {
                if (acquired[c] < 0) continue;
                if (!wait_slot_completed(acquired[c])) {
                    for (int k = c + 1; k < n_chunks; ++k) {
                        if (acquired[k] >= 0) wait_slot_completed(acquired[k]);
                    }
                    cleanup_failed(any_h2d_launched);
                    return false;
                }
                void * dst_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(vram_dev_ptrs[c]));
                if (!dispatch_to_vram_async(acquired[c], dst_ptr, byte_sizes[c])) {
                    for (int k = c + 1; k < n_chunks; ++k) {
                        if (acquired[k] >= 0) wait_slot_completed(acquired[k]);
                    }
                    cleanup_failed(any_h2d_launched);
                    return false;
                }
                any_h2d_launched = true;
            }
        } else {
            // Large-tensor safe path: chunk tensors exceeding MAX_SLICE_BYTES (SLOT_SIZE - SECTOR_ALIGNMENT)
            // synchronizing stream between intermediate slices so pinned host buffer is never overwritten mid-DMA.
            for (int c = 0; c < n_chunks; ++c) {
                if (acquired[c] < 0) continue;
                const int slot = acquired[c];
                const size_t total_bytes = byte_sizes[c];
                const uint64_t base_off  = file_offsets[c];
                const uint64_t base_vram = vram_dev_ptrs[c];
                const int blob_idx       = blob_idxs[c];

                size_t pos = 0;
                while (pos < total_bytes) {
                    const size_t slice_bytes = std::min(total_bytes - pos, MAX_SLICE_BYTES);
                    if (!enqueue_ssd_read(slot, base_off + pos, slice_bytes, layer, expert, blob_idx)) {
                        cleanup_failed(any_h2d_launched);
                        return false;
                    }
                    if (!wait_slot_completed(slot)) {
                        cleanup_failed(any_h2d_launched);
                        return false;
                    }
                    void * dst_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(base_vram + pos));
                    if (!dispatch_to_vram_async(slot, dst_ptr, slice_bytes)) {
                        cleanup_failed(any_h2d_launched);
                        return false;
                    }
                    any_h2d_launched = true;
                    pos += slice_bytes;
                    if (pos < total_bytes) {
                        cuda_sync_stream();
                    }
                }
            }
        }

        out_job.layer          = layer;
        out_job.expert         = expert;
        out_job.vram_slot      = vram_slot;
        out_job.n_chunks       = n_chunks;
        out_job.cuda_event     = nullptr;
        out_job.completed_sync = false;
        out_job.valid          = true;
        for (int c = 0; c < 3; ++c) {
            out_job.dma_slots[c] = (c < n_chunks) ? acquired[c] : -1;
        }

        void * ev = cuda_create_and_record_event();
        if (ev != nullptr) {
            out_job.cuda_event     = ev;
            out_job.completed_sync = false;
        } else {
            cuda_sync_stream();
            out_job.cuda_event     = nullptr;
            out_job.completed_sync = true;
        }
        return true;
    }

    // Non-blocking poll for async expert DMA job completion; releases DMA staging slots and CUevent when done.
    // Preserves job.layer, job.expert, job.vram_slot so caller can immediately commit the VRAM slot.
    bool poll_job_complete(ExpertDmaJob & job) {
        if (!job.valid) return false;

        bool done = false;
        if (job.completed_sync) {
            done = true;
        } else if (job.cuda_event != nullptr) {
            done = cuda_query_event_complete(job.cuda_event);
        } else {
            done = true;
        }
        if (!done) return false;

        if (job.cuda_event != nullptr) {
            cuda_destroy_event(job.cuda_event);
            job.cuda_event = nullptr;
        }
        for (int c = 0; c < job.n_chunks && c < 3; ++c) {
            if (job.dma_slots[c] >= 0) {
                release_slot(job.dma_slots[c]);
                job.dma_slots[c] = -1;
            }
        }
        job.completed_sync = false;
        job.valid          = false;
        return true;
    }

    // Safely drain/destroy CUevent and release all DMA staging slots on error or shutdown.
    void abort_job(ExpertDmaJob & job) {
        if (job.cuda_event != nullptr) {
            cuda_sync_event(job.cuda_event);
            cuda_destroy_event(job.cuda_event);
            job.cuda_event = nullptr;
        }
        for (int c = 0; c < 3; ++c) {
            if (job.dma_slots[c] >= 0) {
                release_slot(job.dma_slots[c]);
                job.dma_slots[c] = -1;
            }
        }
        job.n_chunks       = 0;
        job.completed_sync = false;
        job.valid          = false;
    }

    void * get_slot_ptr(int slot_idx) const {
        if (slot_idx < 0 || slot_idx >= (int)NUM_SLOTS) return nullptr;
        return slots_[slot_idx].host_pinned_ptr;
    }

    size_t get_slot_payload_offset(int slot_idx) const {
        if (slot_idx < 0 || slot_idx >= (int)NUM_SLOTS) return 0;
        return slots_[slot_idx].payload_offset;
    }

    const DmaSlot & get_slot(int slot_idx) const {
        return slots_[slot_idx];
    }

    uint64_t get_submitted_requests() const { return submitted_requests_.load(); }
    uint64_t get_completed_requests() const { return completed_requests_.load(); }
    uint64_t get_dma_transfers() const { return dma_transfers_.load(); }
    uint64_t get_bytes_streamed() const { return bytes_streamed_.load(); }

private:
    int fd_ = -1;
    int fds_[3] = {-1, -1, -1};
    void * stream_ = nullptr;
    DmaSlot slots_[NUM_SLOTS];
    bool ring_initialized_ = false;
    bool is_sqpoll_ = false;
    bool is_cuda_pinned_ = false;
    bool fixed_buffers_registered_ = false;
    std::mutex mtx_;

    std::atomic<uint64_t> submitted_requests_{0};
    std::atomic<uint64_t> completed_requests_{0};
    std::atomic<uint64_t> dma_transfers_{0};
    std::atomic<uint64_t> bytes_streamed_{0};

#if defined(__linux__) || defined(_WIN32)
    struct CudaDmaApi {
#if defined(_WIN32)
        using cuInit_t                   = int (__stdcall *)(unsigned int);
        using cuCtxGetCurrent_t          = int (__stdcall *)(void **);
        using cuDevicePrimaryCtxRetain_t = int (__stdcall *)(void **, int);
        using cuCtxSetCurrent_t          = int (__stdcall *)(void *);
        using cuMemcpyHtoDAsync_t        = int (__stdcall *)(void *, const void *, size_t, void *);
        using cuStreamSync_t             = int (__stdcall *)(void *);
        using cuEventCreate_t            = int (__stdcall *)(void **, unsigned int);
        using cuEventDestroy_t           = int (__stdcall *)(void *);
        using cuEventRecord_t            = int (__stdcall *)(void *, void *);
        using cuEventQuery_t             = int (__stdcall *)(void *);
        using cuEventSync_t              = int (__stdcall *)(void *);
#else
        using cuInit_t                   = int (*)(unsigned int);
        using cuCtxGetCurrent_t          = int (*)(void **);
        using cuDevicePrimaryCtxRetain_t = int (*)(void **, int);
        using cuCtxSetCurrent_t          = int (*)(void *);
        using cuMemcpyHtoDAsync_t        = int (*)(void *, const void *, size_t, void *);
        using cuStreamSync_t             = int (*)(void *);
        using cuEventCreate_t            = int (*)(void **, unsigned int);
        using cuEventDestroy_t           = int (*)(void *);
        using cuEventRecord_t            = int (*)(void *, void *);
        using cuEventQuery_t             = int (*)(void *);
        using cuEventSync_t              = int (*)(void *);
#endif

        bool                       loaded         = false;
        cuInit_t                   fnInit         = nullptr;
        cuCtxGetCurrent_t          fnGetCtx       = nullptr;
        cuDevicePrimaryCtxRetain_t fnRetainCtx    = nullptr;
        cuCtxSetCurrent_t          fnSetCtx       = nullptr;
        cuMemcpyHtoDAsync_t        fnMemcpyHtoD   = nullptr;
        cuStreamSync_t             fnStreamSync   = nullptr;
        cuEventCreate_t            fnEventCreate  = nullptr;
        cuEventDestroy_t           fnEventDestroy = nullptr;
        cuEventRecord_t            fnEventRecord  = nullptr;
        cuEventQuery_t             fnEventQuery   = nullptr;
        cuEventSync_t              fnEventSync    = nullptr;
    };

    static CudaDmaApi get_cuda_api() {
        static std::mutex s_api_mtx;
        static CudaDmaApi s_api;
        std::lock_guard<std::mutex> lk(s_api_mtx);
        if (!s_api.loaded) {
#if defined(_WIN32)
            HMODULE hCuda = GetModuleHandleA("nvcuda.dll");
            if (!hCuda) hCuda = LoadLibraryA("nvcuda.dll");
            auto sym = [&](const char * name) -> void * {
                return hCuda ? reinterpret_cast<void *>(GetProcAddress(hCuda, name)) : nullptr;
            };
#else
            void * hCuda = atlas_get_libcuda_handle();
            auto sym = [&](const char * name) -> void * {
                return hCuda ? dlsym(hCuda, name) : nullptr;
            };
#endif
            if (hCuda) {
                s_api.fnInit       = (CudaDmaApi::cuInit_t)sym("cuInit");
                s_api.fnGetCtx     = (CudaDmaApi::cuCtxGetCurrent_t)sym("cuCtxGetCurrent");
                s_api.fnRetainCtx  = (CudaDmaApi::cuDevicePrimaryCtxRetain_t)sym("cuDevicePrimaryCtxRetain");
                s_api.fnSetCtx     = (CudaDmaApi::cuCtxSetCurrent_t)sym("cuCtxSetCurrent");
                s_api.fnMemcpyHtoD = (CudaDmaApi::cuMemcpyHtoDAsync_t)sym("cuMemcpyHtoDAsync_v2");
                if (!s_api.fnMemcpyHtoD) s_api.fnMemcpyHtoD = (CudaDmaApi::cuMemcpyHtoDAsync_t)sym("cuMemcpyHtoDAsync");
                s_api.fnStreamSync   = (CudaDmaApi::cuStreamSync_t)sym("cuStreamSynchronize");
                s_api.fnEventCreate  = (CudaDmaApi::cuEventCreate_t)sym("cuEventCreate");
                s_api.fnEventDestroy = (CudaDmaApi::cuEventDestroy_t)sym("cuEventDestroy_v2");
                if (!s_api.fnEventDestroy) s_api.fnEventDestroy = (CudaDmaApi::cuEventDestroy_t)sym("cuEventDestroy");
                s_api.fnEventRecord  = (CudaDmaApi::cuEventRecord_t)sym("cuEventRecord");
                s_api.fnEventQuery   = (CudaDmaApi::cuEventQuery_t)sym("cuEventQuery");
                s_api.fnEventSync    = (CudaDmaApi::cuEventSync_t)sym("cuEventSynchronize");
                s_api.loaded = true;
            }
        }
        return s_api;
    }

    static bool ensure_cuda_ctx(const CudaDmaApi & api) {
        if (!api.loaded) return false;
        if (api.fnGetCtx) {
            void * cur = nullptr;
            if (api.fnGetCtx(&cur) == 0 && cur != nullptr) {
                return true;
            }
        }
        if (api.fnInit) api.fnInit(0);
        if (api.fnRetainCtx && api.fnSetCtx) {
            void * ctx = nullptr;
            if (api.fnRetainCtx(&ctx, 0) == 0 && ctx != nullptr) {
                return api.fnSetCtx(ctx) == 0;
            }
        }
        return false;
    }

    void * cuda_create_and_record_event() const {
        const CudaDmaApi & api = get_cuda_api();
        if (!ensure_cuda_ctx(api) || !api.fnEventCreate || !api.fnEventRecord || !api.fnEventQuery || !api.fnEventDestroy) {
            return nullptr;
        }
        void * ev = nullptr;
        // CU_EVENT_DISABLE_TIMING (0x02) minimizes driver overhead for completion polling
        if (api.fnEventCreate(&ev, 0x02u) != 0 || !ev) {
            return nullptr;
        }
        if (api.fnEventRecord(ev, stream_) != 0) {
            api.fnEventDestroy(ev);
            return nullptr;
        }
        return ev;
    }

    static bool cuda_query_event_complete(void * ev) {
        if (!ev) return true;
        const CudaDmaApi & api = get_cuda_api();
        if (!ensure_cuda_ctx(api) || !api.fnEventQuery) return true;
        return api.fnEventQuery(ev) == 0;
    }

    static void cuda_sync_event(void * ev) {
        if (!ev) return;
        const CudaDmaApi & api = get_cuda_api();
        if (ensure_cuda_ctx(api) && api.fnEventSync) {
            api.fnEventSync(ev);
        }
    }

    static void cuda_destroy_event(void * ev) {
        if (!ev) return;
        const CudaDmaApi & api = get_cuda_api();
        if (ensure_cuda_ctx(api) && api.fnEventDestroy) {
            api.fnEventDestroy(ev);
        }
    }

    void cuda_sync_stream() const {
        const CudaDmaApi & api = get_cuda_api();
        if (ensure_cuda_ctx(api) && api.fnStreamSync) {
            api.fnStreamSync(stream_);
        }
    }

#if defined(__linux__)
    struct AppIoUring ring_{};
    void * liburing_handle_ = nullptr;
    fn_io_uring_queue_init_params fn_init_params_ = nullptr;
    fn_io_uring_queue_init        fn_init_ = nullptr;
    fn_io_uring_queue_exit        fn_exit_ = nullptr;
    fn_io_uring_get_sqe           fn_get_sqe_ = nullptr;
    fn_io_uring_submit            fn_submit_ = nullptr;
    fn_io_uring_wait_cqes         fn_wait_cqes_ = nullptr;
    fn_io_uring_register_buffers   fn_register_buffers_ = nullptr;
    fn_io_uring_unregister_buffers fn_unregister_buffers_ = nullptr;
#endif
#else
    void * cuda_create_and_record_event() const { return nullptr; }
    static bool cuda_query_event_complete(void *) { return true; }
    static void cuda_sync_event(void *) {}
    static void cuda_destroy_event(void *) {}
    void cuda_sync_stream() const {}
#endif

    void allocate_pinned_ring() {
        bool all_pinned = true;
        for (size_t i = 0; i < NUM_SLOTS; ++i) {
            void * ptr = nullptr;
#if defined(_WIN32)
            ptr = _aligned_malloc(SLOT_SIZE, SECTOR_ALIGNMENT);
#elif defined(__linux__)
            if (posix_memalign(&ptr, SECTOR_ALIGNMENT, SLOT_SIZE) != 0) {
                ptr = nullptr;
            }
#else
            ptr = std::malloc(SLOT_SIZE);
#endif
            if (ptr) {
                std::memset(ptr, 0, 4096); // Fault first page
                slots_[i].host_pinned_ptr = static_cast<uint8_t *>(ptr);
                slots_[i].size_bytes = SLOT_SIZE;
                slots_[i].in_flight = false;
                slots_[i].is_completed = false;
                slots_[i].reserved_by_job = false;

                if (atlas_cuda_host_register(ptr, SLOT_SIZE)) {
                    // Pinned successfully
                } else {
                    all_pinned = false;
                }
            } else {
                all_pinned = false;
            }
        }
        is_cuda_pinned_ = all_pinned;
    }

    void free_pinned_ring() {
        for (size_t i = 0; i < NUM_SLOTS; ++i) {
            if (slots_[i].host_pinned_ptr) {
                atlas_cuda_host_unregister(slots_[i].host_pinned_ptr);
#if defined(_WIN32)
                _aligned_free(slots_[i].host_pinned_ptr);
#elif defined(__linux__)
                std::free(slots_[i].host_pinned_ptr);
#else
                std::free(slots_[i].host_pinned_ptr);
#endif
                slots_[i].host_pinned_ptr = nullptr;
            }
        }
    }

#if defined(__linux__)
    static bool pread_exact_linux(int fd, uint8_t * dst, size_t req_bytes, uint64_t offset, size_t min_needed) noexcept {
        if (fd < 0 || !dst || req_bytes == 0) return false;
        size_t total = 0;
        while (total < req_bytes) {
            ssize_t n = pread(fd, dst + total, req_bytes - total, static_cast<off_t>(offset + total));
            if (n > 0) {
                total += size_t(n);
            } else if (n == 0) {
                // EOF reached: succeed if full payload was read (trailing sector padding)
                if (total >= min_needed) {
                    if (total < req_bytes) {
                        std::memset(dst + total, 0, req_bytes - total);
                    }
                    return true;
                }
                return false;
            } else {
                if (errno == EINTR) continue;
                return false;
            }
        }
        return total >= min_needed;
    }
#endif

    void init_uring() {
#if defined(__linux__)
        std::memset(&ring_, 0, sizeof(ring_));
        liburing_handle_ = dlopen("liburing.so.2", RTLD_NOW);
        if (!liburing_handle_) {
            liburing_handle_ = dlopen("liburing.so", RTLD_NOW);
        }
        if (liburing_handle_) {
            fn_init_params_ = (fn_io_uring_queue_init_params)dlsym(liburing_handle_, "io_uring_queue_init_params");
            fn_init_        = (fn_io_uring_queue_init)dlsym(liburing_handle_, "io_uring_queue_init");
            fn_exit_        = (fn_io_uring_queue_exit)dlsym(liburing_handle_, "io_uring_queue_exit");
            fn_get_sqe_     = (fn_io_uring_get_sqe)dlsym(liburing_handle_, "io_uring_get_sqe");
            fn_submit_             = (fn_io_uring_submit)dlsym(liburing_handle_, "io_uring_submit");
            fn_wait_cqes_          = (fn_io_uring_wait_cqes)dlsym(liburing_handle_, "io_uring_wait_cqes");
            fn_register_buffers_   = (fn_io_uring_register_buffers)dlsym(liburing_handle_, "io_uring_register_buffers");
            fn_unregister_buffers_ = (fn_io_uring_unregister_buffers)dlsym(liburing_handle_, "io_uring_unregister_buffers");

            if (fn_init_params_ && fn_exit_ && fn_get_sqe_ && fn_submit_ && fn_wait_cqes_) {
                struct io_uring_params params{};
                params.flags = IORING_SETUP_SQPOLL; // Kernel SQ polling thread
                params.sq_thread_idle = 2000;
                int ret = fn_init_params_(RING_ENTRIES, &ring_, &params);
                if (ret == 0) {
                    ring_initialized_ = true;
                    is_sqpoll_ = true;
                    register_fixed_buffers();
                    return;
                }
            }

            if (fn_init_ && fn_exit_ && fn_get_sqe_ && fn_submit_ && fn_wait_cqes_) {
                int ret = fn_init_(RING_ENTRIES, &ring_, 0);
                if (ret == 0) {
                    ring_initialized_ = true;
                    is_sqpoll_ = false;
                    register_fixed_buffers();
                    return;
                }
            }
        }
#endif
    }

    void shutdown_uring() {
#if defined(__linux__)
        if (ring_initialized_ && fixed_buffers_registered_) {
            if (fn_unregister_buffers_) {
                fn_unregister_buffers_(&ring_);
            } else if (ring_.ring_fd >= 0) {
#ifdef __NR_io_uring_register
                ::syscall(__NR_io_uring_register, ring_.ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
#endif
            }
            fixed_buffers_registered_ = false;
        }
        if (ring_initialized_ && fn_exit_) {
            fn_exit_(&ring_);
            ring_initialized_ = false;
        }
        if (liburing_handle_) {
            dlclose(liburing_handle_);
            liburing_handle_ = nullptr;
        }
#endif
    }
};

// ===========================================================================
// v0.19 .aexp v2: Native Linux io_uring + Fixed Bounce Pool + Contiguous-Run
// Coalescing Backend for DirectExpertArena
// ===========================================================================
struct ArenaReadReq {
    uint64_t  file_offset = 0;
    uint8_t * dst         = nullptr;
    size_t    len         = 0;
    bool      ok          = false;
};

struct ArenaCoalescedRun {
    uint64_t            file_offset = 0;
    size_t              len         = 0;
    std::vector<size_t> req_indices;
};

inline void build_arena_coalesced_runs(
        const std::vector<ArenaReadReq> & reqs,
        std::vector<ArenaCoalescedRun> & out_runs,
        size_t max_gap_bytes = 64ULL * 1024ULL,
        size_t max_run_bytes = 4ULL * 1024ULL * 1024ULL) {
    out_runs.clear();
    if (reqs.empty()) return;

    std::vector<size_t> order;
    order.reserve(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        if (reqs[i].dst != nullptr && reqs[i].len > 0) {
            order.push_back(i);
        }
    }
    if (order.empty()) return;

    if (order.size() > 1) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (reqs[a].file_offset != reqs[b].file_offset) {
                return reqs[a].file_offset < reqs[b].file_offset;
            }
            return reqs[a].len < reqs[b].len;
        });
    }

    out_runs.reserve(order.size());
    for (size_t idx : order) {
        const ArenaReadReq & r = reqs[idx];
        if (!out_runs.empty()) {
            ArenaCoalescedRun & cur = out_runs.back();
            const uint64_t cur_end = cur.file_offset + uint64_t(cur.len);
            const uint64_t r_end   = r.file_offset + uint64_t(r.len);
            const uint64_t gap     = (r.file_offset > cur_end) ? (r.file_offset - cur_end) : 0ULL;
            const uint64_t m_end   = std::max(cur_end, r_end);
            const size_t   m_len   = size_t(m_end - cur.file_offset);
            if (r.file_offset >= cur.file_offset && gap <= max_gap_bytes && m_len <= max_run_bytes) {
                cur.len = m_len;
                cur.req_indices.push_back(idx);
                continue;
            }
        }
        ArenaCoalescedRun run{};
        run.file_offset = r.file_offset;
        run.len         = r.len;
        run.req_indices.push_back(idx);
        out_runs.push_back(std::move(run));
    }
}

class ArenaIoUringPool {
public:
    static constexpr unsigned kRingDepth        = 128;
    static constexpr size_t   kBounceChunkBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB per fixed buffer
    static constexpr size_t   kNumBounceChunks  = 8;                        // 32 MiB total fixed bounce pool
    static constexpr size_t   kAlign4K          = 4096;
    static constexpr size_t   kMaxCoalesceGap   = 64ULL * 1024ULL;          // 64 KiB max gap

    ArenaIoUringPool() = default;
    ~ArenaIoUringPool() { shutdown(); }

    ArenaIoUringPool(const ArenaIoUringPool &) = delete;
    ArenaIoUringPool & operator=(const ArenaIoUringPool &) = delete;

    bool init(bool allow_sqpoll = true) {
        std::lock_guard<std::mutex> lk(mtx_);
        shutdown_locked();
#if defined(__linux__)
        // Allocate 8 x 4 MiB = 32 MiB 4 KiB-aligned bounce pool
        for (size_t i = 0; i < kNumBounceChunks; ++i) {
            void * p = nullptr;
            if (posix_memalign(&p, kAlign4K, kBounceChunkBytes) == 0 && p) {
                bounce_[i] = static_cast<uint8_t *>(p);
                // Touch first page so address range is mapped cleanly
                bounce_[i][0] = 0;
            } else {
                bounce_[i] = nullptr;
            }
        }
        size_t alloc_ok = 0;
        for (size_t i = 0; i < kNumBounceChunks; ++i) {
            if (bounce_[i]) ++alloc_ok;
        }
        if (alloc_ok == 0) {
            return false;
        }

        std::memset(&ring_, 0, sizeof(ring_));
        liburing_handle_ = dlopen("liburing.so.2", RTLD_NOW);
        if (!liburing_handle_) {
            liburing_handle_ = dlopen("liburing.so", RTLD_NOW);
        }
        if (!liburing_handle_) {
            return false;
        }
        fn_init_params_        = (fn_io_uring_queue_init_params)dlsym(liburing_handle_, "io_uring_queue_init_params");
        fn_init_               = (fn_io_uring_queue_init)dlsym(liburing_handle_, "io_uring_queue_init");
        fn_exit_               = (fn_io_uring_queue_exit)dlsym(liburing_handle_, "io_uring_queue_exit");
        fn_get_sqe_            = (fn_io_uring_get_sqe)dlsym(liburing_handle_, "io_uring_get_sqe");
        fn_submit_             = (fn_io_uring_submit)dlsym(liburing_handle_, "io_uring_submit");
        fn_wait_cqes_          = (fn_io_uring_wait_cqes)dlsym(liburing_handle_, "io_uring_wait_cqes");
        fn_register_buffers_   = (fn_io_uring_register_buffers)dlsym(liburing_handle_, "io_uring_register_buffers");
        fn_unregister_buffers_ = (fn_io_uring_unregister_buffers)dlsym(liburing_handle_, "io_uring_unregister_buffers");

        if (!fn_exit_ || !fn_get_sqe_ || !fn_submit_ || !fn_wait_cqes_) {
            shutdown_locked();
            return false;
        }

        // Try SQPOLL first when allowed (ext4/tmpfs), fall back cleanly to non-SQPOLL io_uring_queue_init
        // (on ntfs3/FUSE, skipping SQPOLL lets Linux io-wq parallelize NVMe queues instead of a single iou-sqp thread).
        if (allow_sqpoll && fn_init_params_) {
            struct io_uring_params params{};
            params.flags          = IORING_SETUP_SQPOLL;
            params.sq_thread_idle = 2000;
            if (fn_init_params_(kRingDepth, &ring_, &params) == 0) {
                ring_initialized_ = true;
                is_sqpoll_        = true;
            }
        }
        if (!ring_initialized_ && fn_init_) {
            std::memset(&ring_, 0, sizeof(ring_));
            if (fn_init_(kRingDepth, &ring_, 0) == 0) {
                ring_initialized_ = true;
                is_sqpoll_        = false;
            }
        }
        if (!ring_initialized_) {
            // Keep bounce buffers for coalesced pread fallback, close unused liburing handle
            dlclose(liburing_handle_);
            liburing_handle_ = nullptr;
            return false;
        }

        // Register fixed bounce buffers (IORING_REGISTER_BUFFERS); fall back cleanly on RLIMIT_MEMLOCK
        if (alloc_ok == kNumBounceChunks) {
            struct iovec iovs[kNumBounceChunks];
            for (size_t i = 0; i < kNumBounceChunks; ++i) {
                iovs[i].iov_base = bounce_[i];
                iovs[i].iov_len  = kBounceChunkBytes;
            }
            int ret = -ENOSYS;
            if (fn_register_buffers_) {
                ret = fn_register_buffers_(&ring_, iovs, static_cast<unsigned>(kNumBounceChunks));
            } else if (ring_.ring_fd >= 0) {
#ifdef __NR_io_uring_register
                const long sret = ::syscall(__NR_io_uring_register, ring_.ring_fd,
                                            IORING_REGISTER_BUFFERS, iovs, static_cast<unsigned>(kNumBounceChunks));
                ret = (sret == 0) ? 0 : -errno;
#endif
            }
            fixed_buffers_ = (ret == 0);
        }
        return true;
#else
        (void) allow_sqpoll;
        return false;
#endif
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mtx_);
        shutdown_locked();
    }

    bool is_active() const noexcept { return ring_initialized_; }
    bool is_sqpoll() const noexcept { return is_sqpoll_; }
    bool has_fixed_buffers() const noexcept { return fixed_buffers_; }
    size_t fixed_buffer_bytes() const noexcept { return fixed_buffers_ ? (kNumBounceChunks * kBounceChunkBytes) : 0; }

#if defined(__linux__)
    // Execute a batch of reads with contiguous-run coalescing (gap <= 64 KiB, max 4 MiB),
    // native io_uring (IORING_OP_READ_FIXED / IORING_OP_READ), ntfs3 O_DIRECT -EINVAL auto-fallback,
    // and clean pread fallback if io_uring is unavailable.
    void read_batch_linux(
            int & active_fd,
            bool & is_unbuffered,
            const std::function<int()> & disable_odirect_cb,
            std::vector<ArenaReadReq> & reqs,
            uint64_t & out_bytes_read,
            uint64_t & out_uring_reads,
            uint64_t & out_coalesced_reads) {
        out_bytes_read      = 0;
        out_uring_reads     = 0;
        out_coalesced_reads = 0;
        if (reqs.empty() || active_fd < 0) return;

        std::vector<ArenaCoalescedRun> runs;
        build_arena_coalesced_runs(reqs, runs, kMaxCoalesceGap, kBounceChunkBytes);
        if (runs.empty()) return;

        for (const auto & run : runs) {
            if (run.req_indices.size() >= 2) {
                ++out_coalesced_reads;
            }
        }

        auto pread_exact = [&](int fd_in, uint8_t * buf, size_t want_len, uint64_t off) -> bool {
            size_t total = 0;
            bool tried_fb = false;
            int cur_fd = fd_in;
            while (total < want_len) {
                const ssize_t r = ::pread(cur_fd, buf + total, want_len - total, static_cast<off_t>(off + total));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EINVAL && !tried_fb && is_unbuffered && disable_odirect_cb) {
                        tried_fb = true;
                        const int bfd = disable_odirect_cb();
                        if (bfd >= 0) {
                            active_fd     = bfd;
                            cur_fd        = bfd;
                            is_unbuffered = false;
                            total         = 0;
                            continue;
                        }
                    }
                    return false;
                }
                if (r == 0) break;
                total += size_t(r);
            }
            return total >= want_len;
        };

        auto scatter_run = [&](const ArenaCoalescedRun & run, const uint8_t * src_buf, bool already_in_dst) {
            for (size_t ridx : run.req_indices) {
                ArenaReadReq & rq = reqs[ridx];
                if (!already_in_dst) {
                    const size_t rel = size_t(rq.file_offset - run.file_offset);
                    std::memcpy(rq.dst, src_buf + rel, rq.len);
                }
                rq.ok = true;
                out_bytes_read += rq.len;
            }
        };

        std::lock_guard<std::mutex> lk(mtx_);

        if (!ring_initialized_) {
            // Clean pread fallback (still benefits from coalesced runs!)
            for (const auto & run : runs) {
                const bool single_direct = (run.req_indices.size() == 1 && reqs[run.req_indices[0]].len == run.len);
                if (single_direct) {
                    ArenaReadReq & rq = reqs[run.req_indices[0]];
                    if (pread_exact(active_fd, rq.dst, rq.len, rq.file_offset)) {
                        rq.ok = true;
                        out_bytes_read += rq.len;
                    }
                } else if (bounce_[0] && run.len <= kBounceChunkBytes) {
                    if (pread_exact(active_fd, bounce_[0], run.len, run.file_offset)) {
                        scatter_run(run, bounce_[0], false);
                    }
                } else {
                    for (size_t ridx : run.req_indices) {
                        ArenaReadReq & rq = reqs[ridx];
                        if (pread_exact(active_fd, rq.dst, rq.len, rq.file_offset)) {
                            rq.ok = true;
                            out_bytes_read += rq.len;
                        }
                    }
                }
            }
            return;
        }

        // Submit runs in parallel waves of up to kNumBounceChunks (8 x 4 MiB = 32 MiB)
        size_t pos = 0;
        while (pos < runs.size()) {
            const size_t wave_n = std::min<size_t>(kNumBounceChunks, runs.size() - pos);

            auto submit_and_reap_wave = [&](const std::vector<size_t> & run_ids,
                                            std::vector<size_t> & einval_retries) {
                einval_retries.clear();
                struct InFlight {
                    size_t    run_idx       = 0;
                    size_t    bounce_idx    = 0;
                    uint8_t * buf_ptr       = nullptr;
                    bool      direct_in_dst = false;
                    bool      used_uring    = false;
                };
                InFlight inflight[kNumBounceChunks];
                size_t n_submitted = 0;

                for (size_t i = 0; i < run_ids.size(); ++i) {
                    const size_t r_id = run_ids[i];
                    const ArenaCoalescedRun & run = runs[r_id];
                    InFlight & f = inflight[i];
                    f.run_idx    = r_id;
                    f.bounce_idx = i;

                    // Single-request runs read directly into rq.dst via IORING_OP_READ (zero bounce memcpy);
                    // reserve IORING_OP_READ_FIXED + bounce_[i] for coalesced multi-request runs.
                    const bool oversize = (run.len > kBounceChunkBytes);
                    const bool single_direct =
                        (run.req_indices.size() == 1 && reqs[run.req_indices[0]].len == run.len);

                    if (single_direct) {
                        f.buf_ptr       = reqs[run.req_indices[0]].dst;
                        f.direct_in_dst = true;
                    } else if (!oversize && bounce_[i]) {
                        f.buf_ptr       = bounce_[i];
                        f.direct_in_dst = false;
                    } else {
                        // Oversize coalesced run (should not happen since max_run_bytes == kBounceChunkBytes)
                        for (size_t ridx : run.req_indices) {
                            ArenaReadReq & rq = reqs[ridx];
                            if (pread_exact(active_fd, rq.dst, rq.len, rq.file_offset)) {
                                rq.ok = true;
                                out_bytes_read += rq.len;
                            }
                        }
                        continue;
                    }

                    struct io_uring_sqe * sqe = fn_get_sqe_(&ring_);
                    if (!sqe) {
                        // Flush any already-queued SQEs before falling back
                        if (pread_exact(active_fd, f.buf_ptr, run.len, run.file_offset)) {
                            scatter_run(run, f.buf_ptr, f.direct_in_dst);
                        }
                        continue;
                    }
                    std::memset(sqe, 0, sizeof(*sqe));
                    if (fixed_buffers_ && !f.direct_in_dst && !oversize) {
                        sqe->opcode    = IORING_OP_READ_FIXED;
                        sqe->buf_index = static_cast<__u16>(i);
                    } else {
                        sqe->opcode    = IORING_OP_READ;
                    }
                    sqe->fd        = active_fd;
                    sqe->off       = run.file_offset;
                    sqe->addr      = reinterpret_cast<uint64_t>(f.buf_ptr);
                    sqe->len       = static_cast<__u32>(run.len);
                    sqe->user_data = static_cast<uint64_t>(i);
                    f.used_uring   = true;
                    ++n_submitted;
                }

                if (n_submitted == 0) return;

                int sret = 0;
                do {
                    sret = fn_submit_(&ring_);
                } while (sret == -EINTR);
                if (sret < 0) {
                    // Submit failed; complete wave via pread
                    for (size_t i = 0; i < run_ids.size(); ++i) {
                        if (!inflight[i].used_uring) continue;
                        const ArenaCoalescedRun & run = runs[inflight[i].run_idx];
                        if (pread_exact(active_fd, inflight[i].buf_ptr, run.len, run.file_offset)) {
                            scatter_run(run, inflight[i].buf_ptr, inflight[i].direct_in_dst);
                        }
                    }
                    return;
                }

                size_t reaped = 0;
                while (reaped < n_submitted) {
                    struct io_uring_cqe * cqe = nullptr;
                    const int wret = fn_wait_cqes_(&ring_, &cqe, 1, nullptr, nullptr);
                    if (wret == -EINTR) continue;
                    if (wret != 0 || !cqe) {
                        break;
                    }
                    const uint64_t ud  = cqe->user_data;
                    const int      res = cqe->res;
                    if (ring_.cq.khead) {
                        __atomic_store_n(ring_.cq.khead, *ring_.cq.khead + 1, __ATOMIC_RELEASE);
                    }
                    ++reaped;
                    if (ud >= run_ids.size()) continue;
                    InFlight & f = inflight[ud];
                    const ArenaCoalescedRun & run = runs[f.run_idx];
                    if (res >= 0) {
                        ++out_uring_reads;
                        const size_t got = size_t(res);
                        bool ok = (got >= run.len);
                        if (!ok && got > 0) {
                            ok = pread_exact(active_fd, f.buf_ptr + got, run.len - got, run.file_offset + got);
                        } else if (!ok) {
                            ok = pread_exact(active_fd, f.buf_ptr, run.len, run.file_offset);
                        }
                        if (ok) {
                            scatter_run(run, f.buf_ptr, f.direct_in_dst);
                        }
                    } else if (res == -EINVAL && is_unbuffered && disable_odirect_cb) {
                        // ntfs3 O_DIRECT + io_uring -EINVAL: disable O_DIRECT and retry via buffered io_uring
                        einval_retries.push_back(f.run_idx);
                    } else {
                        if (pread_exact(active_fd, f.buf_ptr, run.len, run.file_offset)) {
                            scatter_run(run, f.buf_ptr, f.direct_in_dst);
                        }
                    }
                }
            };

            std::vector<size_t> wave_ids;
            wave_ids.reserve(wave_n);
            for (size_t i = 0; i < wave_n; ++i) {
                wave_ids.push_back(pos + i);
            }
            std::vector<size_t> retries;
            submit_and_reap_wave(wave_ids, retries);
            if (!retries.empty() && disable_odirect_cb) {
                const int bfd = disable_odirect_cb();
                if (bfd >= 0) {
                    active_fd     = bfd;
                    is_unbuffered = false;
                    std::vector<size_t> retries2;
                    submit_and_reap_wave(retries, retries2);
                    // Final safety net if buffered io_uring still had any failure
                    for (size_t r_id : retries2) {
                        const ArenaCoalescedRun & run = runs[r_id];
                        if (bounce_[0] && run.len <= kBounceChunkBytes &&
                            pread_exact(active_fd, bounce_[0], run.len, run.file_offset)) {
                            scatter_run(run, bounce_[0], false);
                        }
                    }
                }
            }
            pos += wave_n;
        }
    }
#endif // __linux__

private:
    void shutdown_locked() {
#if defined(__linux__)
        if (ring_initialized_ && fixed_buffers_) {
            if (fn_unregister_buffers_) {
                fn_unregister_buffers_(&ring_);
            } else if (ring_.ring_fd >= 0) {
#ifdef __NR_io_uring_register
                ::syscall(__NR_io_uring_register, ring_.ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
#endif
            }
            fixed_buffers_ = false;
        }
        if (ring_initialized_ && fn_exit_) {
            fn_exit_(&ring_);
            ring_initialized_ = false;
        }
        is_sqpoll_ = false;
        if (liburing_handle_) {
            dlclose(liburing_handle_);
            liburing_handle_ = nullptr;
        }
        for (size_t i = 0; i < kNumBounceChunks; ++i) {
            if (bounce_[i]) {
                std::free(bounce_[i]);
                bounce_[i] = nullptr;
            }
        }
#endif
    }

    std::mutex mtx_;
    bool ring_initialized_ = false;
    bool is_sqpoll_        = false;
    bool fixed_buffers_    = false;
#if defined(__linux__)
    uint8_t * bounce_[kNumBounceChunks] = {};
    void * liburing_handle_ = nullptr;
    struct AppIoUring ring_{};
    fn_io_uring_queue_init_params  fn_init_params_        = nullptr;
    fn_io_uring_queue_init         fn_init_               = nullptr;
    fn_io_uring_queue_exit         fn_exit_               = nullptr;
    fn_io_uring_get_sqe            fn_get_sqe_            = nullptr;
    fn_io_uring_submit             fn_submit_             = nullptr;
    fn_io_uring_wait_cqes          fn_wait_cqes_          = nullptr;
    fn_io_uring_register_buffers   fn_register_buffers_   = nullptr;
    fn_io_uring_unregister_buffers fn_unregister_buffers_ = nullptr;
#endif
};

} // namespace atlas
