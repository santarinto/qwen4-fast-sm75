#pragma once
// Linux O_DIRECT reader and bounded row cache for a validated PLE GGUF tensor.
// The CUDA engine hashes tokens on-device, copies only the resulting row ids
// to the host, then uses this class to stage the requested raw rows. All direct
// reads use block-aligned offsets, lengths and buffers; cached/staged rows keep
// their original GGUF bytes so the existing typed lookup arithmetic is exact.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "ple_gguf.hpp"

namespace q4iq {

class PleDirectReader {
    struct Slot { int64_t row = -1; uint64_t stamp = 0; uint8_t* data = nullptr; };
public:
    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t io_bytes = 0;
    };
    struct FileIdentity {
        uint64_t dev = 0;
        uint64_t ino = 0;
    };

    // Capture the validated GGUF file identity while the caller still holds
    // the handle that parse_ple_gguf() read, then bind the direct reader to it.
    static bool file_identity(FILE* file, FileIdentity& out) {
#if defined(__linux__)
        struct stat st {};
        if (!file || ::fstat(fileno(file), &st) != 0) return false;
        out.dev = static_cast<uint64_t>(st.st_dev);
        out.ino = static_cast<uint64_t>(st.st_ino);
        return true;
#else
        (void)file; (void)out;
        return false;
#endif
    }

    PleDirectReader() = default;
    PleDirectReader(const PleDirectReader&) = delete;
    PleDirectReader& operator=(const PleDirectReader&) = delete;
    ~PleDirectReader() {
        if (fd_ >= 0 && (stats_.hits || stats_.misses)) {
            std::fprintf(stderr,
                         "PLE_DIRECT_STATS hits=%llu misses=%llu io_bytes=%llu cache_data_bytes=%zu\n",
                         static_cast<unsigned long long>(stats_.hits),
                         static_cast<unsigned long long>(stats_.misses),
                         static_cast<unsigned long long>(stats_.io_bytes), cache_bytes_.size());
        }
        close();
    }

    bool open(const std::string& path, const PleDesc& desc, size_t cache_mb,
              unsigned workers, std::string& error, size_t test_slot_limit = 0,
              const FileIdentity* expected_identity = nullptr) {
#if !defined(__linux__)
        (void)path; (void)desc; (void)cache_mb; (void)workers; (void)test_slot_limit;
        (void)expected_identity;
        error = "PLE direct I/O is supported on Linux only";
        return false;
#else
        close();
        const bool check_identity = expected_identity != nullptr;
        const uint64_t expected_dev = check_identity ? expected_identity->dev : 0;
        const uint64_t expected_ino = check_identity ? expected_identity->ino : 0;
        uint64_t tensor_bytes = 0;
        if (desc.row_bytes == 0 || !ple_checked_mul_u64(desc.rows, desc.row_bytes, tensor_bytes) ||
            desc.bytes != tensor_bytes) {
            error = "invalid PLE descriptor passed to direct reader";
            return false;
        }
        desc_ = desc;
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd_ >= 0) {
            direct_ = true;
        } else {
            const int direct_errno = errno;
            fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd_ < 0) {
                error = "cannot open PLE GGUF: " + std::string(std::strerror(errno));
                return false;
            }
            direct_ = false;
            std::fprintf(stderr, "[PLE] O_DIRECT unavailable (%s); using buffered pread fallback\n",
                         std::strerror(direct_errno));
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            error = "cannot stat PLE GGUF: " + std::string(std::strerror(errno));
            close();
            return false;
        }
        if (check_identity &&
            (static_cast<uint64_t>(st.st_dev) != expected_dev ||
             static_cast<uint64_t>(st.st_ino) != expected_ino)) {
            error = "PLE GGUF identity changed between validation and direct open";
            close();
            return false;
        }
        uint64_t tensor_end = 0;
        if (st.st_size < 0 || !ple_checked_add_u64(desc_.data_off, desc_.bytes, tensor_end) ||
            tensor_end > static_cast<uint64_t>(st.st_size)) {
            error = "PLE tensor interval lies outside the opened file";
            close();
            return false;
        }
        io_alignment_ = std::max<size_t>(4096, st.st_blksize > 0 ? size_t(st.st_blksize) : 4096);
        // POSIX direct-I/O alignments are powers of two on supported filesystems.
        if ((io_alignment_ & (io_alignment_ - 1)) != 0) io_alignment_ = 4096;
        workers_ = std::max(1u, std::min(workers ? workers : 1u, 32u));
        // At least one complete maximum decode/prefill batch remains cacheable,
        // even if the caller requests a very small budget.
        constexpr size_t kSlotMetadataBytes = sizeof(Slot) + sizeof(uint32_t);
        const size_t budget_bytes = std::max<size_t>(1, cache_mb) * 1024 * 1024;
        const size_t slot_count = test_slot_limit ? std::max<size_t>(1, test_slot_limit) :
            std::max<size_t>(256, budget_bytes / (desc_.row_bytes + kSlotMetadataBytes));
        try {
            cache_.resize(slot_count);
            cache_bytes_.resize(slot_count * desc_.row_bytes);
            slot_reserved_.assign(slot_count, 0);
        } catch (...) {
            error = "cannot allocate configured PLE row cache";
            close();
            return false;
        }
        for (size_t i = 0; i < cache_.size(); ++i) cache_[i].data = cache_bytes_.data() + i * desc_.row_bytes;
        return true;
#endif
    }

    void close() {
#if defined(__linux__)
        if (fd_ >= 0) ::close(fd_);
        const int fallback = fallback_fd_.exchange(-1, std::memory_order_relaxed);
        if (fallback >= 0) ::close(fallback);
#endif
        fd_ = -1;
        direct_ = false;
        cache_.clear();
        cache_bytes_.clear();
        slot_reserved_.clear();
        desc_ = PleDesc{};
        tick_ = 1;
        batch_epoch_ = 0;
        stats_ = Stats{};
    }

    bool is_direct() const { return direct_; }
    const Stats& stats() const { return stats_; }
    size_t cache_bytes() const { return cache_bytes_.size(); }
    size_t cache_allocated_bytes() const {
        return cache_.capacity() * sizeof(Slot) + cache_bytes_.capacity() +
               slot_reserved_.capacity() * sizeof(uint32_t);
    }

    // Resolve arbitrary row IDs into tightly packed row_bytes records. Repeated
    // IDs are deduplicated and misses are fetched concurrently (bounded worker
    // count); a direct-mapped row cache provides constant-time bounded lookup.
    bool read_rows(const int64_t* rows, size_t count, uint8_t* output, std::string& error) {
        if ((!rows || !output) && count) { error = "null PLE row batch"; return false; }
        if (count > std::numeric_limits<size_t>::max() / std::max<uint32_t>(1, desc_.row_bytes)) {
            error = "PLE row batch size overflow";
            return false;
        }
        if (count == 0) return true;
        if (fd_ < 0) { error = "PLE direct reader is not open"; return false; }
        struct Request { int64_t row; size_t slot; bool miss; };
        std::lock_guard<std::mutex> batch_lock(batch_mu_);
        std::vector<Request> requests;
        std::unordered_map<int64_t, size_t> request_for_row;
        std::vector<size_t> record_request(count, SIZE_MAX);
        std::vector<uint8_t> resolved(count * desc_.row_bytes);
        requests.reserve(count);
        request_for_row.reserve(count);
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (++batch_epoch_ == 0) {
                std::fill(slot_reserved_.begin(), slot_reserved_.end(), 0);
                batch_epoch_ = 1;
            }
            for (size_t i = 0; i < count; ++i) {
                if (rows[i] < 0 || uint64_t(rows[i]) >= desc_.rows) {
                    error = "PLE row id outside validated table: " + std::to_string(rows[i]);
                    return false;
                }
                auto dup = request_for_row.find(rows[i]);
                if (dup != request_for_row.end()) {
                    record_request[i] = dup->second;
                    continue;
                }
                size_t hit = find_slot(rows[i]);
                if (hit != SIZE_MAX) {
                    cache_[hit].stamp = tick_++;
                    stats_.hits++;
                    slot_reserved_[hit] = batch_epoch_;
                    request_for_row.emplace(rows[i], requests.size());
                    requests.push_back({rows[i], hit, false});
                    record_request[i] = requests.size() - 1;
                    continue;
                }
                stats_.misses++;
                const size_t slot = reserve_slot(rows[i]);
                request_for_row.emplace(rows[i], requests.size());
                requests.push_back({rows[i], slot, true});
                record_request[i] = requests.size() - 1;
            }
        }

        std::unordered_set<size_t> hit_slots;
        for (const Request& request : requests)
            if (!request.miss) hit_slots.insert(request.slot);
        for (Request& request : requests)
            if (request.miss && request.slot != SIZE_MAX && hit_slots.count(request.slot))
                request.slot = SIZE_MAX;

        std::vector<size_t> misses;
        for (size_t i = 0; i < requests.size(); ++i) {
            if (requests[i].miss) misses.push_back(i);
            else std::memcpy(resolved.data() + i * desc_.row_bytes,
                             cache_[requests[i].slot].data, desc_.row_bytes);
        }
        std::vector<std::string> worker_errors(misses.size());
        std::atomic<size_t> cursor{0};
        const unsigned nworkers = misses.empty() ? 0u :
            (misses.size() < workers_ ? static_cast<unsigned>(misses.size()) : workers_);
        std::vector<std::thread> pool;
        const size_t scratch_size = desc_.row_bytes + 2 * io_alignment_;
        auto worker_fn = [&]() {
            void* scratch = nullptr;
#if defined(__linux__)
            const int alloc_rc = ::posix_memalign(&scratch, io_alignment_, scratch_size);
#else
            scratch = std::malloc(scratch_size);
            const int alloc_rc = scratch ? 0 : -1;
#endif
            if (alloc_rc != 0) {
                for (;;) {
                    const size_t m = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (m >= misses.size()) break;
                    worker_errors[m] = "aligned PLE I/O buffer allocation failed";
                }
                return;
            }
            for (;;) {
                const size_t m = cursor.fetch_add(1, std::memory_order_relaxed);
                if (m >= misses.size()) break;
                const size_t ri = misses[m];
                uint8_t* row_data = resolved.data() + ri * desc_.row_bytes;
                if (!read_one(requests[ri].row, row_data, worker_errors[m], scratch, scratch_size)) continue;
                if (requests[ri].slot != SIZE_MAX) {
                    std::lock_guard<std::mutex> lock(mu_);
                    std::memcpy(cache_[requests[ri].slot].data, row_data, desc_.row_bytes);
                    cache_[requests[ri].slot].row = requests[ri].row;
                    cache_[requests[ri].slot].stamp = tick_++;
                }
            }
            std::free(scratch);
        };
        try {
            pool.reserve(nworkers);
            for (unsigned w = 0; w < nworkers; ++w) pool.emplace_back(worker_fn);
        } catch (...) {
            // Thread creation failed after some workers started: those workers
            // drain the shared queue before join. If none started, run inline.
        }
        if (pool.empty() && nworkers > 0) worker_fn();
        for (auto& t : pool) t.join();
#if defined(__linux__)
        const int fallback = fallback_fd_.exchange(-1, std::memory_order_relaxed);
        if (fallback >= 0) {
            std::lock_guard<std::mutex> lock(mu_);
            ::close(fd_);
            fd_ = fallback;
            direct_ = false;
            std::fprintf(stderr, "[PLE] O_DIRECT read rejected; switched to buffered pread fallback\n");
        }
#endif
        for (const auto& e : worker_errors) if (!e.empty()) { error = e; return false; }

        for (size_t i = 0; i < count; ++i) {
            const size_t ri = record_request[i];
            std::memcpy(output + i * desc_.row_bytes,
                        resolved.data() + ri * desc_.row_bytes, desc_.row_bytes);
        }
        return true;
    }

private:
    int fd_ = -1;
    bool direct_ = false;
    unsigned workers_ = 1;
    size_t io_alignment_ = 4096;
    PleDesc desc_{};
    std::vector<Slot> cache_;
    std::vector<uint8_t> cache_bytes_;
    std::vector<uint32_t> slot_reserved_;
    uint32_t batch_epoch_ = 0;
    mutable std::mutex mu_;
    std::mutex batch_mu_;
    std::atomic<int> fallback_fd_{-1};
    uint64_t tick_ = 1;
    Stats stats_{};

    size_t slot_for(int64_t row) const {
        uint64_t h = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        return static_cast<size_t>(h % cache_.size());
    }
    size_t find_slot(int64_t row) const {
        const size_t slot = slot_for(row);
        return cache_[slot].row == row ? slot : SIZE_MAX;
    }
    size_t reserve_slot(int64_t row) {
        const size_t slot = slot_for(row);
        // Avoid evicting another requested row in the same batch. That miss
        // is still read and staged, but not retained in the direct-mapped cache.
        if (slot_reserved_[slot] == batch_epoch_) return SIZE_MAX;
        slot_reserved_[slot] = batch_epoch_;
        return slot;
    }

    bool read_one(int64_t row, uint8_t* dst, std::string& error,
                  void* raw, size_t raw_capacity) {
#if defined(__linux__)
        const uint64_t file_off = desc_.data_off + uint64_t(row) * desc_.row_bytes;
        const uint64_t aligned_off = file_off & ~(uint64_t(io_alignment_) - 1);
        const size_t in_block = size_t(file_off - aligned_off);
        const size_t need = in_block + desc_.row_bytes;
        const size_t io_len = (need + io_alignment_ - 1) & ~(io_alignment_ - 1);
        if (!raw || io_len > raw_capacity ||
            (reinterpret_cast<uintptr_t>(raw) & (io_alignment_ - 1)) != 0) {
            error = "invalid aligned PLE I/O scratch buffer";
            return false;
        }
        ssize_t got;
        do { got = ::pread(fd_, raw, io_len, static_cast<off_t>(aligned_off)); }
        while (got < 0 && errno == EINTR);
        if (direct_ && (got < 0 || size_t(got) < need)) {
            // Some filesystems accept O_DIRECT at open but reject or short-read
            // it later. Reopen the already validated inode through the process
            // fd table (not the path, which may have been replaced) as one
            // temporary buffered descriptor shared until the batch joins; then
            // the reader permanently switches its descriptor.
            int fallback = fallback_fd_.load(std::memory_order_relaxed);
            if (fallback < 0) {
                const std::string self_fd = "/proc/self/fd/" + std::to_string(fd_);
                const int opened = ::open(self_fd.c_str(), O_RDONLY | O_CLOEXEC);
                if (opened >= 0) {
                    int expected = -1;
                    if (!fallback_fd_.compare_exchange_strong(expected, opened,
                                                               std::memory_order_relaxed))
                        ::close(opened);
                    fallback = fallback_fd_.load(std::memory_order_relaxed);
                }
            }
            if (fallback >= 0) {
                do { got = ::pread(fallback, raw, io_len, static_cast<off_t>(aligned_off)); }
                while (got < 0 && errno == EINTR);
            }
        }
        if (got < 0 || size_t(got) < need) {
            error = "short/error reading PLE row " + std::to_string(row) + ": " +
                    std::strerror(got < 0 ? errno : EIO);
            return false;
        }
        std::memcpy(dst, static_cast<const uint8_t*>(raw) + in_block, desc_.row_bytes);
        {
            std::lock_guard<std::mutex> lock(mu_);
            stats_.io_bytes += size_t(got);
        }
        return true;
#else
        (void)row; (void)dst; error = "Linux PLE direct reader unavailable"; return false;
#endif
    }
};

} // namespace q4iq
