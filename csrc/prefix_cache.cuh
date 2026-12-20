#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "prefix_cache_policy.hpp"

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA ERROR %s:%d: %s\\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)
#endif

namespace q4iq {

// Checkpoints contain only recurrent state. The attention/indexer and DFlash2
// caches remain in their original device allocations and are reused in-place;
// exact prompt-prefix matching is therefore mandatory before restoring a slot.
// Snapshot dimensions are runtime-configurable for TP2: each rank owns 16 GDN
// heads (rather than the 32-head single-GPU state).
template<int GDN_CONV_D = 8192, int HC_D = 8192, int NUM_QSA = 10,
         int DF_WIN = 2048, int DF_LAYERS = 5>
struct HybridPrefixCache {
    static constexpr size_t GDN_CONV_BYTES = 3ULL * GDN_CONV_D * sizeof(float);
    static constexpr size_t PLE_CONV_BYTES = 9ULL * HC_D * sizeof(__nv_bfloat16);
    static constexpr size_t PLE_PREV_BYTES = 2ULL * sizeof(int64_t);
    static constexpr size_t IDX_TAIL_BYTES = 3ULL * 128 * sizeof(__nv_bfloat16);
    static constexpr size_t DF_KV_BYTES = (size_t)DF_WIN * 2 * 128 * sizeof(__nv_bfloat16);

    struct Slot : PrefixCheckpointMeta {
        uint8_t* h_blob = nullptr;
        size_t blob_bytes = 0;
        size_t off_gdn_state = 0, off_gdn_conv = 0, off_ple_conv = 0;
        size_t off_ple_prev = 0, off_idx_tail = 0, off_df_k = 0, off_df_v = 0;
        bool has_df = false;
    };

    std::vector<Slot> slots;
    int gdn_state_heads = 32;
    int allocated_slots = 0;
    bool enabled = false;
    uint64_t clock_tick = 0;

    HybridPrefixCache() = default;
    HybridPrefixCache(const HybridPrefixCache&) = delete;
    HybridPrefixCache& operator=(const HybridPrefixCache&) = delete;
    ~HybridPrefixCache() { destroy(); }

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }
    size_t gdn_state_bytes() const {
        return (size_t)gdn_state_heads * 128 * 128 * sizeof(float);
    }

    void destroy() {
        for (auto& s : slots) {
            if (s.h_blob) {
                cudaError_t rc = cudaFreeHost(s.h_blob);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) (void)cudaGetLastError();
                s.h_blob = nullptr;
            }
        }
        slots.clear();
        allocated_slots = 0;
        enabled = false;
    }

    // Pinned host memory is deliberately budgeted per slot. Failure is
    // non-fatal: keep the slots already allocated, and fall back to prefill
    // when no slot could be allocated.
    void init(int requested_slots, int state_heads, bool with_dflash) {
        destroy();
        if (requested_slots <= 0) return;
        if (state_heads != 16 && state_heads != 32) {
            std::fprintf(stderr, "WARNING: prefix cache disabled: invalid GDN state-head count %d\\n", state_heads);
            return;
        }
        gdn_state_heads = state_heads;
        slots.resize(static_cast<size_t>(requested_slots));
        for (int i = 0; i < requested_slots; ++i) {
            Slot& s = slots[static_cast<size_t>(i)];
            size_t cur = 0;
            s.off_gdn_state = cur; cur += align64(30ULL * gdn_state_bytes());
            s.off_gdn_conv = cur; cur += align64(30ULL * GDN_CONV_BYTES);
            s.off_ple_conv = cur; cur += align64(PLE_CONV_BYTES);
            s.off_ple_prev = cur; cur += align64(PLE_PREV_BYTES);
            s.off_idx_tail = cur; cur += align64((size_t)NUM_QSA * IDX_TAIL_BYTES);
            if (with_dflash) {
                s.off_df_k = cur; cur += align64((size_t)DF_LAYERS * DF_KV_BYTES);
                s.off_df_v = cur; cur += align64((size_t)DF_LAYERS * DF_KV_BYTES);
            }
            s.blob_bytes = cur;
            s.has_df = with_dflash;
            const cudaError_t rc = cudaHostAlloc(&s.h_blob, s.blob_bytes, cudaHostAllocDefault);
            if (rc != cudaSuccess) {
                (void)cudaGetLastError();
                std::fprintf(stderr,
                    "WARNING: prefix cache pinned allocation failed at slot %d (%.1f MiB); using %d slots\\n",
                    i, (double)s.blob_bytes / (1024.0 * 1024.0), i);
                slots.resize(static_cast<size_t>(i));
                break;
            }
            ++allocated_slots;
        }
        enabled = allocated_slots > 0;
        if (enabled) {
            const double mb = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            std::fprintf(stderr, "IQPrefixCache: %d slots x %.1f MiB = %.1f MiB pinned host RAM (GDN=%d heads, DFlash2=%s)\\n",
                         allocated_slots, mb, mb * allocated_slots, gdn_state_heads,
                         with_dflash ? "on" : "off");
        }
    }

    std::vector<PrefixCheckpointMeta> metadata() const {
        std::vector<PrefixCheckpointMeta> out;
        out.reserve(slots.size());
        for (const auto& s : slots) out.push_back(static_cast<const PrefixCheckpointMeta&>(s));
        return out;
    }

    int find_best_slot(const std::vector<int64_t>& ids, size_t resident_prefix_limit = SIZE_MAX) const {
        if (!enabled) return -1;
        const auto m = metadata();
        return find_best_prefix_checkpoint(m, ids, resident_prefix_limit);
    }

    int find_slot_at_pos(const std::vector<int64_t>& ids, int pos) const {
        if (!enabled || pos <= 0 || static_cast<size_t>(pos) >= ids.size()) return -1;
        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            const Slot& s = slots[static_cast<size_t>(i)];
            if (s.pos == pos && prefix_checkpoint_matches(s, ids)) return i;
        }
        return -1;
    }

    int common_prefix_pos(const HybridPrefixCache& other, const std::vector<int64_t>& ids,
                          const std::vector<int64_t>& resident_ids,
                          const std::vector<int64_t>& other_resident_ids) const {
        if (!enabled || !other.enabled) return 0;
        const size_t resident_limit = exact_prefix_length(ids, resident_ids);
        const size_t other_limit = exact_prefix_length(ids, other_resident_ids);
        return find_common_prefix_checkpoint(metadata(), other.metadata(), ids,
                                             std::min(resident_limit, other_limit));
    }

    void invalidate_all() {
        for (auto& s : slots) { s.pos = 0; s.prefix_ids.clear(); }
    }

    void invalidate_after(int valid_pos) {
        for (auto& s : slots) {
            if (s.pos > valid_pos) { s.pos = 0; s.prefix_ids.clear(); }
        }
    }

    int choose_victim(int pos) const {
        return choose_prefix_victim(metadata(), pos);
    }

    void save_checkpoint(int pos, const int64_t* ids,
                         float* const* d_gdn_state, float* const* d_gdn_conv_state,
                         const __nv_bfloat16* d_ple_conv_state, const int64_t* d_ple_prev,
                         __nv_bfloat16* const* d_idx_tail,
                         __nv_bfloat16* const* d_df_k_cache, __nv_bfloat16* const* d_df_v_cache,
                         bool has_dflash, cudaStream_t stream) {
        if (!enabled || pos <= 0 || (pos & 63) != 0) return;
        const int idx = choose_victim(pos);
        if (idx < 0) return;
        Slot& s = slots[static_cast<size_t>(idx)];
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.prefix_ids.assign(ids, ids + pos);
        const size_t state_bytes = gdn_state_bytes();
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_gdn_state + (size_t)i * state_bytes,
                                      d_gdn_state[i], state_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                                      d_gdn_conv_state[i], GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_ple_conv, d_ple_conv_state,
                                   PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_ple_prev, d_ple_prev,
                                   PLE_PREV_BYTES, cudaMemcpyDeviceToHost, stream));
        for (int q = 0; q < NUM_QSA; ++q) {
            if (d_idx_tail && d_idx_tail[q])
                CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                                           d_idx_tail[q], IDX_TAIL_BYTES, cudaMemcpyDeviceToHost, stream));
        }
        if (has_dflash && s.has_df && d_df_k_cache && d_df_v_cache) {
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l])
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                               d_df_k_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
                if (d_df_v_cache[l])
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                               d_df_v_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
            }
        }
    }

    int restore_checkpoint(int slot_idx, float* const* d_gdn_state,
                           float* const* d_gdn_conv_state,
                           __nv_bfloat16* d_ple_conv_state, int64_t* d_ple_prev,
                           __nv_bfloat16* const* d_idx_tail,
                           __nv_bfloat16* const* d_df_k_cache, __nv_bfloat16* const* d_df_v_cache,
                           bool has_dflash, cudaStream_t stream) {
        if (slot_idx < 0 || slot_idx >= static_cast<int>(slots.size())) return 0;
        Slot& s = slots[static_cast<size_t>(slot_idx)];
        if (s.pos <= 0 || !s.h_blob) return 0;
        s.stamp = ++clock_tick;
        const size_t state_bytes = gdn_state_bytes();
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], s.h_blob + s.off_gdn_state + (size_t)i * state_bytes,
                                      state_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                                      GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, s.h_blob + s.off_ple_conv,
                                   PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, s.h_blob + s.off_ple_prev,
                                   PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream));
        for (int q = 0; q < NUM_QSA; ++q) {
            if (d_idx_tail && d_idx_tail[q])
                CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                                           IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream));
        }
        if (has_dflash && s.has_df && d_df_k_cache && d_df_v_cache) {
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l])
                    CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                               DF_KV_BYTES, cudaMemcpyHostToDevice, stream));
                if (d_df_v_cache[l])
                    CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                               DF_KV_BYTES, cudaMemcpyHostToDevice, stream));
            }
        }
        return s.pos;
    }
};

} // namespace q4iq
