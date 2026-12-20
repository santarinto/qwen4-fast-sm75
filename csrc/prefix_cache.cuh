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
        std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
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
            std::fprintf(stderr, "WARNING: prefix cache disabled: invalid GDN state-head count %d\n", state_heads);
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
                    "WARNING: prefix cache pinned allocation failed at slot %d (%.1f MiB); using %d slots\n",
                    i, (double)s.blob_bytes / (1024.0 * 1024.0), i);
                slots.resize(static_cast<size_t>(i));
                break;
            }
            ++allocated_slots;
        }
        enabled = allocated_slots > 0;
        if (enabled) {
            const double mb = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            std::fprintf(stderr, "IQPrefixCache: %d slots x %.1f MiB = %.1f MiB pinned host RAM (GDN=%d heads, DFlash2=%s)\n",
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

    int find_best_slot(const std::vector<int64_t>& ids, size_t resident_prefix_limit = SIZE_MAX,
                       int prompt_len = -1, bool require_dflash_coverage = false) const {
        if (!enabled) return -1;
        const auto m = metadata();
        return find_best_prefix_checkpoint(m, ids, resident_prefix_limit, prompt_len, DF_WIN,
                                           require_dflash_coverage);
    }

    int find_slot_at_pos(const std::vector<int64_t>& ids, int pos,
                         int prompt_len = -1, bool require_dflash_coverage = false) const {
        if (!enabled || pos <= 0 || static_cast<size_t>(pos) >= ids.size()) return -1;
        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            const Slot& s = slots[static_cast<size_t>(i)];
            if (s.pos == pos && prefix_checkpoint_matches(s, ids) &&
                (!require_dflash_coverage || prefix_dflash_restore_allowed(s, prompt_len, DF_WIN)))
                return i;
        }
        return -1;
    }

    int common_prefix_pos(const HybridPrefixCache& other, const std::vector<int64_t>& ids,
                          const std::vector<int64_t>& resident_ids,
                          const std::vector<int64_t>& other_resident_ids,
                          int prompt_len = -1, bool require_dflash_self = false,
                          bool require_dflash_other = false) const {
        if (!enabled || !other.enabled) return 0;
        const size_t resident_limit = exact_prefix_length(ids, resident_ids);
        const size_t other_limit = exact_prefix_length(ids, other_resident_ids);
        const size_t limit = std::min(resident_limit, other_limit);
        const auto self_meta = metadata();
        const auto other_meta = other.metadata();
        const int chosen = find_common_prefix_checkpoint(
            self_meta, other_meta, ids, limit, prompt_len, DF_WIN,
            require_dflash_self, require_dflash_other);
        if (chosen == 0 && prompt_len > 0 && (require_dflash_self || require_dflash_other)) {
            const int raw = find_common_prefix_checkpoint(self_meta, other_meta, ids, limit);
            if (raw > 0) {
                int self_lo = 0, self_hi = -1, other_lo = 0, other_hi = -1;
                bool self_found = false, other_found = false;
                for (const auto& sl : self_meta) {
                    if (sl.pos == raw) {
                        self_lo = sl.df_valid_lo; self_hi = sl.df_valid_hi;
                        self_found = true; break;
                    }
                }
                for (const auto& sl : other_meta) {
                    if (sl.pos == raw) {
                        other_lo = sl.df_valid_lo; other_hi = sl.df_valid_hi;
                        other_found = true; break;
                    }
                }
                std::fprintf(stderr,
                    "PFCACHE_REJECT raw_pos=%d chosen=0 prompt_len=%d required_lo=%d "
                    "self_df=[%d,%d] other_df=[%d,%d] self_has=%d other_has=%d\n",
                    raw, prompt_len, std::max(0, prompt_len - DF_WIN),
                    self_found ? self_lo : 0, self_found ? self_hi : -1,
                    other_found ? other_lo : 0, other_found ? other_hi : -1,
                    (int)self_found, (int)other_found);
                std::fflush(stderr);
            }
        }
        return chosen;
    }

    int slot_position(int slot_idx) const {
        if (slot_idx < 0 || slot_idx >= static_cast<int>(slots.size())) return 0;
        return slots[static_cast<size_t>(slot_idx)].pos;
    }

    // True only when the slot's actually saved DFlash2 draft-KV interval covers
    // every position the current suffix prefill will not overwrite. Missing or
    // unproven coverage rejects the restore.
    bool slot_dflash_covers_restore(int slot_idx, int prompt_len) const {
        if (slot_idx < 0 || slot_idx >= static_cast<int>(slots.size()) ||
            prompt_len <= 0) return false;
        const Slot& s = slots[static_cast<size_t>(slot_idx)];
        if (s.pos <= 0 || s.pos >= prompt_len) return false;
        const int window_start = std::max(0, prompt_len - DF_WIN);
        if (s.pos <= window_start) return true;
        return s.has_df && prefix_dflash_range_covers(s, window_start, s.pos - 1);
    }

    bool slot_dflash_range(int slot_idx, int& lo, int& hi) const {
        lo = 0;
        hi = -1;
        if (slot_idx < 0 || slot_idx >= static_cast<int>(slots.size())) return false;
        const Slot& s = slots[static_cast<size_t>(slot_idx)];
        if (!s.has_df || s.df_valid_lo > s.df_valid_hi) return false;
        lo = s.df_valid_lo;
        hi = s.df_valid_hi;
        return true;
    }

    void invalidate_all() {
        for (auto& s : slots) {
            s.pos = 0;
            s.prefix_ids.clear();
            s.df_valid_lo = 0;
            s.df_valid_hi = -1;
        }
    }

    void invalidate_after(int valid_pos) {
        for (auto& s : slots) {
            if (s.pos > valid_pos) {
                s.pos = 0;
                s.prefix_ids.clear();
                s.df_valid_lo = 0;
                s.df_valid_hi = -1;
            }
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
                         bool has_dflash, int df_valid_lo, int df_valid_hi,
                         cudaStream_t stream) {
        if (!enabled || pos <= 0 || (pos & 63) != 0) return;
        const int idx = choose_victim(pos);
        if (idx < 0) return;
        Slot& s = slots[static_cast<size_t>(idx)];
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.prefix_ids.assign(ids, ids + pos);
        s.df_valid_lo = 0;
        s.df_valid_hi = -1;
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
            bool df_copied = true;
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l])
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                               d_df_k_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
                else
                    df_copied = false;
                if (d_df_v_cache[l])
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                               d_df_v_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
                else
                    df_copied = false;
            }
            if (df_copied && df_valid_lo <= df_valid_hi) {
                s.df_valid_lo = df_valid_lo;
                s.df_valid_hi = df_valid_hi;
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
