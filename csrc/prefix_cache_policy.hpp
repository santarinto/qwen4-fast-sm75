#pragma once

// Host-only prefix matching and bounded LRU policy shared by the CUDA cache
// and CPU tests. Matching is always an exact token-by-token comparison: hashes
// may be used by callers as an accelerator, never as proof of equality.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace q4iq {

struct PrefixCheckpointMeta {
    int pos = 0;
    uint64_t stamp = 0;
    std::vector<int64_t> prefix_ids;
    // Inclusive absolute positions actually committed into the DFlash2 draft-KV
    // ring when this checkpoint was saved. An empty/unproven range has
    // df_valid_lo > df_valid_hi.
    int df_valid_lo = 0;
    int df_valid_hi = -1;
};

inline size_t align_prefix_blob(size_t n) { return (n + 63u) & ~size_t(63u); }

inline size_t prefix_cache_slot_bytes(int gdn_state_heads, bool with_dflash,
                                      int gdn_conv_d = 8192, int hc_d = 8192,
                                      int num_qsa = 10, int df_win = 2048,
                                      int df_layers = 5) {
    if (gdn_state_heads != 16 && gdn_state_heads != 32) return 0;
    size_t n = 0;
    n += align_prefix_blob(30ULL * (size_t)gdn_state_heads * 128 * 128 * sizeof(float));
    n += align_prefix_blob(30ULL * 3 * (size_t)gdn_conv_d * sizeof(float));
    n += align_prefix_blob(9ULL * (size_t)hc_d * 2);
    n += align_prefix_blob(2ULL * sizeof(int64_t));
    n += align_prefix_blob((size_t)num_qsa * 3 * 128 * 2);
    if (with_dflash) {
        const size_t layer_kv = (size_t)df_win * 2 * 128 * 2;
        n += align_prefix_blob((size_t)df_layers * layer_kv);
        n += align_prefix_blob((size_t)df_layers * layer_kv);
    }
    return n;
}

inline uint32_t crc32_i64_prefix(const int64_t* ids, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t value = static_cast<uint64_t>(ids[i]);
        for (unsigned byte = 0; byte < 8; ++byte) {
            crc ^= static_cast<uint8_t>((value >> (byte * 8)) & 0xFFu);
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

inline bool reconstruct_delta_prompt(const std::vector<int64_t>& previous,
                                     size_t prefix_len, uint32_t expected_crc,
                                     const std::vector<int64_t>& suffix,
                                     std::vector<int64_t>& out) {
    if (prefix_len > previous.size() ||
        crc32_i64_prefix(previous.data(), prefix_len) != expected_crc) return false;
    out.assign(previous.begin(), previous.begin() + prefix_len);
    out.insert(out.end(), suffix.begin(), suffix.end());
    return true;
}

inline bool prefix_checkpoint_matches(const PrefixCheckpointMeta& slot,
                                      const std::vector<int64_t>& ids) {
    return slot.pos > 0 && static_cast<size_t>(slot.pos) < ids.size() &&
           slot.prefix_ids.size() == static_cast<size_t>(slot.pos) &&
           std::memcmp(slot.prefix_ids.data(), ids.data(),
                       static_cast<size_t>(slot.pos) * sizeof(int64_t)) == 0;
}

inline size_t exact_prefix_length(const std::vector<int64_t>& a,
                                  const std::vector<int64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

inline bool prefix_dflash_range_covers(const PrefixCheckpointMeta& slot,
                                       int required_lo, int required_hi) {
    if (required_lo > required_hi) return true;
    return slot.df_valid_lo <= required_lo && slot.df_valid_hi >= required_hi;
}

// A checkpoint restored for prompt_len (at slot.pos) must actually cover every
// DFlash2 draft-KV position that the remaining suffix prefill will not
// overwrite. Suffix prefill commits positions >= max(0, prompt_len - df_win).
// If slot.pos <= that window start, suffix prefill fills the whole needed
// window; otherwise the saved interval must cover [window_start, pos-1].
inline bool prefix_dflash_restore_allowed(const PrefixCheckpointMeta& slot,
                                          int prompt_len, int df_win) {
    if (slot.pos <= 0 || prompt_len <= 0 || df_win <= 0) return false;
    if (slot.pos >= prompt_len) return false;
    const int window_start = std::max(0, prompt_len - df_win);
    if (slot.pos <= window_start) return true;
    return prefix_dflash_range_covers(slot, window_start, slot.pos - 1);
}

inline int find_best_prefix_checkpoint(const std::vector<PrefixCheckpointMeta>& slots,
                                       const std::vector<int64_t>& ids,
                                       size_t resident_prefix_limit = SIZE_MAX,
                                       int prompt_len = -1,
                                       int df_win = 2048,
                                       bool require_dflash_coverage = false) {
    int best = -1;
    int best_pos = 0;
    if (ids.size() <= 64) return best;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
        const auto& slot = slots[static_cast<size_t>(i)];
        if (static_cast<size_t>(slot.pos) <= resident_prefix_limit &&
            prefix_checkpoint_matches(slot, ids) && slot.pos > best_pos) {
            if (require_dflash_coverage &&
                !prefix_dflash_restore_allowed(slot, prompt_len, df_win)) continue;
            best = i;
            best_pos = slot.pos;
        }
    }
    return best;
}

inline int find_common_prefix_checkpoint(const std::vector<PrefixCheckpointMeta>& a,
                                         const std::vector<PrefixCheckpointMeta>& b,
                                         const std::vector<int64_t>& ids,
                                         size_t resident_prefix_limit = SIZE_MAX,
                                         int prompt_len = -1,
                                         int df_win = 2048,
                                         bool require_dflash_a = false,
                                         bool require_dflash_b = false) {
    int best_pos = 0;
    if (require_dflash_a && prompt_len <= 0) return 0;
    if (require_dflash_b && prompt_len <= 0) return 0;
    for (const auto& sa : a) {
        if (static_cast<size_t>(sa.pos) > resident_prefix_limit ||
            !prefix_checkpoint_matches(sa, ids)) continue;
        if (require_dflash_a && !prefix_dflash_restore_allowed(sa, prompt_len, df_win)) continue;
        for (const auto& sb : b) {
            if (sb.pos != sa.pos || !prefix_checkpoint_matches(sb, ids)) continue;
            if (require_dflash_b && !prefix_dflash_restore_allowed(sb, prompt_len, df_win)) continue;
            best_pos = std::max(best_pos, sa.pos);
            break;
        }
    }
    return best_pos;
}

// During a single prefill, checkpoints are saved in increasing position order
// with strictly increasing LRU stamps. Only the last `capacity` candidates can
// still be resident when prefill finishes; earlier snapshots would be evicted
// by later ones before the prompt returns.
inline std::vector<int> select_tail_prefix_checkpoints(const std::vector<int>& positions,
                                                       size_t capacity) {
    if (capacity == 0 || positions.empty()) return {};
    if (positions.size() <= capacity) return positions;
    return std::vector<int>(positions.end() - static_cast<std::ptrdiff_t>(capacity), positions.end());
}

inline int choose_prefix_victim(const std::vector<PrefixCheckpointMeta>& slots, int pos) {
    if (slots.empty()) return -1;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i)
        if (slots[static_cast<size_t>(i)].pos == pos) return i;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i)
        if (slots[static_cast<size_t>(i)].pos == 0) return i;
    int victim = 0;
    for (int i = 1; i < static_cast<int>(slots.size()); ++i)
        if (slots[static_cast<size_t>(i)].stamp < slots[static_cast<size_t>(victim)].stamp) victim = i;
    return victim;
}

inline void invalidate_prefix_checkpoints(std::vector<PrefixCheckpointMeta>& slots) {
    for (auto& slot : slots) {
        slot.pos = 0;
        slot.prefix_ids.clear();
        slot.df_valid_lo = 0;
        slot.df_valid_hi = -1;
    }
}

inline void invalidate_prefix_checkpoints_after(std::vector<PrefixCheckpointMeta>& slots,
                                                int valid_pos) {
    for (auto& slot : slots) {
        if (slot.pos > valid_pos) {
            slot.pos = 0;
            slot.prefix_ids.clear();
            slot.df_valid_lo = 0;
            slot.df_valid_hi = -1;
        }
    }
}

} // namespace q4iq
