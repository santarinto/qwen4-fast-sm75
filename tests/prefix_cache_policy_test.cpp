#include "../csrc/prefix_cache_policy.hpp"

#include <cassert>
#include <cstdint>
#include <vector>

using q4iq::PrefixCheckpointMeta;

int main() {
    std::vector<int64_t> prompt(192);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int64_t>(1000 + i * 7);

    PrefixCheckpointMeta at64, at128, stale;
    at64.pos = 64;
    at64.stamp = 2;
    at64.prefix_ids.assign(prompt.begin(), prompt.begin() + at64.pos);
    at128.pos = 128;
    at128.stamp = 3;
    at128.prefix_ids.assign(prompt.begin(), prompt.begin() + at128.pos);
    stale.pos = 192; // full-length checkpoints cannot produce next-token logits
    stale.stamp = 1;
    stale.prefix_ids = prompt;
    std::vector<PrefixCheckpointMeta> slots{at64, at128, stale};

    assert(q4iq::find_best_prefix_checkpoint(slots, prompt) == 1);
    assert(q4iq::find_best_prefix_checkpoint(slots, prompt, 96) == 0);
    assert(q4iq::find_best_prefix_checkpoint(slots, prompt, 63) == -1);
    assert(q4iq::find_common_prefix_checkpoint(slots, {at64, stale}, prompt) == 64);
    assert(q4iq::find_common_prefix_checkpoint(slots, {at64, stale}, prompt, 63) == 0);

    // A one-token divergence invalidates deeper exact matches; a merely shared
    // hash/prefix length is never accepted in place of token equality.
    auto changed = prompt;
    changed[73] ^= 1;
    assert(q4iq::find_best_prefix_checkpoint(slots, changed) == 0);
    changed[7] ^= 1;
    assert(q4iq::find_best_prefix_checkpoint(slots, changed) == -1);

    auto shorter = prompt;
    shorter.resize(64);
    assert(q4iq::find_best_prefix_checkpoint(slots, shorter) == -1);
    assert(q4iq::find_best_prefix_checkpoint(slots, std::vector<int64_t>(64, 7)) == -1);

    // Common-position selection is the safe TP2 rule: if either rank lacks a
    // checkpoint at a position, both ranks must cold-prefill from that point.
    assert(q4iq::find_common_prefix_checkpoint(slots, {at64}, prompt) == 64);
    assert(q4iq::find_common_prefix_checkpoint({at128}, {at64}, prompt) == 0);

    assert(q4iq::choose_prefix_victim(slots, 64) == 0); // replace same depth
    assert(q4iq::choose_prefix_victim(slots, 96) == 2); // oldest stamp
    q4iq::invalidate_prefix_checkpoints_after(slots, 64);
    assert(slots[0].pos == 64 && slots[1].pos == 0 && slots[2].pos == 0);
    q4iq::invalidate_prefix_checkpoints(slots);
    for (const auto& slot : slots) assert(slot.pos == 0 && slot.prefix_ids.empty());

    // IEEE CRC32 over little-endian signed int64 token bytes matches Python's
    // zlib.crc32(array('q', ids)) wire format used by GEN_D / GEN_DS.
    const int64_t zero[] = {0};
    const int64_t ids[] = {1, 2, 3};
    const int64_t qwen[] = {151644, 872, 198};
    assert(q4iq::crc32_i64_prefix(nullptr, 0) == 0u);
    assert(q4iq::crc32_i64_prefix(zero, 1) == 0x6522df69u);
    assert(q4iq::crc32_i64_prefix(ids, 3) == 0x2bcb8d87u);
    assert(q4iq::crc32_i64_prefix(qwen, 3) == 0x8c738db4u);
    std::vector<int64_t> wire_previous{1, 2, 3, 4};
    const uint32_t wire_crc = q4iq::crc32_i64_prefix(wire_previous.data(), 3);
    std::vector<int64_t> reconstructed;
    assert(q4iq::reconstruct_delta_prompt(wire_previous, 3, wire_crc, {9, 10}, reconstructed));
    assert((reconstructed == std::vector<int64_t>{1, 2, 3, 9, 10}));
    assert(!q4iq::reconstruct_delta_prompt(wire_previous, 3, wire_crc ^ 1u, {9}, reconstructed));
    assert(!q4iq::reconstruct_delta_prompt(wire_previous, 5, wire_crc, {}, reconstructed));

    assert(q4iq::prefix_cache_slot_bytes(16, false) == 34'561'600);
    assert(q4iq::prefix_cache_slot_bytes(16, true) == 45'047'360);
    assert(q4iq::prefix_cache_slot_bytes(32, false) == 66'018'880);
    assert(q4iq::prefix_cache_slot_bytes(32, true) == 76'504'640);
    assert(q4iq::prefix_cache_slot_bytes(24, false) == 0);

    return 0;
}
