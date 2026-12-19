// Sizing contract for the routed-MoE intermediate Q8_1 buffer (d_moe_inter_q8).
//
// Layout: [n_pos][16] block_q8_1 (36 B each), indexed by sorted position. In
// the engine n_pos_cap = C * TOP_K (C = max chunk / verify width, TOP_K = 8).
//
// Raw k_moe_down_grouped (kernels_iq_sm86.cuh) walks each expert's positions
// in chunks of up to 8 and evaluates fixed-width dot helpers for the chunk
// tail: m = 1, 2 read m positions, m = 3..4 read 4, m = 5..8 read 8. Only the
// stores are masked, so the last expert can read moe_down_grouped_read_width(m)
// - m (at most 3) positions past the last logical position. The kernel and its
// FP order stay untouched; every allocation (and every phase-alias slab) of
// this buffer instead reserves MOE_INTER_Q8_TAIL_PAD_POS extra positions that
// no other buffer shares.
//
// Host-only constexpr helpers (no CUDA types) so the engine, the CPU sizing
// test and the GPU parity test all use the same formula.
#pragma once

#include <cstddef>

namespace q4iq_layout {

constexpr std::size_t MOE_INTER_Q8_BLOCK_BYTES = 36;    // sizeof(block_q8_1)
constexpr std::size_t MOE_INTER_Q8_BLOCKS_PER_POS = 16; // 512 intermediate / 32
constexpr std::size_t MOE_INTER_Q8_POS_BYTES =
    MOE_INTER_Q8_BLOCKS_PER_POS * MOE_INTER_Q8_BLOCK_BYTES; // 576 B
constexpr std::size_t MOE_INTER_Q8_TAIL_PAD_POS = 7;     // >= max over-read (3)

// Positions raw k_moe_down_grouped reads for a chunk tail of m (1..8).
// Mirrors the m == 1 / m == 2 / m <= 4 / else branches of the kernel.
constexpr int moe_down_grouped_read_width(int m) {
    return m <= 2 ? m : (m <= 4 ? 4 : 8);
}

constexpr std::size_t moe_inter_q8_alloc_positions(std::size_t n_pos_cap) {
    return n_pos_cap + MOE_INTER_Q8_TAIL_PAD_POS;
}

constexpr std::size_t moe_inter_q8_alloc_bytes(std::size_t n_pos_cap) {
    return moe_inter_q8_alloc_positions(n_pos_cap) * MOE_INTER_Q8_POS_BYTES;
}

// One past the last position read by raw k_moe_down_grouped for an expert
// whose sorted range is [start, start + cnt).
constexpr std::size_t moe_down_grouped_read_end(std::size_t start, int cnt) {
    if (cnt <= 0) return start;
    const int full = (cnt - 1) / 8 * 8;  // first position of the last chunk
    return start + (std::size_t)full + (std::size_t)moe_down_grouped_read_width(cnt - full);
}

static_assert(moe_down_grouped_read_width(5) - 5 == 3, "max tail over-read");
static_assert(MOE_INTER_Q8_TAIL_PAD_POS >= 3, "pad covers the max over-read");

} // namespace q4iq_layout
