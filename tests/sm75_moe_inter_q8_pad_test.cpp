// CPU check of the d_moe_inter_q8 sizing contract (csrc/moe_inter_q8_layout.hpp)
// used by csrc/engine_iq.cu for every allocation / phase-alias slab of the
// routed-MoE intermediate buffer.
//
// Raw k_moe_down_grouped reads fixed-width tails (m=3 -> 4, m=5..7 -> 8) and
// masks only the stores. This test models its read extent for every chunk
// width and every chunk capacity C the engine accepts, with the last active
// expert ending exactly at n_pos = C*8 (B = C), and requires the read to stay
// inside the allocation. If the engine pad is removed (exact C*8*16 blocks),
// the m=3,5,6,7 cases fail here.
//
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -Icsrc tests/sm75_moe_inter_q8_pad_test.cpp

#include "moe_inter_q8_layout.hpp"

#include <cstdio>
#include <cstdlib>

using namespace q4iq_layout;

int main() {
    int failures = 0;
    // Width table mirrors the kernel branches.
    const int widths[9] = {0, 1, 2, 4, 4, 8, 8, 8, 8};
    for (int m = 1; m <= 8; ++m) {
        if (moe_down_grouped_read_width(m) != widths[m]) {
            std::fprintf(stderr, "FAIL width m=%d got %d want %d\n", m,
                         moe_down_grouped_read_width(m), widths[m]);
            ++failures;
        }
    }
    // Exact (unpadded) allocations must be shown to overflow for m=3,5,6,7,
    // otherwise the model would not detect a reverted pad.
    {
        const std::size_t n_pos = 64 * 8;
        const int expect_over[9] = {0, 0, 0, 1, 0, 3, 2, 1, 0};
        for (int m = 1; m <= 8; ++m) {
            // Expert with cnt=m whose sorted range ends at n_pos.
            const std::size_t end = moe_down_grouped_read_end(n_pos - (std::size_t)m, m);
            const std::size_t over = end > n_pos ? end - n_pos : 0;
            if ((int)over != expect_over[m]) {
                std::fprintf(stderr, "FAIL exact-alloc over-read m=%d got %zu want %d\n", m, over, expect_over[m]);
                ++failures;
            }
            std::printf("B=C=64 last cnt=%d: reads %zu positions past an exact allocation "
                        "(%zu B), pad %zu positions\n",
                        m, over, over * MOE_INTER_Q8_POS_BYTES, MOE_INTER_Q8_TAIL_PAD_POS);
        }
    }
    // Every C up to the largest prefill chunk, every last-expert count up to
    // 64 (multiple chunks), last expert ends exactly at n_pos = C*8.
    for (std::size_t C = 1; C <= 4096; ++C) {
        const std::size_t n_pos = C * 8;
        const std::size_t alloc_pos = moe_inter_q8_alloc_positions(n_pos);
        if (moe_inter_q8_alloc_bytes(n_pos) != alloc_pos * 16 * 36) {
            std::fprintf(stderr, "FAIL bytes C=%zu\n", C);
            ++failures;
        }
        for (int cnt = 1; cnt <= 64 && (std::size_t)cnt <= n_pos; ++cnt) {
            const std::size_t start = n_pos - (std::size_t)cnt;
            const std::size_t end = moe_down_grouped_read_end(start, cnt);
            if (end > alloc_pos) {
                std::fprintf(stderr, "FAIL C=%zu last cnt=%d reads to %zu > %zu\n", C, cnt, end, alloc_pos);
                ++failures;
            }
        }
    }
    // Dedicated-scratch delta vs main (exact C*8*16 blocks).
    std::printf("dedicated d_moe_inter_q8 delta vs main: +%zu B per allocation\n",
                moe_inter_q8_alloc_bytes(8) - 8 * MOE_INTER_Q8_POS_BYTES);
    if (moe_inter_q8_alloc_bytes(8) - 8 * MOE_INTER_Q8_POS_BYTES != 4032) ++failures;
    if (failures) {
        std::fprintf(stderr, "FAIL sm75_moe_inter_q8_pad_test (%d)\n", failures);
        return 1;
    }
    std::printf("PASS sm75_moe_inter_q8_pad_test\n");
    return 0;
}
