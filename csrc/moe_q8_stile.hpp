#pragma once

// TP2-only Q8_0 16x256 stile wire layout and host repacker.
// This header intentionally has no CUDA dependency so the byte-level repack can
// be tested with a host-only C++17 compiler.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace q4iq {

// Byte-compatible with block_q8_0 in ggml_iq_common.cuh. Keeping a wire-only
// declaration here avoids pulling CUDA headers into the CPU repack test.
struct alignas(2) block_q8_0_wire {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0_wire) == 34, "Q8_0 wire block size");

// One dense-compatible 16x32 tile. q[lane] is {a0, a1, a2, a3}, exactly the
// uint4 operand order of s8tc_tile_q8_0. d contains the original half bits.
struct alignas(16) s8tc_stile_q8_0_tile {
    uint32_t q[32][4];
    uint16_t d[16];
};
static_assert(sizeof(s8tc_stile_q8_0_tile) == 544, "Q8_0 stile tile size");
static_assert(offsetof(s8tc_stile_q8_0_tile, d) == 512, "Q8_0 stile scale offset");

// Eight consecutive 16x32 tiles form one 16x256 stile. There is no padding
// between tiles, so the complete unit remains byte-identical in size to raw.
struct alignas(16) s8tc_stile_q8_0 {
    s8tc_stile_q8_0_tile tile[8];
};
static_assert(sizeof(s8tc_stile_q8_0) == 4352, "Q8_0 stile unit size");
static_assert(sizeof(s8tc_stile_q8_0) == 16 * 8 * sizeof(block_q8_0_wire),
              "Q8_0 stile must be size-preserving");

inline size_t q8_0_stile_row_bytes(int K) {
    if (K <= 0 || (K & 31) != 0) return 0;
    return (size_t)(K >> 5) * sizeof(block_q8_0_wire);
}

// B=1 TP2 dispatch policy. The actual stile choices can differ from the
// flag-off reference when only one Q8_0 side is opted in. Keep the reference
// epilogue and raw-GU launch independent of the exchange/DN branch: a raw GU
// T1 result is already canonical (tok=0, slot=k), so sorted merge/scatter can
// consume it when the other side uses stile.
struct tp2_b1_stile_policy {
    bool raw_gu_t1;
    bool raw_t1_epilogue;
    bool t1_exchange;
};

inline tp2_b1_stile_policy make_tp2_b1_stile_policy(
    bool use_stile_gu, bool use_stile_dn,
    bool reference_stile_gu, bool reference_stile_dn
) {
    const bool reference_t1 = !reference_stile_gu && !reference_stile_dn;
    return {
        !use_stile_gu && reference_t1,
        reference_t1,
        !use_stile_gu && !use_stile_dn
    };
}

// Repack a raw [N,K] Q8_0 matrix in place. Every 16-row band is completely
// materialized in scratch before any source byte in that band is overwritten.
// Returns false for an invalid shape, size, or alignment; no bytes are changed
// in those cases. Allocation failure is allowed to propagate to the caller.
inline bool repack_q8_0_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    if (mat == nullptr || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0)
        return false;
    if ((reinterpret_cast<uintptr_t>(mat) & 15u) != 0) return false;

    const int n_kbx = K >> 8;
    const size_t row_bytes = q8_0_stile_row_bytes(K);
    if (row_bytes == 0 || (row_bytes & 15u) != 0) return false;
    if ((size_t)N > std::numeric_limits<size_t>::max() / row_bytes) return false;
    if ((size_t)n_kbx > std::numeric_limits<size_t>::max() / sizeof(s8tc_stile_q8_0))
        return false;

    const size_t band_bytes = (size_t)16 * row_bytes;
    if (band_bytes != (size_t)n_kbx * sizeof(s8tc_stile_q8_0)) return false;

    std::vector<s8tc_stile_q8_0> scratch((size_t)n_kbx);
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        if ((reinterpret_cast<uintptr_t>(base) & 15u) != 0) return false;

        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_q8_0& st = scratch[(size_t)kbx];
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                const int block = kbx * 8 + sub8;
                s8tc_stile_q8_0_tile& tile = st.tile[sub8];
                for (int r = 0; r < 16; ++r) {
                    const block_q8_0_wire* b =
                        reinterpret_cast<const block_q8_0_wire*>(base + (size_t)r * row_bytes) + block;
                    std::memcpy(&tile.d[r], &b->d, sizeof(tile.d[r]));
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid = lane >> 2;
                    const int gth = lane & 3;
                    const block_q8_0_wire* b0 =
                        reinterpret_cast<const block_q8_0_wire*>(base + (size_t)gid * row_bytes) + block;
                    const block_q8_0_wire* b1 =
                        reinterpret_cast<const block_q8_0_wire*>(base + (size_t)(gid + 8) * row_bytes) + block;
                    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    std::memcpy(&a0, b0->qs + gth * 4, 4);
                    std::memcpy(&a1, b1->qs + gth * 4, 4);
                    std::memcpy(&a2, b0->qs + (gth + 4) * 4, 4);
                    std::memcpy(&a3, b1->qs + (gth + 4) * 4, 4);
                    tile.q[lane][0] = a0;
                    tile.q[lane][1] = a1;
                    tile.q[lane][2] = a2;
                    tile.q[lane][3] = a3;
                }
            }
        }
        std::memcpy(base, scratch.data(), band_bytes);
    }
    return true;
}

} // namespace q4iq
