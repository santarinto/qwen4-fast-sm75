#pragma once

// TP2-only Q6_K 16x256 stile wire layout and host repacker.
//
// This header has no CUDA dependency so the byte-level repack can be tested
// with a host-only C++17 compiler (tests/sm75_q6k_stile_repack_test.cpp).
// The byte/lane contract, golden fixture and parity commands are documented in
// docs/SM75_Q6K_STILE_SPEC.md.
//
// Layout goal: one warp consumes one 16-row x 256-K stile with native sm_75
// m8n8k16 INT8 MMAs. Every lane gets its four A operands (rows gid/gid+8, K
// halves 0..15/16..31 of a 32-wide Q6_K sub-block) from exactly one 8-byte
// low-nibble load and one 4-byte high-bit load. Both loads are fully
// coalesced (256 B and 128 B per warp). The unit is size-preserving:
// 16 rows * 210 B = 3360 B, so the in-place repack needs no extra VRAM and
// keeps every TP2 row/blob offset unchanged.
//
// Per stile (all regions 16-byte aligned):
//   ql[8][32][2] uint32  2048 B  [sub8][lane] = {row gid, row gid+8}
//                                 byte b of a word: low nibble = q(j=4*gth+b),
//                                 high nibble = q(j=16+4*gth+b) (low 4 bits)
//   qh[8][32]    uint32  1024 B  [sub8][lane], byte b:
//                                 bits 0-1: row gid,   j=4*gth+b      (a0)
//                                 bits 2-3: row gid+8, j=4*gth+b      (a1)
//                                 bits 4-5: row gid,   j=16+4*gth+b   (a2)
//                                 bits 6-7: row gid+8, j=16+4*gth+b   (a3)
//                                 Each 2-bit field stores (hi ^ 2): the
//                                 6-bit code c=lo|hi<<4 then becomes c^0x20,
//                                 whose 6-bit two's-complement value is c-32.
//                                 The device decoder only sign-extends bit 5.
//   sc[16][16]   int8     256 B  canonical signed scales, row-major
//   d[16]        fp16      32 B  canonical super-block scale bits
//
// j is the position inside the 32-wide sub-block sub8 (0..7) of a K=256
// super-block, using the canonical GGML Q6_K element order.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace q4iq {

// Byte-compatible with block_q6_K in ggml_iq_common.cuh.
struct block_q6_K_wire {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K_wire) == 210, "Q6_K wire block size");

struct alignas(16) s8tc_stile_q6_K {
    uint32_t ql[8][32][2];
    uint32_t qh[8][32];
    int8_t   sc[16][16];
    uint16_t d[16];
};
static_assert(sizeof(s8tc_stile_q6_K) == 3360, "Q6_K stile unit size");
static_assert(sizeof(s8tc_stile_q6_K) == 16 * sizeof(block_q6_K_wire),
              "Q6_K stile must be size-preserving");
static_assert(offsetof(s8tc_stile_q6_K, qh) == 2048, "Q6_K stile qh offset");
static_assert(offsetof(s8tc_stile_q6_K, sc) == 3072, "Q6_K stile scale offset");
static_assert(offsetof(s8tc_stile_q6_K, d) == 3328, "Q6_K stile d offset");

inline size_t q6_K_stile_row_bytes(int K) {
    if (K <= 0 || (K & 255) != 0) return 0;
    return (size_t)(K >> 8) * sizeof(block_q6_K_wire);
}

// Canonical 6-bit code (0..63) of element k (0..255) of one raw block.
inline int q6k_wire_code(const block_q6_K_wire& b, int k) {
    const int g = k >> 5, j = k & 31, ip = g >> 2, qg = g & 3;
    const int lo = (b.ql[64 * ip + 32 * (qg & 1) + j] >> ((qg >= 2) ? 4 : 0)) & 15;
    const int hi = (b.qh[32 * ip + j] >> (2 * qg)) & 3;
    return lo | (hi << 4);
}

inline void q6k_wire_set_code(block_q6_K_wire& b, int k, int code) {
    const int g = k >> 5, j = k & 31, ip = g >> 2, qg = g & 3;
    const int lsh = (qg >= 2) ? 4 : 0;
    uint8_t& lb = b.ql[64 * ip + 32 * (qg & 1) + j];
    lb = (uint8_t)((lb & ~(15 << lsh)) | ((code & 15) << lsh));
    uint8_t& hb = b.qh[32 * ip + j];
    hb = (uint8_t)((hb & ~(3 << (2 * qg))) | (((code >> 4) & 3) << (2 * qg)));
}

// Stile field accessors shared by the repacker, the inverse and the tests.
// field: 0=a0 (row gid, K half 0), 1=a1 (row gid+8, half 0),
//        2=a2 (row gid, half 1),   3=a3 (row gid+8, half 1).
inline int q6k_stile_lane_of(int r, int j, int& field, int& byte) {
    const int gid = r & 7, hi_row = r >> 3, half = j >> 4, jj = j & 15;
    const int gth = jj >> 2;
    byte = jj & 3;
    field = half * 2 + hi_row;
    return gid * 4 + gth;
}

inline int q6k_stile_code(const s8tc_stile_q6_K& st, int r, int k) {
    const int sub8 = k >> 5, j = k & 31;
    int field = 0, byte = 0;
    const int lane = q6k_stile_lane_of(r, j, field, byte);
    const uint32_t qlw = st.ql[sub8][lane][field & 1];
    const int lo = (int)((qlw >> (8 * byte + ((field >> 1) ? 4 : 0))) & 15u);
    const int h2 = (int)((st.qh[sub8][lane] >> (8 * byte + 2 * field)) & 3u) ^ 2;
    return lo | (h2 << 4);
}

inline void q6k_stile_set_code(s8tc_stile_q6_K& st, int r, int k, int code) {
    const int sub8 = k >> 5, j = k & 31;
    int field = 0, byte = 0;
    const int lane = q6k_stile_lane_of(r, j, field, byte);
    uint32_t& qlw = st.ql[sub8][lane][field & 1];
    const int lsh = 8 * byte + ((field >> 1) ? 4 : 0);
    qlw = (qlw & ~(15u << lsh)) | ((uint32_t)(code & 15) << lsh);
    uint32_t& qhw = st.qh[sub8][lane];
    const int hsh = 8 * byte + 2 * field;
    qhw = (qhw & ~(3u << hsh)) | ((uint32_t)(((code >> 4) & 3) ^ 2) << hsh);
}

// Repack a raw row-major [N,K] Q6_K matrix in place. Each 16-row band is fully
// materialized in scratch before any source byte of that band is overwritten.
// Returns false (without modifying any byte) for an invalid shape or
// alignment.
inline bool repack_q6_K_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    if (mat == nullptr || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0)
        return false;
    if ((reinterpret_cast<uintptr_t>(mat) & 15u) != 0) return false;
    const int n_kbx = K >> 8;
    const size_t row_bytes = q6_K_stile_row_bytes(K);
    if (row_bytes == 0) return false;
    if ((size_t)N > std::numeric_limits<size_t>::max() / row_bytes) return false;
    const size_t band_bytes = (size_t)16 * row_bytes;
    if (band_bytes != (size_t)n_kbx * sizeof(s8tc_stile_q6_K)) return false;

    std::vector<s8tc_stile_q6_K> scratch((size_t)n_kbx);
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)rt * band_bytes;
        std::memset(scratch.data(), 0, band_bytes);
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_q6_K& st = scratch[(size_t)kbx];
            for (int r = 0; r < 16; ++r) {
                block_q6_K_wire b;
                std::memcpy(&b, base + (size_t)r * row_bytes + (size_t)kbx * sizeof(b), sizeof(b));
                for (int k = 0; k < 256; ++k) q6k_stile_set_code(st, r, k, q6k_wire_code(b, k));
                std::memcpy(st.sc[r], b.scales, 16);
                st.d[r] = b.d;
            }
        }
        std::memcpy(base, scratch.data(), band_bytes);
    }
    return true;
}

// Exact inverse of repack_q6_K_matrix_to_stile_host (out-of-place).
inline bool unpack_q6_K_stile_to_raw_host(const uint8_t* stile, uint8_t* raw, int N, int K) {
    if (stile == nullptr || raw == nullptr || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0)
        return false;
    const int n_kbx = K >> 8;
    const size_t row_bytes = q6_K_stile_row_bytes(K);
    const size_t band_bytes = (size_t)16 * row_bytes;
    for (int rt = 0; rt < (N >> 4); ++rt) {
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_q6_K st;
            std::memcpy(&st, stile + (size_t)rt * band_bytes + (size_t)kbx * sizeof(st), sizeof(st));
            for (int r = 0; r < 16; ++r) {
                block_q6_K_wire b;
                std::memset(&b, 0, sizeof(b));
                for (int k = 0; k < 256; ++k) q6k_wire_set_code(b, k, q6k_stile_code(st, r, k));
                std::memcpy(b.scales, st.sc[r], 16);
                b.d = st.d[r];
                std::memcpy(raw + (size_t)rt * band_bytes + (size_t)r * row_bytes + (size_t)kbx * sizeof(b),
                            &b, sizeof(b));
            }
        }
    }
    return true;
}

// Host model of the device A-operand decode for one lane/sub8: returns the
// four packed signed-int8 MMA operands {a0, a1, a2, a3}. Mirrors
// stile_q6_K_unpack_a in kernels_iq_w4.cuh bit for bit.
inline void q6k_stile_decode_lane_host(uint32_t qlx, uint32_t qly, uint32_t qh, uint32_t a[4]) {
    const uint32_t h[4] = {
        (qh << 4) & 0x30303030u, (qh << 2) & 0x30303030u,
        qh & 0x30303030u,        (qh >> 2) & 0x30303030u
    };
    const uint32_t lo[4] = {
        qlx & 0x0F0F0F0Fu, qly & 0x0F0F0F0Fu,
        (qlx >> 4) & 0x0F0F0F0Fu, (qly >> 4) & 0x0F0F0F0Fu
    };
    for (int i = 0; i < 4; ++i) a[i] = lo[i] | h[i] | ((h[i] & 0x20202020u) * 6u);
}

} // namespace q4iq
