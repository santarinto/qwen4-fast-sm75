// CPU-only byte test for the TP2 Q8_0 stile repacker.
// Build: c++ -O2 -std=c++17 -Icsrc tests/sm75_q8_stile_repack_test.cpp -o q8_stile_repack_test
// Run:   ./q8_stile_repack_test

#include "moe_q8_stile.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace q4iq;

static uint32_t rng_state = 0x5117eU;
static uint32_t next_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

struct AlignedBuffer {
    std::vector<uint8_t> storage;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;

    explicit AlignedBuffer(size_t n) : storage(n + 64), bytes(n) {
        uintptr_t p = reinterpret_cast<uintptr_t>(storage.data());
        ptr = reinterpret_cast<uint8_t*>((p + 15u) & ~uintptr_t(15u));
    }
};

static void fill_raw(uint8_t* raw, int N, int K, uint32_t seed, bool edge) {
    rng_state = seed;
    const size_t rb = q8_0_stile_row_bytes(K);
    const uint16_t edge_scales[] = {
        0x0000, 0x0001, 0x0002, 0x03ff, 0x0400, 0x3555,
        0x3c00, 0x7bff, 0x8000, 0x8001, 0xbc00, 0xfbff
    };
    for (int r = 0; r < N; ++r) {
        block_q8_0_wire* row = reinterpret_cast<block_q8_0_wire*>(raw + (size_t)r * rb);
        const int blocks = K >> 5;
        for (int b = 0; b < blocks; ++b) {
            if (edge) {
                row[b].d = edge_scales[(r * 7 + b * 3) % (sizeof(edge_scales) / sizeof(edge_scales[0]))];
                for (int q = 0; q < 32; ++q) {
                    switch ((r + b + q) % 5) {
                        case 0: row[b].qs[q] = 0; break;
                        case 1: row[b].qs[q] = -128; break;
                        case 2: row[b].qs[q] = 127; break;
                        case 3: row[b].qs[q] = -1; break;
                        default: row[b].qs[q] = 1; break;
                    }
                }
            } else {
                // Finite, nonzero scales for arithmetic tests; the byte test also
                // includes subnormal, signed-zero, and maximum-finite half bits.
                row[b].d = (uint16_t)(0x2800u + (next_u32() % 0x1000u));
                for (int q = 0; q < 32; ++q) row[b].qs[q] = (int8_t)next_u32();
            }
        }
    }
}

// Independent inverse of the documented lane mapping. This deliberately does
// not call any production decode helper.
static void decode_stile(const uint8_t* stile, uint8_t* raw, int N, int K) {
    const size_t rb = q8_0_stile_row_bytes(K);
    const int n_kbx = K >> 8;
    for (int rt = 0; rt < (N >> 4); ++rt) {
        const size_t band_bytes = (size_t)16 * rb;
        const uint8_t* band = stile + (size_t)rt * band_bytes;
        uint8_t* raw_band = raw + (size_t)rt * band_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            const s8tc_stile_q8_0& st =
                *reinterpret_cast<const s8tc_stile_q8_0*>(band + (size_t)kbx * sizeof(st));
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                const int block = kbx * 8 + sub8;
                const s8tc_stile_q8_0_tile& tile = st.tile[sub8];
                for (int r = 0; r < 16; ++r) {
                    block_q8_0_wire* b =
                        reinterpret_cast<block_q8_0_wire*>(raw_band + (size_t)r * rb) + block;
                    std::memcpy(&b->d, &tile.d[r], sizeof(b->d));
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid = lane >> 2;
                    const int gth = lane & 3;
                    block_q8_0_wire* b0 =
                        reinterpret_cast<block_q8_0_wire*>(raw_band + (size_t)gid * rb) + block;
                    block_q8_0_wire* b1 =
                        reinterpret_cast<block_q8_0_wire*>(raw_band + (size_t)(gid + 8) * rb) + block;
                    std::memcpy(b0->qs + gth * 4, &tile.q[lane][0], 4);
                    std::memcpy(b1->qs + gth * 4, &tile.q[lane][1], 4);
                    std::memcpy(b0->qs + (gth + 4) * 4, &tile.q[lane][2], 4);
                    std::memcpy(b1->qs + (gth + 4) * 4, &tile.q[lane][3], 4);
                }
            }
        }
    }
}

static bool run_case(int N, int K, uint32_t seed, bool edge, const char* name) {
    const size_t bytes = (size_t)N * q8_0_stile_row_bytes(K);
    AlignedBuffer original(bytes), work(bytes), decoded(bytes);
    fill_raw(original.ptr, N, K, seed, edge);
    std::memcpy(work.ptr, original.ptr, bytes);
    std::memset(decoded.ptr, 0xa5, bytes);

    if (!repack_q8_0_matrix_to_stile_host(work.ptr, N, K)) {
        std::fprintf(stderr, "FAIL %s: repack rejected a valid shape\n", name);
        return false;
    }
    decode_stile(work.ptr, decoded.ptr, N, K);
    if (std::memcmp(original.ptr, decoded.ptr, bytes) != 0) {
        size_t bad = 0;
        while (bad < bytes && original.ptr[bad] == decoded.ptr[bad]) ++bad;
        std::fprintf(stderr, "FAIL %s: decode mismatch at byte %zu (of %zu)\n", name, bad, bytes);
        return false;
    }
    std::printf("PASS %-24s N=%4d K=%4d bytes=%7zu scratch<=%7zu\n",
                name, N, K, bytes, (size_t)(K >> 8) * sizeof(s8tc_stile_q8_0));
    return true;
}

static bool run_invalid_cases() {
    AlignedBuffer buf((size_t)32 * q8_0_stile_row_bytes(256));
    fill_raw(buf.ptr, 32, 256, 99, true);
    std::vector<uint8_t> before(buf.ptr, buf.ptr + buf.bytes);
    bool ok = true;
    ok &= !repack_q8_0_matrix_to_stile_host(buf.ptr, 15, 256);
    ok &= !repack_q8_0_matrix_to_stile_host(buf.ptr, 16, 128);
    ok &= !repack_q8_0_matrix_to_stile_host(buf.ptr + 1, 16, 256);
    ok &= !repack_q8_0_matrix_to_stile_host(nullptr, 16, 256);
    ok &= std::memcmp(before.data(), buf.ptr, buf.bytes) == 0;
    std::printf("%s invalid-shape/alignment rejection and no-write check\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    ok &= run_case(32, 2048, 1, false, "multi-band-random");
    ok &= run_case(32, 2048, 2, true, "multi-band-edge");
    ok &= run_case(256, 2048, 3, false, "tp2-gu-local");
    ok &= run_case(256, 2048, 4, true, "tp2-gu-local-edge");
    ok &= run_case(1024, 512, 5, false, "tp2-dn-local");
    ok &= run_case(1024, 512, 6, true, "tp2-dn-local-edge");
    ok &= run_invalid_cases();
    if (!ok) {
        std::fprintf(stderr, "FAIL: Q8_0 stile CPU repack/round-trip\n");
        return 1;
    }
    std::printf("PASS: Q8_0 stile CPU repack/round-trip (7 cases)\n");
    return 0;
}
