// Host-only byte/decode test for the TP2 Q6_K 16x256 stile layout.
// Build: g++ -O2 -std=c++17 -Wall -Wextra -Werror -Icsrc
//          tests/sm75_q6k_stile_repack_test.cpp -o q6k_stile_repack_test
#include "moe_q6k_stile.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace q4iq;

namespace {
int failures = 0;
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

uint32_t rng = 0x12345678u;
uint32_t next_u32() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

struct Aligned {
    std::vector<uint8_t> s;
    uint8_t* p;
    explicit Aligned(size_t n) : s(n + 32) {
        p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(s.data()) + 15u) & ~uintptr_t(15u));
    }
};

// Independent canonical decoder written directly from the GGML Q6_K
// dequantize_row_q6_K loop (l = 0..31, four outputs per 128-half).
void ggml_codes(const block_q6_K_wire& b, int out[256]) {
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = b.ql + 64 * n;
        const uint8_t* qh = b.qh + 32 * n;
        for (int l = 0; l < 32; ++l) {
            out[128 * n + l +  0] = (ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            out[128 * n + l + 32] = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            out[128 * n + l + 64] = (ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4);
            out[128 * n + l + 96] = (ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4);
        }
    }
}

bool run_shape(int N, int K, bool edge) {
    const size_t rb = q6_K_stile_row_bytes(K);
    const size_t bytes = (size_t)N * rb;
    Aligned raw(bytes), st(bytes), back(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        uint8_t v = (uint8_t)next_u32();
        if (edge) v = (i % 3 == 0) ? 0x00 : ((i % 3 == 1) ? 0xFF : (uint8_t)(i * 37));
        raw.p[i] = v;
    }
    // Canonical decode equivalence for every block.
    for (size_t off = 0; off < bytes; off += sizeof(block_q6_K_wire)) {
        block_q6_K_wire b;
        std::memcpy(&b, raw.p + off, sizeof(b));
        int ref[256];
        ggml_codes(b, ref);
        for (int k = 0; k < 256; ++k) {
            if (q6k_wire_code(b, k) != ref[k]) { require(false, "wire decoder vs GGML order"); return false; }
        }
    }
    std::memcpy(st.p, raw.p, bytes);
    require(repack_q6_K_matrix_to_stile_host(st.p, N, K), "in-place repack accepted");
    require(unpack_q6_K_stile_to_raw_host(st.p, back.p, N, K), "inverse accepted");
    require(std::memcmp(raw.p, back.p, bytes) == 0, "byte-exact round trip");

    // Device operand model: each lane's four packed operands must equal the
    // signed codes (c - 32) the raw dot256_sub8_q6_K feeds to DP4A.
    const int n_kbx = K >> 8;
    long long bad = 0;
    for (int rt = 0; rt < N / 16; ++rt) {
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            const s8tc_stile_q6_K* s = reinterpret_cast<const s8tc_stile_q6_K*>(
                st.p + (size_t)rt * 16 * rb) + kbx;
            for (int r = 0; r < 16; ++r) {
                block_q6_K_wire b;
                std::memcpy(&b, raw.p + (size_t)(rt * 16 + r) * rb + (size_t)kbx * sizeof(b), sizeof(b));
                bad += std::memcmp(s->sc[r], b.scales, 16) != 0;
                bad += s->d[r] != b.d;
            }
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid = lane >> 2, gth = lane & 3;
                    uint32_t a[4];
                    q6k_stile_decode_lane_host(s->ql[sub8][lane][0], s->ql[sub8][lane][1], s->qh[sub8][lane], a);
                    for (int f = 0; f < 4; ++f) {
                        const int row = rt * 16 + gid + ((f & 1) ? 8 : 0);
                        block_q6_K_wire b;
                        std::memcpy(&b, raw.p + (size_t)row * rb + (size_t)kbx * sizeof(b), sizeof(b));
                        for (int byte = 0; byte < 4; ++byte) {
                            const int j = ((f >> 1) ? 16 : 0) + 4 * gth + byte;
                            const int expect = q6k_wire_code(b, sub8 * 32 + j) - 32;
                            const int got = (int)(int8_t)(uint8_t)(a[f] >> (8 * byte));
                            bad += got != expect;
                        }
                    }
                }
            }
        }
    }
    require(bad == 0, "lane operand / scale / d mapping");
    return failures == 0;
}
} // namespace

int main() {
    // Real TP2 local shapes: G/U 256x2048, D 1024x512; plus small shapes.
    run_shape(16, 256, false);
    run_shape(32, 512, true);
    run_shape(256, 2048, false);
    run_shape(1024, 512, false);
    run_shape(256, 2048, true);

    // Exhaustive 6-bit decode check of the sign-extension trick.
    for (int c = 0; c < 64; ++c) {
        const uint32_t lo = (uint32_t)(c & 15), h2 = (uint32_t)(((c >> 4) & 3) ^ 2);
        uint32_t a[4];
        q6k_stile_decode_lane_host(lo, 0, h2, a);
        require((int)(int8_t)(uint8_t)a[0] == c - 32, "sign-extension decode");
    }

    // Rejections leave the input untouched.
    Aligned buf(16 * 210 + 32);
    std::memset(buf.p, 0x5a, 16 * 210);
    require(!repack_q6_K_matrix_to_stile_host(buf.p, 15, 256), "reject N%16");
    require(!repack_q6_K_matrix_to_stile_host(buf.p, 16, 128), "reject K%256");
    require(!repack_q6_K_matrix_to_stile_host(buf.p + 1, 16, 256), "reject misaligned");
    require(!repack_q6_K_matrix_to_stile_host(nullptr, 16, 256), "reject null");
    bool untouched = true;
    for (int i = 0; i < 16 * 210; ++i) untouched &= buf.p[i] == 0x5a;
    require(untouched, "rejections do not modify bytes");

    if (failures) { std::fprintf(stderr, "FAIL q6k stile repack (%d)\n", failures); return 1; }
    std::puts("PASS sm75_q6k_stile_repack_test");
    return 0;
}
