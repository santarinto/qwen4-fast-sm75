// TP2-local Q6_K stile parity test for one sm_75 device.
//
// Uses the production raw TP2 GU/DN kernels (k_tp2_moe_gu_silu_q8_pf / _t1,
// k_moe_down_grouped / k_moe_down_t1) and the production Q6_K TP2 stile
// kernels (k_tp2_moe_gu_silu_s8tc_stile<Q6_K>, k_tp2_moe_down_s8tc_stile<Q6_K>)
// at the real local shapes (G/U 256x2048, D 1024x512). Independent scalar
// oracles decode the raw and the stile byte layouts and check per-lane K-half
// terms, FP32 G/U before SiLU, BF16 products, Q8_1 blocks and DN partials.
// Gate: every raw-vs-stile comparison must be bitwise identical (0-diff).
//
// Build (sm_75):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75
//     -Xptxas=-v,-warn-spills tests/sm75_tp2_q6k_stile_test.cu
//     -o sm75_tp2_q6k_stile_test        (one command line)
// Memory check on the rig (the engine-size cases use an exact allocation
// with the production d_moe_inter_q8 formula):
//   compute-sanitizer --tool memcheck --error-exitcode 1 ./sm75_tp2_q6k_stile_test
// Run (one visible sm_75 device):
//   ./sm75_tp2_q6k_stile_test
//
// Data sets (CASE ... weights=<set>):
//   random  large-magnitude stress set; G/U Q8_1 scales saturate to FP16 Inf
//           by design (FP16 overflow behaviour must also match bitwise).
//   finite  smaller FP16 weight/activation scales, real ds.y; every written
//           Q8_1 block has finite ds halves and d > 0, except an all-zero
//           token whose blocks must be 36 zero bytes. Also runs the coupled
//           GU -> merge -> DN chain (two different GU halves, both rank
//           orders, raw grouped DN and stile DN on the real merged buffer),
//           and in the B=1 fixture (eight different, permuted expert IDs,
//           sorted_slot = [1,3,5,7,2,6,0,4]) the mixed Q5_K raw T1 GU ->
//           merge -> Q6_K DN handoff, including the engine's B=1 "gu" path
//           (canonical T1 merge -> raw T1 DN).
//   edge    directed extreme codes/scales, different templates for G/U/D.
//   fusion  one nonzero Q6_K sub8 term per matrix whose FP32 result differs
//           between low- and high-half FMA fusion; G/U/DN results are
//           compared to host-computed bits.
//   vec-*   grouped-GU vectors with known Q8_1 output bytes (RNE quantizer,
//           inner FMA placement, outer FMA with nonzero acc), checked on the
//           raw and stile production outputs in production and debug builds.
// Two-sentinel write masks (outputs run with 0xa5 and 0x5a; written units
// must be fully overwritten, all others keep their sentinel) cover the main
// GU and DN runs of every fixture, the rank-1 GU half, both Q5_K GU halves,
// the merged buffers and DN outputs of every chain run, and the engine-size
// DN outputs. The ds sanity check is always paired with a mask check,
// because an untouched 0xa5a5 sentinel is a finite negative half. Engine-size cases run raw grouped DN at
// B=C=64 with an exact production-size d_moe_inter_q8 and the last expert's
// cnt = 3, 5, 6, 7 (over-reading tails) and 8 (control).
//
// Output: one CASE line per weight/count fixture, STAGE lines with an exact
// mismatches=N count, and a final PASS or FAIL summary. Any mismatch exits 1.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../csrc/kernels_iq_sm86.cuh" // includes kernels_iq_w4.cuh
#include "../csrc/kernels_tp2.cuh"
#include "sm75_quant_reference.hpp"
#include "sm75_tile_reference.hpp"
#include "../csrc/moe_inter_q8_layout.hpp"

using namespace q4iq;

#define Q6_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {

constexpr int GU_N = 256, GU_K = 2048;
constexpr int DN_N = 1024, DN_K = 512;
constexpr size_t GU_RB = (GU_K / 256) * sizeof(block_q6_K_wire);
constexpr size_t DN_RB = (DN_K / 256) * sizeof(block_q6_K_wire);
constexpr size_t GU_BYTES = (size_t)GU_N * GU_RB;
constexpr size_t DN_BYTES = (size_t)DN_N * DN_RB;
constexpr size_t UP_OFF = GU_BYTES;
constexpr size_t DN_OFF = 2 * GU_BYTES;
constexpr size_t BLOB_BYTES = DN_OFF + DN_BYTES;
static_assert(GU_RB == 1680 && DN_RB == 420, "TP2 Q6_K row sizes");
static_assert(GU_BYTES == 430080 && DN_BYTES == 430080, "TP2 local matrix sizes");
static_assert(BLOB_BYTES == 1290240, "TP2 local blob size");

struct AlignedBuffer {
    std::vector<uint8_t> storage;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    explicit AlignedBuffer(size_t n) : storage(n + 64), bytes(n) {
        uintptr_t p = reinterpret_cast<uintptr_t>(storage.data());
        ptr = reinterpret_cast<uint8_t*>((p + 15u) & ~uintptr_t(15u));
    }
};

template<class T>
struct DeviceArray {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DeviceArray(size_t n) : count(n) {
        void* p = nullptr;
        Q6_CHECK(cudaMalloc(&p, count * sizeof(T)));
        ptr = reinterpret_cast<T*>(p);
    }
    ~DeviceArray() { if (ptr) cudaFree(ptr); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    void from_host(const T* src) {
        Q6_CHECK(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void from_host(const std::vector<T>& src) {
        if (src.size() != count) std::abort();
        from_host(src.data());
    }
    std::vector<T> to_host() const {
        std::vector<T> dst(count);
        Q6_CHECK(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
    void set_bytes(uint8_t v) { Q6_CHECK(cudaMemset(ptr, v, count * sizeof(T))); }
};

enum TestData : int {
    DATA_RANDOM = 0, DATA_EDGE = 1, DATA_FINITE = 2,
    DATA_FUSION = 3, DATA_VEC_RNE = 4, DATA_VEC_INNER = 5, DATA_VEC_OUTER = 6
};
const char* data_name(int data) {
    static const char* names[] = {"random", "edge", "finite", "fusion",
                                  "vec-rne", "vec-inner-fma", "vec-outer-fma"};
    return names[data];
}
bool is_directed(int data) { return data >= DATA_FUSION; }

uint16_t f2h_bits(float f) { __half_raw r = __float2half_rn(f); return r.x; }
float h2f_bits(uint16_t b) { __half_raw r; r.x = b; return __half2float(__half(r)); }
bool half_bits_finite(uint16_t h) { return (h & 0x7c00u) != 0x7c00u; }
bool half_bits_positive(uint16_t h) { return (h & 0x8000u) == 0 && (h & 0x7fffu) != 0; }

// ---------------------------------------------------------------------------
// Directed sets. Every unlisted weight is zero (d = 0, scales 0, q = 0) and
// every unlisted activation block is zero (qs = 0, ds = 0). q values are
// signed; Q6_K stores q + 32. Activation ds.y = half(d8 * sum(qs)).
//
// fusion: row 0, block 0 of G, U and D: d = 2010/2^20, scales (-66, 62),
//   q[0,1,16] = (13, 1, 5); X block 0: a[0,1,16] = (127, 27, -114), d8 = 1.
//   Dots (1678, -570). The raw helper acc += d8 * (sc0*s0 + sc1*s1) is
//   contracted by nvcc to fma(fma(sc0, s0, sc1*s1), d8, acc); fusing the
//   high half instead, or not contracting, gives different FP32 bits.
// vec-*: grouped-GU vectors with known output bytes (reviewer-provided,
//   re-derived on the host with the production silu/bf16/quantizer code):
//   vec-rne:   Q8_1 round-to-nearest-even of the GU quantizer.
//   vec-inner: the inner FMA placement is visible in the production Q8_1
//              block (BF16 product lands on a rounding midpoint).
//   vec-outer: the outer fma(inner, d8, acc) with a nonzero acc (kbx 0 then
//              kbx 4 on the same lane) is visible in the Q8_1 block.
// D uses the fusion pattern in every directed set.
// ---------------------------------------------------------------------------
struct SparseW { int row, blk; uint16_t d; int8_t sc0, sc1; int n; int k[3]; int q[3]; };
struct SparseX { int blk; uint16_t d8; int n; int k[3]; int a[3]; };

constexpr uint16_t FUSION_D_BITS = 0x17da;   // 2010 / 1048576
const SparseW W_FUSION = {0, 0, FUSION_D_BITS, -66, 62, 3, {0, 1, 16}, {13, 1, 5}};
const SparseX X_FUSION = {0, 0x3c00, 3, {0, 1, 16}, {127, 27, -114}};
// vec-rne U.d = [254, 1, 3, 5, -1, -3, -5, 2.984375, 3.015625] / 128
const uint16_t VEC_RNE_U_D[9] = {0x3ff0, 0x2000, 0x2600, 0x2900, 0xa000,
                                 0xa600, 0xa900, 0x25f8, 0x2608};

std::vector<SparseW> sparse_weights(int data, int salt) {
    std::vector<SparseW> w;
    if (salt == 2 || data == DATA_FUSION) { w.push_back(W_FUSION); return w; }
    switch (data) {
        case DATA_VEC_RNE:
            for (int r = 0; r < 9; ++r)
                w.push_back({r, 0, salt == 0 ? (uint16_t)0x5800 : VEC_RNE_U_D[r], 1, 0, 1, {0}, {1}});
            break;
        case DATA_VEC_INNER:
            if (salt == 0) w.push_back({0, 0, 0x2b0a, 1, 0, 2, {0, 1}, {17, 1}});
            else w.push_back(W_FUSION);
            break;
        case DATA_VEC_OUTER:
            if (salt == 0) {
                w.push_back({0, 0, 0x3bd9, 1, 0, 2, {0, 1}, {14, 1}});
            } else {
                w.push_back({0, 0, 0x6c00, 1, 0, 1, {0}, {-1}});   // d = 4096
                w.push_back({0, 4, 0x3c01, 1, 0, 1, {0}, {31}});   // d = 1025/1024
            }
            break;
        default: std::abort();
    }
    return w;
}

std::vector<SparseX> sparse_gu_x(int data) {
    switch (data) {
        case DATA_FUSION: case DATA_VEC_INNER: return {X_FUSION};
        case DATA_VEC_RNE: return {{0, 0x3c00, 1, {0}, {1}}};
        case DATA_VEC_OUTER: return {{0, 0x3c00, 2, {0, 1}, {1, 127}},
                                     {32, 0x3c01, 1, {0}, {127}}};  // d8 = 1025/1024
        default: std::abort();
    }
}

// Expected grouped-PF GU output (canonical blocks 0..7 of one assignment) for
// the vec-* sets: block 0 below, blocks 1..7 all 36 bytes zero.
struct VecExpect { int nq; int8_t qs[9]; uint16_t ds0, ds1; uint32_t g_row0, u_row0; bool has_gu; };
bool vec_expect(int data, VecExpect& e) {
    switch (data) {
        case DATA_VEC_RNE:
            e = {9, {127, 0, 2, 2, 0, -2, -2, 1, 2}, 0x4000, 0x5c10, 0, 0, false}; return true;
        case DATA_VEC_INNER:  // G = 120.2139892578125, U = low-half fusion
            e = {1, {-127}, 0x5c20, 0xf818, 0x42f06d90u, 0xc38c0458u, true}; return true;
        case DATA_VEC_OUTER:
            e = {1, {-127}, 0x5922, 0xf518, 0, 0xc3174e8au, true}; return true;
        default: return false;
    }
}

struct FusionExpect { float low, high, unfused; };
FusionExpect fusion_expect() {
    const float d = 2010.0f / 1048576.0f;
    if (h2f_bits(FUSION_D_BITS) != d) std::abort();
    const int s0 = 13 * 127 + 1 * 27, s1 = 5 * -114;
    if (s0 != 1678 || s1 != -570) std::abort();
    const float sc0 = d * -66.0f, sc1 = d * 62.0f;
    const float p0 = sc0 * (float)s0, p1 = sc1 * (float)s1;
    FusionExpect e;
    e.low = std::fma(sc0, (float)s0, p1);
    e.high = std::fma(sc1, (float)s1, p0);
    e.unfused = p0 + p1;
    return e;
}

uint32_t rng_state = 1;
uint32_t next_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

// salt (0 = gate, 1 = up, 2 = down) shifts the deterministic edge templates
// so G, U and D differ even in the edge set (a G/U mix-up must be visible).
void fill_matrix(uint8_t* mat, int N, int K, uint32_t seed, int data, int salt) {
    rng_state = seed;
    const bool edge = data == DATA_EDGE;
    const size_t rb = q6_K_stile_row_bytes(K);
    if (is_directed(data)) {
        for (int r = 0; r < N; ++r) {
            block_q6_K_wire* row = reinterpret_cast<block_q6_K_wire*>(mat + (size_t)r * rb);
            for (int b = 0; b < (K >> 8); ++b) {
                row[b].d = 0;
                for (int i = 0; i < 16; ++i) row[b].scales[i] = 0;
                for (int k = 0; k < 256; ++k) q6k_wire_set_code(row[b], k, 32);
            }
        }
        for (const SparseW& w : sparse_weights(data, salt)) {
            block_q6_K_wire& blk = reinterpret_cast<block_q6_K_wire*>(mat + (size_t)w.row * rb)[w.blk];
            blk.d = w.d;
            blk.scales[0] = w.sc0;
            blk.scales[1] = w.sc1;
            for (int i = 0; i < w.n; ++i) q6k_wire_set_code(blk, w.k[i], w.q[i] + 32);
        }
        return;
    }
    const uint16_t scales[] = {
        0x0000, 0x8000, 0x0001, 0x0002, 0x03ff, 0x0400,
        0x3555, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x4000
    };
    const int8_t sc_edge[] = {0, -128, 127, -1, 1, 64, -64, 33};
    for (int r = 0; r < N; ++r) {
        block_q6_K_wire* row = reinterpret_cast<block_q6_K_wire*>(mat + (size_t)r * rb);
        for (int b = 0; b < (K >> 8); ++b) {
            block_q6_K_wire& blk = row[b];
            // random: d in [2^-9, 2^-5) (stress); finite: d in [2^-14, 2^-10).
            blk.d = edge ? scales[(r * 5 + b * 7 + 5 * salt) % 12]
                         : (uint16_t)((data == DATA_FINITE ? 0x0400u : 0x1800u) + next_u32() % 0x1000u);
            for (int i = 0; i < 16; ++i)
                blk.scales[i] = edge ? sc_edge[(r + 3 * b + i + 3 * salt) % 8] : (int8_t)next_u32();
            for (int k = 0; k < 256; ++k) {
                int code;
                if (!edge) code = (int)(next_u32() & 63u);
                else {
                    switch ((r + 3 * b + k + salt) % 6) {
                        case 0: code = 0; break;   // q = -32
                        case 1: code = 63; break;  // q = +31
                        case 2: code = 32; break;  // q = 0
                        case 3: code = 31; break;  // q = -1
                        case 4: code = 33; break;  // q = +1
                        default: code = (k * 17 + r + 23 * salt) & 63; break;
                    }
                }
                q6k_wire_set_code(blk, k, code);
            }
        }
    }
}

// Random Q5_K matrix with finite FP16 d/dmin (for the mixed Q5_K GU ->
// Q6_K DN handoff check). Any byte pattern is a valid Q5_K block.
void fill_matrix_q5_K(uint8_t* mat, int N, int K, uint32_t seed) {
    rng_state = seed;
    const size_t nblk = (size_t)N * (K >> 8);
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = mat + b * sizeof(block_q5_K);
        const uint16_t d = (uint16_t)(0x0400u + next_u32() % 0x1000u);
        const uint16_t dmin = (uint16_t)(0x0400u + next_u32() % 0x1000u);
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &dmin, 2);
        for (size_t i = 4; i < sizeof(block_q5_K); ++i) p[i] = (uint8_t)next_u32();
    }
}

void set_ds(block_q8_1& b, uint16_t d0, uint16_t d1) {
    const uint16_t ds[2] = {d0, d1};
    std::memcpy(static_cast<void*>(&b.ds), ds, sizeof(ds));
}
int qs_sum(const block_q8_1& b) { int s = 0; for (int q = 0; q < 32; ++q) s += b.qs[q]; return s; }

// blocks_per_pos: 64 for GU token rows, 16 for DN sorted positions.
// gu: GU activations (vec-* sets have GU-specific X); DN always uses the
// fusion X in directed sets.
void fill_activations(std::vector<block_q8_1>& x, uint32_t seed, int data,
                      size_t blocks_per_pos, bool gu) {
    rng_state = seed;
    const bool edge = data == DATA_EDGE;
    if (is_directed(data)) {
        const std::vector<SparseX> sx = gu ? sparse_gu_x(data) : std::vector<SparseX>{X_FUSION};
        for (size_t i = 0; i < x.size(); ++i) {
            std::memset(x[i].qs, 0, sizeof(x[i].qs));
            set_ds(x[i], 0, 0);
            for (const SparseX& s : sx) {
                if ((int)(i % blocks_per_pos) != s.blk) continue;
                for (int j = 0; j < s.n; ++j) x[i].qs[s.k[j]] = (int8_t)s.a[j];
                set_ds(x[i], s.d8, f2h_bits(h2f_bits(s.d8) * (float)qs_sum(x[i])));
            }
        }
        return;
    }
    const uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x3c00, 0x4000, 0x4800, 0xbc00};
    for (size_t i = 0; i < x.size(); ++i) {
        bool zero = edge && (i % 19 == 0);
        for (int q = 0; q < 32; ++q) {
            if (zero) x[i].qs[q] = 0;
            else if (!edge) x[i].qs[q] = (int8_t)next_u32();
            else {
                switch ((i + q) % 5) {
                    case 0: x[i].qs[q] = -128; break;
                    case 1: x[i].qs[q] = 127; break;
                    case 2: x[i].qs[q] = 0; break;
                    default: x[i].qs[q] = (int8_t)(q * 29 + i * 7); break;
                }
            }
        }
        // random: d8 in [2^-3, 2); finite: d8 in [2^-12, 2^-8), with the
        // real ds.y = d8 * sum(qs) (Q5_K GU reads it); random/edge keep
        // ds.y = ds.x as a stress pattern.
        const uint16_t d0 = zero ? 0 : (edge ? scales[(i * 3) % 7]
                                : (uint16_t)((data == DATA_FINITE ? 0x0c00u : 0x3000u) + next_u32() % 0x1000u));
        const uint16_t d1 = data == DATA_FINITE ? f2h_bits(h2f_bits(d0) * (float)qs_sum(x[i])) : d0;
        set_ds(x[i], d0, d1);
    }
}

// Independent stile decoder used for the full-blob round-trip check. It
// follows the documented lane mapping in moe_q6k_stile.hpp directly instead
// of calling the header's inverse.
void decode_stile(const uint8_t* stile, uint8_t* raw, int N, int K) {
    const size_t rb = q6_K_stile_row_bytes(K);
    const int n_kbx = K >> 8;
    for (int rt = 0; rt < (N >> 4); ++rt) {
        const size_t band_bytes = (size_t)16 * rb;
        const uint8_t* band = stile + (size_t)rt * band_bytes;
        uint8_t* raw_band = raw + (size_t)rt * band_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            const s8tc_stile_q6_K& st =
                *reinterpret_cast<const s8tc_stile_q6_K*>(band + (size_t)kbx * sizeof(st));
            for (int r = 0; r < 16; ++r) {
                block_q6_K_wire* b =
                    reinterpret_cast<block_q6_K_wire*>(raw_band + (size_t)r * rb) + kbx;
                std::memcpy(b->scales, st.sc[r], 16);
                b->d = st.d[r];
            }
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int gid = lane >> 2, gth = lane & 3;
                    for (int f = 0; f < 4; ++f) {
                        const int r = gid + ((f & 1) ? 8 : 0);
                        block_q6_K_wire* b =
                            reinterpret_cast<block_q6_K_wire*>(raw_band + (size_t)r * rb) + kbx;
                        for (int byte = 0; byte < 4; ++byte) {
                            const int j = ((f >> 1) ? 16 : 0) + 4 * gth + byte;
                            const uint32_t qlw = st.ql[sub8][lane][f & 1];
                            const int lo = (int)((qlw >> (8 * byte + ((f >> 1) ? 4 : 0))) & 15u);
                            const int hi = (int)(((st.qh[sub8][lane] >> (8 * byte + 2 * f)) & 3u) ^ 2u);
                            q6k_wire_set_code(*b, sub8 * 32 + j, lo | (hi << 4));
                        }
                    }
                }
            }
        }
    }
}

// Scalar logical-K decode for the independent arithmetic oracle. STILE=false
// reads a raw Q6_K block in GGML order; STILE=true reverses the documented
// stile lane mapping element by element. Both form the same eight packed
// (q-32) words, the same two DP4A chains and the dot256_sub8_q6_K FP32
// expression.
template<bool STILE>
__device__ __forceinline__ void oracle_term_strided(
    const uint8_t* __restrict__ base, int row, size_t row_bytes,
    int n_kbx, int kbx, int sub8, const block_q8_1* __restrict__ x, float& acc
) {
    int v[8];
    float d6;
    int scl0, scl1;
    if constexpr (STILE) {
        const int st_idx = (row >> 4) * n_kbx + kbx;
        const s8tc_stile_q6_K* st = reinterpret_cast<const s8tc_stile_q6_K*>(base) + st_idx;
        const int ri = row & 15, gid = ri & 7, hrow = ri >> 3;
        d6 = __half2float(reinterpret_cast<const half*>(st->d)[ri]);
        scl0 = st->sc[ri][2 * sub8 + 0];
        scl1 = st->sc[ri][2 * sub8 + 1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t w = 0;
            for (int byte = 0; byte < 4; ++byte) {
                const int j = 4 * i + byte;           // 0..31 inside sub8
                const int half_k = j >> 4, jj = j & 15;
                const int gth = jj >> 2, bb = jj & 3;
                const int lane = gid * 4 + gth;
                const int f = half_k * 2 + hrow;
                const uint32_t qlw = st->ql[sub8][lane][f & 1];
                const int lo = (int)((qlw >> (8 * bb + (half_k ? 4 : 0))) & 15u);
                const int hi = (int)(((st->qh[sub8][lane] >> (8 * bb + 2 * f)) & 3u) ^ 2u);
                const int q = (lo | (hi << 4)) - 32;
                w |= (uint32_t)(uint8_t)(int8_t)q << (8 * byte);
            }
            v[i] = (int)w;
        }
    } else {
        const block_q6_K_wire* b =
            reinterpret_cast<const block_q6_K_wire*>(base + (size_t)row * row_bytes) + kbx;
        d6 = __half2float(reinterpret_cast<const half*>(&b->d)[0]);
        scl0 = b->scales[2 * sub8 + 0];
        scl1 = b->scales[2 * sub8 + 1];
        const int g = sub8, ip = g >> 2, qg = g & 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t w = 0;
            for (int byte = 0; byte < 4; ++byte) {
                const int j = 4 * i + byte;
                const int lo = (b->ql[64 * ip + 32 * (qg & 1) + j] >> ((qg >= 2) ? 4 : 0)) & 15;
                const int hi = (b->qh[32 * ip + j] >> (2 * qg)) & 3;
                const int q = (lo | (hi << 4)) - 32;
                w |= (uint32_t)(uint8_t)(int8_t)q << (8 * byte);
            }
            v[i] = (int)w;
        }
    }
    const float sc0 = d6 * (float)scl0;
    const float sc1 = d6 * (float)scl1;
    int s0 = 0, s1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s0 = __dp4a(v[i],     get_int_b4(x->qs, i),     s0);
        s1 = __dp4a(v[i + 4], get_int_b4(x->qs, i + 4), s1);
    }
    const float d8 = __low2float(x->ds);
    acc += d8 * (sc0 * (float)s0 + sc1 * (float)s1);
}

template<bool STILE>
__global__ void __launch_bounds__(256) k_gu_oracle(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ sorted_exp,
    const int* __restrict__ sorted_tok, const int* __restrict__ sorted_slot,
    const block_q8_1* __restrict__ x_q8, block_q8_1* __restrict__ canon_out,
    size_t up_off, int raw_t1_epilogue,
    float* __restrict__ glo, float* __restrict__ ghi,
    float* __restrict__ ulo, float* __restrict__ uhi,
    float* __restrict__ dg, float* __restrict__ du, float* __restrict__ dv
) {
    const int pos = blockIdx.x, blk = blockIdx.y;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb0 = lane >> 3, sub8 = lane & 7;
    const int tok = sorted_tok[pos], slot = sorted_slot[pos];
    const block_q8_1* x = x_q8 + (size_t)tok * 64;
    const uint8_t* base_g = exp_ptrs[sorted_exp[pos]];
    const uint8_t* base_u = base_g + up_off;
    __shared__ float s_act[32];

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        const int row = blk * 32 + r;
        float ag = 0.0f, au = 0.0f;
        float aglo = 0.0f, aghi = 0.0f, aulo = 0.0f, auhi = 0.0f;
        oracle_term_strided<STILE>(base_g, row, GU_RB, 8, sb0, sub8, x + sb0 * 8 + sub8, ag);
        oracle_term_strided<STILE>(base_u, row, GU_RB, 8, sb0, sub8, x + sb0 * 8 + sub8, au);
        oracle_term_strided<STILE>(base_g, row, GU_RB, 8, sb0 + 4, sub8, x + (sb0 + 4) * 8 + sub8, ag);
        oracle_term_strided<STILE>(base_u, row, GU_RB, 8, sb0 + 4, sub8, x + (sb0 + 4) * 8 + sub8, au);
        oracle_term_strided<STILE>(base_g, row, GU_RB, 8, sb0, sub8, x + sb0 * 8 + sub8, aglo);
        oracle_term_strided<STILE>(base_g, row, GU_RB, 8, sb0 + 4, sub8, x + (sb0 + 4) * 8 + sub8, aghi);
        oracle_term_strided<STILE>(base_u, row, GU_RB, 8, sb0, sub8, x + sb0 * 8 + sub8, aulo);
        oracle_term_strided<STILE>(base_u, row, GU_RB, 8, sb0 + 4, sub8, x + (sb0 + 4) * 8 + sub8, auhi);
        const size_t li = ((size_t)pos * 256 + row) * 32 + lane;
        glo[li] = aglo; ghi[li] = aghi; ulo[li] = aulo; uhi[li] = auhi;
        const float g = warp_reduce_sum(ag), u = warp_reduce_sum(au);
        if (lane == 0) {
            const size_t di = ((size_t)tok * 8 + slot) * 256 + row;
            dg[di] = g; du[di] = u;
            const float sg = raw_t1_epilogue ? silu_f32(g) : silu_bitexact_f32(g);
            const float v = __bfloat162float(__float2bfloat16(sg * u));
            dv[di] = v;
            s_act[r] = v;
        }
    }
    __syncthreads();
    if (wid == 0) {
        const float v = s_act[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax * (1.0f / 127.0f);
        int q = raw_t1_epilogue
            ? ((amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0)
            : ((amax > 0.0f) ? __float2int_rn(v * __fdiv_rn(127.0f, amax)) : 0);
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = canon_out + ((size_t)tok * 8 + slot) * 8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

template<bool STILE>
__global__ void __launch_bounds__(128) k_dn_oracle(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ sorted_exp,
    const int* __restrict__ sorted_tok, const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w, const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ part8, size_t dn_off
) {
    const int pos = blockIdx.x;
    const int local_row = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const int row = blockIdx.y * 8 + local_row;
    const int sub8 = lane & 7, kbx = lane >> 3;
    const int tok = sorted_tok[pos], slot = sorted_slot[pos];
    const uint8_t* base = exp_ptrs[sorted_exp[pos]] + dn_off;
    const block_q8_1* x = inter_q8 + (size_t)pos * 16 + kbx * 8 + sub8;
    float acc = 0.0f;
    oracle_term_strided<STILE>(base, row, DN_RB, 2, kbx, sub8, x, acc);
    float s = acc;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) {
        const size_t out = ((size_t)tok * 8 + slot) * HIDDEN_SIZE + row;
        part8[out] = s * topk_w[(size_t)tok * 8 + slot];
    }
}

long long byte_mismatches(const std::vector<block_q8_1>& a, const std::vector<block_q8_1>& b) {
    if (a.size() != b.size()) return -1;
    const uint8_t* pa = reinterpret_cast<const uint8_t*>(a.data());
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(b.data());
    long long n = 0;
    for (size_t i = 0; i < a.size() * sizeof(block_q8_1); ++i) n += pa[i] != pb[i];
    return n;
}

long long float_mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return -1;
    long long n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += sm75_test::copy_bits<uint32_t>(a[i]) != sm75_test::copy_bits<uint32_t>(b[i]);
    }
    return n;
}

// Write-mask check from two runs with different output sentinels (sa, sb).
// Units marked written must be fully overwritten (identical bytes in both
// runs, so no byte kept either sentinel); every other unit must keep its
// sentinel in both runs. A single shared sentinel cannot see a partially
// skipped write when both sides skip the same bytes.
template<class T>
long long mask_mismatches(const std::vector<T>& run_a, const std::vector<T>& run_b,
                          const std::vector<char>& written, uint8_t sa, uint8_t sb) {
    if (run_a.size() != written.size() || run_b.size() != written.size()) return -1;
    const uint8_t* pa = reinterpret_cast<const uint8_t*>(run_a.data());
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(run_b.data());
    long long bad = 0;
    for (size_t u = 0; u < written.size(); ++u) {
        bool unit_ok = true;
        for (size_t i = u * sizeof(T); i < (u + 1) * sizeof(T); ++i) {
            if (written[u]) unit_ok &= pa[i] == pb[i];
            else unit_ok &= pa[i] == sa && pb[i] == sb;
        }
        bad += !unit_ok;
    }
    return bad;
}

struct ExpertSet {
    // Device copies of raw and stile blobs plus a [256] or [experts] pointer
    // table for each layout.
    DeviceArray<uint8_t> raw_dev, stile_dev;
    DeviceArray<const uint8_t*> raw_exps, stile_exps;
    ExpertSet(const AlignedBuffer& raw, const AlignedBuffer& stile, size_t blobs,
              const std::vector<int>& ptr_blob)  // ptr index -> blob index
        : raw_dev(blobs * BLOB_BYTES), stile_dev(blobs * BLOB_BYTES),
          raw_exps(ptr_blob.size()), stile_exps(ptr_blob.size()) {
        raw_dev.from_host(raw.ptr); stile_dev.from_host(stile.ptr);
        std::vector<const uint8_t*> rp(ptr_blob.size()), sp(ptr_blob.size());
        for (size_t i = 0; i < ptr_blob.size(); ++i) {
            rp[i] = raw_dev.ptr + (size_t)ptr_blob[i] * BLOB_BYTES;
            sp[i] = stile_dev.ptr + (size_t)ptr_blob[i] * BLOB_BYTES;
        }
        raw_exps.from_host(rp); stile_exps.from_host(sp);
    }
};

// Fill and repack `experts` blobs (G, U and D, all Q6_K) and check the
// byte-exact stile round trip. The raw set feeds the raw kernels and the
// raw-layout oracles; the stile set feeds the stile kernels and the
// stile-layout oracles. Returns false if the repack or round trip fails.
bool build_blobs(AlignedBuffer& raw, AlignedBuffer& stile, int experts, int count, int data,
                 uint32_t seed_base, const char* kind) {
    AlignedBuffer decoded((size_t)experts * BLOB_BYTES);
    const uint32_t seed_off = 100u * (uint32_t)data + seed_base;
    for (int e = 0; e < experts; ++e) {
        uint8_t* dst = raw.ptr + (size_t)e * BLOB_BYTES;
        fill_matrix(dst, GU_N, GU_K, 1000 + 17 * e + count + seed_off, data, 0);
        fill_matrix(dst + UP_OFF, GU_N, GU_K, 2000 + 17 * e + count + seed_off, data, 1);
        fill_matrix(dst + DN_OFF, DN_N, DN_K, 3000 + 17 * e + count + seed_off, data, 2);
    }
    std::memcpy(stile.ptr, raw.ptr, (size_t)experts * BLOB_BYTES);
    std::memset(decoded.ptr, 0, (size_t)experts * BLOB_BYTES);
    for (int e = 0; e < experts; ++e) {
        uint8_t* dst = stile.ptr + (size_t)e * BLOB_BYTES;
        uint8_t* dec = decoded.ptr + (size_t)e * BLOB_BYTES;
        if (!repack_q6_K_matrix_to_stile_host(dst, GU_N, GU_K) ||
            !repack_q6_K_matrix_to_stile_host(dst + UP_OFF, GU_N, GU_K) ||
            !repack_q6_K_matrix_to_stile_host(dst + DN_OFF, DN_N, DN_K)) {
            std::fprintf(stderr, "FAIL repack rejected count=%d weights=%s expert=%d\n", count, kind, e);
            return false;
        }
        decode_stile(dst, dec, GU_N, GU_K);
        decode_stile(dst + UP_OFF, dec + UP_OFF, GU_N, GU_K);
        decode_stile(dst + DN_OFF, dec + DN_OFF, DN_N, DN_K);
    }
    const long long bad = std::memcmp(raw.ptr, decoded.ptr, (size_t)experts * BLOB_BYTES) == 0 ? 0 : 1;
    std::printf("STAGE repack_roundtrip mismatches=%lld\n", bad);
    return bad == 0;
}

bool run_count(int count, int data, bool t1_fixture = false, bool instrument = false,
               bool single_expert = false) {
    using namespace q4iq_layout;
    const char* kind = data_name(data);
    const uint32_t seed_off = 100u * (uint32_t)data;
    if (t1_fixture && count != 8) std::abort();
    std::printf("CASE count=%d weights=%s mode=%s instrumentation=%s\n", count, kind,
                t1_fixture ? "B1-eight-slots" : "grouped", instrument ? "debug" : "production");
    bool ok = true;
    // Multi-expert fixtures split count over three experts (count=7 -> 3/2/2),
    // so the per-expert chunk tails m=1..8 are exercised by the single-expert
    // fixtures, where m = count % 8 (or 8) is the real per-expert tail. The
    // B=1 fixture routes its eight slots to eight different experts in a
    // permuted order, so sorted position != slot (sorted_slot =
    // [1,3,5,7,2,6,0,4]) and a canonical/sorted mix-up changes addresses.
    const int experts = t1_fixture ? 8 : (single_expert ? 1 : std::min(3, count));
    const size_t blob_bytes = (size_t)experts * BLOB_BYTES;
    std::printf("CASE experts=%d sorted=grouped-by-expert\n", experts);
    AlignedBuffer raw(blob_bytes), stile(blob_bytes);
    if (!build_blobs(raw, stile, experts, count, data, 0, kind)) return false;
    std::vector<int> ident(experts);
    for (int e = 0; e < experts; ++e) ident[e] = e;
    ExpertSet set(raw, stile, experts, ident);
    const uint8_t* const* raw_exps_ptr = set.raw_exps.ptr;
    const uint8_t* const* stile_exps_ptr = set.stile_exps.ptr;

    // Canonical position p belongs to expert p%experts. Sorted positions are
    // permuted into expert-major order, as k_moe_group_tokens produces.
    std::vector<int> exp_h(count), order;
    order.reserve(count);
    constexpr int t1_ids[8] = {6, 0, 4, 1, 7, 2, 5, 3};
    for (int p = 0; p < count; ++p) exp_h[p] = t1_fixture ? t1_ids[p] : p % experts;
    for (int e = 0; e < experts; ++e)
        for (int p = 0; p < count; ++p) if (exp_h[p] == e) order.push_back(p);
    std::vector<int> active_h(256, 0), nact_h(1, experts), offsets_h(257, 0);
    std::vector<int> tok_h(count), slot_h(count, 0), exp_sorted_h(count), topk_h(8, 0);
    std::vector<float> topkw_h((size_t)count * 8, 0.0f);
    for (int e = 0; e < experts; ++e) active_h[e] = e;
    for (int e = 0; e < 256; ++e) {
        const int cnt = e < experts ? (int)std::count(exp_h.begin(), exp_h.end(), e) : 0;
        offsets_h[e + 1] = offsets_h[e] + cnt;
    }
    for (int pos = 0; pos < count; ++pos) {
        const int p = order[pos];
        tok_h[pos] = t1_fixture ? 0 : p;
        slot_h[pos] = t1_fixture ? p : 0;
        exp_sorted_h[pos] = exp_h[p];
        topkw_h[t1_fixture ? (size_t)p : (size_t)p * 8] =
            0.01f * (float)(1 + p % 5);
        if (t1_fixture) topk_h[p] = exp_h[p];
    }
    if (t1_fixture) {
        const int want_slot[8] = {1, 3, 5, 7, 2, 6, 0, 4};
        for (int pos = 0; pos < count; ++pos) if (slot_h[pos] != want_slot[pos]) std::abort();
    }
    DeviceArray<int> active(256), nact(1), offsets(257), sorted_exp(count),
        sorted_tok(count), sorted_slot(count), topk_ids(8);
    active.from_host(active_h); nact.from_host(nact_h); offsets.from_host(offsets_h);
    sorted_exp.from_host(exp_sorted_h); sorted_tok.from_host(tok_h);
    sorted_slot.from_host(slot_h); topk_ids.from_host(topk_h);
    DeviceArray<float> topkw((size_t)count * 8); topkw.from_host(topkw_h);

    // DN activations use the engine's allocation formula for d_moe_inter_q8
    // (logical count positions + tail pad; pad positions zeroed like the
    // engine's cudaMemset). The engine-size cases below test the production
    // size itself with an exact allocation.
    const size_t dn_alloc_pos = moe_inter_q8_alloc_positions((size_t)count);
    std::vector<block_q8_1> gux_h((size_t)count * 64), dnx_h(dn_alloc_pos * 16);
    fill_activations(gux_h, 4000 + count + seed_off, data, 64, true);
    fill_activations(dnx_h, 5000 + count + seed_off, data, 16, false);
    std::memset(static_cast<void*>(dnx_h.data() + (size_t)count * 16), 0,
                (dn_alloc_pos - count) * 16 * sizeof(block_q8_1));
    // Finite set: the last canonical token gets all-zero activations, so its
    // G/U rows are exactly zero and the Q8_1 quantizer takes the amax == 0
    // branch (all 36 bytes of every block must be zero).
    const int zero_tok = (data == DATA_FINITE && !t1_fixture && count >= 2) ? count - 1 : -1;
    if (zero_tok >= 0) {
        for (int b = 0; b < 64; ++b) {
            block_q8_1& blk = gux_h[(size_t)zero_tok * 64 + b];
            std::memset(blk.qs, 0, sizeof(blk.qs));
            set_ds(blk, 0, 0);
        }
    }
    DeviceArray<block_q8_1> gux(gux_h.size()), dnx(dnx_h.size()), dnx_t1(dnx_h.size());
    gux.from_host(gux_h); dnx.from_host(dnx_h);
    if (t1_fixture) {
        // Grouped DN reads sorted-position activations; raw T1 reads canonical
        // slot activations. Supply the same logical values in both layouts.
        std::vector<block_q8_1> t1_h(dnx_h.size());
        for (int pos = 0; pos < count; ++pos) {
            const int p = order[pos];
            std::copy_n(dnx_h.data() + (size_t)pos * 16, 16,
                        t1_h.data() + (size_t)p * 16);
        }
        dnx_t1.from_host(t1_h);
    }

    // Canonical GU output [B][8 slots][8 blocks]; B = 1 for the T1 fixture.
    const size_t canon_n = (t1_fixture ? (size_t)1 : (size_t)count) * 64;
    DeviceArray<block_q8_1> raw_canon(canon_n), stile_canon(canon_n);
    DeviceArray<block_q8_1> raw_oracle_canon(canon_n), stile_oracle_canon(canon_n);
    // Debug outputs use canonical (tok,slot) addressing, just like canon_out.
    // Grouped fixtures use slot zero, so their canonical stride is eight times
    // the sorted-position count. Initialize every buffer to make untouched
    // canonical entries identical instead of comparing uninitialized memory.
    const size_t debug_n = (size_t)count * 8 * 256, lane_n = (size_t)count * 256 * 32;
    DeviceArray<float> prod_g(debug_n), prod_u(debug_n), prod_v(debug_n);
    DeviceArray<float> raw_prod_g(debug_n), raw_prod_u(debug_n), raw_prod_v(debug_n);
    DeviceArray<float> raw_g(debug_n), raw_u(debug_n), raw_v(debug_n);
    DeviceArray<float> stile_g(debug_n), stile_u(debug_n), stile_v(debug_n);
    DeviceArray<float> raw_glo(lane_n), raw_ghi(lane_n), raw_ulo(lane_n), raw_uhi(lane_n);
    DeviceArray<float> stile_glo(lane_n), stile_ghi(lane_n), stile_ulo(lane_n), stile_uhi(lane_n);
    for (DeviceArray<float>* a : {&prod_g, &prod_u, &prod_v,
             &raw_prod_g, &raw_prod_u, &raw_prod_v,
             &raw_g, &raw_u, &raw_v, &stile_g, &stile_u, &stile_v,
             &raw_glo, &raw_ghi, &raw_ulo, &raw_uhi,
             &stile_glo, &stile_ghi, &stile_ulo, &stile_uhi}) {
        a->set_bytes(0xa5);
    }

    auto check_floats = [&](const char* stage, DeviceArray<float>& a, DeviceArray<float>& b) {
        long long n = float_mismatches(a.to_host(), b.to_host());
        std::printf("STAGE %s mismatches=%lld\n", stage, n);
        ok &= n == 0;
    };
    auto check_blocks = [&](const char* stage, DeviceArray<block_q8_1>& a, DeviceArray<block_q8_1>& b) {
        long long n = byte_mismatches(a.to_host(), b.to_host());
        std::printf("STAGE %s mismatches=%lld\n", stage, n);
        ok &= n == 0;
    };

    // Raw and stile production GU launches on an arbitrary weight set.
    auto launch_gu_production = [&](const uint8_t* const* rexps, const uint8_t* const* sexps,
                                    bool t1_mode, bool dbg,
                                    block_q8_1* rcanon, block_q8_1* scanon) {
        if (t1_mode) {
            if (dbg) {
                k_tp2_moe_gu_silu_q8_t1<GGML_TYPE_Q6_K, true><<<dim3(8, 8), 256>>>
                    (rexps, topk_ids.ptr, gux.ptr, rcanon, GU_RB, UP_OFF,
                     raw_prod_g.ptr, raw_prod_u.ptr, raw_prod_v.ptr);
            } else {
                k_tp2_moe_gu_silu_q8_t1<GGML_TYPE_Q6_K, false><<<dim3(8, 8), 256>>>
                    (rexps, topk_ids.ptr, gux.ptr, rcanon, GU_RB, UP_OFF,
                     nullptr, nullptr, nullptr);
            }
        } else {
            if (dbg) {
                k_tp2_moe_gu_silu_q8_pf<GGML_TYPE_Q6_K, true><<<dim3(experts, 8), 256>>>
                    (rexps, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                     gux.ptr, rcanon, GU_RB, UP_OFF,
                     raw_prod_g.ptr, raw_prod_u.ptr, raw_prod_v.ptr);
            } else {
                k_tp2_moe_gu_silu_q8_pf<GGML_TYPE_Q6_K, false><<<dim3(experts, 8), 256>>>
                    (rexps, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                     gux.ptr, rcanon, GU_RB, UP_OFF,
                     nullptr, nullptr, nullptr);
            }
        }
        if (dbg) {
            k_tp2_moe_gu_silu_s8tc_stile<GGML_TYPE_Q6_K, 36, true><<<3, 256>>>
                (sexps, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                 gux.ptr, scanon, UP_OFF, t1_mode ? 1 : 0,
                 prod_g.ptr, prod_u.ptr, prod_v.ptr);
        } else {
            k_tp2_moe_gu_silu_s8tc_stile<GGML_TYPE_Q6_K, 36, false><<<3, 256>>>
                (sexps, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                 gux.ptr, scanon, UP_OFF, t1_mode ? 1 : 0,
                 nullptr, nullptr, nullptr);
        }
    };

    // Canonical blocks this fixture's GU must write.
    std::vector<char> gu_written(canon_n, 0);
    for (int pos = 0; pos < count; ++pos) {
        const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
        for (int blk = 0; blk < 8; ++blk) gu_written[assign * 8 + blk] = 1;
    }

    // Q8_1 scale sanity on the canonical blocks this fixture writes. An
    // untouched 0xa5a5 sentinel is a finite negative half, so this check is
    // always paired with the two-sentinel write mask. Finite set: both ds
    // halves finite and d > 0 (ds.y = d*sum(q) may legitimately be 0); the
    // all-zero token must produce 36 zero bytes per block. Other sets only
    // report the counts (random saturates to Inf by design).
    auto check_ds = [&](const char* stage, const std::vector<block_q8_1>& canon_h, bool require) {
        if (canon_h.size() != canon_n) { ok = false; return; }
        long long nonfinite = 0, nonpos_d = 0, bad_zero_tok = 0, written = 0;
        for (int pos = 0; pos < count; ++pos) {
            const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
            for (int blk = 0; blk < 8; ++blk) {
                const block_q8_1& b = canon_h[assign * 8 + blk];
                uint16_t ds[2];
                std::memcpy(ds, &b.ds, sizeof(ds));
                ++written;
                nonfinite += !half_bits_finite(ds[0]) || !half_bits_finite(ds[1]);
                if (tok_h[pos] == zero_tok) {
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&b);
                    bool all_zero = true;
                    for (size_t i = 0; i < sizeof(block_q8_1); ++i) all_zero &= bytes[i] == 0;
                    bad_zero_tok += !all_zero;
                } else {
                    nonpos_d += !half_bits_positive(ds[0]);
                }
            }
        }
        std::printf("STAGE %s.ds blocks=%lld nonfinite=%lld d-not-positive=%lld zero-token-bad=%lld\n",
                    stage, written, nonfinite, nonpos_d, bad_zero_tok);
        if (require && data == DATA_FINITE) ok &= nonfinite == 0 && nonpos_d == 0 && bad_zero_tok == 0;
    };
    // Two GU halves must differ on at least one written block (unwritten
    // canonical entries hold run-specific sentinels and are ignored).
    auto written_blocks_differ = [&](const std::vector<block_q8_1>& a, const std::vector<block_q8_1>& b) {
        if (a.size() != canon_n || b.size() != canon_n) std::abort();
        for (size_t i = 0; i < canon_n; ++i)
            if (gu_written[i] && std::memcmp(&a[i], &b[i], sizeof(block_q8_1)) != 0) return true;
        return false;
    };
    // Production GU on any weight set, run with sentinels 0xa5 and 0x5a:
    // raw-vs-stile bitwise, write mask for both outputs, and ds sanity.
    // Returns the stile output of the second run.
    auto gu_half_two_sentinels = [&](const char* stage, const uint8_t* const* rexps,
                                     const uint8_t* const* sexps, bool t1_mode) {
        DeviceArray<block_q8_1> r(canon_n), st(canon_n);
        std::vector<block_q8_1> ra, sa;
        for (uint8_t sent : {(uint8_t)0xa5, (uint8_t)0x5a}) {
            r.set_bytes(sent); st.set_bytes(sent);
            launch_gu_production(rexps, sexps, t1_mode, false, r.ptr, st.ptr);
            Q6_CHECK(cudaGetLastError());
            Q6_CHECK(cudaDeviceSynchronize());
            const long long n = byte_mismatches(r.to_host(), st.to_host());
            std::printf("STAGE %s.q8_1.raw-production-vs-stile-production sentinel=0x%02x mismatches=%lld\n",
                        stage, sent, n);
            ok &= n == 0;
            if (sent == 0xa5) { ra = r.to_host(); sa = st.to_host(); }
        }
        const std::vector<block_q8_1> rb = r.to_host(), sb = st.to_host();
        const long long mr = mask_mismatches(ra, rb, gu_written, 0xa5, 0x5a);
        const long long ms = mask_mismatches(sa, sb, gu_written, 0xa5, 0x5a);
        std::printf("STAGE %s.q8_1.write-mask raw=%lld stile=%lld (blocks)\n", stage, mr, ms);
        ok &= mr == 0 && ms == 0;
        check_ds(stage, sb, true);
        return sb;
    };

    auto run_gu = [&](bool t1_mode, uint8_t sentinel) {
        std::printf("CASE GU count=%d weights=%s mode=%s sentinel=0x%02x\n", count, kind,
                    t1_mode ? "raw-t1" : "raw-pf", sentinel);
        raw_canon.set_bytes(sentinel); stile_canon.set_bytes(sentinel);
        raw_oracle_canon.set_bytes(sentinel); stile_oracle_canon.set_bytes(sentinel);
        launch_gu_production(raw_exps_ptr, stile_exps_ptr, t1_mode, instrument,
                             raw_canon.ptr, stile_canon.ptr);
        k_gu_oracle<false><<<dim3(count, 8), 256>>>
            (raw_exps_ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, gux.ptr, raw_oracle_canon.ptr,
             UP_OFF, t1_mode ? 1 : 0, raw_glo.ptr, raw_ghi.ptr, raw_ulo.ptr, raw_uhi.ptr,
             raw_g.ptr, raw_u.ptr, raw_v.ptr);
        k_gu_oracle<true><<<dim3(count, 8), 256>>>
            (stile_exps_ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, gux.ptr, stile_oracle_canon.ptr,
             UP_OFF, t1_mode ? 1 : 0, stile_glo.ptr, stile_ghi.ptr, stile_ulo.ptr, stile_uhi.ptr,
             stile_g.ptr, stile_u.ptr, stile_v.ptr);
        Q6_CHECK(cudaGetLastError());
        Q6_CHECK(cudaDeviceSynchronize());

        // Both production and oracle buffers start with the same sentinel.
        // Require the independent oracle to overwrite it, otherwise a common
        // no-op/launch-geometry failure could make every equality check pass.
        const std::vector<block_q8_1> raw_oracle_h = raw_oracle_canon.to_host();
        const uint8_t* raw_oracle_bytes = reinterpret_cast<const uint8_t*>(raw_oracle_h.data());
        long long non_sentinel = 0;
        for (size_t i = 0; i < raw_oracle_h.size() * sizeof(block_q8_1); ++i)
            non_sentinel += raw_oracle_bytes[i] != sentinel;
        std::printf("STAGE GU.raw-oracle.non-sentinel-bytes=%lld\n", non_sentinel);
        ok &= non_sentinel > 0;

        // The K-half terms come from the two independent oracles (raw-layout
        // decode vs stile-layout decode); production kernels are compared at
        // FP32 G/U (debug builds) and at the Q8_1 output (every build).
        check_floats("GU.khalf.g.lo.raw-oracle-vs-stile-oracle", raw_glo, stile_glo);
        check_floats("GU.khalf.g.hi.raw-oracle-vs-stile-oracle", raw_ghi, stile_ghi);
        check_floats("GU.khalf.u.lo.raw-oracle-vs-stile-oracle", raw_ulo, stile_ulo);
        check_floats("GU.khalf.u.hi.raw-oracle-vs-stile-oracle", raw_uhi, stile_uhi);
        check_floats("GU.fp32.g.raw-oracle-vs-stile-oracle", raw_g, stile_g);
        check_floats("GU.fp32.u.raw-oracle-vs-stile-oracle", raw_u, stile_u);
        check_floats("GU.bf16.raw-oracle-vs-stile-oracle", raw_v, stile_v);
        if (instrument) {
            check_floats("GU.fp32.g.raw-production-vs-raw-oracle", raw_prod_g, raw_g);
            check_floats("GU.fp32.u.raw-production-vs-raw-oracle", raw_prod_u, raw_u);
            check_floats("GU.fp32.g.stile-production-vs-stile-oracle", prod_g, stile_g);
            check_floats("GU.fp32.u.stile-production-vs-stile-oracle", prod_u, stile_u);
            check_floats("GU.fp32.g.raw-production-vs-stile-production", raw_prod_g, prod_g);
            check_floats("GU.fp32.u.raw-production-vs-stile-production", raw_prod_u, prod_u);
            check_floats("GU.bf16.raw-production-vs-raw-oracle", raw_prod_v, raw_v);
            check_floats("GU.bf16.stile-production-vs-stile-oracle", prod_v, stile_v);
            check_floats("GU.bf16.raw-production-vs-stile-production", raw_prod_v, prod_v);
        }
        check_blocks("GU.q8_1.raw-production-vs-raw-oracle", raw_canon, raw_oracle_canon);
        check_blocks("GU.q8_1.stile-production-vs-stile-oracle", stile_canon, stile_oracle_canon);
        check_blocks("GU.q8_1.raw-production-vs-stile-production", raw_canon, stile_canon);

        check_ds("GU.q8_1", raw_canon.to_host(), true);

        if (data == DATA_FUSION) {
            const FusionExpect fe = fusion_expect();
            const uint32_t want = sm75_test::copy_bits<uint32_t>(fe.low);
            long long bad = 0;
            auto check_row0 = [&](const std::vector<float>& v) {
                for (int pos = 0; pos < count; ++pos) {
                    const size_t di = ((size_t)tok_h[pos] * 8 + slot_h[pos]) * 256;
                    bad += sm75_test::copy_bits<uint32_t>(v[di]) != want;
                }
            };
            check_row0(raw_g.to_host()); check_row0(raw_u.to_host());
            check_row0(stile_g.to_host()); check_row0(stile_u.to_host());
            if (instrument) {
                check_row0(raw_prod_g.to_host()); check_row0(raw_prod_u.to_host());
                check_row0(prod_g.to_host()); check_row0(prod_u.to_host());
            }
            std::printf("STAGE GU.fusion.row0 want=0x%08x mismatches=%lld\n", want, bad);
            ok &= bad == 0;
        }

        // Known output bytes for the grouped-PF vectors, checked on the raw
        // and stile production outputs of every build (debug or not).
        VecExpect ve;
        if (!t1_mode && vec_expect(data, ve)) {
            std::vector<block_q8_1> want(canon_n);
            std::memset(static_cast<void*>(want.data()), sentinel, canon_n * sizeof(block_q8_1));
            for (int pos = 0; pos < count; ++pos) {
                const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
                for (int blk = 0; blk < 8; ++blk) {
                    block_q8_1& b = want[assign * 8 + blk];
                    std::memset(static_cast<void*>(&b), 0, sizeof(b));
                    if (blk == 0) {
                        for (int q = 0; q < ve.nq; ++q) b.qs[q] = ve.qs[q];
                        set_ds(b, ve.ds0, ve.ds1);
                    }
                }
            }
            const long long nr = byte_mismatches(raw_canon.to_host(), want);
            const long long ns = byte_mismatches(stile_canon.to_host(), want);
            std::printf("STAGE GU.vector.q8_1.raw-production-vs-constant mismatches=%lld\n", nr);
            std::printf("STAGE GU.vector.q8_1.stile-production-vs-constant mismatches=%lld\n", ns);
            ok &= nr == 0 && ns == 0;
            if (ve.has_gu) {
                long long bad = 0;
                auto check_bits = [&](const std::vector<float>& v, uint32_t w) {
                    if (!w) return;
                    for (int pos = 0; pos < count; ++pos) {
                        const size_t di = ((size_t)tok_h[pos] * 8 + slot_h[pos]) * 256;
                        bad += sm75_test::copy_bits<uint32_t>(v[di]) != w;
                    }
                };
                check_bits(raw_g.to_host(), ve.g_row0); check_bits(raw_u.to_host(), ve.u_row0);
                check_bits(stile_g.to_host(), ve.g_row0); check_bits(stile_u.to_host(), ve.u_row0);
                if (instrument) {
                    check_bits(raw_prod_g.to_host(), ve.g_row0); check_bits(raw_prod_u.to_host(), ve.u_row0);
                    check_bits(prod_g.to_host(), ve.g_row0); check_bits(prod_u.to_host(), ve.u_row0);
                }
                std::printf("STAGE GU.vector.fp32.row0-vs-constant mismatches=%lld\n", bad);
                ok &= bad == 0;
            }
        }
    };

    // Two sentinels: the second run also provides the write-mask check.
    run_gu(t1_fixture, 0xa5);
    const std::vector<block_q8_1> raw_canon_a = raw_canon.to_host(), stile_canon_a = stile_canon.to_host();
    run_gu(t1_fixture, 0x5a);
    {
        const long long nr = mask_mismatches(raw_canon_a, raw_canon.to_host(), gu_written, 0xa5, 0x5a);
        const long long ns = mask_mismatches(stile_canon_a, stile_canon.to_host(), gu_written, 0xa5, 0x5a);
        std::printf("STAGE GU.q8_1.write-mask raw=%lld stile=%lld (blocks)\n", nr, ns);
        ok &= nr == 0 && ns == 0;
    }

    // Feed the production canonical GU output through sorted merge/scatter.
    // In the B=1 fixture this is specifically the raw-T1 -> grouped-exchange
    // handoff used when raw GU is paired with newly enabled stile DN. The
    // simulated inbox contains the peer's canonical half at sequence slot 1.
    const uint64_t seq_h = 1;
    DeviceArray<uint64_t> cur_seq(1);
    cur_seq.from_host(&seq_h);
    auto make_inbox = [&](const std::vector<block_q8_1>& peer) {
        if (peer.size() * sizeof(block_q8_1) > TP2_INBOX_SLOT_BYTES) std::abort();
        std::vector<uint8_t> inbox_h(2 * TP2_INBOX_SLOT_BYTES, 0xa5);
        std::memcpy(inbox_h.data() + TP2_INBOX_SLOT_BYTES, peer.data(), peer.size() * sizeof(block_q8_1));
        return inbox_h;
    };
    {
        const std::vector<block_q8_1> local_h = raw_canon.to_host();
        std::vector<block_q8_1> peer_h(canon_n);
        uint8_t* peer_bytes = reinterpret_cast<uint8_t*>(peer_h.data());
        for (size_t i = 0; i < peer_h.size() * sizeof(block_q8_1); ++i)
            peer_bytes[i] = (uint8_t)(37 * i + 11);
        DeviceArray<uint8_t> inbox(2 * TP2_INBOX_SLOT_BYTES);
        inbox.from_host(make_inbox(peer_h));
        DeviceArray<block_q8_1> merged((size_t)count * 16);
        for (int rank = 0; rank < 2; ++rank) {
            merged.set_bytes(0x5a);
            k_tp2_gu_merge_scatter<<<count, 128>>>
                (raw_canon.ptr, inbox.ptr, cur_seq.ptr, sorted_tok.ptr, sorted_slot.ptr,
                 merged.ptr, t1_fixture ? 1 : count, count, 0, rank);
            Q6_CHECK(cudaGetLastError());
            Q6_CHECK(cudaDeviceSynchronize());
            std::vector<block_q8_1> expected((size_t)count * 16);
            for (int pos = 0; pos < count; ++pos) {
                const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
                for (int blk = 0; blk < 16; ++blk) {
                    const int half = blk >> 3;
                    const std::vector<block_q8_1>& src = (half == rank) ? local_h : peer_h;
                    expected[(size_t)pos * 16 + blk] = src[assign * 8 + (blk & 7)];
                }
            }
            const long long n = byte_mismatches(merged.to_host(), expected);
            std::printf("STAGE GU.merge_scatter.rank%d.sorted-from-canonical mismatches=%lld\n", rank, n);
            ok &= n == 0;
        }
    }

    const size_t part_n = (size_t)count * 8 * HIDDEN_SIZE;
    DeviceArray<float> raw_part(part_n), stile_part(part_n), raw_oracle_part(part_n);
    DeviceArray<float> stile_oracle_part(part_n), t1_part(part_n);
    // Local DN writes rows 0..DN_N-1 of every assignment's HIDDEN_SIZE stride.
    std::vector<char> dn_written(part_n, 0);
    for (int pos = 0; pos < count; ++pos) {
        const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
        for (int row = 0; row < DN_N; ++row) dn_written[assign * HIDDEN_SIZE + row] = 1;
    }
    auto launch_dn = [&](const block_q8_1* x_prod, const block_q8_1* x_ref,
                         float* rpart, float* spart, float* roracle, float* soracle) {
        k_moe_down_grouped<GGML_TYPE_Q6_K><<<dim3(experts, 128), 128>>>
            (raw_exps_ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
             topkw.ptr, x_prod, rpart, DN_RB, DN_OFF);
        k_tp2_moe_down_s8tc_stile<GGML_TYPE_Q6_K><<<3, 128>>>
            (stile_exps_ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
             topkw.ptr, x_prod, spart, DN_OFF);
        k_dn_oracle<false><<<dim3(count, 128), 128>>>
            (raw_exps_ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, topkw.ptr, x_ref, roracle, DN_OFF);
        k_dn_oracle<true><<<dim3(count, 128), 128>>>
            (stile_exps_ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, topkw.ptr, x_ref, soracle, DN_OFF);
    };
    auto run_dn = [&](uint8_t sentinel) {
        std::printf("CASE DN count=%d weights=%s sentinel=0x%02x\n", count, kind, sentinel);
        raw_part.set_bytes(sentinel); stile_part.set_bytes(sentinel);
        raw_oracle_part.set_bytes(sentinel); stile_oracle_part.set_bytes(sentinel); t1_part.set_bytes(sentinel);
        launch_dn(dnx.ptr, dnx.ptr, raw_part.ptr, stile_part.ptr, raw_oracle_part.ptr, stile_oracle_part.ptr);
        if (t1_fixture) {
            k_moe_down_t1<GGML_TYPE_Q6_K><<<dim3(8, 128), 128>>>
                (raw_exps_ptr, topk_ids.ptr, topkw.ptr, dnx_t1.ptr, t1_part.ptr, DN_RB, DN_OFF);
        }
        Q6_CHECK(cudaGetLastError());
        Q6_CHECK(cudaDeviceSynchronize());
        const uint32_t sent_bits = 0x01010101u * sentinel;
        const std::vector<float> raw_dn_oracle_h = raw_oracle_part.to_host();
        long long dn_non_sentinel = 0;
        for (float v : raw_dn_oracle_h)
            dn_non_sentinel += sm75_test::copy_bits<uint32_t>(v) != sent_bits;
        std::printf("STAGE DN.raw-oracle.non-sentinel-values=%lld\n", dn_non_sentinel);
        ok &= dn_non_sentinel > 0;
        check_floats("DN.part8.raw-oracle-vs-stile-oracle", raw_oracle_part, stile_oracle_part);
        check_floats("DN.part8.raw-production-vs-raw-oracle", raw_part, raw_oracle_part);
        check_floats("DN.part8.stile-production-vs-stile-oracle", stile_part, stile_oracle_part);
        check_floats("DN.part8.raw-production-vs-stile-production", raw_part, stile_part);
        if (is_directed(data)) {
            // Every directed set uses the fusion D pattern and fusion DN X.
            const FusionExpect fe = fusion_expect();
            long long bad = 0;
            auto check_row0 = [&](const std::vector<float>& v) {
                for (int pos = 0; pos < count; ++pos) {
                    const size_t a = (size_t)tok_h[pos] * 8 + slot_h[pos];
                    const float want = fe.low * topkw_h[a];
                    bad += sm75_test::copy_bits<uint32_t>(v[a * HIDDEN_SIZE]) !=
                           sm75_test::copy_bits<uint32_t>(want);
                }
            };
            check_row0(raw_oracle_part.to_host()); check_row0(stile_oracle_part.to_host());
            check_row0(raw_part.to_host()); check_row0(stile_part.to_host());
            if (t1_fixture) check_row0(t1_part.to_host());
            std::printf("STAGE DN.fusion.row0 mismatches=%lld\n", bad);
            ok &= bad == 0;
        }
        if (t1_fixture) {
            check_floats("DN.part8.raw-t1-vs-raw-oracle", t1_part, raw_oracle_part);
            check_floats("DN.part8.raw-t1-vs-raw-grouped", t1_part, raw_part);
            check_floats("DN.part8.raw-t1-vs-stile-production", t1_part, stile_part);
        }
    };
    run_dn(0xa5);
    {
        const std::vector<float> raw_a = raw_part.to_host(), stile_a = stile_part.to_host();
        run_dn(0x5a);
        const long long nr = mask_mismatches(raw_a, raw_part.to_host(), dn_written, 0xa5, 0x5a);
        const long long ns = mask_mismatches(stile_a, stile_part.to_host(), dn_written, 0xa5, 0x5a);
        std::printf("STAGE DN.part8.write-mask raw=%lld stile=%lld (floats)\n", nr, ns);
        ok &= nr == 0 && ns == 0;
    }

    // ------------------------------------------------------------------
    // Coupled GU -> merge -> DN check (finite set). Two different valid GU
    // halves (rank 0: this fixture's weights; rank 1: a second Q6_K weight
    // set, or two Q5_K sets for the mixed-pack case) go through the real
    // merge for both rank orders. The merged buffer is allocated with the
    // engine formula; its tail pad is filled with the run's sentinel (the
    // engine zeroes it), so pad bytes provably cannot reach any result. The
    // merged buffer feeds raw grouped DN and stile DN (the stile path of
    // Q4SM_TP2_Q6_STILE=gu+dn). The reference is assembled on the host from
    // the canonical halves and fed to the independent DN oracles; merged
    // bytes and part8 are compared bitwise. Each rank order runs with
    // sentinels 0xa5 and 0x5a and checks the merged and part8 write masks.
    //
    // D comes from this fixture's separate raw/stile Q6_K sets. For grouped
    // fixtures raw grouped DN is the engine's "gu" DN. For B=1 the engine's
    // "gu" path is raw T1 GU -> canonical (T1) merge -> raw T1 DN, which is
    // run here as well and compared with the sorted results; raw grouped DN
    // on the sorted buffer is an extra control there.
    // ------------------------------------------------------------------
    if (data == DATA_FINITE) {
        auto run_chain = [&](const char* tag, const std::vector<block_q8_1>& half_a,
                             const std::vector<block_q8_1>& half_b) {
            // The halves must differ on a written block; negative control: a
            // copy of half_a whose unwritten entries carry another sentinel
            // must not count as different.
            std::vector<block_q8_1> same_a = half_a;
            for (size_t i = 0; i < canon_n; ++i)
                if (!gu_written[i]) std::memset(static_cast<void*>(&same_a[i]), 0x3c, sizeof(block_q8_1));
            const bool distinct = written_blocks_differ(half_a, half_b);
            const bool control = written_blocks_differ(half_a, same_a);
            std::printf("STAGE CHAIN.%s.halves written-distinct=%d negative-control=%d\n", tag, distinct, control);
            ok &= distinct && !control;

            std::vector<block_q8_1> ref_h(dn_alloc_pos * 16);
            std::memset(static_cast<void*>(ref_h.data()), 0, ref_h.size() * sizeof(block_q8_1));
            for (int pos = 0; pos < count; ++pos) {
                const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
                for (int blk = 0; blk < 16; ++blk)
                    ref_h[(size_t)pos * 16 + blk] = (blk < 8 ? half_a : half_b)[assign * 8 + (blk & 7)];
            }
            DeviceArray<block_q8_1> ref(ref_h.size());
            ref.from_host(ref_h);
            const std::vector<block_q8_1> ref_logical(ref_h.begin(), ref_h.begin() + (size_t)count * 16);
            // B=1: canonical (slot-indexed) layout of the same halves. It must
            // differ from the sorted layout, otherwise a T1/sorted merge
            // mix-up would be invisible.
            std::vector<block_q8_1> ref_canon;
            if (t1_fixture) {
                ref_canon.resize((size_t)count * 16);
                for (int p = 0; p < count; ++p)
                    for (int blk = 0; blk < 16; ++blk)
                        ref_canon[(size_t)p * 16 + blk] = (blk < 8 ? half_a : half_b)[(size_t)p * 8 + (blk & 7)];
                const long long nd = byte_mismatches(ref_canon, ref_logical);
                std::printf("STAGE CHAIN.%s.canonical-vs-sorted-layout differing-bytes=%lld\n", tag, nd);
                ok &= nd > 0;
            }
            std::vector<char> merged_written(dn_alloc_pos * 16, 0);
            std::fill(merged_written.begin(), merged_written.begin() + (size_t)count * 16, 1);

            DeviceArray<block_q8_1> local(canon_n);
            DeviceArray<uint8_t> inbox(2 * TP2_INBOX_SLOT_BYTES);
            DeviceArray<block_q8_1> merged(dn_alloc_pos * 16), merged_t1(dn_alloc_pos * 16);
            DeviceArray<float> p_raw(part_n), p_st(part_n), p_ref_raw(part_n), p_ref_st(part_n), p_t1(part_n);
            for (int rank = 0; rank < 2; ++rank) {
                local.from_host(rank == 0 ? half_a : half_b);
                inbox.from_host(make_inbox(rank == 0 ? half_b : half_a));
                std::vector<block_q8_1> merged_a, merged_t1_a;
                std::vector<float> raw_a, st_a, t1_a;
                for (uint8_t sent : {(uint8_t)0xa5, (uint8_t)0x5a}) {
                    merged.set_bytes(sent); merged_t1.set_bytes(sent);
                    k_tp2_gu_merge_scatter<<<count, 128>>>
                        (local.ptr, inbox.ptr, cur_seq.ptr, sorted_tok.ptr, sorted_slot.ptr,
                         merged.ptr, t1_fixture ? 1 : count, count, 0, rank);
                    for (DeviceArray<float>* a : {&p_raw, &p_st, &p_ref_raw, &p_ref_st, &p_t1}) a->set_bytes(sent);
                    launch_dn(merged.ptr, ref.ptr, p_raw.ptr, p_st.ptr, p_ref_raw.ptr, p_ref_st.ptr);
                    if (t1_fixture) {
                        k_tp2_gu_merge_scatter<<<count, 128>>>
                            (local.ptr, inbox.ptr, cur_seq.ptr, sorted_tok.ptr, sorted_slot.ptr,
                             merged_t1.ptr, 1, count, 1, rank);
                        k_moe_down_t1<GGML_TYPE_Q6_K><<<dim3(8, 128), 128>>>
                            (raw_exps_ptr, topk_ids.ptr, topkw.ptr, merged_t1.ptr, p_t1.ptr, DN_RB, DN_OFF);
                    }
                    Q6_CHECK(cudaGetLastError());
                    Q6_CHECK(cudaDeviceSynchronize());
                    std::vector<block_q8_1> merged_h = merged.to_host();
                    const std::vector<block_q8_1> merged_full = merged_h;
                    merged_h.resize((size_t)count * 16);
                    const long long nm = byte_mismatches(merged_h, ref_logical);
                    const long long n1 = float_mismatches(p_raw.to_host(), p_ref_raw.to_host());
                    const long long n2 = float_mismatches(p_st.to_host(), p_ref_st.to_host());
                    const long long n3 = float_mismatches(p_ref_raw.to_host(), p_ref_st.to_host());
                    const long long n4 = float_mismatches(p_raw.to_host(), p_st.to_host());
                    std::printf("STAGE CHAIN.%s.rank%d.sentinel=0x%02x merged-vs-host=%lld "
                                "raw-grouped-DN-vs-oracle=%lld stile-DN(gu+dn)-vs-oracle=%lld "
                                "oracles=%lld raw-vs-stile=%lld\n",
                                tag, rank, sent, nm, n1, n2, n3, n4);
                    ok &= nm == 0 && n1 == 0 && n2 == 0 && n3 == 0 && n4 == 0;
                    if (t1_fixture) {
                        std::vector<block_q8_1> mt1 = merged_t1.to_host();
                        if (sent == 0xa5) merged_t1_a = mt1;
                        else {
                            const long long mk = mask_mismatches(merged_t1_a, mt1, merged_written, 0xa5, 0x5a);
                            std::printf("STAGE CHAIN.%s.rank%d.t1-merged.write-mask=%lld (blocks)\n", tag, rank, mk);
                            ok &= mk == 0;
                        }
                        mt1.resize((size_t)count * 16);
                        const long long nc = byte_mismatches(mt1, ref_canon);
                        const long long n5 = float_mismatches(p_t1.to_host(), p_ref_raw.to_host());
                        const long long n6 = float_mismatches(p_t1.to_host(), p_st.to_host());
                        std::printf("STAGE CHAIN.%s.rank%d.sentinel=0x%02x t1-merged-vs-host-canonical=%lld "
                                    "raw-T1-DN(gu)-vs-sorted-oracle=%lld raw-T1-DN-vs-stile-DN=%lld\n",
                                    tag, rank, sent, nc, n5, n6);
                        ok &= nc == 0 && n5 == 0 && n6 == 0;
                    }
                    if (sent == 0xa5) {
                        merged_a = merged_full;
                        raw_a = p_raw.to_host(); st_a = p_st.to_host();
                        if (t1_fixture) t1_a = p_t1.to_host();
                    } else {
                        const long long mm = mask_mismatches(merged_a, merged_full, merged_written, 0xa5, 0x5a);
                        const long long mr = mask_mismatches(raw_a, p_raw.to_host(), dn_written, 0xa5, 0x5a);
                        const long long ms = mask_mismatches(st_a, p_st.to_host(), dn_written, 0xa5, 0x5a);
                        const long long mt = t1_fixture ? mask_mismatches(t1_a, p_t1.to_host(), dn_written, 0xa5, 0x5a) : 0;
                        std::printf("STAGE CHAIN.%s.rank%d.write-mask merged=%lld raw-DN=%lld stile-DN=%lld raw-T1-DN=%lld\n",
                                    tag, rank, mm, mr, ms, mt);
                        ok &= mm == 0 && mr == 0 && ms == 0 && mt == 0;
                    }
                }
            }
        };

        // Rank-1 half: same tokens, second Q6_K weight set; raw and stile
        // production GU with two sentinels (bitwise, write mask, ds sanity).
        AlignedBuffer raw2(blob_bytes), stile2(blob_bytes);
        if (!build_blobs(raw2, stile2, experts, count, data, 7000, kind)) return false;
        ExpertSet set2(raw2, stile2, experts, ident);
        const std::vector<block_q8_1> half_a = stile_canon.to_host();
        const std::vector<block_q8_1> half_b =
            gu_half_two_sentinels("CHAIN.half1", set2.raw_exps.ptr, set2.stile_exps.ptr, t1_fixture);
        run_chain(t1_fixture ? "q6-t1" : "q6-grouped", half_a, half_b);

        if (t1_fixture) {
            // Mixed pack layer: Q5_K GU (raw T1, no Q5_K stile) on both ranks
            // -> merge -> Q6_K DN. Eight different, permuted expert IDs on the
            // eight B=1 slots.
            constexpr size_t Q5_RB = (GU_K / 256) * sizeof(block_q5_K);
            constexpr size_t Q5_UP = (size_t)GU_N * Q5_RB;
            constexpr size_t Q5_BLOB = 2 * Q5_UP;
            std::vector<block_q8_1> q5_half[2];
            for (int r = 0; r < 2; ++r) {
                std::vector<uint8_t> q5_h((size_t)experts * Q5_BLOB);
                for (int e = 0; e < experts; ++e) {
                    fill_matrix_q5_K(q5_h.data() + (size_t)e * Q5_BLOB, GU_N, GU_K, 9000 + 31 * e + 7 * r);
                    fill_matrix_q5_K(q5_h.data() + (size_t)e * Q5_BLOB + Q5_UP, GU_N, GU_K, 9500 + 31 * e + 7 * r);
                }
                DeviceArray<uint8_t> q5_dev(q5_h.size());
                q5_dev.from_host(q5_h);
                std::vector<const uint8_t*> q5_ptrs(experts);
                for (int e = 0; e < experts; ++e) q5_ptrs[e] = q5_dev.ptr + (size_t)e * Q5_BLOB;
                DeviceArray<const uint8_t*> q5_exps(experts);
                q5_exps.from_host(q5_ptrs);
                DeviceArray<block_q8_1> q5_canon(canon_n);
                std::vector<block_q8_1> first;
                for (uint8_t sent : {(uint8_t)0xa5, (uint8_t)0x5a}) {
                    q5_canon.set_bytes(sent);
                    k_tp2_moe_gu_silu_q8_t1<GGML_TYPE_Q5_K, false><<<dim3(8, 8), 256>>>
                        (q5_exps.ptr, topk_ids.ptr, gux.ptr, q5_canon.ptr, Q5_RB, Q5_UP,
                         nullptr, nullptr, nullptr);
                    Q6_CHECK(cudaGetLastError());
                    Q6_CHECK(cudaDeviceSynchronize());
                    if (sent == 0xa5) first = q5_canon.to_host();
                }
                q5_half[r] = q5_canon.to_host();
                char stage[64];
                std::snprintf(stage, sizeof(stage), "CHAIN.q5k-t1.rank%d.gu", r);
                const long long mk = mask_mismatches(first, q5_half[r], gu_written, 0xa5, 0x5a);
                std::printf("STAGE %s.q8_1.write-mask=%lld (blocks)\n", stage, mk);
                ok &= mk == 0;
                check_ds(stage, q5_half[r], true);
            }
            run_chain("q5k-t1-gu+q6k-dn", q5_half[0], q5_half[1]);
        }
    }
    return ok;
}

// ----------------------------------------------------------------------------
// Production-size case for raw k_moe_down_grouped (engine allocation formula,
// exact cudaMalloc, no test-side padding). B = C = 64; every token routes
// slots 0..6 to experts 0..6 and slot 7 to expert 7, except the last m tokens,
// whose slot 7 goes to expert 255, so expert 255 is the last sorted range with
// cnt = m and ends exactly at B*8. m = 3, 5, 6, 7 read past an unpadded
// buffer; m = 8 is the control. Run under compute-sanitizer memcheck on the
// rig to catch a regressed allocation formula; without memcheck the host-side
// read-extent check below still fails if the formula loses its pad.
// ----------------------------------------------------------------------------
bool run_engine_size_case(int m) {
    using namespace q4iq_layout;
    constexpr int B = 64, C = 64;
    const size_t n_pos = (size_t)B * 8;
    const size_t alloc_pos = moe_inter_q8_alloc_positions((size_t)C * 8);
    if (moe_inter_q8_alloc_bytes((size_t)C * 8) != alloc_pos * 16 * sizeof(block_q8_1)) std::abort();
    bool ok = true;
    auto expert_of = [&](int t, int s) { return s < 7 ? s : ((t >= B - m) ? 255 : 7); };
    const int act_list[9] = {0, 1, 2, 3, 4, 5, 6, 7, 255};
    std::vector<int> active_h(256, 0), offsets_h(257, 0), tok_h, slot_h, exp_sorted_h;
    for (int i = 0; i < 9; ++i) active_h[i] = act_list[i];
    std::vector<int> cnt(256, 0);
    for (int t = 0; t < B; ++t) for (int s = 0; s < 8; ++s) ++cnt[expert_of(t, s)];
    for (int e = 0; e < 256; ++e) offsets_h[e + 1] = offsets_h[e] + cnt[e];
    for (int e : act_list)
        for (int t = 0; t < B; ++t)
            for (int s = 0; s < 8; ++s)
                if (expert_of(t, s) == e) { tok_h.push_back(t); slot_h.push_back(s); exp_sorted_h.push_back(e); }
    if (tok_h.size() != n_pos) std::abort();
    const int last_start = offsets_h[255], last_cnt = cnt[255];
    const size_t read_end = moe_down_grouped_read_end((size_t)last_start, last_cnt);
    std::printf("CASE engine-size B=C=%d last-expert=255 start=%d cnt=%d read_end=%zu "
                "logical=%zu alloc_positions=%zu (over-read vs exact=%zu)\n",
                B, last_start, last_cnt, read_end, n_pos, alloc_pos,
                read_end > n_pos ? read_end - n_pos : (size_t)0);
    ok &= last_cnt == m && (size_t)(last_start + last_cnt) == n_pos;
    ok &= read_end <= alloc_pos;

    // Three blobs; expert id -> blob e % 3 (255 -> blob 0).
    AlignedBuffer raw(3 * BLOB_BYTES), stile(3 * BLOB_BYTES);
    if (!build_blobs(raw, stile, 3, 100 + m, DATA_FINITE, 11000, "finite")) return false;
    std::vector<int> ptr_blob(256);
    for (int e = 0; e < 256; ++e) ptr_blob[e] = e % 3;
    ExpertSet set(raw, stile, 3, ptr_blob);

    std::vector<float> topkw_h((size_t)B * 8);
    for (int t = 0; t < B; ++t)
        for (int s = 0; s < 8; ++s) topkw_h[(size_t)t * 8 + s] = 0.01f * (float)(1 + (t + s) % 5);
    // Exact production allocation; logical positions random finite, pad zero.
    std::vector<block_q8_1> x_h(alloc_pos * 16);
    fill_activations(x_h, 12000 + m, DATA_FINITE, 16, false);
    std::memset(static_cast<void*>(x_h.data() + n_pos * 16), 0, (alloc_pos - n_pos) * 16 * sizeof(block_q8_1));
    DeviceArray<block_q8_1> x(alloc_pos * 16);
    x.from_host(x_h);
    DeviceArray<int> active(256), nact(1), offsets(257), sorted_exp(n_pos), sorted_tok(n_pos), sorted_slot(n_pos);
    const int nact_h = 9;
    active.from_host(active_h); nact.from_host(&nact_h); offsets.from_host(offsets_h);
    sorted_exp.from_host(exp_sorted_h); sorted_tok.from_host(tok_h); sorted_slot.from_host(slot_h);
    DeviceArray<float> topkw((size_t)B * 8); topkw.from_host(topkw_h);
    const size_t part_n = (size_t)B * 8 * HIDDEN_SIZE;
    DeviceArray<float> p_raw(part_n), p_st(part_n), p_or(part_n), p_os(part_n);
    // Every (tok, slot) assignment writes local rows 0..DN_N-1.
    std::vector<char> written(part_n, 0);
    for (size_t a = 0; a < (size_t)B * 8; ++a)
        for (int row = 0; row < DN_N; ++row) written[a * HIDDEN_SIZE + row] = 1;
    std::vector<float> raw_a, st_a;
    for (uint8_t sent : {(uint8_t)0xa5, (uint8_t)0x5a}) {
        for (DeviceArray<float>* a : {&p_raw, &p_st, &p_or, &p_os}) a->set_bytes(sent);
        k_moe_down_grouped<GGML_TYPE_Q6_K><<<dim3(9, 128), 128>>>
            (set.raw_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
             topkw.ptr, x.ptr, p_raw.ptr, DN_RB, DN_OFF);
        k_tp2_moe_down_s8tc_stile<GGML_TYPE_Q6_K><<<36, 128>>>
            (set.stile_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
             topkw.ptr, x.ptr, p_st.ptr, DN_OFF);
        k_dn_oracle<false><<<dim3((unsigned)n_pos, 128), 128>>>
            (set.raw_exps.ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, topkw.ptr, x.ptr, p_or.ptr, DN_OFF);
        k_dn_oracle<true><<<dim3((unsigned)n_pos, 128), 128>>>
            (set.stile_exps.ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, topkw.ptr, x.ptr, p_os.ptr, DN_OFF);
        Q6_CHECK(cudaGetLastError());
        Q6_CHECK(cudaDeviceSynchronize());
        const long long n1 = float_mismatches(p_raw.to_host(), p_or.to_host());
        const long long n2 = float_mismatches(p_st.to_host(), p_os.to_host());
        const long long n3 = float_mismatches(p_or.to_host(), p_os.to_host());
        const long long n4 = float_mismatches(p_raw.to_host(), p_st.to_host());
        std::printf("STAGE ENGINE-SIZE.m%d.sentinel=0x%02x raw-grouped-vs-oracle=%lld stile-vs-oracle=%lld "
                    "oracles=%lld raw-vs-stile=%lld\n", m, sent, n1, n2, n3, n4);
        ok &= n1 == 0 && n2 == 0 && n3 == 0 && n4 == 0;
        if (sent == 0xa5) { raw_a = p_raw.to_host(); st_a = p_st.to_host(); }
    }
    const long long mr = mask_mismatches(raw_a, p_raw.to_host(), written, 0xa5, 0x5a);
    const long long ms = mask_mismatches(st_a, p_st.to_host(), written, 0xa5, 0x5a);
    std::printf("STAGE ENGINE-SIZE.m%d.write-mask raw=%lld stile=%lld (floats)\n", m, mr, ms);
    ok &= mr == 0 && ms == 0;
    return ok;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    Q6_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 5) {
        std::fprintf(stderr, "Expected sm_75 on device 0, found sm_%d%d\n", prop.major, prop.minor);
        return 2;
    }
    Q6_CHECK(cudaSetDevice(0));
    {
        const FusionExpect fe = fusion_expect();
        std::printf("FUSION fixture: low=0x%08x (%.9g) high=0x%08x (%.9g) unfused=0x%08x (%.9g)\n",
                    sm75_test::copy_bits<uint32_t>(fe.low), fe.low,
                    sm75_test::copy_bits<uint32_t>(fe.high), fe.high,
                    sm75_test::copy_bits<uint32_t>(fe.unfused), fe.unfused);
        if (fe.low == fe.high || fe.low == fe.unfused ||
            sm75_test::copy_bits<uint32_t>(fe.low) != 0xc38c0458u) {
            std::fprintf(stderr, "FAIL: fusion fixture does not discriminate FMA placement\n");
            return 1;
        }
    }
    const int counts[] = {1, 2, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    bool ok = true;
    int cases = 0;
    for (int data : {DATA_RANDOM, DATA_EDGE, DATA_FINITE}) {
        for (int count : counts) {
            ok &= run_count(count, data);
            ++cases;
        }
        ok &= run_count(8, data, true);
        ++cases;
        // Single-expert boundary fixtures: per-expert counts hit every chunk
        // tail m=1..8 and the 8-wide chunk boundaries of both consumers.
        const int single_counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 63, 64, 65};
        for (int count : single_counts) {
            ok &= run_count(count, data, false, false, true);
            ++cases;
        }
    }
    // Stage diagnostics use instrumented instantiations only for selected
    // fixtures; every case above already tested the normal production path.
    ok &= run_count(8, DATA_RANDOM, false, true); ++cases;
    ok &= run_count(7, DATA_EDGE, false, true); ++cases;
    ok &= run_count(8, DATA_RANDOM, true, true); ++cases;
    ok &= run_count(7, DATA_RANDOM, false, true, true); ++cases;
    ok &= run_count(65, DATA_EDGE, false, true, true); ++cases;
    ok &= run_count(9, DATA_FINITE, false, true); ++cases;
    ok &= run_count(8, DATA_FINITE, true, true); ++cases;
    // Directed FMA fixtures, production and debug builds: fusion (grouped,
    // B=1 T1, single-expert tail) and the three known-output GU vectors (one
    // grouped position each; the T1 run compares fast-division T1 raw vs
    // stile only).
    for (int dbg = 0; dbg <= 1; ++dbg) {
        ok &= run_count(1, DATA_FUSION, false, dbg != 0); ++cases;
        ok &= run_count(8, DATA_FUSION, true, dbg != 0); ++cases;
        ok &= run_count(9, DATA_FUSION, false, dbg != 0, true); ++cases;
        for (int vec : {DATA_VEC_RNE, DATA_VEC_INNER, DATA_VEC_OUTER}) {
            ok &= run_count(1, vec, false, dbg != 0, true); ++cases;
            ok &= run_count(8, vec, true, dbg != 0); ++cases;
        }
    }
    // Production d_moe_inter_q8 size (engine formula, exact allocation).
    for (int m : {3, 5, 6, 7, 8}) {
        ok &= run_engine_size_case(m);
        ++cases;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL: TP2 Q6_K stile parity (cases=%d)\n", cases);
        return 1;
    }
    std::printf("PASS: TP2 Q6_K stile parity (cases=%d, production counts=1..65, "
                "random/edge/finite/fusion/vector sets, multi- and single-expert tails m=1..8, "
                "write masks, GU->merge->DN chains incl. Q5_K GU -> Q6_K DN, engine-size DN, "
                "selected debug stages)\n", cases);
    return 0;
}
