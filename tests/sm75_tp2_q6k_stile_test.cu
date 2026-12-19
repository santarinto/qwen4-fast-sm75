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
// Optional memory check on the rig:
//   compute-sanitizer --tool memcheck ./sm75_tp2_q6k_stile_test
// Run (one visible sm_75 device):
//   ./sm75_tp2_q6k_stile_test
//
// Data sets (CASE ... weights=<set>):
//   random  large-magnitude stress set; G/U Q8_1 scales saturate to FP16 Inf
//           by design (FP16 overflow behaviour must also match bitwise).
//   finite  same shapes, smaller FP16 weight/activation scales; every Q8_1
//           scale must be finite and nonzero (except a zero-activation token,
//           which must produce exactly zero blocks).
//   edge    directed extreme codes/scales, different templates for G/U/D.
//   fusion  one nonzero Q6_K sub8 term per matrix whose FP32 result differs
//           between low- and high-half FMA fusion; results are compared to
//           host-computed bits, so the raw helper and oracle are pinned too.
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

enum TestData : int { DATA_RANDOM = 0, DATA_EDGE = 1, DATA_FINITE = 2, DATA_FUSION = 3 };
const char* data_name(int data) {
    static const char* names[] = {"random", "edge", "finite", "fusion"};
    return names[data];
}

// Directed FMA-fusion fixture (row 0, block 0, sub8 0 of every matrix and
// Q8_1 block 0 of every position; everything else is exactly zero):
// d = 2010/2^20 (exact in FP16), scales (-66, 62), dots (1678, -570), d8 = 1.
// The raw helper acc += d8 * (sc0*s0 + sc1*s1) is contracted by nvcc to
// fma(fma(sc0, s0, sc1*s1), d8, acc); fusing the high half instead, or not
// contracting, gives different FP32 bits.
constexpr uint16_t FUSION_D_BITS = 0x17da;          // 2010 / 1048576
constexpr int8_t FUSION_SC0 = -66, FUSION_SC1 = 62;
constexpr int FUSION_Q[3] = {13, 1, 5};             // q at k = 0, 1, 16
constexpr int8_t FUSION_A[3] = {127, 27, -114};     // a at k = 0, 1, 16
struct FusionExpect { float low, high, unfused; };
FusionExpect fusion_expect() {
    const float d = 2010.0f / 1048576.0f;
    const int s0 = FUSION_Q[0] * FUSION_A[0] + FUSION_Q[1] * FUSION_A[1];
    const int s1 = FUSION_Q[2] * FUSION_A[2];
    if (s0 != 1678 || s1 != -570) std::abort();
    const float sc0 = d * (float)FUSION_SC0, sc1 = d * (float)FUSION_SC1;
    const float p0 = sc0 * (float)s0, p1 = sc1 * (float)s1;
    FusionExpect e;
    e.low = std::fma(sc0, (float)s0, p1);
    e.high = std::fma(sc1, (float)s1, p0);
    e.unfused = p0 + p1;
    return e;
}

bool half_bits_finite(uint16_t h) { return (h & 0x7c00u) != 0x7c00u; }
bool half_bits_zero(uint16_t h) { return (h & 0x7fffu) == 0; }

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
    if (data == DATA_FUSION) {
        for (int r = 0; r < N; ++r) {
            block_q6_K_wire* row = reinterpret_cast<block_q6_K_wire*>(mat + (size_t)r * rb);
            for (int b = 0; b < (K >> 8); ++b) {
                block_q6_K_wire& blk = row[b];
                const bool hot = r == 0 && b == 0;
                blk.d = hot ? FUSION_D_BITS : 0;
                for (int i = 0; i < 16; ++i) blk.scales[i] = 0;
                if (hot) { blk.scales[0] = FUSION_SC0; blk.scales[1] = FUSION_SC1; }
                for (int k = 0; k < 256; ++k) {
                    int q = 0;
                    if (hot && k == 0) q = FUSION_Q[0];
                    if (hot && k == 1) q = FUSION_Q[1];
                    if (hot && k == 16) q = FUSION_Q[2];
                    q6k_wire_set_code(blk, k, q + 32);
                }
            }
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

// blocks_per_pos: 64 for GU token rows, 16 for DN sorted positions (only used
// by the fusion set, which activates block 0 of every position).
void fill_activations(std::vector<block_q8_1>& x, uint32_t seed, int data, size_t blocks_per_pos) {
    rng_state = seed;
    const bool edge = data == DATA_EDGE;
    if (data == DATA_FUSION) {
        for (size_t i = 0; i < x.size(); ++i) {
            const bool hot = i % blocks_per_pos == 0;
            for (int q = 0; q < 32; ++q) x[i].qs[q] = 0;
            if (hot) { x[i].qs[0] = FUSION_A[0]; x[i].qs[1] = FUSION_A[1]; x[i].qs[16] = FUSION_A[2]; }
            uint16_t ds[2] = {(uint16_t)(hot ? 0x3c00u : 0u), (uint16_t)(hot ? 0x3c00u : 0u)};
            std::memcpy(static_cast<void*>(&x[i].ds), ds, sizeof(ds));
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
        uint16_t ds[2];
        // random: d8 in [2^-3, 2); finite: d8 in [2^-12, 2^-8).
        ds[0] = zero ? 0 : (edge ? scales[(i * 3) % 7]
                                : (uint16_t)((data == DATA_FINITE ? 0x0c00u : 0x3000u) + next_u32() % 0x1000u));
        ds[1] = ds[0];
        std::memcpy(static_cast<void*>(&x[i].ds), ds, sizeof(ds));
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

bool run_count(int count, int data, bool t1_fixture = false, bool instrument = false,
               bool single_expert = false) {
    const char* kind = data_name(data);
    const uint32_t seed_off = 100u * (uint32_t)data;
    if (t1_fixture && count != 8) std::abort();
    std::printf("CASE count=%d weights=%s mode=%s instrumentation=%s\n", count, kind,
                t1_fixture ? "B1-eight-slots" : "grouped", instrument ? "debug" : "production");
    bool ok = true;
    // Multi-expert fixtures split count over three experts (count=7 -> 3/2/2),
    // so the per-expert chunk tails m=1..8 are exercised by the single-expert
    // fixtures, where m = count % 8 (or 8) is the real per-expert tail.
    const int experts = single_expert ? 1 : std::min(3, count);
    const size_t blob_bytes = (size_t)experts * BLOB_BYTES;
    std::printf("CASE experts=%d sorted=grouped-by-expert\n", experts);
    AlignedBuffer raw(blob_bytes), stile(blob_bytes), decoded(blob_bytes);
    for (int e = 0; e < experts; ++e) {
        uint8_t* dst = raw.ptr + (size_t)e * BLOB_BYTES;
        fill_matrix(dst, GU_N, GU_K, 1000 + 17 * e + count + seed_off, data, 0);
        fill_matrix(dst + UP_OFF, GU_N, GU_K, 2000 + 17 * e + count + seed_off, data, 1);
        fill_matrix(dst + DN_OFF, DN_N, DN_K, 3000 + 17 * e + count + seed_off, data, 2);
    }
    std::memcpy(stile.ptr, raw.ptr, blob_bytes);
    std::memset(decoded.ptr, 0, blob_bytes);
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
    const long long repack_bad = std::memcmp(raw.ptr, decoded.ptr, blob_bytes) == 0 ? 0 : 1;
    std::printf("STAGE repack_roundtrip mismatches=%lld\n", repack_bad);
    ok &= repack_bad == 0;
    if (!ok) return false;

    DeviceArray<uint8_t> raw_dev(blob_bytes), stile_dev(blob_bytes);
    raw_dev.from_host(raw.ptr); stile_dev.from_host(stile.ptr);
    DeviceArray<const uint8_t*> raw_exps(experts), stile_exps(experts);
    std::vector<const uint8_t*> raw_ptrs(experts), stile_ptrs(experts);
    for (int e = 0; e < experts; ++e) {
        raw_ptrs[e] = raw_dev.ptr + (size_t)e * BLOB_BYTES;
        stile_ptrs[e] = stile_dev.ptr + (size_t)e * BLOB_BYTES;
    }
    raw_exps.from_host(raw_ptrs); stile_exps.from_host(stile_ptrs);

    // Canonical position p belongs to expert p%experts. Sorted positions are
    // permuted into expert-major order, as k_moe_group_tokens produces.
    std::vector<int> exp_h(count), order;
    order.reserve(count);
    for (int p = 0; p < count; ++p) exp_h[p] = p % experts;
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
    DeviceArray<int> active(256), nact(1), offsets(257), sorted_exp(count),
        sorted_tok(count), sorted_slot(count), topk_ids(8);
    active.from_host(active_h); nact.from_host(nact_h); offsets.from_host(offsets_h);
    sorted_exp.from_host(exp_sorted_h); sorted_tok.from_host(tok_h);
    sorted_slot.from_host(slot_h); topk_ids.from_host(topk_h);
    DeviceArray<float> topkw((size_t)count * 8); topkw.from_host(topkw_h);

    // The raw grouped DN kernel evaluates fixed four-/eight-position tail
    // helpers before masking output stores. Seven initialized padding
    // positions (16 blocks each) cover every such read, including an
    // eight-position read starting at the last logical position. The logical
    // count and all output/oracle sizes remain unchanged.
    constexpr int dn_tail_pad_positions = 7;
    std::vector<block_q8_1> gux_h((size_t)count * 64),
        dnx_h((size_t)(count + dn_tail_pad_positions) * 16);
    fill_activations(gux_h, 4000 + count + seed_off, data, 64);
    fill_activations(dnx_h, 5000 + count + seed_off, data, 16);
    // Finite set: the last canonical token gets all-zero activations, so its
    // G/U rows are exactly zero and the Q8_1 quantizer takes the amax == 0
    // branch (all qs and both ds halves must be +0).
    const int zero_tok = (data == DATA_FINITE && !t1_fixture && count >= 2) ? count - 1 : -1;
    if (zero_tok >= 0) {
        for (int b = 0; b < 64; ++b) {
            block_q8_1& blk = gux_h[(size_t)zero_tok * 64 + b];
            std::memset(blk.qs, 0, sizeof(blk.qs));
            const uint16_t zds[2] = {0, 0};
            std::memcpy(static_cast<void*>(&blk.ds), zds, sizeof(zds));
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

    const size_t canon_n = (size_t)count * 64;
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

    auto run_gu = [&](bool t1_mode) {
        std::printf("CASE GU count=%d weights=%s mode=%s\n", count, kind, t1_mode ? "raw-t1" : "raw-pf");
        raw_canon.set_bytes(0xa5); stile_canon.set_bytes(0xa5);
        raw_oracle_canon.set_bytes(0xa5); stile_oracle_canon.set_bytes(0xa5);
        if (t1_mode) {
            if (instrument) {
                k_tp2_moe_gu_silu_q8_t1<GGML_TYPE_Q6_K, true><<<dim3(8, 8), 256>>>
                    (raw_exps.ptr, topk_ids.ptr, gux.ptr, raw_canon.ptr, GU_RB, UP_OFF,
                     raw_prod_g.ptr, raw_prod_u.ptr, raw_prod_v.ptr);
            } else {
                k_tp2_moe_gu_silu_q8_t1<GGML_TYPE_Q6_K, false><<<dim3(8, 8), 256>>>
                    (raw_exps.ptr, topk_ids.ptr, gux.ptr, raw_canon.ptr, GU_RB, UP_OFF,
                     nullptr, nullptr, nullptr);
            }
        } else {
            if (instrument) {
                k_tp2_moe_gu_silu_q8_pf<GGML_TYPE_Q6_K, true><<<dim3(experts, 8), 256>>>
                    (raw_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                     gux.ptr, raw_canon.ptr, GU_RB, UP_OFF,
                     raw_prod_g.ptr, raw_prod_u.ptr, raw_prod_v.ptr);
            } else {
                k_tp2_moe_gu_silu_q8_pf<GGML_TYPE_Q6_K, false><<<dim3(experts, 8), 256>>>
                    (raw_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                     gux.ptr, raw_canon.ptr, GU_RB, UP_OFF,
                     nullptr, nullptr, nullptr);
            }
        }
        if (instrument) {
            k_tp2_moe_gu_silu_s8tc_stile<GGML_TYPE_Q6_K, 36, true><<<3, 256>>>
                (stile_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                 gux.ptr, stile_canon.ptr, UP_OFF, t1_mode ? 1 : 0,
                 prod_g.ptr, prod_u.ptr, prod_v.ptr);
        } else {
            k_tp2_moe_gu_silu_s8tc_stile<GGML_TYPE_Q6_K, 36, false><<<3, 256>>>
                (stile_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
                 gux.ptr, stile_canon.ptr, UP_OFF, t1_mode ? 1 : 0,
                 nullptr, nullptr, nullptr);
        }
        k_gu_oracle<false><<<dim3(count, 8), 256>>>
            (raw_exps.ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, gux.ptr, raw_oracle_canon.ptr,
             UP_OFF, t1_mode ? 1 : 0, raw_glo.ptr, raw_ghi.ptr, raw_ulo.ptr, raw_uhi.ptr,
             raw_g.ptr, raw_u.ptr, raw_v.ptr);
        k_gu_oracle<true><<<dim3(count, 8), 256>>>
            (stile_exps.ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, gux.ptr, stile_oracle_canon.ptr,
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
            non_sentinel += raw_oracle_bytes[i] != 0xa5;
        std::printf("STAGE GU.raw-oracle.non-sentinel-bytes=%lld\n", non_sentinel);

        ok &= non_sentinel > 0;

        check_floats("GU.khalf.g.lo.raw-vs-stile-oracle", raw_glo, stile_glo);
        check_floats("GU.khalf.g.hi.raw-vs-stile-oracle", raw_ghi, stile_ghi);
        check_floats("GU.khalf.u.lo.raw-vs-stile-oracle", raw_ulo, stile_ulo);
        check_floats("GU.khalf.u.hi.raw-vs-stile-oracle", raw_uhi, stile_uhi);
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

        // Q8_1 scale sanity on the blocks this fixture writes. Identical Inf
        // scales compare equal bitwise, so the finite set must stay finite
        // and nonzero to make the q/scale comparisons meaningful.
        const std::vector<block_q8_1> canon_h = raw_canon.to_host();
        long long nonfinite = 0, zero_d = 0, bad_zero_tok = 0, written = 0;
        for (int pos = 0; pos < count; ++pos) {
            const size_t assign = (size_t)tok_h[pos] * 8 + slot_h[pos];
            for (int blk = 0; blk < 8; ++blk) {
                const block_q8_1& b = canon_h[assign * 8 + blk];
                uint16_t ds[2];
                std::memcpy(ds, &b.ds, sizeof(ds));
                ++written;
                nonfinite += !half_bits_finite(ds[0]) || !half_bits_finite(ds[1]);
                if (tok_h[pos] == zero_tok) {
                    bool all_zero = ds[0] == 0 && ds[1] == 0;
                    for (int q = 0; q < 32; ++q) all_zero &= b.qs[q] == 0;
                    bad_zero_tok += !all_zero;
                } else {
                    zero_d += half_bits_zero(ds[0]);
                }
            }
        }
        std::printf("STAGE GU.q8_1.ds blocks=%lld nonfinite=%lld zero-d=%lld zero-token-bad=%lld\n",
                    written, nonfinite, zero_d, bad_zero_tok);
        if (data == DATA_FINITE) ok &= nonfinite == 0 && zero_d == 0 && bad_zero_tok == 0;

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
    };

    run_gu(t1_fixture);

    // Feed the production canonical GU output through sorted merge/scatter.
    // In the B=1 fixture this is specifically the raw-T1 -> grouped-exchange
    // handoff used when raw GU is paired with newly enabled stile DN. The
    // simulated inbox contains the peer's canonical half at sequence slot 1.
    const std::vector<block_q8_1> local_h = raw_canon.to_host();
    std::vector<block_q8_1> peer_h(canon_n);
    uint8_t* peer_bytes = reinterpret_cast<uint8_t*>(peer_h.data());
    for (size_t i = 0; i < peer_h.size() * sizeof(block_q8_1); ++i)
        peer_bytes[i] = (uint8_t)(37 * i + 11);
    if (peer_h.size() * sizeof(block_q8_1) > TP2_INBOX_SLOT_BYTES) std::abort();
    std::vector<uint8_t> inbox_h(2 * TP2_INBOX_SLOT_BYTES, 0xa5);
    std::memcpy(inbox_h.data() + TP2_INBOX_SLOT_BYTES, peer_h.data(),
                peer_h.size() * sizeof(block_q8_1));
    DeviceArray<uint8_t> inbox(inbox_h.size());
    inbox.from_host(inbox_h);
    const uint64_t seq_h = 1;
    DeviceArray<uint64_t> cur_seq(1);
    cur_seq.from_host(&seq_h);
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

    const size_t part_n = (size_t)count * 8 * HIDDEN_SIZE;
    DeviceArray<float> raw_part(part_n), stile_part(part_n), raw_oracle_part(part_n);
    DeviceArray<float> stile_oracle_part(part_n), t1_part(part_n);
    raw_part.set_bytes(0xa5); stile_part.set_bytes(0xa5);
    raw_oracle_part.set_bytes(0xa5); stile_oracle_part.set_bytes(0xa5); t1_part.set_bytes(0xa5);
    k_moe_down_grouped<GGML_TYPE_Q6_K><<<dim3(experts, 128), 128>>>
        (raw_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
         topkw.ptr, dnx.ptr, raw_part.ptr, DN_RB, DN_OFF);
    k_tp2_moe_down_s8tc_stile<GGML_TYPE_Q6_K><<<3, 128>>>
        (stile_exps.ptr, active.ptr, nact.ptr, offsets.ptr, sorted_tok.ptr, sorted_slot.ptr,
         topkw.ptr, dnx.ptr, stile_part.ptr, DN_OFF);
    k_dn_oracle<false><<<dim3(count, 128), 128>>>
        (raw_exps.ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, topkw.ptr, dnx.ptr, raw_oracle_part.ptr, DN_OFF);
    k_dn_oracle<true><<<dim3(count, 128), 128>>>
        (stile_exps.ptr, sorted_exp.ptr, sorted_tok.ptr, sorted_slot.ptr, topkw.ptr, dnx.ptr, stile_oracle_part.ptr, DN_OFF);
    if (t1_fixture) {
        k_moe_down_t1<GGML_TYPE_Q6_K><<<dim3(8, 128), 128>>>
            (raw_exps.ptr, topk_ids.ptr, topkw.ptr, dnx_t1.ptr, t1_part.ptr, DN_RB, DN_OFF);
    }
    Q6_CHECK(cudaGetLastError());
    Q6_CHECK(cudaDeviceSynchronize());
    const std::vector<float> raw_dn_oracle_h = raw_oracle_part.to_host();
    long long dn_non_sentinel = 0;
    for (float v : raw_dn_oracle_h)
        dn_non_sentinel += sm75_test::copy_bits<uint32_t>(v) != 0xa5a5a5a5u;
    std::printf("STAGE DN.raw-oracle.non-sentinel-values=%lld\n", dn_non_sentinel);
    ok &= dn_non_sentinel > 0;
    check_floats("DN.part8.raw-oracle-vs-stile-oracle", raw_oracle_part, stile_oracle_part);
    check_floats("DN.part8.raw-production-vs-raw-oracle", raw_part, raw_oracle_part);
    check_floats("DN.part8.stile-production-vs-stile-oracle", stile_part, stile_oracle_part);
    check_floats("DN.part8.raw-production-vs-stile-production", raw_part, stile_part);
    if (data == DATA_FUSION) {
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
    const int counts[] = {1, 2, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    bool ok = true;
    int cases = 0;
    {
        const FusionExpect fe = fusion_expect();
        std::printf("FUSION fixture: low=0x%08x (%.9g) high=0x%08x (%.9g) unfused=0x%08x (%.9g)\n",
                    sm75_test::copy_bits<uint32_t>(fe.low), fe.low,
                    sm75_test::copy_bits<uint32_t>(fe.high), fe.high,
                    sm75_test::copy_bits<uint32_t>(fe.unfused), fe.unfused);
        if (fe.low == fe.high || fe.low == fe.unfused) {
            std::fprintf(stderr, "FAIL: fusion fixture does not discriminate FMA placement\n");
            return 1;
        }
    }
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
    // Directed FMA-fusion fixtures (grouped, B=1 T1, single-expert tail).
    ok &= run_count(1, DATA_FUSION, false, true); ++cases;
    ok &= run_count(8, DATA_FUSION, true, true); ++cases;
    ok &= run_count(9, DATA_FUSION, false, true, true); ++cases;
    if (!ok) {
        std::fprintf(stderr, "FAIL: TP2 Q6_K stile parity (cases=%d)\n", cases);
        return 1;
    }
    std::printf("PASS: TP2 Q6_K stile parity (cases=%d, production counts=1..65, random/edge/finite/fusion sets, multi- and single-expert tails m=1..8, selected debug stages)\n", cases);
    return 0;
}
