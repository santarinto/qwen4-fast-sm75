// Q4SM-29 regression test: QSA KV addressing must stay correct when the
// element/byte offset of a token row exceeds 2^31. Exercises the production
// k_qsa_qkv_rope_store_kv_iq and k_qsa_splitkv_stage1_iq<0> kernels directly.
//
// Phase 1 (short context): split-KV attention vs a host FP32 reference.
// Phase 2 (long offset): POS = 4,400,000 tokens. In BF16 KV (2 heads x 256
// dims) that row starts at element offset POS*512 = 2.25e9 (> INT_MAX) and
// byte offset ~4.5 GB (> 2 GiB), so any int32 truncation in the addressing
// arithmetic reads/writes the wrong row and fails the checks below.
#include "kernels_iq_sm86.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace q4iq;

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void* xalloc(size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    return p;
}

static void xfree(void* p) { if (p) cudaFree(p); }

static void xcopy_h2d(void* dst, const void* src, size_t bytes) {
    check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}
static void xcopy_d2h(void* dst, const void* src, size_t bytes) {
    check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

static float bf(__nv_bfloat16 v) { return __bfloat162float(v); }
static __nv_bfloat16 bf(float v) { return __float2bfloat16(v); }

static void expect_near(double got, double want, double tol, const char* what, long idx) {
    if (!(std::fabs(got - want) <= tol)) {
        std::fprintf(stderr, "FAIL %s[%ld]: got %.9g want %.9g (tol %.3g)\n", what, idx, got, want, tol);
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Phase 1: short-context split-KV attention vs host reference.
// ---------------------------------------------------------------------------
static void test_short() {
    constexpr int TOKENS = 48;
    constexpr int ELEMS = TOKENS * 512; // [tok][2 heads][256]
    std::vector<__nv_bfloat16> hK(ELEMS), hV(ELEMS);
    auto kval = [](int tok, int d) { return ((tok * 31 + d * 7) % 11 - 5) * 0.13f; };
    auto vval = [](int tok, int d) { return ((tok * 17 + d * 3) % 13 - 6) * 0.21f; };
    for (int tok = 0; tok < TOKENS; ++tok)
        for (int d = 0; d < 256; ++d) {
            hK[(tok * 2 + 0) * 256 + d] = bf(kval(tok, d));
            hV[(tok * 2 + 0) * 256 + d] = bf(vval(tok, d));
        }

    __nv_bfloat16* dK = (__nv_bfloat16*)xalloc(ELEMS * sizeof(__nv_bfloat16));
    __nv_bfloat16* dV = (__nv_bfloat16*)xalloc(ELEMS * sizeof(__nv_bfloat16));
    xcopy_h2d(dK, hK.data(), ELEMS * sizeof(__nv_bfloat16));
    xcopy_h2d(dV, hV.data(), ELEMS * sizeof(__nv_bfloat16));

    std::vector<__nv_bfloat16> hQ(16 * 256, bf(0.0f));
    for (int d = 0; d < 256; ++d) hQ[d] = bf(((d % 5) - 2) * 0.37f);
    __nv_bfloat16* dQ = (__nv_bfloat16*)xalloc(hQ.size() * sizeof(__nv_bfloat16));
    xcopy_h2d(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16));

    std::vector<int> hTop(512, -1);
    hTop[0] = 10; // tokens 40..43
    hTop[1] = 3;  // tokens 12..15
    int* dTop = (int*)xalloc(512 * sizeof(int));
    xcopy_h2d(dTop, hTop.data(), 512 * sizeof(int));

    float* dO = (float*)xalloc(256 * sizeof(float));
    float* dM = (float*)xalloc(sizeof(float));
    float* dL = (float*)xalloc(sizeof(float));
    k_qsa_splitkv_stage1_iq<0><<<dim3(1, 1, 1), 256>>>(
        dQ, dK, dV, nullptr, nullptr, dTop, dO, dM, dL, nullptr, 43, 1);
    check(cudaDeviceSynchronize(), "stage1 short");

    // Host reference over the eight processed tokens, in kernel order.
    const int toks[8] = {40, 41, 42, 43, 12, 13, 14, 15};
    double scores[8];
    for (int i = 0; i < 8; ++i) {
        double s = 0.0;
        for (int d = 0; d < 256; ++d)
            s += (double)(bf(hQ[d]) * 0.0625f) * (double)bf(hK[(toks[i] * 2) * 256 + d]);
        scores[i] = s;
    }
    double m = scores[0];
    for (int i = 1; i < 8; ++i) m = std::fmax(m, scores[i]);
    double lse = 0.0, ref_o[256] = {};
    for (int i = 0; i < 8; ++i) {
        double w = std::exp(scores[i] - m);
        lse += w;
        for (int d = 0; d < 256; ++d)
            ref_o[d] += w * (double)bf(hV[(toks[i] * 2) * 256 + d]);
    }

    float hm = 0, hl = 0;
    xcopy_d2h(&hm, dM, sizeof(float));
    xcopy_d2h(&hl, dL, sizeof(float));
    std::printf("sm75_kv64_test: short part_m got %.9g want %.9g; part_l got %.9g want %.9g\n",
                hm, m, hl, lse);
    expect_near(hm, m, 2e-3, "short.part_m", 0);
    expect_near(hl, lse, 2e-3, "short.part_l", 0);
    std::vector<float> o(256);
    xcopy_d2h(o.data(), dO, 256 * sizeof(float));
    // Stage1 keeps the unnormalized accumulator sum_i exp(s_i-m) * v_i
    // (normalization by part_l happens in stage2), hence ref_o, not ref_o/lse.
    for (int d = 0; d < 256; ++d) expect_near(o[d], ref_o[d], 3e-3, "short.part_O", d);

    xfree(dK); xfree(dV); xfree(dQ); xfree(dTop); xfree(dO); xfree(dM); xfree(dL);
    std::printf("sm75_kv64_test: short-context split-KV parity PASS\n");
}

// ---------------------------------------------------------------------------
// Phase 2: store + split-KV at a token whose BF16 KV row lies beyond 2 GiB
// of byte offset and beyond INT_MAX element offset.
// ---------------------------------------------------------------------------
static void test_long_offset() {
    constexpr int POS = 4400000; // divisible by 4
    const size_t elems = (size_t)(POS + 1) * 512;
    const size_t bytes = elems * sizeof(__nv_bfloat16);
    std::printf("sm75_kv64_test: long-offset row byte offset = %.3f GiB, elements = %zu\n",
                (double)(bytes - 512 * sizeof(__nv_bfloat16)) / 1073741824.0, elems - 512);

    __nv_bfloat16* dK = (__nv_bfloat16*)xalloc(bytes);
    __nv_bfloat16* dV = (__nv_bfloat16*)xalloc(bytes);
    check(cudaMemset(dK, 0, bytes), "memset K");
    check(cudaMemset(dV, 0, bytes), "memset V");

    // --- production store kernel writes token POS ---
    __nv_bfloat16* d_qraw = (__nv_bfloat16*)xalloc(8192 * sizeof(__nv_bfloat16));
    __nv_bfloat16* d_kraw = (__nv_bfloat16*)xalloc(512 * sizeof(__nv_bfloat16));
    __nv_bfloat16* d_vraw = (__nv_bfloat16*)xalloc(512 * sizeof(__nv_bfloat16));
    __nv_bfloat16* d_idxqk = (__nv_bfloat16*)xalloc(640 * sizeof(__nv_bfloat16));
    __nv_bfloat16* d_tail = (__nv_bfloat16*)xalloc(3 * 128 * sizeof(__nv_bfloat16));
    __nv_bfloat16* d_qout = (__nv_bfloat16*)xalloc(16 * 256 * sizeof(__nv_bfloat16));
    __nv_bfloat16* d_gate = (__nv_bfloat16*)xalloc(16 * 256 * sizeof(__nv_bfloat16));
    int8_t* d_iqs8 = (int8_t*)xalloc(4 * 128);
    float* d_iqsc = (float*)xalloc(4 * sizeof(float));
    int8_t* d_grp = (int8_t*)xalloc(1 << 20);
    float* d_grpsc = (float*)xalloc(4096 * sizeof(float));
    float* d_qn = (float*)xalloc(256 * sizeof(float));
    float* d_kn = (float*)xalloc(256 * sizeof(float));
    float* d_iqn = (float*)xalloc(128 * sizeof(float));
    float* d_ikn = (float*)xalloc(128 * sizeof(float));
    check(cudaMemset(d_qraw, 0, 8192 * sizeof(__nv_bfloat16)), "memset qraw");
    check(cudaMemset(d_idxqk, 0, 640 * sizeof(__nv_bfloat16)), "memset idxqk");
    check(cudaMemset(d_tail, 0, 3 * 128 * sizeof(__nv_bfloat16)), "memset tail");
    {
        std::vector<__nv_bfloat16> ones(512, bf(1.0f)), twos(512, bf(2.0f));
        xcopy_h2d(d_kraw, ones.data(), 512 * sizeof(__nv_bfloat16));
        xcopy_h2d(d_vraw, twos.data(), 512 * sizeof(__nv_bfloat16));
        std::vector<float> fn(256, 1.0f), fs(128, 1.0f);
        xcopy_h2d(d_qn, fn.data(), 256 * sizeof(float));
        xcopy_h2d(d_kn, fn.data(), 256 * sizeof(float));
        xcopy_h2d(d_iqn, fs.data(), 128 * sizeof(float));
        xcopy_h2d(d_ikn, fs.data(), 128 * sizeof(float));
    }
    k_qsa_qkv_rope_store_kv_iq<<<dim3(1, 25), 256>>>(
        d_qraw, d_kraw, d_vraw, d_idxqk, d_qn, d_kn, d_iqn, d_ikn, d_tail,
        d_qout, d_gate, d_iqs8, d_iqsc, dK, dV, nullptr, nullptr,
        d_grp, d_grpsc, nullptr, nullptr, POS, 0, nullptr, nullptr, nullptr);
    check(cudaDeviceSynchronize(), "store long-offset");

    std::vector<__nv_bfloat16> row(256);
    auto read_row = [&](const __nv_bfloat16* cache, int tok, int kh) {
        xcopy_d2h(row.data(), cache + (size_t)tok * 512 + (size_t)kh * 256,
                  256 * sizeof(__nv_bfloat16));
    };
    read_row(dK, POS, 0);
    // Dims >= 64 are outside the RoPE pair range; RMS-normalized ones read ~1.
    expect_near(bf(row[100]), 1.0, 0.01, "long.store K[POS][100]", 0);
    expect_near(bf(row[200]), 1.0, 0.01, "long.store K[POS][200]", 0);
    read_row(dK, POS - 1, 0);
    expect_near(bf(row[100]), 0.0, 0.0, "long.store K[POS-1][100] must stay zero", 0);
    read_row(dK, 0, 0);
    expect_near(bf(row[100]), 0.0, 0.0, "long.store K[0][100] must stay zero", 0);
    read_row(dV, POS, 0);
    expect_near(bf(row[100]), 2.0, 0.01, "long.store V[POS][100]", 0);
    // v_raw holds both KV heads (512 values): head 1 legitimately stores 2.0 too.
    read_row(dV, POS, 1);
    expect_near(bf(row[100]), 2.0, 0.01, "long.store V[POS][kh1][100]", 0);
    read_row(dK, POS, 1);
    expect_near(bf(row[100]), 1.0, 0.01, "long.store K[POS][kh1][100]", 0);
    std::printf("sm75_kv64_test: long-offset KV store PASS\n");

    // --- split-KV attention reads the same far row ---
    {
        std::vector<__nv_bfloat16> krow(256, bf(0.0f)), vrow(256, bf(1.0f));
        krow[0] = bf(1.0f);
        __nv_bfloat16* kdst = dK + (size_t)POS * 512;
        __nv_bfloat16* vdst = dV + (size_t)POS * 512;
        xcopy_h2d(kdst, krow.data(), 256 * sizeof(__nv_bfloat16));
        xcopy_h2d(vdst, vrow.data(), 256 * sizeof(__nv_bfloat16));
    }
    std::vector<__nv_bfloat16> hQ(16 * 256, bf(0.0f));
    hQ[0] = bf(1.0f);
    __nv_bfloat16* dQ = (__nv_bfloat16*)xalloc(hQ.size() * sizeof(__nv_bfloat16));
    xcopy_h2d(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16));
    std::vector<int> hTop(512, -1);
    hTop[0] = POS / 4;
    int* dTop = (int*)xalloc(512 * sizeof(int));
    xcopy_h2d(dTop, hTop.data(), 512 * sizeof(int));
    float* dO = (float*)xalloc(256 * sizeof(float));
    float* dM = (float*)xalloc(sizeof(float));
    float* dL = (float*)xalloc(sizeof(float));
    k_qsa_splitkv_stage1_iq<0><<<dim3(1, 1, 1), 256>>>(
        dQ, dK, dV, nullptr, nullptr, dTop, dO, dM, dL, nullptr, POS, 1);
    check(cudaDeviceSynchronize(), "stage1 long-offset");

    // Two processed items (group token + tail token), both the POS row:
    // score = 0.0625, V = 1 everywhere -> unnormalized part_O = 2 (see stage1
    // semantics above), part_m = 0.0625, part_l = 2.
    std::vector<float> o(256);
    xcopy_d2h(o.data(), dO, 256 * sizeof(float));
    for (int d = 0; d < 256; ++d) expect_near(o[d], 2.0, 1e-4, "long.splitkv part_O", d);
    float hm = 0, hl = 0;
    xcopy_d2h(&hm, dM, sizeof(float));
    xcopy_d2h(&hl, dL, sizeof(float));
    expect_near(hm, 0.0625, 1e-6, "long.splitkv part_m", 0);
    expect_near(hl, 2.0, 1e-5, "long.splitkv part_l", 0);
    std::printf("sm75_kv64_test: long-offset split-KV read PASS\n");

    xfree(dK); xfree(dV); xfree(d_qraw); xfree(d_kraw); xfree(d_vraw);
    xfree(d_idxqk); xfree(d_tail); xfree(d_qout); xfree(d_gate);
    xfree(d_iqs8); xfree(d_iqsc); xfree(d_grp); xfree(d_grpsc);
    xfree(d_qn); xfree(d_kn); xfree(d_iqn); xfree(d_ikn);
    xfree(dQ); xfree(dTop); xfree(dO); xfree(dM); xfree(dL);
}

int main() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "device props");
    std::printf("sm75_kv64_test: GPU %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    test_short();
    test_long_offset();
    std::printf("sm75_kv64_test: PASS\n");
    return 0;
}
