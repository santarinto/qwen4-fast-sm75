// Independent check for q4_sample::k_logits_topk64_stage1/2 (csrc/sampling.cuh).
// CPU reference: top64 by (value desc, id asc) after the kernel's clamp.
// Modes: no arg = full functional test; "race" = limited B=2 batch for racecheck.
#include "sampling.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace q4_sample;

static int failures = 0;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__);                  \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

static float clampv(float v) {
    if (!(v > -1e37f)) v = -1e37f;
    if (v == 0.0f) v = 0.0f; // normalize -0 so CPU (value,id) order matches sortable key
    return v;
}

struct Cand { float v; int id; };
static std::vector<Cand> cpu_top64(const float* row) {
    std::vector<Cand> a;
    a.reserve(SAMPLE_VOCAB_SIZE);
    for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i) a.push_back({clampv(row[i]), i});
    std::sort(a.begin(), a.end(), [](const Cand& x, const Cand& y) {
        if (x.v != y.v) return x.v > y.v;
        return x.id < y.id;
    });
    a.resize(SAMPLE_TOPK);
    return a;
}

static std::vector<float> make_row(int kind) {
    std::vector<float> r(SAMPLE_VOCAB_SIZE);
    if (kind == 0) { // fixed random + NaN/-inf sentinels (clamped to -1e37)
        std::mt19937 rng(20261213u);
        std::uniform_real_distribution<float> d(-10.0f, 10.0f);
        for (auto& v : r) v = d(rng);
        r[7] = NAN; r[9] = -INFINITY; r[11] = -1e38f;
    } else if (kind == 1) { // all equal: stage1 pass-B ties + stage2 rare tie-break
        std::fill(r.begin(), r.end(), 1.0f);
    } else if (kind == 2) { // threshold ties spread over every partition
        for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i) {
            int off = i % SAMPLE_PART_LEN;
            r[i] = (off < 32) ? 5.0f : (off < 64) ? 3.0f : 1.0f - 0.0001f * off;
        }
    } else if (kind == 3) { // 63 distinct above, ids 63..199 tied for 64th place
        for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i)
            r[i] = (i < 63) ? 10.0f - 0.01f * i : (i < 200) ? 1.0f : -0.001f * i;
    } else { // kind 4: 32 above max, then 468-way tie in first partition only
        for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i)
            r[i] = (i < 32) ? 5.0f : (i < 500) ? 3.0f : -0.001f * i;
    }
    return r;
}

static bool run_gpu(const std::vector<std::vector<float>>& rows,
                    std::vector<float>& out_v, std::vector<int>& out_i,
                    std::vector<int64_t>& argmax) {
    const int B = (int)rows.size();
    const int M = SAMPLE_TOPK_PARTS * SAMPLE_TOPK;
    float *d_logits = nullptr, *d_pv = nullptr, *d_ov = nullptr;
    int *d_pi = nullptr, *d_oi = nullptr;
    int64_t* d_am = nullptr;
    cudaMalloc(&d_logits, (size_t)B * SAMPLE_VOCAB_SIZE * sizeof(float));
    cudaMalloc(&d_pv, (size_t)B * M * sizeof(float));
    cudaMalloc(&d_pi, (size_t)B * M * sizeof(int));
    cudaMalloc(&d_ov, (size_t)B * SAMPLE_TOPK * sizeof(float));
    cudaMalloc(&d_oi, (size_t)B * SAMPLE_TOPK * sizeof(int));
    cudaMalloc(&d_am, (size_t)B * sizeof(int64_t));
    for (int b = 0; b < B; ++b)
        cudaMemcpy(d_logits + (size_t)b * SAMPLE_VOCAB_SIZE, rows[b].data(),
                   SAMPLE_VOCAB_SIZE * sizeof(float), cudaMemcpyHostToDevice);
    k_logits_topk64_stage1<<<dim3(SAMPLE_TOPK_PARTS, B), 256>>>(d_logits, d_pv, d_pi);
    k_logits_topk64_stage2<<<B, 256>>>(d_pv, d_pi, d_ov, d_oi, d_am);
    bool ok = (cudaDeviceSynchronize() == cudaSuccess);
    out_v.assign((size_t)B * SAMPLE_TOPK, 0.0f);
    out_i.assign((size_t)B * SAMPLE_TOPK, -1);
    argmax.assign(B, -1);
    cudaMemcpy(out_v.data(), d_ov, (size_t)B * SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_i.data(), d_oi, (size_t)B * SAMPLE_TOPK * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(argmax.data(), d_am, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_pv); cudaFree(d_pi);
    cudaFree(d_ov); cudaFree(d_oi); cudaFree(d_am);
    return ok;
}

static void check_rows(const std::vector<std::vector<float>>& rows, const char* tag) {
    std::vector<float> ov; std::vector<int> oi; std::vector<int64_t> am;
    CHECK(run_gpu(rows, ov, oi, am), "%s: kernel launch/sync failed", tag);
    for (size_t b = 0; b < rows.size(); ++b) {
        auto ref = cpu_top64(rows[b].data());
        for (int k = 0; k < SAMPLE_TOPK; ++k) {
            float gv = ov[b * SAMPLE_TOPK + k];
            int gi = oi[b * SAMPLE_TOPK + k];
            if (!(gv == ref[k].v && gi == ref[k].id)) {
                CHECK(false, "%s row%zu k=%d gpu(v=%g,id=%d) cpu(v=%g,id=%d)",
                      tag, b, k, gv, gi, ref[k].v, ref[k].id);
                break;
            }
        }
        CHECK(am[b] == ref[0].id, "%s row%zu argmax gpu=%lld cpu=%d",
              tag, b, (long long)am[b], ref[0].id);
    }
    std::printf("%s: %zu rows vs CPU top64 done\n", tag, rows.size());
}

// Independent double-precision top_k -> temp softmax -> top_p recomputation.
static void check_dist(const float* vals, const int* ids, const SampleConfig& cfg, const char* tag) {
    SampleDist d = build_sample_dist(vals, ids, cfg);
    if (cfg.temp <= 0.0f) {
        CHECK(d.n == 1 && d.ids[0] == ids[0] && d.probs[0] == 1.0f, "%s greedy dist", tag);
        return;
    }
    int K = (cfg.top_k > 0 && cfg.top_k < SAMPLE_TOPK) ? cfg.top_k : SAMPLE_TOPK;
    double inv_t = 1.0 / (double)cfg.temp, vmax = vals[0], sum = 0.0, tmp[SAMPLE_TOPK];
    for (int i = 0; i < K; ++i) { tmp[i] = std::exp((vals[i] - vmax) * inv_t); sum += tmp[i]; }
    int keep = K;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < K; ++i) { cum += tmp[i] / sum; if (cum >= cfg.top_p) { keep = i + 1; break; } }
    }
    double sum2 = 0.0;
    for (int i = 0; i < keep; ++i) sum2 += tmp[i];
    CHECK(d.n == keep, "%s n gpu=%d cpu=%d", tag, d.n, keep);
    double psum = 0.0;
    for (int i = 0; i < keep && i < d.n; ++i) {
        double p = tmp[i] / sum2;
        psum += d.probs[i];
        CHECK(d.ids[i] == ids[i] && std::fabs(d.probs[i] - p) < 1e-6,
              "%s i=%d gpu(id=%d,p=%g) cpu(id=%d,p=%g)", tag, i, d.ids[i], d.probs[i], ids[i], p);
    }
    CHECK(std::fabs(psum - 1.0) < 1e-5, "%s prob sum=%g", tag, psum);
}

int main(int argc, char** argv) {
    bool race = (argc > 1 && std::strcmp(argv[1], "race") == 0);
    std::vector<std::vector<float>> rows;
    if (race) {
        rows = {make_row(0), make_row(1)}; // random (stage2 common+tied) & all-equal (rare)
        check_rows(rows, "race-batch");
        std::printf("%s\n", failures ? "RACE-BATCH FAIL" : "RACE-BATCH PASS");
        return failures ? 1 : 0;
    }

    for (int k = 0; k < 5; ++k) rows.push_back(make_row(k));
    check_rows(rows, "full");

    // Spot-check hand-derived tie expectations (also implied by CPU ref above).
    {
        std::vector<float> ov; std::vector<int> oi; std::vector<int64_t> am;
        run_gpu(rows, ov, oi, am);
        CHECK(oi[1 * SAMPLE_TOPK + 63] == 63, "all-equal last id=%d want 63", oi[1 * SAMPLE_TOPK + 63]);
        CHECK(oi[2 * SAMPLE_TOPK + 32] == SAMPLE_PART_LEN,
              "spread-ties [32]=%d want %d", oi[2 * SAMPLE_TOPK + 32], SAMPLE_PART_LEN);
        CHECK(oi[3 * SAMPLE_TOPK + 63] == 63, "threshold-tie last id=%d want 63", oi[3 * SAMPLE_TOPK + 63]);
        CHECK(oi[4 * SAMPLE_TOPK + 63] == 63, "partition-tie last id=%d want 63", oi[4 * SAMPLE_TOPK + 63]);

        const float* vals = &ov[0];
        const int* ids = &oi[0];
        check_dist(vals, ids, SampleConfig{0.0f, 1.0f, 0, 42}, "greedy");
        check_dist(vals, ids, SampleConfig{0.7f, 0.9f, 0, 42}, "temp0.7/top_p0.9");
        check_dist(vals, ids, SampleConfig{2.0f, 1.0f, 5, 42}, "temp2/top_k5");
        check_dist(vals, ids, SampleConfig{1.0f, 0.5f, 0, 42}, "temp1/top_p0.5");

        // Empirical temp>0 distribution + speculative-rejection sanity (fixed seeds).
        SampleDist d = build_sample_dist(vals, ids, SampleConfig{0.7f, 0.9f, 0, 42});
        if (d.n > 1) {
            const int N = 200000;
            std::mt19937_64 rng(42);
            std::vector<int> cnt(d.n, 0);
            for (int t = 0; t < N; ++t) {
                int64_t tok = sample_from_dist(d, rng);
                for (int i = 0; i < d.n; ++i) if (d.ids[i] == tok) { cnt[i]++; break; }
            }
            double maxdev = 0.0;
            for (int i = 0; i < d.n; ++i)
                maxdev = std::max(maxdev, std::fabs((double)cnt[i] / N - d.probs[i]));
            CHECK(maxdev < 0.01, "empirical freq maxdev=%g (n=%d)", maxdev, d.n);
            std::printf("empirical: n=%d maxdev=%g over %d draws\n", d.n, maxdev, N);

            std::mt19937_64 rng2(123);
            const int T = 60000;
            int accepts = 0;
            for (int t = 0; t < T; ++t) {
                int64_t rej = -1;
                if (spec_verify_sample(d, d.ids[0], rng2, rej)) ++accepts;
                else CHECK(rej != d.ids[0] && (rej >= 0 && rej < SAMPLE_VOCAB_SIZE), "reject tok=%lld", (long long)rej);
            }
            double rate = (double)accepts / T;
            CHECK(std::fabs(rate - d.probs[0]) < 0.01,
                  "spec accept rate=%g want p0=%g", rate, (double)d.probs[0]);
            std::printf("spec_verify: accept rate=%g p0=%g over %d trials\n", rate, (double)d.probs[0], T);
        }
    }

    std::printf("%s (failures=%d)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
