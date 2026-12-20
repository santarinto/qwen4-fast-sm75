// CPU oracle test for TP2 Top-64 sampling math (Q4SM-79):
//  - mirrors f32_to_sortable_u32 + -0.0f normalization
//  - mirrors rank-local stage1/stage2 + cross-rank disjoint k_tp2_lm_topk64_merge
//  - verifies exact match with full-vocab descending top-64 (ties broken by lowest id)
//  - verifies single-controller RNG equivalence between TP2 nospec and linear dflash2
//  - verifies static invariants of Tp2LmPair / TP2_LM_ROWS / TP2_SAMPLE_TOPK_PARTS

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int VOCAB_SIZE = 248320;
constexpr int TP2_LM_ROWS = VOCAB_SIZE / 2;          // 124160
constexpr int SAMPLE_TOPK = 64;
constexpr int SAMPLE_PART_LEN = 3880;
constexpr int TP2_SAMPLE_TOPK_PARTS = 32;

static_assert(TP2_LM_ROWS * 2 == VOCAB_SIZE);
static_assert(TP2_SAMPLE_TOPK_PARTS * SAMPLE_PART_LEN == TP2_LM_ROWS);

struct alignas(8) Tp2LmPair {
    float v;
    int id;
};
static_assert(sizeof(Tp2LmPair) == 8);
static_assert(8 * SAMPLE_TOPK * sizeof(Tp2LmPair) == 4096);

inline uint32_t f32_to_sortable_u32(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

inline bool tp2_lm_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline float norm_logit(float v) {
    if (!(v > -1e37f)) v = -1e37f;
    if (v == 0.0f) v = 0.0f;
    return v;
}

std::vector<Tp2LmPair> rank_topk64(const std::vector<float>& half_logits, int base_id) {
    assert((int)half_logits.size() == TP2_LM_ROWS);
    std::vector<Tp2LmPair> part_winners;
    part_winners.reserve(TP2_SAMPLE_TOPK_PARTS * SAMPLE_TOPK);

    // Mirror stage1: 32 partitions of 3880 elements each.
    for (int p = 0; p < TP2_SAMPLE_TOPK_PARTS; ++p) {
        int base = p * SAMPLE_PART_LEN;
        std::vector<Tp2LmPair> chunk;
        chunk.reserve(SAMPLE_PART_LEN);
        for (int i = 0; i < SAMPLE_PART_LEN; ++i) {
            float v = norm_logit(half_logits[base + i]);
            chunk.push_back({v, base_id + base + i});
        }
        std::sort(chunk.begin(), chunk.end(), [](const Tp2LmPair& a, const Tp2LmPair& b) {
            return tp2_lm_better(a.v, a.id, b.v, b.id);
        });
        for (int k = 0; k < SAMPLE_TOPK; ++k) part_winners.push_back(chunk[k]);
    }

    // Mirror stage2: exact top-64 across 32 * 64 = 2048 winners sorted by tp2_lm_better.
    std::sort(part_winners.begin(), part_winners.end(), [](const Tp2LmPair& a, const Tp2LmPair& b) {
        return tp2_lm_better(a.v, a.id, b.v, b.id);
    });
    part_winners.resize(SAMPLE_TOPK);
    return part_winners;
}

std::vector<Tp2LmPair> merge_topk64(const std::vector<Tp2LmPair>& a, const std::vector<Tp2LmPair>& b) {
    assert((int)a.size() == SAMPLE_TOPK && (int)b.size() == SAMPLE_TOPK);
    std::vector<Tp2LmPair> out(SAMPLE_TOPK, {-1e37f, -1});
    for (int tid = 0; tid < 2 * SAMPLE_TOPK; ++tid) {
        const bool is_b = (tid >> 6) != 0;
        const int idx = tid & (SAMPLE_TOPK - 1);
        const Tp2LmPair me = is_b ? b[idx] : a[idx];
        const auto& other = is_b ? a : b;
        int lo = 0, hi = SAMPLE_TOPK;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (tp2_lm_better(other[mid].v, other[mid].id, me.v, me.id)) lo = mid + 1;
            else hi = mid;
        }
        const int rank = idx + lo;
        if (rank < SAMPLE_TOPK) {
            assert(out[rank].id == -1); // bijection check
            out[rank] = me;
        }
    }
    return out;
}

std::vector<Tp2LmPair> full_vocab_oracle(const std::vector<float>& logits) {
    std::vector<Tp2LmPair> all;
    all.reserve(VOCAB_SIZE);
    for (int i = 0; i < VOCAB_SIZE; ++i) {
        all.push_back({norm_logit(logits[i]), i});
    }
    std::sort(all.begin(), all.end(), [](const Tp2LmPair& a, const Tp2LmPair& b) {
        return tp2_lm_better(a.v, a.id, b.v, b.id);
    });
    all.resize(SAMPLE_TOPK);
    return all;
}

void assert_exact_pair_match(const std::vector<Tp2LmPair>& got, const std::vector<Tp2LmPair>& ref, const char* label) {
    assert(got.size() == ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i].v, &ref[i].v, sizeof(float)) != 0 || got[i].id != ref[i].id) {
            std::fprintf(stderr, "FAIL %s at idx=%zu: got=(%.9g,%d) ref=(%.9g,%d)\n",
                         label, i, got[i].v, got[i].id, ref[i].v, ref[i].id);
            std::abort();
        }
    }
}

void test_neg_zero_sortable_key() {
    float pz = +0.0f;
    float nz = -0.0f;
    assert(std::memcmp(&pz, &nz, sizeof(float)) != 0);
    float npz = norm_logit(pz);
    float nnz = norm_logit(nz);
    assert(std::memcmp(&npz, &nnz, sizeof(float)) == 0);
    assert(f32_to_sortable_u32(npz) == f32_to_sortable_u32(nnz));
    assert(f32_to_sortable_u32(norm_logit(-1e-6f)) < f32_to_sortable_u32(npz));
    assert(f32_to_sortable_u32(npz) < f32_to_sortable_u32(norm_logit(+1e-6f)));
    assert(norm_logit(std::numeric_limits<float>::quiet_NaN()) == -1e37f);
    assert(norm_logit(-std::numeric_limits<float>::infinity()) == -1e37f);
}

void test_random_and_tie_merges() {
    std::mt19937 rng(20261219u);
    std::normal_distribution<float> nd(0.0f, 5.0f);

    // Case 1: Random full vocab with injected NaN/-inf/+0/-0.
    std::vector<float> logits(VOCAB_SIZE);
    for (int i = 0; i < VOCAB_SIZE; ++i) logits[i] = nd(rng);
    logits[17] = std::numeric_limits<float>::quiet_NaN();
    logits[124160 + 5] = -std::numeric_limits<float>::infinity();
    logits[124159] = -0.0f;
    logits[124160] = +0.0f;

    std::vector<float> h0(logits.begin(), logits.begin() + TP2_LM_ROWS);
    std::vector<float> h1(logits.begin() + TP2_LM_ROWS, logits.end());
    auto r0 = rank_topk64(h0, 0);
    auto r1 = rank_topk64(h1, TP2_LM_ROWS);
    auto m0 = merge_topk64(r0, r1);
    auto m1 = merge_topk64(r1, r0);
    auto oracle = full_vocab_oracle(logits);
    assert_exact_pair_match(m0, oracle, "random-r0");
    assert_exact_pair_match(m1, oracle, "random-r1");
    assert(m0[0].id == oracle[0].id);

    // Case 2: Heavy cross-rank ties at +0.0f / -0.0f and equal top value.
    std::fill(logits.begin(), logits.end(), -10.0f);
    for (int i = 0; i < 50; ++i) {
        logits[1000 + i * 2000] = (i % 2 == 0) ? -0.0f : +0.0f;
        logits[TP2_LM_ROWS + 1000 + i * 2000] = (i % 2 == 0) ? +0.0f : -0.0f;
    }
    logits[500] = 3.25f;
    logits[TP2_LM_ROWS + 500] = 3.25f;
    logits[TP2_LM_ROWS + 1234] = 3.25f;
    logits[900] = 3.25f;
    h0.assign(logits.begin(), logits.begin() + TP2_LM_ROWS);
    h1.assign(logits.begin() + TP2_LM_ROWS, logits.end());
    r0 = rank_topk64(h0, 0);
    r1 = rank_topk64(h1, TP2_LM_ROWS);
    m0 = merge_topk64(r0, r1);
    m1 = merge_topk64(r1, r0);
    oracle = full_vocab_oracle(logits);
    assert_exact_pair_match(m0, oracle, "ties-r0");
    assert_exact_pair_match(m1, oracle, "ties-r1");
    assert(m0[0].id == 500 && m0[1].id == 900 && m0[2].id == TP2_LM_ROWS + 500);

    // Case 3: All winners strictly in rank1 half.
    std::fill(logits.begin(), logits.end(), -100.0f);
    for (int i = 0; i < 80; ++i) logits[TP2_LM_ROWS + 40000 + i] = 10.0f + (float)i * 0.01f;
    h0.assign(logits.begin(), logits.begin() + TP2_LM_ROWS);
    h1.assign(logits.begin() + TP2_LM_ROWS, logits.end());
    r0 = rank_topk64(h0, 0);
    r1 = rank_topk64(h1, TP2_LM_ROWS);
    m0 = merge_topk64(r0, r1);
    m1 = merge_topk64(r1, r0);
    oracle = full_vocab_oracle(logits);
    assert_exact_pair_match(m0, oracle, "rank1-only-r0");
    assert_exact_pair_match(m1, oracle, "rank1-only-r1");
}

void test_single_rng_stream_linear_spec_equivalence() {
    auto sample_step = [](std::mt19937_64& rng) -> int {
        return (int)(rng() % 5ULL);
    };
    const std::vector<int> target_draws = {
        3, 1, 4, 1, 0, 2, 2, 4, 3, 0, 1, 1, 2, 3, 4, 0, 2, 1, 3, 3
    };
    // Nospec: 1 RNG call per emitted token.
    std::mt19937_64 rng_ns(42ULL);
    std::vector<int> ns_out;
    for (size_t i = 0; i < target_draws.size(); ++i) ns_out.push_back(sample_step(rng_ns));

    // Linear dflash2 (deterministic draft): also 1 RNG call per emitted token,
    // advancing RNG only on accepted prefix + first mismatch.
    std::mt19937_64 rng_df(42ULL);
    std::mt19937_64 rng_draft(99ULL);
    std::vector<int> df_out;
    while (df_out.size() < ns_out.size()) {
        int T = std::min<int>(8, (int)(ns_out.size() - df_out.size()));
        int draft[8] = {0};
        for (int k = 1; k < T; ++k) draft[k] = (int)(rng_draft() % 5ULL);
        int n_acc = 1;
        int emitted[8] = {0};
        for (int k = 0; k < T; ++k) {
            int pred = sample_step(rng_df);
            emitted[k] = pred;
            if (k + 1 < T && pred == draft[k + 1]) n_acc++;
            else break;
        }
        for (int k = 0; k < n_acc; ++k) df_out.push_back(emitted[k]);
    }
    assert(ns_out == df_out);
}

void test_tiny_positive_temperature_stays_finite() {
    auto eval_two = [](float v0, float v1, float temp) -> std::pair<float, float> {
        double inv_t = 1.0 / (double)temp;
        double p0 = std::exp((double)(v0 - v0) * inv_t);
        double p1 = std::exp((double)(v1 - v0) * inv_t);
        double sum = p0 + p1;
        return {(float)(p0 / sum), (float)(p1 / sum)};
    };
    for (float t : {1e-37f, 1e-39f, std::numeric_limits<float>::denorm_min()}) {
        auto [p0, p1] = eval_two(0.0f, -1.0f, t);
        assert(std::isfinite(p0) && std::isfinite(p1));
        assert(p0 == 1.0f && p1 == 0.0f);
    }
}

} // namespace

int main() {
    test_neg_zero_sortable_key();
    test_random_and_tie_merges();
    test_single_rng_stream_linear_spec_equivalence();
    test_tiny_positive_temperature_stays_finite();
    std::printf("sm75_tp2_sampling_test: PASS\n");
    return 0;
}
