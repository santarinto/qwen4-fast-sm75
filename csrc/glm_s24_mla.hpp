#pragma once
// CPU short absorbed MLA for GLM-5.3-Flash S24 layer 3.
#include "glm_s24_dense.hpp"
#include "glm_s24_route_order.hpp"

#include <limits>

namespace q4iq::glm_s24 {

constexpr int mla_q_rank = 1536;
constexpr int mla_kv_rank = 512;
constexpr int mla_head_count = 64;
constexpr int mla_head_width = 256;
constexpr int mla_query_width = mla_head_count * mla_head_width;
constexpr int mla_prefix_limit = 16;

struct MlaWeights {
    std::vector<std::array<QueryBlock, 16>> qa, kva;
    std::vector<std::array<QueryBlock, 6>> qb;
    std::vector<std::array<QueryBlock, 64>> output;
    std::vector<block_q6_K_wire> kb, vb;
    std::vector<float> qnorm, kvnorm;
};

struct MlaState {
    std::array<std::array<float, mla_kv_rank>, mla_prefix_limit> kv{};
    int length = 0;
};

struct MlaTrace {
    std::array<float, mla_q_rank> qr;
    std::array<float, mla_kv_rank> kv;
    Hidden output;
};
static_assert(sizeof(MlaTrace) == (mla_q_rank + mla_kv_rank + width) * sizeof(float));

inline void mla_step(const MlaWeights& w, const Hidden& x, MlaState& state, MlaTrace& t) {
    if (state.length < 0 || state.length > mla_prefix_limit)
        throw std::runtime_error("invalid MLA state length");
    if (state.length == mla_prefix_limit)
        throw std::runtime_error("MLA state capacity exceeded");

    if (w.qa.size() != std::size_t(mla_q_rank))
        throw std::runtime_error("bad MLA q_a dimensions");
    if (w.kva.size() != std::size_t(mla_kv_rank))
        throw std::runtime_error("bad MLA kv_a dimensions");
    if (w.qb.size() != std::size_t(mla_query_width))
        throw std::runtime_error("bad MLA q_b dimensions");
    if (w.output.size() != std::size_t(width))
        throw std::runtime_error("bad MLA output dimensions");
    if (w.qnorm.size() != std::size_t(mla_q_rank))
        throw std::runtime_error("bad MLA q_norm dimensions");
    if (w.kvnorm.size() != std::size_t(mla_kv_rank))
        throw std::runtime_error("bad MLA kv_norm dimensions");
    constexpr std::size_t kb_per_head = std::size_t(mla_kv_rank) * (mla_head_width / 256);
    constexpr std::size_t vb_per_head = std::size_t(mla_head_width) * (mla_kv_rank / 256);
    if (w.kb.size() != std::size_t(mla_head_count) * kb_per_head)
        throw std::runtime_error("bad MLA k_b dimensions");
    if (w.vb.size() != std::size_t(mla_head_count) * vb_per_head)
        throw std::runtime_error("bad MLA v_b dimensions");

    for (float v : w.qnorm)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite MLA q_norm");
    for (float v : w.kvnorm)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite MLA kv_norm");
    for (float v : x)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite MLA input");
    for (int pos = 0; pos < state.length; ++pos)
        for (float v : state.kv[pos])
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite MLA state");

    std::array<detail::QueryActivation, width / 256> encoded_x;
    for (std::size_t i = 0; i < encoded_x.size(); ++i)
        encoded_x[i] = detail::encode_query_block(x.data() + i * 256);

    std::array<float, mla_q_rank> qr_raw;
    for (int r = 0; r < mla_q_rank; ++r) {
        qr_raw[r] = detail::query_dot(w.qa[r], encoded_x);
        if (!std::isfinite(qr_raw[r])) throw std::runtime_error("nonfinite MLA q_a projection");
    }
    std::array<float, mla_kv_rank> kv_raw;
    for (int r = 0; r < mla_kv_rank; ++r) {
        kv_raw[r] = detail::query_dot(w.kva[r], encoded_x);
        if (!std::isfinite(kv_raw[r])) throw std::runtime_error("nonfinite MLA kv_a projection");
    }

    const float q_scale = detail::inv_rms(qr_raw);
    for (int i = 0; i < mla_q_rank; ++i) {
        t.qr[i] = qr_raw[i] * q_scale * w.qnorm[i];
        if (!std::isfinite(t.qr[i])) throw std::runtime_error("nonfinite MLA q_a output");
    }
    const float kv_scale = detail::inv_rms(kv_raw);
    for (int i = 0; i < mla_kv_rank; ++i) {
        t.kv[i] = kv_raw[i] * kv_scale * w.kvnorm[i];
        if (!std::isfinite(t.kv[i])) throw std::runtime_error("nonfinite MLA kv_a output");
    }

    std::array<detail::QueryActivation, mla_q_rank / 256> encoded_qr;
    for (std::size_t i = 0; i < encoded_qr.size(); ++i)
        encoded_qr[i] = detail::encode_query_block(t.qr.data() + i * 256);

    std::array<float, mla_query_width> values;
    std::array<const float*, mla_prefix_limit> prefix{};
    for (int pos = 0; pos < state.length; ++pos) prefix[pos] = state.kv[pos].data();
    prefix[state.length] = t.kv.data();
    const int prefix_length = state.length + 1;

    for (int h = 0; h < mla_head_count; ++h) {
        std::array<float, mla_head_width> q;
        for (int j = 0; j < mla_head_width; ++j) {
            q[j] = detail::query_dot(w.qb[h * mla_head_width + j], encoded_qr);
            if (!std::isfinite(q[j])) throw std::runtime_error("nonfinite MLA q_b projection");
        }
        std::array<float, mla_kv_rank> absorbed;
        detail::q6_project<mla_head_width, mla_kv_rank>(
            w.kb.data() + std::size_t(h) * kb_per_head, q, absorbed);

        // At most four complete four-token groups. All fit into the 512
        // selected groups, and the incomplete tail stays in time order.
        std::array<float, mla_prefix_limit> scores{};
        float peak = -std::numeric_limits<float>::infinity();
        for (int pos = 0; pos < prefix_length; ++pos) {
            const float score = detail::prefill_dot(absorbed, prefix[pos]) / 16.f;
            if (!std::isfinite(score)) throw std::runtime_error("nonfinite MLA latent score");
            scores[pos] = score;
            peak = std::max(peak, score);
        }
        std::array<float, mla_prefix_limit> probs{};
        for (int pos = 0; pos < prefix_length; ++pos) {
            probs[pos] = detail::activation_exp(scores[pos] - peak);
            if (!std::isfinite(probs[pos])) throw std::runtime_error("nonfinite MLA latent softmax");
        }
        // GGML accumulates AVX2 softmax sums in double, one vector at a time.
        std::array<float, 8> first{}, second{};
        std::copy_n(probs.begin(), 8, first.begin());
        std::copy_n(probs.begin() + 8, 8, second.begin());
        const double sum = double(detail::sum8(first)) + detail::sum8(second);
        if (!std::isfinite(sum) || sum <= 0.f) throw std::runtime_error("nonfinite MLA latent softmax");
        const float scale = float(1.0 / sum);
        for (int pos = 0; pos < prefix_length; ++pos) probs[pos] *= scale;

        std::array<float, mla_kv_rank> combined;
        for (int d = 0; d < mla_kv_rank; ++d) {
            std::array<float, 8> products{};
            for (int pos = 0; pos < prefix_length; ++pos)
                products[pos % 8] = std::fma(probs[pos], prefix[pos][d], products[pos % 8]);
            const float value = detail::sum8(products);
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite MLA latent output");
            combined[d] = value;
        }

        std::array<float, mla_head_width> head_output;
        detail::q6_project<mla_kv_rank, mla_head_width>(
            w.vb.data() + std::size_t(h) * vb_per_head, combined, head_output);
        for (int j = 0; j < mla_head_width; ++j)
            values[h * mla_head_width + j] = head_output[j];
    }

    std::array<detail::QueryActivation, mla_query_width / 256> encoded_values;
    for (std::size_t i = 0; i < encoded_values.size(); ++i)
        encoded_values[i] = detail::encode_query_block(values.data() + i * 256);
    for (int j = 0; j < width; ++j) {
        t.output[j] = detail::query_dot(w.output[j], encoded_values);
        if (!std::isfinite(t.output[j])) throw std::runtime_error("nonfinite MLA attention output");
    }

    state.kv[state.length] = t.kv;
    ++state.length;
}

struct RouterWeights {
    AttentionWeights attention;
    MlaWeights mla;
    AttentionWeights ffn = ffn_mix_weights();
    std::vector<float> gate, bias;
};

struct Routing {
    Hidden norm;
    std::array<float, 288> logits;
    std::array<int32_t, 8> ids;
    std::array<float, 8> weights;
};
struct RouterTrace {
    MlaTrace attention;
    Routing routing;
};
static_assert(sizeof(RouterTrace) == sizeof(MlaTrace) + (width + 288 + 16) * sizeof(float));

inline void select_router(const std::array<float, 288>& prob, const float* bias,
                          int32_t* ids) {
    std::array<float, 288> score;
    for (int i = 0; i < 288; ++i)
        score[i] = prob[i] + bias[i];
    gpu::route_order::select(score.data(), ids);
}

// MLA and KDA supply the same projected attention width to the MoE.
inline void route_projected(const RouterWeights& w, const Input& residual, const Hidden& projected,
                            Routing& t, Input& mid, AttentionInput& mix) {
    detail::merge_streams(residual, mix, projected, mid);
    prepare_attention(w.ffn, mid, mix);
    t.norm = mix.norm;

    std::array<float, 288> prob;
    for (int i = 0; i < 288; ++i) {
        t.logits[i] = detail::prefill_dot(t.norm, w.gate.data() + i * width);
        if (!std::isfinite(t.logits[i])) throw std::runtime_error("nonfinite router logit");
        prob[i] = detail::logistic(t.logits[i]);
    }
    // Selection bias affects rank only. The normalized weights use raw probabilities.
    // Match the pinned GGML/libstdc++ unstable argsort permutation on ties exactly.
    select_router(prob, w.bias.data(), t.ids.data());
    double sum = 0;
    for (int j = 0; j < 8; ++j)
        sum += prob[t.ids[j]];
    for (int j = 0; j < 8; ++j)
        t.weights[j] = (prob[t.ids[j]] / std::max(float(sum), 0x1p-14f)) * 2.5f;
}

} // namespace q4iq::glm_s24
