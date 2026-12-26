#pragma once
#include "glm_s24_kda.hpp"
#include "moe_q6k_stile.hpp"

namespace q4iq::glm_s24 {

constexpr int dense_width = 12288;

inline AttentionWeights ffn_mix_weights() {
    return {
        {"hc_ffn_fn.weight", streams * width, 24},
        {"hc_ffn_base.weight", 24, 1},
        {"hc_ffn_scale.weight", 3, 1},
        {"ffn_norm.weight", width, 1}
    };
}

struct DenseWeights {
    AttentionWeights mix = ffn_mix_weights();
    std::vector<block_q6_K_wire> gate, up, down;
};

struct DenseTrace {
    Input mid;
    Hidden norm;
    Input output;
};
static_assert(sizeof(DenseTrace) == (2 * streams + 1) * width * sizeof(float));

namespace detail {

inline void merge_streams(const Input& residual, const AttentionInput& mix, const Hidden& x, Input& out) {
    for (int dst = 0; dst < streams; ++dst) {
        for (int j = 0; j < width; ++j) {
            float v = mix.post[dst] * x[j];
            for (int src = 0; src < streams; ++src)
                v += residual[src * width + j] * mix.comb[src * streams + dst];
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite mHC residual");
            out[dst * width + j] = v;
        }
    }
}

template<std::size_t N, std::size_t M>
inline void q6_project(const block_q6_K_wire* w, const std::array<float, N>& x,
                       std::array<float, M>& out) {
    static_assert(N % 256 == 0);
    constexpr std::size_t blocks = N / 256;
    std::array<QueryActivation, blocks> encoded;
    for (std::size_t b = 0; b < blocks; ++b)
        encoded[b] = encode_query_block(x.data() + b * 256);
    for (std::size_t j = 0; j < M; ++j) {
        float lanes[8]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto& row = w[j * blocks + b];
            const auto& a = encoded[b];
            const float d = a.d * scale(row.d, "nonfinite FFN Q6_K scale");
            int sums[8]{};
            // AVX2 accumulates unsigned products in groups of four but
            // subtracts the zero point in groups of 32 before the FP32 FMA.
            for (int k = 0; k < 256; ++k) {
                const int scaled = row.scales[k / 16] * a.codes[k];
                sums[(k % 32) / 4] += q6k_wire_code(row, k) * scaled;
                sums[k / 32] -= 32 * scaled;
            }
            for (int i = 0; i < 8; ++i) lanes[i] = std::fma(d, float(sums[i]), lanes[i]);
        }
        for (int n = 4; n; n /= 2)
            for (int i = 0; i < n; ++i) lanes[i] += lanes[i+n];
        if (!std::isfinite(lanes[0])) throw std::runtime_error("nonfinite Q6_K projection");
        out[j] = lanes[0];
    }
}

template<std::size_t N, std::size_t M>
inline void q6_project(const std::vector<block_q6_K_wire>& w, const std::array<float, N>& x,
                       std::array<float, M>& out) {
    static_assert(N % 256 == 0);
    constexpr std::size_t blocks = N / 256;
    if (w.size() != blocks * M) throw std::runtime_error("bad Q6_K dimensions");
    q6_project<N, M>(w.data(), x, out);
}

} // namespace detail

inline void dense_step(const DenseWeights& w, const Input& residual, const AttentionInput& attn,
                       const Hidden& projected, DenseTrace& t) {
    detail::merge_streams(residual, attn, projected, t.mid);
    AttentionInput ffn;
    prepare_attention(w.mix, t.mid, ffn);
    t.norm = ffn.norm;
    std::array<float, dense_width> gate, up;
    detail::q6_project(w.gate, t.norm, gate);
    detail::q6_project(w.up, t.norm, up);
    for (int i = 0; i < dense_width; ++i) {
        const float x = std::min(gate[i], 10.f);
        gate[i] = x / (1.f + std::exp(-x)) * std::clamp(up[i], -10.f, 10.f);
    }
    Hidden down;
    detail::q6_project(w.down, gate, down);
    detail::merge_streams(t.mid, ffn, down, t.output);
}

} // namespace q4iq::glm_s24
