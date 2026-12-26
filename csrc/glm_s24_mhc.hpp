#pragma once
// Host-only attention input for GLM-5.3-Flash block 0, before recurrence.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace q4iq::glm_s24 {

constexpr int width = 4096;
constexpr int streams = 4;
constexpr int sinkhorn_steps = 20;
constexpr float hc_eps = 1e-6f;
constexpr float rms_eps = 1e-5f;
using Input = std::array<float, streams * width>;

struct FloatWeight {
    const char* name;
    const int cols, rows;
    std::vector<float> values{};
};

struct AttentionWeights {
    FloatWeight fn{"hc_attn_fn.weight", streams * width, 24};
    FloatWeight base{"hc_attn_base.weight", 24, 1};
    FloatWeight scale{"hc_attn_scale.weight", 3, 1};
    FloatWeight norm{"attn_norm.weight", width, 1};

    std::array<FloatWeight*, 4> tensors() { return {&fn, &base, &scale, &norm}; }
};

struct AttentionInput {
    std::array<float, streams> pre, post;
    std::array<float, streams * streams> comb;  // [source, destination]
    std::array<float, width> read, norm;
};
static_assert(sizeof(AttentionInput) == (24 + 2 * width) * sizeof(float));

namespace detail {

template<std::size_t N>
inline float inv_rms(const std::array<float, N>& x) {
    double squares = 0;
    for (float v : x) squares += double(v * v);
    return 1.f / std::sqrt(float(squares / N) + rms_eps);
}

// Horizontal sum used by the AVX2 prefill matrix products.
inline float sum8(const std::array<float, 8>& x) {
    return ((x[0]+x[4]) + (x[2]+x[6])) + ((x[1]+x[5]) + (x[3]+x[7]));
}

template<std::size_t N>
inline float prefill_dot(const std::array<float, N>& x, const float* w, float scale = 1.f) {
    std::array<float, 8> sums{};
    for (std::size_t j = 0; j < N; ++j)
        sums[j % 8] = std::fma(x[j] * scale, w[j], sums[j % 8]);
    return sum8(sums);
}

inline void sinkhorn(std::array<float, streams * streams>& matrix) {
    // First row pass is softmax with epsilon added AFTER normalization.
    for (int src = 0; src < streams; ++src) {
        float* row = matrix.data() + src * streams;
        const float peak = *std::max_element(row, row + streams);
        float sum = 0;
        for (int j = 0; j < streams; ++j) {
            row[j] = std::exp(row[j] - peak);
            sum += row[j];
        }
        const float inv = 1.f / sum;
        for (int j = 0; j < streams; ++j) row[j] = std::fma(row[j], inv, hc_eps);
    }
    auto normalize = [](float* x, int stride) {
        float sum = hc_eps;
        for (int i = 0; i < streams; ++i) sum += x[i * stride];
        const float inv = 1.f / sum;
        for (int i = 0; i < streams; ++i) x[i * stride] *= inv;
    };
    for (int step = 0; step < sinkhorn_steps; ++step) {
        if (step != 0)
            for (int i = 0; i < streams; ++i) normalize(matrix.data() + streams * i, 1);
        for (int i = 0; i < streams; ++i) normalize(matrix.data() + i, streams);
    }
}

} // namespace detail

inline void prepare_attention(const AttentionWeights& w, const Input& input, AttentionInput& out) {
    for (const auto* tensor : {&w.fn, &w.base, &w.scale, &w.norm}) {
        if (tensor->values.size() != std::size_t(tensor->cols * tensor->rows))
            throw std::runtime_error(tensor->name);
    }
    const float inv = detail::inv_rms(input);
    std::array<float, 24> mix;
    for (std::size_t i = 0; i < mix.size(); ++i) {
        const float* fn = w.fn.values.data() + i * input.size();
        const float dot = detail::prefill_dot(input, fn, inv);
        const int group = i < 4 ? 0 : (i < 8 ? 1 : 2);
        const float scale = w.scale.values[group], bias = w.base.values[i];
        mix[i] = group == 2 ? std::fma(dot, scale, bias) : dot * scale + bias;
        if (!std::isfinite(mix[i])) throw std::runtime_error("nonfinite mHC projection");
    }
    for (int i = 0; i < streams; ++i) {
        out.pre[i] = 1.f / (1.f + std::exp(-mix[i])) + hc_eps;
        out.post[i] = 2.f / (1.f + std::exp(-mix[streams + i]));
    }
    std::copy_n(mix.data() + 2 * streams, out.comb.size(), out.comb.data());
    detail::sinkhorn(out.comb);

    out.read.fill(0);
    for (int i = 0; i < streams; ++i)
        for (int j = 0; j < width; ++j)
            out.read[j] += out.pre[i] * input[i * width + j];
    const float scale = detail::inv_rms(out.read);
    for (int j = 0; j < width; ++j) {
        out.norm[j] = out.read[j] * scale * w.norm.values[j];
        if (!std::isfinite(out.norm[j])) throw std::runtime_error("nonfinite attention RMSNorm");
    }
}

} // namespace q4iq::glm_s24
