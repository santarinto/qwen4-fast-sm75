#pragma once
#include "glm_s24_query.hpp"
#include "glm_s24_exp.hpp"

namespace q4iq::glm_s24 {

constexpr int head_width = 128, head_count = query_width / head_width;
using QKV = std::array<Query, 3>;
using Hidden = std::array<float, width>;
using OutputRow = std::array<QueryBlock, query_width / 256>;

struct Q8Block {
    uint16_t d;
    int8_t codes[32];
};
static_assert(sizeof(Q8Block) == 34);

struct KdaWeights {
    std::array<QueryWeights, 3> qkv;
    std::array<std::vector<float>, 3> conv;
    std::vector<Q8Block> fa, fb, ga, gb, beta;
    std::vector<float> bias, decay, norm;
    std::vector<OutputRow> output;
};

struct KdaState {
    std::array<QKV, 3> history{};
    std::vector<float> scan = std::vector<float>(query_width * head_width);
};

struct KdaTrace {
    QKV raw, filtered;
    Query gated;
    Hidden output;
};
static_assert(sizeof(KdaTrace) == (7 * query_width + width) * sizeof(float));

namespace detail {

inline float logistic(float x) { return 1.f / (1.f + std::exp(-x)); }

// Round a nonnegative activation scale to the nearest binary16 grid point.
inline float round_scale(float d) {
    if (d == 0) return 0;
    if (!std::isfinite(d) || d >= 65520.f) throw std::runtime_error("invalid Q8_0 scale");
    const int shift = std::max(-24, std::ilogb(d) - 10);
    return std::ldexp(std::nearbyint(std::ldexp(d, -shift)), shift);
}

template<std::size_t N, std::size_t M>
inline void q8_project(const std::vector<Q8Block>& w, const std::array<float, N>& x,
                       std::array<float, M>& out) {
    static_assert(N % 32 == 0);
    constexpr std::size_t blocks = N / 32;
    if (w.size() != blocks * M) throw std::runtime_error("bad Q8_0 dimensions");
    float scales[blocks];
    int8_t codes[N];
    for (std::size_t b = 0; b < blocks; ++b) {
        float peak = 0;
        for (int i = 0; i < 32; ++i) peak = std::max(peak, std::abs(x[32*b+i]));
        scales[b] = round_scale(peak / 127.f);
        const float inv = peak == 0 ? 0 : 127.f / peak;
        if (!std::isfinite(inv)) throw std::runtime_error("invalid Q8_0 multiplier");
        for (int i = 0; i < 32; ++i)
            codes[32*b+i] = static_cast<int8_t>(std::nearbyint(x[32*b+i] * inv));
    }
    for (std::size_t j = 0; j < M; ++j) {
        float lanes[8]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto& block = w[j * blocks + b];
            const float d = scales[b] * scale(block.d, "nonfinite Q8_0 scale");
            for (int i = 0; i < 32; i += 4) {
                int sum = 0;
                for (int l = i; l < i+4; ++l) sum += codes[b*32+l] * block.codes[l];
                lanes[i/4] = std::fma(d, float(sum), lanes[i/4]);
            }
        }
        for (int n = 4; n; n /= 2)
            for (int i = 0; i < n; ++i) lanes[i] += lanes[i+n];
        if (!std::isfinite(lanes[0])) throw std::runtime_error("nonfinite Q8_0 projection");
        out[j] = lanes[0];
    }
}

inline void filter(const KdaWeights& w, KdaState& state, KdaTrace& t) {
    for (int p = 0; p < 3; ++p) {
        for (int h = 0; h < query_width; h += head_width) {
            float* y = t.filtered[p].data() + h;
            double squares = 0;
            for (int j = 0; j < head_width; ++j) {
                const int c = h+j;
                const float* taps = w.conv[p].data() + 4*c;
                float sum = 0;
                for (int i = 0; i < 3; ++i) sum += state.history[i][p][c] * taps[i];
                sum += t.raw[p][c] * taps[3];
                y[j] = sum / (1.f + activation_exp(-sum));
                squares += double(y[j] * y[j]);
            }
            if (p < 2) {
                const float inv = 1.f / std::sqrt(float(squares / head_width) + 1e-6f / head_width);
                for (int j = 0; j < head_width; ++j) y[j] = (y[j] * inv) * (1.f / std::sqrt(float(head_width)));
            }
        }
    }
    state.history[0] = state.history[1];
    state.history[1] = state.history[2];
    state.history[2] = t.raw;
}

// Four AVX2 accumulators reduced in pairs, then two horizontal adds.
inline float head_dot(const float* a, const float* b) {
    float partial[32]{};
    for (int i = 0; i < head_width; ++i)
        partial[i % 32] = std::fma(a[i], b[i], partial[i % 32]);
    for (int n = 16; n >= 4; n /= 2)
        for (int j = 0; j < n; ++j) partial[j] += partial[j+n];
    return (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

inline void scan_head(float* state, const float* q, const float* k, const float* v,
                      const float* decay, float beta, float* y) {
    // Each contiguous row has a fixed value channel and 128 key channels.
    for (int j = 0; j < head_width; ++j) {
        float* row = state + j * head_width;
        for (int i = 0; i < head_width; ++i) row[i] *= decay[i];
        const float delta = beta * (v[j] - head_dot(row, k));
        for (int i = 0; i < head_width; ++i)
            row[i] = std::fma(delta, k[i], row[i]);
        y[j] = head_dot(row, q) * (1.f / std::sqrt(float(head_width)));
    }
}

} // namespace detail

inline void kda_step(const KdaWeights& w, const AttentionInput& in, KdaState& state, KdaTrace& t) {
    for (int p = 0; p < 3; ++p) project_query(w.qkv[p], in, t.raw[p]);
    detail::filter(w, state, t);
    std::array<float, head_width> low;
    std::array<float, head_count> beta;
    Query f, g;
    detail::q8_project(w.fa, in.norm, low);
    detail::q8_project(w.fb, low, f);
    detail::q8_project(w.ga, in.norm, low);
    detail::q8_project(w.gb, low, g);
    detail::q8_project(w.beta, in.norm, beta);
    for (int h = 0; h < head_count; ++h) {
        const int base = h * head_width;
        std::array<float, head_width> decay, y;
        for (int j = 0; j < head_width; ++j) {
            const float d = (f[base+j] + w.bias[base+j]) * w.decay[h];
            decay[j] = std::exp(-5.f * detail::logistic(-d));
        }
        detail::scan_head(state.scan.data() + base * head_width, t.filtered[0].data() + base,
                          t.filtered[1].data() + base, t.filtered[2].data() + base,
                          decay.data(), detail::logistic(beta[h]), y.data());
        const float inv = detail::inv_rms(y);
        for (int j = 0; j < head_width; ++j) {
            t.gated[base+j] = y[j] * inv * w.norm[j] * detail::logistic(g[base+j]);
            if (!std::isfinite(t.gated[base+j])) throw std::runtime_error("nonfinite gated attention");
        }
    }
    std::array<detail::QueryActivation, query_width / 256> encoded;
    for (std::size_t i = 0; i < encoded.size(); ++i)
        encoded[i] = detail::encode_query_block(t.gated.data() + i*256);
    for (int j = 0; j < width; ++j) {
        t.output[j] = detail::query_dot(w.output[j], encoded);
        if (!std::isfinite(t.output[j])) throw std::runtime_error("nonfinite attention output");
    }
}

} // namespace q4iq::glm_s24
