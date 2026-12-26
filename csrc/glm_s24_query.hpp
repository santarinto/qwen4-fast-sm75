#pragma once
// CPU checkpoint for the raw block-0 Q projection, before convolution.
#include "glm_s24_mhc.hpp"
#include <cstdint>

namespace q4iq::glm_s24 {

constexpr int query_width = 8192;
using Query = std::array<float, query_width>;

struct QueryBlock {
    uint16_t d, dmin;
    uint8_t scales[12], packed[128];
};
static_assert(sizeof(QueryBlock) == 144);
using QueryRow = std::array<QueryBlock, width / 256>;
static_assert(sizeof(QueryRow) == 2304);
using QueryWeights = std::vector<QueryRow>;

namespace detail {

inline float scale(uint16_t bits, const char* error) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    if (exponent == 31) throw std::runtime_error(error);
    const float magnitude = std::ldexp(float(exponent ? 1024 + fraction : fraction),
                                       exponent ? exponent - 25 : -24);
    return (bits & 0x8000) ? -magnitude : magnitude;
}


// Host equivalent of the prototype's Q8_K activation. Keep the first
// signed peak on ties and use nearest-even rounding in the default mode.
struct QueryActivation {
    float d = 0;
    int8_t codes[256]{};
    int sums[8]{}; // Q4_K applies one minimum per 32 features
};

inline QueryActivation encode_query_block(const float* x) {
    QueryActivation block;
    float peak = 0;
    for (int i = 0; i < 256; ++i)
        if (std::abs(x[i]) > std::abs(peak)) peak = x[i];
    if (peak == 0) return block;
    const float inv = -127.f / peak;
    if (!std::isfinite(inv)) throw std::runtime_error("invalid Q8_K input scale");
    block.d = 1.f / inv;
    for (int i = 0; i < 256; ++i) {
        block.codes[i] = static_cast<int8_t>(std::nearbyint(x[i] * inv));
        block.sums[i / 32] += block.codes[i];
    }
    return block;
}

// Same lane grouping and reduction tree as exp/glm53-sm75/q8_dot.cu.
// Separate the minimum term so its cancellation follows the AVX2 oracle.
template<std::size_t N>
inline float query_dot(const std::array<QueryBlock, N>& row, const std::array<QueryActivation, N>& x) {
    float dot[8]{}, bias[4]{};
    for (std::size_t b = 0; b < row.size(); ++b) {
        const auto& w = row[b];
        const auto& a = x[b];
        int sums[8]{}, mins[4]{};
        for (int g = 0; g < 8; ++g) {
            const auto* s = w.scales;
            const int sc = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
            const int mn = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
            mins[g/2] += mn * a.sums[g];
            for (int j = 0; j < 32; ++j) {
                const int code = (w.packed[32*(g/2) + j] >> (4*(g%2))) & 15;
                sums[j/4] += sc * code * a.codes[32*g + j];
            }
        }
        const float d = a.d * scale(w.d, "nonfinite Q4_K scale");
        const float dm = -a.d * scale(w.dmin, "nonfinite Q4_K minimum");
        for (int i = 0; i < 8; ++i) dot[i] = std::fma(d, float(sums[i]), dot[i]);
        for (int i = 0; i < 4; ++i) bias[i] = std::fma(dm, float(mins[i]), bias[i]);
    }
    for (int n = 4; n; n /= 2) {
        for (int i = 0; i < n; ++i) {
            dot[i] += dot[i+n];
            if (n < 4) bias[i] += bias[i+n];
        }
    }
    return dot[0] + bias[0];
}

} // namespace detail

inline void project_query(const QueryWeights& w, const AttentionInput& in, Query& out) {
    if (w.size() != query_width) throw std::runtime_error("incomplete Q projection");
    std::array<detail::QueryActivation, width / 256> x;
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = detail::encode_query_block(in.norm.data() + 256*i);
    for (int r = 0; r < query_width; ++r) {
        out[r] = detail::query_dot(w[r], x);
        if (!std::isfinite(out[r])) throw std::runtime_error("nonfinite Q projection");
    }
}

} // namespace q4iq::glm_s24
