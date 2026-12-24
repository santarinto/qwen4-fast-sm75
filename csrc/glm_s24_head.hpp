#pragma once
// CPU output head for GLM-5.3-Flash S24. The four residual streams are
// averaged, RMS-normalized, then projected through the Q6_K output matrix.
#include "glm_s24_dense.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace q4iq::glm_s24 {

constexpr int vocab = 154880;

struct HeadWeights {
    std::vector<float> norm;
    std::vector<block_q6_K_wire> output;
};

inline std::vector<float> output_head(const HeadWeights& w, const Input& input) {
    constexpr std::size_t blocks = width / 256;
    static_assert(width % 256 == 0 && streams == 4);
    if (w.norm.size() != std::size_t(width))
        throw std::runtime_error("bad output norm dimensions");
    if (w.output.size() != std::size_t(vocab) * blocks)
        throw std::runtime_error("bad output head dimensions");

    for (float v : input)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite output head input");
    std::array<float, width> mean;
    for (int j = 0; j < width; ++j) {
        float sum = input[j];
        for (int lane = 1; lane < streams; ++lane) sum += input[lane * width + j];
        if (!std::isfinite(sum)) throw std::runtime_error("nonfinite output head mean");
        mean[j] = sum * 0.25f;
        if (!std::isfinite(mean[j])) throw std::runtime_error("nonfinite output head mean");
    }

    for (float v : w.norm)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite output norm");
    const float inv = detail::inv_rms(mean);
    if (!std::isfinite(inv)) throw std::runtime_error("nonfinite output RMSNorm");
    std::array<float, width> normalized;
    for (int j = 0; j < width; ++j) {
        normalized[j] = mean[j] * inv * w.norm[j];
        if (!std::isfinite(normalized[j]))
            throw std::runtime_error("nonfinite output RMSNorm");
    }

    constexpr int head_chunk = 8192;
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (int start = 0; start + head_chunk <= vocab; start += head_chunk) {
        std::array<float, head_chunk> part;
        detail::q6_project<width, head_chunk>(
            w.output.data() + std::size_t(start) * blocks, normalized, part);
        std::copy(part.begin(), part.end(), logits.begin() + start);
    }
    constexpr int tail = vocab % head_chunk;
    if constexpr (tail != 0) {
        std::array<float, tail> part;
        constexpr int start = vocab - tail;
        detail::q6_project<width, tail>(
            w.output.data() + std::size_t(start) * blocks, normalized, part);
        std::copy(part.begin(), part.end(), logits.begin() + start);
    }
    for (float v : logits)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite output logits");
    return logits;
}

} // namespace q4iq::glm_s24
