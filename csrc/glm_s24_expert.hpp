#pragma once
// CPU projection for one GLM-5.3-Flash routed expert: IQ2_XXS gate/up and
// IQ3_XXS or IQ2_S down, with Q8_K activations and clamped SwiGLU.
#include "glm_s24_dense.hpp"
#ifndef NGRID_IQ1S
#define NGRID_IQ1S 2048
#define Q4IQ_EXPERT_UNDEF_NGRID_IQ1S
#endif
#include "ggml_iq_tables_host.hpp"
#ifdef Q4IQ_EXPERT_UNDEF_NGRID_IQ1S
#undef NGRID_IQ1S
#undef Q4IQ_EXPERT_UNDEF_NGRID_IQ1S
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace q4iq::glm_s24 {

enum class ExpertDown { iq3_xxs, iq2_s };

namespace detail {

constexpr std::size_t expert_width = 2048;
constexpr std::size_t iq2_xxs_block_bytes = 66;
constexpr std::size_t iq2_s_block_bytes = 82;
constexpr std::size_t iq3_xxs_block_bytes = 98;
constexpr std::size_t expert_gate_blocks = width / 256;
constexpr std::size_t expert_down_blocks = expert_width / 256;
constexpr std::size_t expert_gate_bytes =
    expert_width * expert_gate_blocks * iq2_xxs_block_bytes;
constexpr std::size_t expert_down_bytes =
    width * expert_down_blocks * iq3_xxs_block_bytes;
constexpr std::size_t expert_down_iq2_s_bytes =
    width * expert_down_blocks * iq2_s_block_bytes;

inline uint16_t expert_u16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t expert_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Lane sums of one raw IQ2_XXS block, grouped as in the AVX2 dot product:
// lane l accumulates the four bytes [4*l, 4*l+3] of every 32-value group.
inline void expert_iq2_xxs_lanes(const uint8_t* block, const QueryActivation& x,
                                 int32_t lanes[8]) {
    for (int l = 0; l < 8; ++l) lanes[l] = 0;
    for (int g = 0; g < 8; ++g) {
        const uint8_t* p = block + 2 + 8 * g;
        const uint32_t aux = expert_u32(p + 4);
        const int scale = 1 + 2 * int(aux >> 28);
        for (int code = 0; code < 4; ++code) {
            const uint64_t grid = h_iq2xxs_grid[p[code]];
            const uint8_t signs = h_ksigns_iq2xs[(aux >> (7 * code)) & 127u];
            for (int k = 0; k < 8; ++k) {
                const int magnitude = int((grid >> (8 * k)) & 0xFFu);
                const int sign = (signs & (uint8_t(1) << k)) ? -1 : 1;
                const int q = x.codes[32 * g + 8 * code + k];
                lanes[(8 * code + k) / 4] += scale * sign * magnitude * q;
            }
        }
    }
}

// Lane sums of one raw IQ3_XXS block, grouped as in the AVX2 dot product:
// each four-byte grid entry is one lane of a 32-value group.
inline void expert_iq3_xxs_lanes(const uint8_t* block, const QueryActivation& x,
                                 int32_t lanes[8]) {
    const uint8_t* codes = block + 2;
    const uint8_t* aux_bytes = block + 2 + 64;
    for (int l = 0; l < 8; ++l) lanes[l] = 0;
    for (int g = 0; g < 8; ++g) {
        const uint8_t* group = codes + 8 * g;
        const uint32_t aux = expert_u32(aux_bytes + 4 * g);
        const int scale = 1 + 2 * int(aux >> 28);
        for (int code = 0; code < 8; ++code) {
            const uint32_t grid = h_iq3xxs_grid[group[code]];
            const int part = code / 2;
            const uint8_t signs = h_ksigns_iq2xs[(aux >> (7 * part)) & 127u];
            const int bit = 4 * (code % 2);
            for (int k = 0; k < 4; ++k) {
                const int magnitude = int((grid >> (8 * k)) & 0xFFu);
                const int sign = (signs & (uint8_t(1) << (bit + k))) ? -1 : 1;
                const int q = x.codes[32 * g + 4 * code + k];
                lanes[code] += scale * sign * magnitude * q;
            }
        }
    }
}

// Lane sums of one raw IQ2_S block, grouped as in the AVX2 dot product:
// lane l covers the four values [4*l, 4*l+3] of every 32-value group.
inline void expert_iq2_s_lanes(const uint8_t* block, const QueryActivation& x,
                               int32_t lanes[8]) {
    const uint8_t* qs = block + 2;
    const uint8_t* signs = block + 2 + 32;
    const uint8_t* qh = block + 2 + 64;
    const uint8_t* scales = block + 2 + 64 + 8;
    for (int l = 0; l < 8; ++l) lanes[l] = 0;
    for (int g = 0; g < 8; ++g) {
        for (int code = 0; code < 4; ++code) {
            const int index = qs[4 * g + code] |
                              ((int(qh[g]) << (8 - 2 * code)) & 0x300);
            const uint64_t grid = h_iq2s_grid[index];
            const uint8_t sign_bits = signs[4 * g + code];
            const int scale =
                1 + 2 * int((scales[g] >> (4 * (code / 2))) & 0x0F);
            for (int k = 0; k < 8; ++k) {
                const int magnitude = int((grid >> (8 * k)) & 0xFFu);
                const int sign = (sign_bits & (uint8_t(1) << k)) ? -1 : 1;
                const int q = x.codes[32 * g + 8 * code + k];
                lanes[(8 * code + k) / 4] += scale * sign * magnitude * q;
            }
        }
    }
}

inline float expert_hsum8(const float lanes[8]) {
    const float a = (lanes[0] + lanes[4]) + (lanes[2] + lanes[6]);
    const float b = (lanes[1] + lanes[5]) + (lanes[3] + lanes[7]);
    return a + b;
}

template<std::size_t Blocks, std::size_t Rows>
inline void expert_iq2_xxs_project(const std::vector<uint8_t>& w,
                                   const std::array<QueryActivation, Blocks>& x,
                                   std::array<float, Rows>& out) {
    constexpr std::size_t row_bytes = Blocks * iq2_xxs_block_bytes;
    if (w.size() != row_bytes * Rows)
        throw std::runtime_error("bad IQ2_XXS expert dimensions");
    for (std::size_t row_index = 0; row_index < Rows; ++row_index) {
        const uint8_t* row = w.data() + row_index * row_bytes;
        float accum[8] = {};
        for (std::size_t b = 0; b < Blocks; ++b) {
            const uint8_t* block = row + b * iq2_xxs_block_bytes;
            const float d = scale(expert_u16(block), "nonfinite IQ2_XXS scale") * x[b].d;
            int32_t lanes[8];
            expert_iq2_xxs_lanes(block, x[b], lanes);
            for (int l = 0; l < 8; ++l)
                accum[l] = std::fma(d, float(lanes[l]), accum[l]);
        }
        const float value = 0.125f * expert_hsum8(accum);
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite IQ2_XXS projection");
        out[row_index] = value;
    }
}

template<std::size_t Blocks, std::size_t Rows>
inline void expert_iq2_s_project(const std::vector<uint8_t>& w,
                                 const std::array<QueryActivation, Blocks>& x,
                                 std::array<float, Rows>& out) {
    constexpr std::size_t row_bytes = Blocks * iq2_s_block_bytes;
    if (w.size() != row_bytes * Rows)
        throw std::runtime_error("bad IQ2_S expert dimensions");
    for (std::size_t row_index = 0; row_index < Rows; ++row_index) {
        const uint8_t* row = w.data() + row_index * row_bytes;
        float accum[8] = {};
        for (std::size_t b = 0; b < Blocks; ++b) {
            const uint8_t* block = row + b * iq2_s_block_bytes;
            const float d = scale(expert_u16(block), "nonfinite IQ2_S scale") * x[b].d;
            int32_t lanes[8];
            expert_iq2_s_lanes(block, x[b], lanes);
            for (int l = 0; l < 8; ++l)
                accum[l] = std::fma(d, float(lanes[l]), accum[l]);
        }
        const float value = 0.125f * expert_hsum8(accum);
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite IQ2_S projection");
        out[row_index] = value;
    }
}

template<std::size_t Blocks, std::size_t Rows>
inline void expert_iq3_xxs_project(const std::vector<uint8_t>& w,
                                   const std::array<QueryActivation, Blocks>& x,
                                   std::array<float, Rows>& out) {
    constexpr std::size_t row_bytes = Blocks * iq3_xxs_block_bytes;
    if (w.size() != row_bytes * Rows)
        throw std::runtime_error("bad IQ3_XXS expert dimensions");
    for (std::size_t row_index = 0; row_index < Rows; ++row_index) {
        const uint8_t* row = w.data() + row_index * row_bytes;
        float accum[8] = {};
        for (std::size_t b = 0; b < Blocks; ++b) {
            const uint8_t* block = row + b * iq3_xxs_block_bytes;
            const float d = scale(expert_u16(block), "nonfinite IQ3_XXS scale") * x[b].d;
            int32_t lanes[8];
            expert_iq3_xxs_lanes(block, x[b], lanes);
            for (int l = 0; l < 8; ++l)
                accum[l] = std::fma(d, float(lanes[l]), accum[l]);
        }
        const float value = 0.25f * expert_hsum8(accum);
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite IQ3_XXS projection");
        out[row_index] = value;
    }
}

} // namespace detail

inline void routed_expert(const std::vector<uint8_t>& gate,
                          const std::vector<uint8_t>& up,
                          const std::vector<uint8_t>& down,
                          const Hidden& x, Hidden& out,
                          ExpertDown down_type = ExpertDown::iq3_xxs) {
    if (gate.size() != detail::expert_gate_bytes)
        throw std::runtime_error("bad routed expert gate size");
    if (up.size() != detail::expert_gate_bytes)
        throw std::runtime_error("bad routed expert up size");
    std::size_t expected_down;
    switch (down_type) {
    case ExpertDown::iq3_xxs:
        expected_down = detail::expert_down_bytes;
        break;
    case ExpertDown::iq2_s:
        expected_down = detail::expert_down_iq2_s_bytes;
        break;
    default:
        throw std::runtime_error("bad routed expert down type");
    }
    if (down.size() != expected_down)
        throw std::runtime_error("bad routed expert down size");
    for (float v : x)
        if (!std::isfinite(v))
            throw std::runtime_error("nonfinite routed expert input");

    std::array<detail::QueryActivation, detail::expert_gate_blocks> encoded_x;
    for (std::size_t b = 0; b < encoded_x.size(); ++b)
        encoded_x[b] = detail::encode_query_block(x.data() + 256 * b);

    std::array<float, detail::expert_width> proj_gate, proj_up;
    detail::expert_iq2_xxs_project<detail::expert_gate_blocks, detail::expert_width>(
        gate, encoded_x, proj_gate);
    detail::expert_iq2_xxs_project<detail::expert_gate_blocks, detail::expert_width>(
        up, encoded_x, proj_up);

    std::array<float, detail::expert_width> hidden;
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        const float g = std::min(proj_gate[i], 10.f);
        hidden[i] = g / (1.f + std::exp(-g)) * std::clamp(proj_up[i], -10.f, 10.f);
        if (!std::isfinite(hidden[i]))
            throw std::runtime_error("nonfinite routed expert activation");
    }

    std::array<detail::QueryActivation, detail::expert_down_blocks> encoded_hidden;
    for (std::size_t b = 0; b < encoded_hidden.size(); ++b)
        encoded_hidden[b] = detail::encode_query_block(hidden.data() + 256 * b);

    Hidden result;
    if (down_type == ExpertDown::iq2_s)
        detail::expert_iq2_s_project<detail::expert_down_blocks, width>(
            down, encoded_hidden, result);
    else
        detail::expert_iq3_xxs_project<detail::expert_down_blocks, width>(
            down, encoded_hidden, result);
    out = result;
}

} // namespace q4iq::glm_s24
