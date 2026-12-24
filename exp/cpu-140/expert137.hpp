#pragma once
#include "q8k.hpp"
#include "glm_s24_expert.hpp"
#include "glm_s24_scalar_exp.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>

namespace cpu137 {

namespace gs = q4iq::glm_s24;

inline uint16_t rd_u16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
inline uint32_t rd_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

template<int T> constexpr int block_bytes() {
    static_assert(T == 16 || T == 18 || T == 22);
    return T == 16 ? 66 : T == 18 ? 98 : 82;
}

// Decode one 32-weight group into 8 signed int8 weight bytes repeated per
// DP4A lane (4 lanes/bytes each) and lane scales. Mirrors raw GGUF layouts
// used by glm_s24_expert.hpp / csrc/glm_s24_iq.cuh.
template<int T>
inline void decode_group(const uint8_t* block, int g, int8_t w[32], int32_t lane_scale[8]) {
    if constexpr (T == 16) {
        const uint8_t* p = block + 2 + 8 * g;
        const uint32_t aux = rd_u32(p + 4);
        const int scale = 1 + 2 * int(aux >> 28);
        for (int l = 0; l < 8; ++l) lane_scale[l] = scale;
        for (int code = 0; code < 4; ++code) {
            const uint64_t grid = ::q4iq::h_iq2xxs_grid[p[code]];
            const uint8_t signs = ::q4iq::h_ksigns_iq2xs[(aux >> (7 * code)) & 127u];
            for (int k = 0; k < 8; ++k) {
                const int mag = int((grid >> (8 * k)) & 0xFFu);
                const int sign = (signs & (uint8_t(1) << k)) ? -1 : 1;
                if (mag > 127) throw Error("IQ2_XXS table magnitude >127");
                w[8 * code + k] = static_cast<int8_t>(sign * mag);
            }
        }
    } else if constexpr (T == 22) {
        const uint8_t* qs = block + 2;
        const uint8_t* signs = block + 34;
        const uint8_t* qh = block + 66;
        const uint8_t* scales = block + 74;
        const int s0 = 1 + 2 * int(scales[g] & 0x0F);
        const int s1 = 1 + 2 * int((scales[g] >> 4) & 0x0F);
        for (int l = 0; l < 8; ++l) lane_scale[l] = l < 4 ? s0 : s1;
        for (int code = 0; code < 4; ++code) {
            const int index = int(qs[4 * g + code]) |
                              ((int(qh[g]) << (8 - 2 * code)) & 0x300);
            const uint64_t grid = ::q4iq::h_iq2s_grid[index];
            const uint8_t sign_bits = signs[4 * g + code];
            for (int k = 0; k < 8; ++k) {
                const int mag = int((grid >> (8 * k)) & 0xFFu);
                const int sign = (sign_bits & (uint8_t(1) << k)) ? -1 : 1;
                if (mag > 127) throw Error("IQ2_S table magnitude >127");
                w[8 * code + k] = static_cast<int8_t>(sign * mag);
            }
        }
    } else {
        const uint8_t* codes = block + 2;
        const uint8_t* aux_bytes = block + 66;
        const uint8_t* group = codes + 8 * g;
        const uint32_t aux = rd_u32(aux_bytes + 4 * g);
        const int scale = 1 + 2 * int(aux >> 28);
        for (int l = 0; l < 8; ++l) lane_scale[l] = scale;
        for (int code = 0; code < 8; ++code) {
            const uint32_t grid = ::q4iq::h_iq3xxs_grid[group[code]];
            const int part = code / 2;
            const uint8_t signs = ::q4iq::h_ksigns_iq2xs[(aux >> (7 * part)) & 127u];
            const int bit = 4 * (code % 2);
            for (int k = 0; k < 4; ++k) {
                const int mag = int((grid >> (8 * k)) & 0xFFu);
                const int sign = (signs & (uint8_t(1) << (bit + k))) ? -1 : 1;
                if (mag > 127) throw Error("IQ3_XXS table magnitude >127");
                w[4 * code + k] = static_cast<int8_t>(sign * mag);
            }
        }
    }
}

template<int T>
inline void lanes_scalar(const uint8_t* block, const Q8KBlock& xq, int32_t lanes[8]) {
    for (int l = 0; l < 8; ++l) lanes[l] = 0;
    for (int g = 0; g < 8; ++g) {
        int8_t w[32];
        int32_t ls[8];
        decode_group<T>(block, g, w, ls);
        const int8_t* q = xq.qs + 32 * g;
        for (int j = 0; j < 32; ++j) {
            const int lane = j / 4;
            lanes[lane] += ls[lane] * int(w[j]) * int(q[j]);
        }
    }
}

// Compact 256-entry sign-mask -> eight signed byte vector LUT (0x01 positive,
// 0xFF negative). Used by the register-native GGUF unpackers below.
constexpr std::array<uint64_t, 256> make_sign_vec_lut() {
    std::array<uint64_t, 256> out{};
    for (int m = 0; m < 256; ++m) {
        uint64_t v = 0;
        for (int k = 0; k < 8; ++k) {
            const uint64_t byte = ((m >> k) & 1) ? 0xFFull : 0x01ull;
            v |= byte << (8 * k);
        }
        out[m] = v;
    }
    return out;
}
inline constexpr std::array<uint64_t, 256> kSignVecLut = make_sign_vec_lut();

inline __m256i join_u64x4(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(a1),
                                      static_cast<long long>(a0));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(a3),
                                      static_cast<long long>(a2));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline __m256i join_u32x8(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                          uint32_t a4, uint32_t a5, uint32_t a6, uint32_t a7) {
    const __m128i lo = _mm_set_epi32(int(a3), int(a2), int(a1), int(a0));
    const __m128i hi = _mm_set_epi32(int(a7), int(a6), int(a5), int(a4));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

template<int T>
inline __m256i lanes_avx2(const uint8_t* block, const Q8KBlock& xq) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    if constexpr (T == 16) {
        for (int g = 0; g < 8; ++g) {
            const uint8_t* p = block + 2 + 8 * g;
            const uint32_t aux = rd_u32(p + 4);
            const int scale = 1 + 2 * int(aux >> 28);
            const uint64_t g0 = ::q4iq::h_iq2xxs_grid[p[0]];
            const uint64_t g1 = ::q4iq::h_iq2xxs_grid[p[1]];
            const uint64_t g2 = ::q4iq::h_iq2xxs_grid[p[2]];
            const uint64_t g3 = ::q4iq::h_iq2xxs_grid[p[3]];
            const __m256i magv = join_u64x4(g0, g1, g2, g3);
            const uint64_t s0 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 0) & 127u]];
            const uint64_t s1 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 7) & 127u]];
            const uint64_t s2 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 14) & 127u]];
            const uint64_t s3 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 21) & 127u]];
            const __m256i signv = join_u64x4(s0, s1, s2, s3);
            const __m256i qv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xq.qs + 32 * g));
            const __m256i sq = _mm256_sign_epi8(qv, signv);
            const __m256i pairs = _mm256_maddubs_epi16(magv, sq);
            const __m256i dot4 = _mm256_madd_epi16(pairs, ones16);
            const __m256i sv = _mm256_set1_epi32(scale);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(dot4, sv));
        }
    } else if constexpr (T == 22) {
        const uint8_t* qs = block + 2;
        const uint8_t* signs = block + 34;
        const uint8_t* qh = block + 66;
        const uint8_t* scales = block + 74;
        for (int g = 0; g < 8; ++g) {
            const uint32_t qs4 = rd_u32(qs + 4 * g);
            const uint32_t sb4 = rd_u32(signs + 4 * g);
            const uint32_t qhv = qh[g];
            const int i0 = int(qs4 & 0xFFu) | int((qhv << 8) & 0x300u);
            const int i1 = int((qs4 >> 8) & 0xFFu) | int((qhv << 6) & 0x300u);
            const int i2 = int((qs4 >> 16) & 0xFFu) | int((qhv << 4) & 0x300u);
            const int i3 = int((qs4 >> 24) & 0xFFu) | int((qhv << 2) & 0x300u);
            const __m256i magv = join_u64x4(::q4iq::h_iq2s_grid[i0],
                                            ::q4iq::h_iq2s_grid[i1],
                                            ::q4iq::h_iq2s_grid[i2],
                                            ::q4iq::h_iq2s_grid[i3]);
            const uint64_t s0 = kSignVecLut[int(sb4 & 0xFFu)];
            const uint64_t s1 = kSignVecLut[int((sb4 >> 8) & 0xFFu)];
            const uint64_t s2 = kSignVecLut[int((sb4 >> 16) & 0xFFu)];
            const uint64_t s3 = kSignVecLut[int((sb4 >> 24) & 0xFFu)];
            const __m256i signv = join_u64x4(s0, s1, s2, s3);
            const __m256i qv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xq.qs + 32 * g));
            const __m256i sq = _mm256_sign_epi8(qv, signv);
            const __m256i pairs = _mm256_maddubs_epi16(magv, sq);
            const __m256i dot4 = _mm256_madd_epi16(pairs, ones16);
            const int sl = 1 + 2 * int(scales[g] & 0x0F);
            const int sh = 1 + 2 * int((scales[g] >> 4) & 0x0F);
            const __m256i sv = _mm256_setr_epi32(sl, sl, sl, sl, sh, sh, sh, sh);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(dot4, sv));
        }
    } else {
        const uint8_t* codes = block + 2;
        const uint8_t* aux_bytes = block + 66;
        for (int g = 0; g < 8; ++g) {
            const uint8_t* group = codes + 8 * g;
            const uint32_t aux = rd_u32(aux_bytes + 4 * g);
            const int scale = 1 + 2 * int(aux >> 28);
            const __m256i magv = join_u32x8(
                ::q4iq::h_iq3xxs_grid[group[0]], ::q4iq::h_iq3xxs_grid[group[1]],
                ::q4iq::h_iq3xxs_grid[group[2]], ::q4iq::h_iq3xxs_grid[group[3]],
                ::q4iq::h_iq3xxs_grid[group[4]], ::q4iq::h_iq3xxs_grid[group[5]],
                ::q4iq::h_iq3xxs_grid[group[6]], ::q4iq::h_iq3xxs_grid[group[7]]);
            const uint64_t sv0 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 0) & 127u]];
            const uint64_t sv1 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 7) & 127u]];
            const uint64_t sv2 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 14) & 127u]];
            const uint64_t sv3 = kSignVecLut[::q4iq::h_ksigns_iq2xs[(aux >> 21) & 127u]];
            const __m256i signv = join_u32x8(
                uint32_t(sv0), uint32_t(sv0 >> 32),
                uint32_t(sv1), uint32_t(sv1 >> 32),
                uint32_t(sv2), uint32_t(sv2 >> 32),
                uint32_t(sv3), uint32_t(sv3 >> 32));
            const __m256i qv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xq.qs + 32 * g));
            const __m256i sq = _mm256_sign_epi8(qv, signv);
            const __m256i pairs = _mm256_maddubs_epi16(magv, sq);
            const __m256i dot4 = _mm256_madd_epi16(pairs, ones16);
            const __m256i sv = _mm256_set1_epi32(scale);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(dot4, sv));
        }
    }
    return acc;
}

inline float hsum8_scalar(const float a[8]) {
    const float a0 = a[0] + a[4];
    const float a1 = a[1] + a[5];
    const float a2 = a[2] + a[6];
    const float a3 = a[3] + a[7];
    const float b0 = a0 + a2;
    const float b1 = a1 + a3;
    return b0 + b1;
}

inline float hsum8_avx(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s = _mm_add_ps(lo, hi); // [a0+a4,a1+a5,a2+a6,a3+a7]
    const __m128 hi2 = _mm_shuffle_ps(s, s, _MM_SHUFFLE(3, 2, 3, 2)); // [s2,s3,...]
    const __m128 t = _mm_add_ps(s, hi2); // [b0,b1,...]
    const __m128 b1 = _mm_shuffle_ps(t, t, _MM_SHUFFLE(1, 1, 1, 1));
    return _mm_cvtss_f32(_mm_add_ss(t, b1));
}

template<int T>
inline const char* scale_error() {
    return T == 16 ? "nonfinite IQ2_XXS scale"
         : T == 18 ? "nonfinite IQ3_XXS scale"
                   : "nonfinite IQ2_S scale";
}
template<int T>
inline const char* projection_error() {
    return T == 16 ? "nonfinite IQ2_XXS projection"
         : T == 18 ? "nonfinite IQ3_XXS projection"
                   : "nonfinite IQ2_S projection";
}

template<int T, int Blocks, int Rows>
inline void project_scalar(const uint8_t* raw, size_t raw_size,
                           const Q8KBlock* xq, float* out) {
    constexpr int bb = block_bytes<T>();
    constexpr int row_bytes = Blocks * bb;
    if (raw_size != size_t(Rows) * row_bytes)
        throw Error("bad routed expert size");
    for (int row = 0; row < Rows; ++row) {
        float accum[8] = {};
        for (int b = 0; b < Blocks; ++b) {
            const uint8_t* block = raw + row * row_bytes + b * bb;
            const float wscale = gs::detail::scale(rd_u16(block), scale_error<T>());
            if (!std::isfinite(xq[b].d)) throw Error("nonfinite Q8_K scale");
            int32_t lanes[8];
            lanes_scalar<T>(block, xq[b], lanes);
            const float d = xq[b].d * wscale;
            for (int l = 0; l < 8; ++l)
                accum[l] = std::fma(d, float(lanes[l]), accum[l]);
        }
        const float h = hsum8_scalar(accum);
        const float v = h * (T == 18 ? 0.25f : 0.125f);
        if (!std::isfinite(v)) throw Error(projection_error<T>());
        out[row] = v;
    }
}

template<int T, int Blocks, int Rows>
inline void project_avx2(const uint8_t* raw, size_t raw_size,
                         const Q8KBlock* xq, float* out) {
    constexpr int bb = block_bytes<T>();
    constexpr int row_bytes = Blocks * bb;
    if (raw_size != size_t(Rows) * row_bytes)
        throw Error("bad routed expert size");
    for (int row = 0; row < Rows; ++row) {
        __m256 accv = _mm256_setzero_ps();
        for (int b = 0; b < Blocks; ++b) {
            const uint8_t* block = raw + row * row_bytes + b * bb;
            const float wscale = gs::detail::scale(rd_u16(block), scale_error<T>());
            if (!std::isfinite(xq[b].d)) throw Error("nonfinite Q8_K scale");
            const __m256i lanes = lanes_avx2<T>(block, xq[b]);
            const __m256 lf = _mm256_cvtepi32_ps(lanes);
            const float d = xq[b].d * wscale;
            accv = _mm256_fmadd_ps(_mm256_set1_ps(d), lf, accv);
        }
        const float h = hsum8_avx(accv);
        const float v = h * (T == 18 ? 0.25f : 0.125f);
        if (!std::isfinite(v)) throw Error(projection_error<T>());
        out[row] = v;
    }
}

inline void swiglu_scalar(const float* gate, const float* up, float* hidden, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(gate[i]) || !std::isfinite(up[i]))
            throw Error("unsupported nonfinite SwiGLU input");
    }
    for (size_t i = 0; i < n; ++i) {
        const float g = std::min(gate[i], 10.0f);
        const float u = std::max(-10.0f, std::min(up[i], 10.0f));
        const float v = (g / (1.0f + gs::gpu::scalar_exp(-g))) * u;
        if (!std::isfinite(v)) throw Error("nonfinite routed expert activation");
        hidden[i] = v;
    }
}

inline void swiglu_avx2(const float* gate, const float* up, float* hidden, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(gate[i]) || !std::isfinite(up[i]))
            throw Error("unsupported nonfinite SwiGLU input");
    }
    const __m256 ten = _mm256_set1_ps(10.0f);
    const __m256 negten = _mm256_set1_ps(-10.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    for (size_t i = 0; i < n; i += 8) {
        const __m256 gv0 = _mm256_loadu_ps(gate + i);
        const __m256 uv0 = _mm256_loadu_ps(up + i);
        const __m256 gv = _mm256_min_ps(gv0, ten);
        const __m256 uv = _mm256_max_ps(negten, _mm256_min_ps(uv0, ten));
        alignas(32) float gs[8], ex[8];
        _mm256_store_ps(gs, gv);
        for (int j = 0; j < 8; ++j) ex[j] = gs::gpu::scalar_exp(-gs[j]);
        const __m256 exv = _mm256_load_ps(ex);
        const __m256 q = _mm256_div_ps(gv, _mm256_add_ps(one, exv));
        const __m256 out = _mm256_mul_ps(q, uv);
        alignas(32) float res[8];
        _mm256_store_ps(res, out);
        for (int j = 0; j < 8; ++j) {
            if (!std::isfinite(res[j])) throw Error("nonfinite routed expert activation");
            hidden[i + j] = res[j];
        }
    }
}

inline void weighted_contrib_scalar(const float* down, float weight, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = down[i] * weight;
}
inline void weighted_contrib_avx2(const float* down, float weight, float* out, size_t n) {
    const __m256 w = _mm256_set1_ps(weight);
    for (size_t i = 0; i < n; i += 8) {
        const __m256 x = _mm256_loadu_ps(down + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(x, w));
    }
}

inline void ordered_add_scalar(float* sum, const float* contrib, size_t n) {
    for (size_t i = 0; i < n; ++i) sum[i] = sum[i] + contrib[i];
}
inline void ordered_add_avx2(float* sum, const float* contrib, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const __m256 s = _mm256_loadu_ps(sum + i);
        const __m256 c = _mm256_loadu_ps(contrib + i);
        _mm256_storeu_ps(sum + i, _mm256_add_ps(s, c));
    }
}

} // namespace cpu137
