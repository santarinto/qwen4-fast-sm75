#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <immintrin.h>

namespace cpu137 {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

struct alignas(4) Q8KBlock {
    float d;
    int8_t qs[256];
    int16_t sums[16];
};
static_assert(sizeof(Q8KBlock) == 292);
static_assert(offsetof(Q8KBlock, qs) == 4);
static_assert(offsetof(Q8KBlock, sums) == 260);

inline void q8k_zero(Q8KBlock& b) { std::memset(&b, 0, sizeof b); }

inline bool q8k_equal(const Q8KBlock& a, const Q8KBlock& b) {
    return std::memcmp(&a, &b, sizeof(Q8KBlock)) == 0;
}

inline void q8k_check_finite(const float* x, size_t blocks) {
    const size_t n = blocks * 256;
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(x[i]))
            throw Error("unsupported nonfinite Q8_K input");
}

inline void q8k_prepare_scale(const float* x, float& peak, float& inv, float& d) {
    peak = 0.0f;
    for (int i = 0; i < 256; ++i) {
        if (std::fabs(x[i]) > std::fabs(peak)) peak = x[i];
    }
    if (peak == 0.0f) {
        inv = 0.0f;
        d = 0.0f;
        return;
    }
    inv = -127.0f / peak;
    if (!std::isfinite(inv))
        throw Error("invalid Q8_K input scale");
    d = inv == 0.0f ? 0.0f : 1.0f / inv;
    if (!std::isfinite(d))
        throw Error("invalid Q8_K input scale");
}

inline void q8k_fill_sums(Q8KBlock& b) {
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int j = 0; j < 16; ++j) sum += int(b.qs[16 * g + j]);
        b.sums[g] = static_cast<int16_t>(sum);
    }
}

// Scalar exact Q8_K encoder. Finite inputs only; all-zeros gives the zero block.
inline void q8k_encode_scalar(const float* x, size_t blocks, Q8KBlock* out) {
    q8k_check_finite(x, blocks);
    for (size_t b = 0; b < blocks; ++b) {
        const float* src = x + b * 256;
        Q8KBlock& q = out[b];
        float peak, inv, d;
        q8k_prepare_scale(src, peak, inv, d);
        if (peak == 0.0f) { q8k_zero(q); continue; }
        q.d = d;
        for (int i = 0; i < 256; ++i) {
            const float r = std::nearbyint(src[i] * inv);
            if (!(r >= -127.0f && r <= 127.0f))
                throw Error("Q8_K code out of range");
            q.qs[i] = static_cast<int8_t>(int(r));
        }
        q8k_fill_sums(q);
    }
}

// AVX2 exact Q8_K encoder. Peak/tie selection remains scalar strict-> so
// equal-magnitude signed ties choose the lowest index, exactly as encode<false>.
// Quantization uses vector mulps + cvtps2dq (round-to-nearest-even).
inline void q8k_encode_avx2(const float* x, size_t blocks, Q8KBlock* out) {
    q8k_check_finite(x, blocks);
    for (size_t b = 0; b < blocks; ++b) {
        const float* src = x + b * 256;
        Q8KBlock& q = out[b];
        float peak, inv, d;
        q8k_prepare_scale(src, peak, inv, d);
        if (peak == 0.0f) { q8k_zero(q); continue; }
        q.d = d;
        alignas(32) int32_t codes[256];
        const __m256 invv = _mm256_set1_ps(inv);
        for (int i = 0; i < 256; i += 8) {
            const __m256 xv = _mm256_loadu_ps(src + i);
            const __m256 pv = _mm256_mul_ps(xv, invv);
            const __m256i iv = _mm256_cvtps_epi32(pv);
            _mm256_store_si256(reinterpret_cast<__m256i*>(codes + i), iv);
        }
        for (int i = 0; i < 256; ++i) {
            const int32_t v = codes[i];
            if (v < -127 || v > 127)
                throw Error("Q8_K code out of range");
            q.qs[i] = static_cast<int8_t>(v);
        }
        q8k_fill_sums(q);
    }
}

} // namespace cpu137
