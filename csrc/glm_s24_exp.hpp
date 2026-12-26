#pragma once
#include <cmath>
namespace q4iq::glm_s24::detail {
// Coefficients and rounding order adapted from ggml/src/ggml-cpu/vec.h
// (ggml-org/llama.cpp 223a76a1f31bb95728a96ea5278a11c5f469a9c3).
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Scalar evaluation of the GGML AVX2 exponential polynomial for SiLU and softmax.
// Keep the same FP32 rounding boundaries before the next Q8_K encoder.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float activation_exp(float x) {
    if (!std::isfinite(x) || std::abs(x) > 87.f) return std::exp(x);
    const float n = std::fma(x, 0x1.715476p0f, 0x1.8p23f) - 0x1.8p23f;
    const float r = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const float high = std::fma(0x1.0e402p-7f, r, 0x1.573e2ep-5f);
    const float low = std::fma(0x1.555e66p-3f, r, 0x1.fffdb6p-2f);
    const float p = std::fma(std::fma(high, r*r, low), r*r, r * 0x1.ffffecp-1f);
    return std::ldexp(1.f + p, int(n));
}
} // namespace q4iq::glm_s24::detail
