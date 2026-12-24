#pragma once
#include <cmath>

/*
MIT License

Copyright (c) 2017-2023, Arm Limited. All rights reserved.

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
namespace q4iq::glm_s24::gpu {
// Scalar expf rounding used by the x86 GGML oracle. Split x/log(2)
// into k/32 and a remainder within +/-1/64. The cubic coefficients
// are the Arm expf coefficients (Arm optimized-routines, MIT, Arm Ltd
// 2017-2023). The vector SiLU/softmax polynomial remains separate.
// Keep the final FP32 rounding before sigmoid and the next Q8 encoder.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float scalar_exp(float x) {
    if (!(x >= -104.f && x <= 89.f)) return std::exp(x);
    const double z = double(x) * 0x1.71547652b82fep+5;
    const double k = std::nearbyint(z);
    const double r = (z-k) * 0x1p-5;
    const double high = std::fma(0x1.c6af84b912394p-5,r,0x1.ebfce50fac4f3p-3);
    const double low = std::fma(0x1.62e42ff0c52d6p-1,r,1.0);
    return float(std::exp2(k * 0x1p-5) * std::fma(high,r*r,low));
}
} // namespace q4iq::glm_s24::gpu
