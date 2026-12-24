#pragma once
// Opt-in exact warp-per-256 Q8_K activation encoder for PP2 S24.
//
// Each warp owns one contiguous 256-float block and writes the same 292-byte
// Q8_K record as the scalar encode<false>: float scale, 256 signed bytes,
// 16 int16 group sums. Peak selection reproduces the scalar strict >
// magnitude scan: NaNs are ignored, +0/-0 never replace the initial +0,
// equal magnitude keeps the lowest index (including signed tie order).
// No fast math or FMA; quantization uses the same float expressions and
// __float2int_rn per element.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace q4iq::glm_s24::gpu {

__global__ void encode_warp_q8k(const float* __restrict__ x,
                                unsigned char* __restrict__ out,
                                int count) {
    const int b = blockIdx.x;
    if (b >= count) return;
    const int lane = threadIdx.x;
    const float* src = x + static_cast<size_t>(b) * 256;
    unsigned char* dst = out + static_cast<size_t>(b) * 292;

    float values[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        values[k] = src[lane * 8 + k];

    // Local strict-> scan in ascending index order. Zero/NaN never win over
    // the initial +0 magnitude; lower index wins equal positive magnitudes.
    float local_abs = 0.0f;
    float local_val = 0.0f;
    int local_idx = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float a = fabsf(values[k]);
        if (a > local_abs) {
            local_abs = a;
            local_val = values[k];
            local_idx = lane * 8 + k;
        }
    }

    // Stable warp max: larger |x|, then lower original index; invalid (-1)
    // candidates (all zeros / NaNs in a lane) never win.
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_abs = __shfl_down_sync(0xffffffffu, local_abs, offset);
        const float other_val = __shfl_down_sync(0xffffffffu, local_val, offset);
        const int other_idx = __shfl_down_sync(0xffffffffu, local_idx, offset);
        const bool take = other_idx >= 0 &&
            (local_idx < 0 || other_abs > local_abs ||
             (other_abs == local_abs && other_idx < local_idx));
        if (take) {
            local_abs = other_abs;
            local_val = other_val;
            local_idx = other_idx;
        }
    }
    const int best_idx = __shfl_sync(0xffffffffu, local_idx, 0);
    float peak = __shfl_sync(0xffffffffu, local_val, 0);
    if (best_idx < 0) peak = 0.0f;

    const float inv = peak == 0 ? 0 : -127.f / peak;
    if (lane == 0)
        *reinterpret_cast<float*>(dst) = inv == 0 ? 0 : 1.f / inv;

    int local_sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = __float2int_rn(values[k] * inv);
        dst[4 + lane * 8 + k] = static_cast<unsigned char>(q);
        local_sum += q;
    }
    // Two contiguous lanes cover each 16-element Q8_K group in order.
    const int peer_sum = __shfl_down_sync(0xffffffffu, local_sum, 1);
    if ((lane & 1) == 0)
        reinterpret_cast<int16_t*>(dst + 260)[lane >> 1] =
            static_cast<int16_t>(local_sum + peer_sum);
}

} // namespace q4iq::glm_s24::gpu
