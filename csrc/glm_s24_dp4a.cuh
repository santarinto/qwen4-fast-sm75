#pragma once
#include "glm_s24_dot.cuh"
#undef HD

namespace q4iq::glm_s24::gpu {

// STile aux words and Q8_K quartets both start at four-byte boundaries.
__host__ __device__ inline uint32_t iq_word(const Byte* p) {
#ifdef __CUDA_ARCH__
    return *reinterpret_cast<const uint32_t*>(p);
#else
    uint32_t word;
    memcpy(&word, p, sizeof(word));
    return word;
#endif
}

// One lane keeps the same four columns per group as dot<T,false>.
// Apply signs to magnitudes before the signed dot and subscale after it.
// All three grids contain only 4..62, so negating a byte cannot carry
// into its neighbor. Worst magnitude of the sum is 32*62*128*31 < 2^23.
template<int T>
__host__ __device__ inline int packed_iq_dot(const Byte* tile, const Byte* q, int r, int lane) {
    static_assert(T == 16 || T == 22 || T == 18);
#ifdef __CUDA_ARCH__
    const auto* signs = ksigns_iq2xs;
    const auto* grid2 = iq2xxs_grid;
    const auto* grid3 = iq3xxs_grid;
    const auto* grid_s = iq2s_grid;
#else
    const auto* signs = h_ksigns_iq2xs;
    const auto* grid2 = h_iq2xxs_grid;
    const auto* grid3 = h_iq3xxs_grid;
    const auto* grid_s = h_iq2s_grid;
#endif
    const int part = lane / 2;
    const int half = lane % 2;
    int sum = 0;
    #pragma unroll
    for (int g=0; g<8; ++g) {
        const int field = 16*g + r;
        uint32_t mag, mask, scale;
        if constexpr (T == 22) {
            const int code = tile[800 + 4*field + part] |
                             (((tile[160+field] >> (2*part)) & 3) << 8);
            mag = uint32_t(grid_s[code] >> (32*half));
            mask = tile[288 + 4*field + part];
            scale = 1 + 2*((tile[32+field] >> (4*(part/2))) & 15);
        } else {
            const auto aux = iq_word(tile + 32 + 4*field);
            mask = signs[(aux >> (7*part)) & 127];
            scale = 1 + 2*(aux >> 28);
            if constexpr (T == 16) {
                mag = uint32_t(grid2[tile[544 + 4*field + part]] >> (32*half));
            } else {
                const int slot = (r%8)*4 + lane%4;
                mag = grid3[tile[544 + g*128 + 4*slot + 2*(r/8) + lane/4]];
            }
        }
        // Spread sign bits 0..3 into bit zero of each little-endian byte.
        const unsigned neg = (((mask >> (4*half)) & 15u)*0x204081u) & 0x01010101u;
        const uint32_t w = (mag ^ (neg*255u)) + neg;
        const uint32_t x = iq_word(q + 4 + 32*g + 4*lane);
#ifdef __CUDA_ARCH__
        const int dot4 = __dp4a(int(w), int(x), 0);
#else
        int dot4 = 0;
        for (int j=0; j<4; ++j)
            dot4 += int8_t(w >> (8*j)) * int8_t(x >> (8*j));
#endif
        sum += int(scale) * dot4;
    }
    return sum;
}

// One CTA owns one 16-row STile. Eight lanes per row retain the pinned
// AVX2 block FMA sequence and horizontal reduction, including its order.
template<int T>
__device__ inline void packed_iq_rows(const Byte* w, const Byte* x, float* y) {
    constexpr int blocks = T == 16 ? 16 : 8;
    constexpr int bytes = T == 16 ? 66 : T == 22 ? 82 : 98;
    const int r = threadIdx.x/8, lane = threadIdx.x%8;
    float acc = 0.f;
    #pragma unroll 1
    for (int b=0; b<blocks; ++b) {
        const Byte* tile = w + (blockIdx.x*blocks+b)*16*bytes;
        const Byte* q = x + b*292;
        const int sum = packed_iq_dot<T>(tile,q,r,lane);
        const float d = *reinterpret_cast<const float*>(q);
        acc = fmaf(d*fp16(tile+2*r),float(sum),acc);
    }
    for (int k=4; k; k/=2) acc += __shfl_down_sync(0xffffffff,acc,k,8);
    if (!lane) y[blockIdx.x*16+r] = finish<T>(acc,0.f);
}

} // namespace q4iq::glm_s24::gpu
