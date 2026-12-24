#pragma once
#include "glm_s24_dp4a.cuh"

namespace q4iq::glm_s24::gpu {

// GGUF Q4_K row and Q8_K activations, both four-byte aligned.
// Four unsigned nibbles fit signed bytes. Moving the common scale after
// each quartet is exact: 32 * 15 * 128 * 63 < 2^22 per lane and block.
__host__ __device__ inline int q4k_dot4(uint32_t w, uint32_t x) {
#ifdef __CUDA_ARCH__
    return __dp4a(int(w),int(x),0);
#else
    int s = 0;
    for (int i=0; i<4; ++i) s += int((w>>(8*i))&15)*int8_t(x>>(8*i));
    return s;
#endif
}

__host__ __device__ inline void q4k_dot(const Byte* w, const Byte* x, int blocks,
                                       int lane, float& acc, float& bias) {
    for (int b=0; b<blocks; ++b) {
        const Byte* p = w + 144*b;
        const Byte* q = x + 292*b;
        const uint32_t lo = iq_word(p+4), mn = iq_word(p+8), hi = iq_word(p+12);
        const uint32_t s0 = lo & 0x3f3f3f3fu;
        const uint32_t s1 = (hi & 0x0f0f0f0fu) | ((lo>>2) & 0x30303030u);
        int sum = 0;
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const uint32_t pair = iq_word(p+16+32*i+4*lane);
            const uint32_t scales = (i<2 ? s0 : s1) >> (16*(i%2));
            const Byte* v = q+4+64*i+4*lane;
            sum += int(scales&63)*q4k_dot4(pair&0x0f0f0f0fu,iq_word(v));
            sum += int((scales>>8)&63)*q4k_dot4((pair>>4)&0x0f0f0f0fu,iq_word(v+32));
        }
        float d;
        memcpy(&d,q,4);
        if (lane<4) {
            const uint32_t m1 = ((hi>>4)&0x0f0f0f0fu) | ((mn>>2)&0x30303030u);
            const uint32_t mins = (lane<2 ? mn : m1) >> (16*(lane%2));
            const auto* bs = reinterpret_cast<const int16_t*>(q+260+8*lane);
            const int m = int(mins&63)*(bs[0]+bs[1]) + int((mins>>8)&63)*(bs[2]+bs[3]);
            bias = fmaf(-d*fp16(p+2),float(m),bias);
        }
        acc = fmaf(d*fp16(p),float(sum),acc);
    }
}

// Four independent warps per CTA. Keep the scalar path's lane assignment,
// order of blocks, separate bias accumulator and eight-lane shuffle tree.
template<bool QKV>
__global__ void q4k_project(const Byte* w, const Byte* k, const Byte* v,
                            const Byte* x, float* y, int rows, int blocks) {
    const int row = blockIdx.x*16 + threadIdx.x/8;
    const int lane = threadIdx.x%8;
    if constexpr (QKV) {
        w = blockIdx.y==0 ? w : blockIdx.y==1 ? k : v;
        y += blockIdx.y*rows;
    }
    float a=0, b=0;
    if (row<rows) q4k_dot(w+size_t(row)*blocks*144,x,blocks,lane,a,b);
    for (int offset=4; offset; offset/=2) {
        a += __shfl_down_sync(0xffffffff,a,offset,8);
        if (offset<4) b += __shfl_down_sync(0xffffffff,b,offset,8);
    }
    if (row<rows && lane==0) y[row]=finish<12>(a,b);
}
} // namespace q4iq::glm_s24::gpu
