#pragma once
#include "glm_s24_scalar_exp.hpp"
#include "glm_s24_dp4a.cuh"

namespace q4iq::glm_s24::gpu {

// One thread per activation block. Preserve the signed first peak for Q8_K.
template<bool small>
__global__ void encode(const float* x, Byte* out, int count) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    constexpr int n = small ? 32 : 256;
    x += b*n;
    out += b*(small ? 34 : 292);
    float peak = 0;
    for (int i = 0; i < n; ++i)
        if (fabsf(x[i]) > fabsf(peak)) peak = x[i];
    float inv = peak == 0 ? 0 : (small ? 127.f / fabsf(peak) : -127.f / peak);
    if constexpr (small) {
        *reinterpret_cast<__half*>(out) = __float2half_rn(fabsf(peak)/127.f);
    } else {
        *reinterpret_cast<float*>(out) = inv == 0 ? 0 : 1.f/inv;
    }
    for (int g = 0; g < n/16; ++g) {
        int sum = 0;
        for (int j = 16*g; j < 16*g+16; ++j) {
            int v = __float2int_rn(x[j] * inv);
            out[(small ? 2 : 4) + j] = Byte(v);
            sum += v;
        }
        if constexpr (!small) reinterpret_cast<int16_t*>(out+260)[g] = int16_t(sum);
    }
}

__global__ void swiglu(float* gate, const float* up) {
    int i = blockIdx.x*256 + threadIdx.x;
    float g = fminf(gate[i],10.f);
    gate[i] = g/(1.f+scalar_exp(-g))*fminf(10.f,fmaxf(-10.f,up[i]));
}
// Kernel arguments capture the slot addresses by value on the default stream.
struct ExpertBatch {
    const Byte *gate[8], *up[8], *down[8];
};
template<bool GGUF, bool packed=false>
__global__ void grouped_gate_up(ExpertBatch batch, const Byte* codes, float* gate, float* up) {
    int i = blockIdx.y;
    bool second = blockIdx.z != 0;
    const auto* w = second ? batch.up[i] : batch.gate[i];
    float* y = (second ? up : gate)+i*2048;
    static_assert(!packed || !GGUF);
    if constexpr (packed) packed_iq_rows<16>(w,codes,y);
    else gemv_row<16,GGUF>(w,codes,y,2048,16*66,16);
}
template<int type, bool GGUF, bool packed=false>
__global__ void grouped_down(ExpertBatch batch, const Byte* codes, float* down) {
    static_assert(type==22 || type==18);
    int i = blockIdx.y;
    static_assert(!packed || !GGUF);
    const Byte* x = codes+i*8*292;
    float* y = down+i*4096;
    if constexpr (packed) packed_iq_rows<type>(batch.down[i],x,y);
    else gemv_row<type,GGUF>(batch.down[i],x,y,4096,8*(type==22 ? 82 : 98),8);
}
__global__ void grouped_sum(float* sum, const float* down, const float* weights, int count) {
    int j = blockIdx.x*256 + threadIdx.x;
    float value = sum[j];
    for (int i=0; i<count; ++i) value += down[i*4096+j]*weights[i];
    sum[j] = value;
}

} // namespace q4iq::glm_s24::gpu
