// Compile/disassemble only. Do not launch before stand-side numerical validation.
#include <cuda_bf16.h>
#include "kernels_iq_sm75.cuh"

extern "C" __global__ void probe_sm75_int8_k16(const uint32_t* in, int* out) {
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    int lane = threadIdx.x & 31;
    q4iq::sm75::mma_m16n8k16_s8(d0, d1, d2, d3, in[lane], in[32 + lane], in[64 + lane]);
    out[4 * lane] = d0; out[4 * lane + 1] = d1;
    out[4 * lane + 2] = d2; out[4 * lane + 3] = d3;
}

extern "C" __global__ void probe_sm75_int8_k32(const uint32_t* in, int* out) {
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    int lane = threadIdx.x & 31;
    q4iq::sm75::mma_m16n8k32_s8(d0, d1, d2, d3, in[lane], in[32 + lane],
                               in[64 + lane], in[96 + lane], in[128 + lane], in[160 + lane]);
    out[4 * lane] = d0; out[4 * lane + 1] = d1;
    out[4 * lane + 2] = d2; out[4 * lane + 3] = d3;
}

extern "C" __global__ void probe_sm75_fp16(const uint32_t* in, float* out) {
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    int lane = threadIdx.x & 31;
    q4iq::sm75::mma_m16n8k16_f16(d0, d1, d2, d3, in[lane], in[32 + lane],
                                in[64 + lane], in[96 + lane], in[128 + lane], in[160 + lane]);
    out[4 * lane] = d0; out[4 * lane + 1] = d1;
    out[4 * lane + 2] = d2; out[4 * lane + 3] = d3;
}

extern "C" __global__ void probe_sm75_bf16_storage(const float2* in, float2* out, unsigned short* bits) {
    int i = threadIdx.x;
    __nv_bfloat162 packed = __float22bfloat162_rn(in[i]);
    out[i] = __bfloat1622float2(packed);
    bits[i] = __bfloat16_as_ushort(__float2bfloat16_rn(in[i].x));
}
