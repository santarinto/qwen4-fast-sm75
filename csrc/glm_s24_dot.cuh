#pragma once
// Diagnostic batched GEMV. Match ggml-cpu x86 AVX2 integer sums, FMA and hsum.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
using Byte = unsigned char;
#define HD __host__ __device__ inline
HD float fp16(const Byte *p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}
#include "glm_s24_iq.cuh"

HD int scale4(const Byte *s, int g) {
    return g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
}
HD int bias4(const Byte *s, int g) {
    return g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
}
template<int T, bool GGUF> HD void dot(const Byte *w, const Byte *x, int row, int pitch, int blocks,
                            int lane, float &acc, float &bias) {
    constexpr int size = T==8 ? 34 : T==12 ? 144 : T==14 ? 210 : T==16 ? 66 : T==18 ? 98 : 82;
    for (int b=0; b<blocks; ++b) {
        const Byte *p = w + row*pitch + b*size;
        int sum = 0;
        if constexpr (T==8) {
            const Byte *q = x+b*34;
            for (int j=2+4*lane;j<6+4*lane;j++) sum += int8_t(q[j])*int8_t(p[j]);
            acc = fmaf(fp16(q)*fp16(p),float(sum),acc);
        } else {
            const Byte *q = x+b*292;
            float d;
            memcpy(&d,q,4);
            const auto *bs = reinterpret_cast<const int16_t*>(q+260);
            for (int g=0;g<8;g++) {
                for (int j=4*lane;j<4*lane+4;j++) {
                    int v;
                    if constexpr (T==12) {
                        v = scale4(p+4,g)*((p[16+(g/2)*32+j]>>(4*(g%2)))&15);
                    } else if constexpr (T==14) {
                        int lo = (p[64*(g/4)+32*(g%2)+j]>>(4*((g/2)%2)))&15;
                        int hi = (p[128+32*(g/4)+j]>>(2*(g%4)))&3;
                        v = (lo+16*hi)*int8_t(p[192+2*g+lane/4]);
                    } else {
                        v = iq_code<T,GGUF>(w,pitch,row,256*b+32*g+j);
                    }
                    sum += v*int8_t(q[4+32*g+j]);
                }
            }
            if constexpr (T==12) {
                if (lane<4) {
                    int m=0;
                    for (int g=2*lane;g<2*lane+2;g++)
                        m += bias4(p+4,g)*(bs[2*g]+bs[2*g+1]);
                    bias = fmaf(-d*fp16(p+2),float(m),bias);
                }
            } else if constexpr (T==14) {
                for (int j=2*lane;j<2*lane+2;j++) sum -= 32*int8_t(p[192+j])*bs[j];
                p += 208;
            } else if constexpr (!GGUF) {
                p = w+(row/16)*16*pitch+b*size*16+2*(row%16);
            }
            acc = fmaf(d*fp16(p),float(sum),acc);
        }
    }
}
template<int T> HD float finish(float acc, float bias) {
    return T==12 ? acc+bias : T==18 ? acc*0.25f : T>=16 ? acc*0.125f : acc;
}

template<int T, bool GGUF> __device__ inline void gemv_row(
        const Byte* w, const Byte* x, float* y, int rows, int pitch, int blocks) {
    int row=blockIdx.x*4+threadIdx.x/8, lane=threadIdx.x%8;
    float a=0, b=0;
    if (row<rows) dot<T,GGUF>(w,x,row,pitch,blocks,lane,a,b);
    for (int k=4;k;k/=2) {
        a += __shfl_down_sync(0xffffffff,a,k,8);
        if (k<4) b += __shfl_down_sync(0xffffffff,b,k,8);
    }
    if (row<rows && lane==0) y[row]=finish<T>(a,b);
}

template<int T, bool GGUF> __global__ void kernel(const Byte *w,const Byte *x,float *y,int rows,int pitch,
                                      int blocks,int stride) {
    int t=blockIdx.y;
    gemv_row<T,GGUF>(w,x+t*stride,y+t*rows,rows,pitch,blocks);
}
