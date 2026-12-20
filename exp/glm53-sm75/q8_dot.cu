// Diagnostic batched GEMV. Match ggml-cpu x86 AVX2 integer sums, FMA and hsum.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
using Byte = unsigned char;
#define HD __host__ __device__ inline
#define TRY(expr) do { auto e = (expr); if (e != cudaSuccess) return int(e); } while (0)
HD float fp16(const Byte *p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}
#include "iq.cuh"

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

template<int T, bool GGUF> __global__ void kernel(const Byte *w,const Byte *x,float *y,int rows,int pitch,
                                      int blocks,int stride) {
    int row=blockIdx.x*4+threadIdx.x/8, lane=threadIdx.x%8;
    int t=blockIdx.y;
    float a=0, b=0;
    if (row<rows) dot<T,GGUF>(w,x+t*stride,row,pitch,blocks,lane,a,b);
    for (int k=4;k;k/=2) {
        a += __shfl_down_sync(0xffffffff,a,k,8);
        if (k<4) b += __shfl_down_sync(0xffffffff,b,k,8);
    }
    if (row<rows && lane==0) y[t*rows+row]=finish<T>(a,b);
}
namespace {
struct Buffer {
    void *p = nullptr;
    size_t capacity = 0;

    cudaError_t reserve(size_t bytes) {
        if (bytes <= capacity) return cudaSuccess;
        void *next = nullptr;
        cudaError_t rc = cudaMalloc(&next, bytes);
        if (rc != cudaSuccess) return rc;
        if (p) rc = cudaFree(p);
        p = next;
        capacity = bytes;
        return rc;
    }
};

// D2H completes the launch before this thread can reuse the buffers.
// Keep the two ranks separate, but share scratch across quant types.
struct Scratch {
    int device;
    Buffer W, X, Y;

    ~Scratch() {
        if (!W.p && !X.p && !Y.p) return;
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (W.p) cudaFree(W.p);
        if (X.p) cudaFree(X.p);
        if (Y.p) cudaFree(Y.p);
        if (previous != device) cudaSetDevice(previous);
    }
};

Scratch& scratch(int dev) {
    thread_local Scratch ranks[2] = {{0}, {1}};
    return ranks[dev];
}
}
// The model owns one immutable allocation per rank, independent of W/X/Y scratch.
extern "C" int dense_alloc(int dev, size_t bytes, void **base) {
    if (dev < 0 || dev >= 2 || !bytes || !base) return -1;
    TRY(cudaSetDevice(dev));
    TRY(cudaMalloc(base, bytes));
    return 0;
}
extern "C" int dense_upload(int dev, Byte *dst, const Byte *src, size_t bytes) {
    TRY(cudaSetDevice(dev));
    TRY(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int dense_free(int dev, void *base) {
    TRY(cudaSetDevice(dev));
    TRY(cudaFree(base));
    return 0;
}

template<int T, bool GGUF=false> int run(int dev,int n,int rows,int tokens,int pitch,const Byte *w,const Byte *x,float *y,
                        bool resident) {
    int blocks=n/(T==8 ? 32 : 256), stride=blocks*(T==8 ? 34 : 292);
    if (dev==-1) {
        for (int t=0;t<tokens;t++) for (int i=0;i<rows;i++) {
            float a[8]={}, b[8]={};
            for (int j=0;j<8;j++) dot<T,GGUF>(w,x+t*stride,i,pitch,blocks,j,a[j],b[j]);
            for (int k=4;k;k/=2) for (int j=0;j<k;j++) {
                a[j]+=a[j+k];
                if (k<4) b[j]+=b[j+k];
            }
            y[t*rows+i]=finish<T>(a[0],b[0]);
        }
        return 0;
    }
    if (dev < 0 || dev >= 2) return -1;
    TRY(cudaSetDevice(dev));
    Scratch& s = scratch(dev);
    size_t wb=size_t(rows)*pitch,xb=size_t(tokens)*stride,yb=size_t(tokens)*rows*sizeof(float);
    if (!resident) TRY(s.W.reserve(wb));
    TRY(s.X.reserve(xb));
    TRY(s.Y.reserve(yb));
    if (!resident) {
        TRY(cudaMemcpy(s.W.p,w,wb,cudaMemcpyHostToDevice));
        w = static_cast<const Byte*>(s.W.p);
    }
    TRY(cudaMemcpy(s.X.p,x,xb,cudaMemcpyHostToDevice));
    kernel<T,GGUF><<<dim3((rows+3)/4,tokens),32>>>(w,(Byte*)s.X.p,(float*)s.Y.p,rows,pitch,blocks,stride);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(y,s.Y.p,yb,cudaMemcpyDeviceToHost));
    return 0;
}
static int dispatch(int dev,int type,int n,int rows,int tokens,int pitch,const Byte *w,const Byte *x,float *y,
                    bool resident) {
    if (n<=0 || rows<=0 || tokens<=0 || n%(type==8?32:256) || (type>=16 && rows%16)) return -1;
#define CASE(T,S) case T: if (pitch!=n/(T==8?32:256)*S) return -1; return run<T>(dev,n,rows,tokens,pitch,w,x,y,resident)
    switch(type) {
        CASE(8,34); CASE(12,144); CASE(14,210); CASE(16,66); CASE(18,98); CASE(22,82);
        default: return -1;
    }
}
extern "C" int q8dot(int dev,int type,int n,int rows,int tokens,int pitch,const Byte *w,const Byte *x,float *y) {
    return dispatch(dev,type,n,rows,tokens,pitch,w,x,y,false);
}
extern "C" int q8dot_dense(int dev,int type,int n,int rows,int tokens,int pitch,const Byte *w,const Byte *x,float *y) {
    if (dev < 0 || !w || type >= 16) return -1;
    return dispatch(dev,type,n,rows,tokens,pitch,w,x,y,true);
}
// Resident native expert rows. dev=-1 exercises the same layout on the CPU.
extern "C" int q8dot_gguf(int dev,int type,int n,int rows,int tokens,int pitch,const Byte *w,const Byte *x,float *y) {
    if (!w || n<=0 || rows<=0 || tokens<=0 || n%256) return -1;
    if (type==16 && pitch==n/256*66) return run<16,true>(dev,n,rows,tokens,pitch,w,x,y,true);
    if (type==18 && pitch==n/256*98) return run<18,true>(dev,n,rows,tokens,pitch,w,x,y,true);
    if (type==22 && pitch==n/256*82) return run<22,true>(dev,n,rows,tokens,pitch,w,x,y,true);
    return -1;
}
