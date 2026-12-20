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

namespace {
// expf in the reference x86 libm (glibc 2.44, FMA). The GGML clamp op calls
// scalar expf, not the vector SiLU approximation. Round back to FP32 before
// adding one. Table entries are double(2^(i/32)), i = 0..31.
__device__ __constant__ double exp_fraction[32] = {
    0x1.0000000000000p0, 0x1.059b0d3158574p0, 0x1.0b5586cf9890fp0, 0x1.11301d0125b51p0,
    0x1.172b83c7d517bp0, 0x1.1d4873168b9aap0, 0x1.2387a6e756238p0, 0x1.29e9df51fdee1p0,
    0x1.306fe0a31b715p0, 0x1.371a7373aa9cbp0, 0x1.3dea64c123422p0, 0x1.44e086061892dp0,
    0x1.4bfdad5362a27p0, 0x1.5342b569d4f82p0, 0x1.5ab07dd485429p0, 0x1.6247eb03a5585p0,
    0x1.6a09e667f3bcdp0, 0x1.71f75e8ec5f74p0, 0x1.7a11473eb0187p0, 0x1.82589994cce13p0,
    0x1.8ace5422aa0dbp0, 0x1.93737b0cdc5e5p0, 0x1.9c49182a3f090p0, 0x1.a5503b23e255dp0,
    0x1.ae89f995ad3adp0, 0x1.b7f76f2fb5e47p0, 0x1.c199bdd85529cp0, 0x1.cb720dcef9069p0,
    0x1.d5818dcfba487p0, 0x1.dfc97337b9b5fp0, 0x1.ea4afa2a490dap0, 0x1.f50765b6e4540p0,
};

__device__ float expert_exp(float x) {
    // x = -min(gate, 10), so there is no underflow range.
    if (x > 0x1.62e42ep6f) return __int_as_float(0x7f800000);
    constexpr double inv = 0x1.71547652b82fep5;
    const double n = __fma_rn(x, inv, 0x1.8p52) - 0x1.8p52;
    const int k = (int)n;
    const double r = __fma_rn(x, inv, -n);
    const double a = __fma_rn(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    const double b = __fma_rn(0x1.62e42ff0c52d6p-6, r, 1.0);
    const double scale = ldexp(exp_fraction[k & 31], k >> 5);
    return __double2float_rn(scale * __fma_rn(a, r*r, b));
}

struct ActivationBlock {
    float d;
    int8_t qs[256];
    int16_t sums[16];
};
static_assert(sizeof(ActivationBlock) == 292);

// One CTA per GGML Q8_K block. Reduce adjacent ranges so equal magnitudes
// retain the first signed maximum, just like quantize_row_q8_K_ref.
__global__ void expert_activation(const float *gate, const float *up, ActivationBlock *dst,
                                  float *debug) {
    const int i = threadIdx.x, j = blockIdx.x*256 + i;
    const float g = fminf(gate[j], 10.f);
    const float u = fminf(10.f, fmaxf(-10.f, up[j]));
    const float a = __fdiv_rn(g, 1.f + expert_exp(-g)) * u;
    if (debug) debug[j] = a;
    __shared__ float peak[256];
    peak[i] = a;
    for (int step = 1; step < 256; step *= 2) {
        __syncthreads();
        if (i % (2*step) == 0 && fabsf(peak[i+step]) > fabsf(peak[i]))
            peak[i] = peak[i+step];
    }
    __syncthreads();
    const float m = peak[0];
    const float inv = m == 0.f ? 0.f : __fdiv_rn(-127.f, m);
    int v = min(127, __float2int_rn(__fmul_rn(a, inv)));
    ActivationBlock &q = dst[blockIdx.x];
    if (!i) q.d = m == 0.f ? 0.f : __fdiv_rn(1.f, inv);
    q.qs[i] = v;
    for (int offset = 8; offset; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset, 16);
    if (!(i % 16)) q.sums[i/16] = v;
}
}

// The default stream orders reuse of X for down after both input GEMVs,
// and reuse of gate/up scratch between consecutive experts on this rank.
static int enqueue_expert(int type, int tokens, const Byte *wg, const Byte *wu,
                          const Byte *wd, Byte *qx, float *gate, float *out, bool debug) {
    auto *up = gate + tokens*2048;
    const dim3 grid(2048/4, tokens);
    kernel<16,true><<<grid,32>>>(wg,qx,gate,2048,16*66,16,16*292);
    TRY(cudaGetLastError());
    kernel<16,true><<<grid,32>>>(wu,qx,up,2048,16*66,16,16*292);
    TRY(cudaGetLastError());
    expert_activation<<<tokens*8,256>>>(gate,up,reinterpret_cast<ActivationBlock *>(qx),
                                         debug ? up + tokens*2048 : nullptr);
    TRY(cudaGetLastError());
    const dim3 down(4096/4, tokens);
    if (type == 18)
        kernel<18,true><<<down,32>>>(wd,qx,out,4096,8*98,8,8*292);
    else
        kernel<22,true><<<down,32>>>(wd,qx,out,4096,8*82,8,8*292);
    TRY(cudaGetLastError());
    return 0;
}

extern "C" int q8_expert(int dev, int type, int tokens, const Byte *wg, const Byte *wu,
                         const Byte *wd, const Byte *x, float *y, Byte *debug) {
    if (dev < 0 || dev > 1 || (type != 18 && type != 22) || tokens < 1 || tokens > 8 ||
        !wg || !wu || !wd || !x || !y) return -1;
    TRY(cudaSetDevice(dev));
    Scratch& s = scratch(dev);
    const size_t mid = tokens*2048*sizeof(float);
    const size_t xb = tokens*16*sizeof(ActivationBlock);
    TRY(s.X.reserve(xb));
    TRY(s.W.reserve((debug ? 3 : 2)*mid));
    TRY(s.Y.reserve(2*mid));
    auto *qx = static_cast<Byte *>(s.X.p);
    auto *gate = static_cast<float *>(s.W.p);
    auto *out = static_cast<float *>(s.Y.p);
    TRY(cudaMemcpy(qx, x, xb, cudaMemcpyHostToDevice));
    int rc = enqueue_expert(type,tokens,wg,wu,wd,qx,gate,out,debug != nullptr);
    if (rc) return rc;
    TRY(cudaMemcpy(y, out, 2*mid, cudaMemcpyDeviceToHost));
    if (debug) { // single-expert regression only
        TRY(cudaMemcpy(debug, gate, 3*mid, cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(debug+3*mid, qx, xb/2, cudaMemcpyDeviceToHost));
    }
    return 0;
}

struct ExpertJob {
    const Byte *gate, *up, *down;
    int rows;
};

// On an early return drain any submitted work before the caller can recycle
// model slots. Normally each blocking result copy is the only host wait.
struct PendingExperts {
    bool pending[2] = {};
    ~PendingExperts() {
        for (int d=0; d<2; ++d)
            if (pending[d] && cudaSetDevice(d)==cudaSuccess) cudaStreamSynchronize(nullptr);
    }
};

extern "C" int q8_expert_groups(int type, int n0, int n1, int tokens,
                                const ExpertJob *jobs, const Byte *x, float *y) {
    if ((type!=18 && type!=22) || tokens<1 || tokens>8 || !jobs || !x || !y ||
        n0<0 || n1<0 || n0>64 || n1>64 || n0+n1>tokens*8) return -1;
    constexpr int xb = 16*sizeof(ActivationBlock), width = 4096;
    const int split[] = {0,n0,n0+n1};
    int rows[2] = {}, largest[2] = {};
    for (int d=0; d<2; ++d) {
        for (int i=split[d]; i<split[d+1]; ++i) {
            const auto &j = jobs[i];
            if (!j.gate || !j.up || !j.down || j.rows<1 || j.rows>tokens) return -1;
            rows[d] += j.rows;
            if (j.rows>largest[d]) largest[d] = j.rows;
        }
    }
    if (rows[0]+rows[1]!=tokens*8) return -1;
    // Allocate before enqueueing. Output ranges stay disjoint until collection.
    for (int d=0; d<2; ++d) if (rows[d]) {
        TRY(cudaSetDevice(d));
        Scratch &s = scratch(d);
        TRY(s.X.reserve(rows[d]*xb));
        TRY(s.W.reserve(largest[d]*width*sizeof(float)));
        TRY(s.Y.reserve(rows[d]*width*sizeof(float)));
    }
    PendingExperts guard;
    for (int d=0; d<2; ++d) if (rows[d]) {
        TRY(cudaSetDevice(d));
        Scratch &s = scratch(d);
        auto *qx = static_cast<Byte *>(s.X.p);
        auto *out = static_cast<float *>(s.Y.p);
        guard.pending[d] = true;
        TRY(cudaMemcpy(qx,x,rows[d]*xb,cudaMemcpyHostToDevice));
        x += rows[d]*xb;
        for (int i=split[d]; i<split[d+1]; ++i) {
            const auto &j = jobs[i];
            int rc = enqueue_expert(type,j.rows,j.gate,j.up,j.down,qx,
                                    static_cast<float *>(s.W.p),out,false);
            if (rc) return rc;
            qx += j.rows*xb;
            out += j.rows*width;
        }
    }
    for (int d=0; d<2; ++d) if (rows[d]) {
        TRY(cudaSetDevice(d));
        TRY(cudaMemcpy(y,scratch(d).Y.p,rows[d]*width*sizeof(float),cudaMemcpyDeviceToHost));
        guard.pending[d] = false;
        y += rows[d]*width;
    }
    return 0;
}
