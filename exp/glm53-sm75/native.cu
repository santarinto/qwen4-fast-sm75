// Correctness path. No peer access, device globals, graph capture or fast math.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

using Byte = unsigned char;
#define HD __host__ __device__ inline
#define TRY(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) return int(e); } while (0)

HD float fp16(const Byte *p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

#include "iq.cuh"

template<int T> HD float weight(const Byte *w, int pitch, int j, int i) {
    if constexpr (T == 16 || T == 18 || T == 22) return iq_weight<T>(w,pitch,j,i);
    const Byte *row = w + size_t(j)*pitch;
    if constexpr (T == 8) {
        const Byte *b = row + i / 32 * 34;
        return fp16(b) * int8_t(b[2 + i % 32]);
    } else if constexpr (T == 12) {
        const Byte *b = row + i / 256 * 144;
        const Byte *sc = b + 4;
        int g = i / 32 % 8;
        int scale = g < 4 ? sc[g] & 63 : (sc[g+4] & 15) | ((sc[g-4] >> 6) << 4);
        int bias = g < 4 ? sc[g+4] & 63 : (sc[g+4] >> 4) | ((sc[g] >> 6) << 4);
        int q = (b[16 + g/2*32 + i%32] >> (4*(g%2))) & 15;
        return fp16(b)*scale*q - fp16(b+2)*bias;
    } else {
        const Byte *b = row + i / 256 * 210;
        int half_id = i/128 % 2, group = i/32 % 4;
        int lo = (b[64*half_id + i%64] >> (4*(group/2))) & 15;
        int hi = (b[128 + 32*half_id + i%32] >> (2*group)) & 3;
        return fp16(b+208) * int8_t(b[192 + i/16%16]) * (lo + 16*hi - 32);
    }
}

template<int T> __global__ void gemv(const Byte *w, const float *x, float *y, int n, int pitch) {
    const int lane = threadIdx.x;
    float sum = 0;
    for (int i = lane; i < n; i += 32) sum += weight<T>(w,pitch,blockIdx.x,i)*x[i];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane) y[blockIdx.x] = sum;
}

// Short-lived allocations keep the probe independent of any production runtime.
struct Buffer {
    void *ptr = nullptr;
    ~Buffer() { if (ptr) cudaFree(ptr); }
};

#include "latent.cuh"

template<int T> int project(int device, const Byte *w, const float *x, float *y,
                            int rows, int n, int pitch) {
    if (device == -1) {
        for (int j = 0; j < rows; ++j) {
            float sums[32] = {};
            for (int i = 0; i < n; ++i) sums[i%32] += weight<T>(w,pitch,j,i)*x[i];
            for (int d = 16; d; d >>= 1)
                for (int k = 0; k < d; ++k) sums[k] += sums[k+d];
            y[j] = sums[0];
        }
        return 0;
    }
    TRY(cudaSetDevice(device));
    Buffer W, X, Y;
    size_t bytes = size_t(rows)*pitch;
    TRY(cudaMalloc(&W.ptr, bytes));
    TRY(cudaMalloc(&X.ptr, n*sizeof(float)));
    TRY(cudaMalloc(&Y.ptr, rows*sizeof(float)));
    TRY(cudaMemcpy(W.ptr, w, bytes, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(X.ptr, x, n*sizeof(float), cudaMemcpyHostToDevice));
    gemv<T><<<rows,32>>>((Byte*)W.ptr, (float*)X.ptr, (float*)Y.ptr, n, pitch);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(y, Y.ptr, rows*sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int matvec(int device, int type, const Byte *w, const float *x, float *y,
                      int rows, int n, int pitch) {
    if (type == 8) return project<8>(device,w,x,y,rows,n,pitch);
    if (type == 12) return project<12>(device,w,x,y,rows,n,pitch);
    if (type == 14) return project<14>(device,w,x,y,rows,n,pitch);
    if (rows%16 || n%256) return -1;
    if (type == 16) return project<16>(device,w,x,y,rows,n,pitch);
    if (type == 18) return project<18>(device,w,x,y,rows,n,pitch);
    if (type == 22) return project<22>(device,w,x,y,rows,n,pitch);
    return -1;
}

// Each row is a value channel. Independent of the reference [head,key,value] layout.
HD void update(float *state, const float *input, float *out, int j, int channels) {
    constexpr int D = 128;
    const float *q = input + j/D*D;
    const float *k = q + channels;
    const float *decay = k + 2*channels;
    const float v = input[2*channels + j], beta = input[4*channels + j/D];
    float *s = state + j*D;
    float predicted = 0;
    for (int i = 0; i < D; ++i) {
        s[i] *= decay[i];
        predicted += k[i]*s[i];
    }
    float delta = beta*(v-predicted), result = 0;
    for (int i = 0; i < D; ++i) {
        s[i] += k[i]*delta;
        result += q[i]*s[i];
    }
    out[j] = result/sqrtf(float(D));
}

__global__ void scan(float *s, const float *input, float *out, int n) {
    update(s, input, out, blockIdx.x*128 + threadIdx.x, n);
}

extern "C" int kda(int device, float *state, const float *input, float *out, int heads) {
    int n = heads*128;
    if (device == -1) {
        for (int j = 0; j < n; ++j) update(state,input,out,j,n);
        return 0;
    }
    TRY(cudaSetDevice(device));
    Buffer S, X, Y;
    size_t sb = n*128*sizeof(float), xb = (4*n+heads)*sizeof(float);
    TRY(cudaMalloc(&S.ptr, sb));
    TRY(cudaMalloc(&X.ptr, xb));
    TRY(cudaMalloc(&Y.ptr, n*sizeof(float)));
    TRY(cudaMemcpy(S.ptr, state, sb, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(X.ptr, input, xb, cudaMemcpyHostToDevice));
    scan<<<heads,128>>>((float*)S.ptr, (float*)X.ptr, (float*)Y.ptr, n);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out, Y.ptr, n*sizeof(float), cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(state, S.ptr, sb, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int check_pair() {
    int count = 0;
    TRY(cudaGetDeviceCount(&count));
    if (count != 2) return -2;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp props{};
        TRY(cudaGetDeviceProperties(&props, i));
        if (props.major != 7 || props.minor != 5) return -3;
    }
    return 0;
}
