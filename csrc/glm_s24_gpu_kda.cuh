#pragma once
#include "glm_s24_scalar_exp.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace q4iq::glm_s24::gpu {

namespace kda_detail {

constexpr int width = 8192;
constexpr int head_width = 128;
constexpr int head_count = 64;

__device__ __forceinline__ float logistic(float x) {
    return 1.f / (1.f + scalar_exp(-x));
}

__device__ __forceinline__ float head_dot(const float* a, const float* b) {
    float partial[32]{};
    #pragma unroll
    for (int i = 0; i < head_width; ++i)
        partial[i % 32] = fmaf(a[i], b[i], partial[i % 32]);
    for (int n = 16; n >= 4; n /= 2)
        for (int j = 0; j < n; ++j)
            partial[j] += partial[j + n];
    return (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

__global__ void filter_kernel(float* qkv, const float* conv, float* history) {
    const int p = blockIdx.x / head_count;
    const int h = blockIdx.x % head_count;
    const int j = threadIdx.x;
    const int c = h * head_width + j;

    const float* taps = conv + (size_t(p) * width + c) * 4;
    const float h0 = history[(0 * 3 + p) * width + c];
    const float h1 = history[(1 * 3 + p) * width + c];
    const float h2 = history[(2 * 3 + p) * width + c];
    const float raw = qkv[size_t(p) * width + c];

    float sum = 0;
    sum += h0 * taps[0];
    sum += h1 * taps[1];
    sum += h2 * taps[2];
    sum += raw * taps[3];

    history[(0 * 3 + p) * width + c] = h1;
    history[(1 * 3 + p) * width + c] = h2;
    history[(2 * 3 + p) * width + c] = raw;

    __shared__ float values[head_width];
    __shared__ float inv_scale;
    float y = sum / (1.f + act_exp(-sum));
    values[j] = y;
    __syncthreads();

    if (p < 2) {
        if (j == 0) {
            double squares = 0;
            for (int i = 0; i < head_width; ++i)
                squares += double(values[i] * values[i]);
            inv_scale = 1.f / sqrtf(float(squares / head_width) + 1e-6f / head_width);
        }
        __syncthreads();
        y = (y * inv_scale) * (1.f / sqrtf(float(head_width)));
    }
    qkv[size_t(p) * width + c] = y;
}

__global__ void scan_kernel(const float* qkv, float* scan, const float* f, const float* g,
                            const float* beta, const float* bias, const float* decay,
                            const float* norm, float* gated) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int base = h * head_width;

    __shared__ float dec[head_width];
    __shared__ float ys[head_width];
    __shared__ float inv_rms;

    const float d = (f[base + j] + bias[base + j]) * decay[h];
    dec[j] = scalar_exp(-5.f * logistic(-d));
    __syncthreads();

    const float beta_value = logistic(beta[h]);
    float* state = scan + size_t(base) * head_width;
    const float* q = qkv + base;
    const float* k = qkv + width + base;
    const float* v = qkv + 2 * width + base;
    float* row = state + size_t(j) * head_width;

    for (int i = 0; i < head_width; ++i) row[i] *= dec[i];
    const float delta = beta_value * (v[j] - head_dot(row, k));
    for (int i = 0; i < head_width; ++i)
        row[i] = fmaf(delta, k[i], row[i]);
    const float y = head_dot(row, q) * (1.f / sqrtf(float(head_width)));
    ys[j] = y;
    __syncthreads();

    if (j == 0) {
        double squares = 0;
        for (int i = 0; i < head_width; ++i)
            squares += double(ys[i] * ys[i]);
        inv_rms = 1.f / sqrtf(float(squares / head_width) + 1e-5f);
    }
    __syncthreads();

    float value = y * inv_rms;
    value = value * norm[j];
    value = value * logistic(g[base + j]);
    gated[base + j] = value;
}

} // namespace kda_detail

inline void kda_filter(float* qkv, const float* conv, float* history) {
    kda_detail::filter_kernel<<<3 * kda_detail::head_count, kda_detail::head_width>>>(
        qkv, conv, history);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

inline void kda_scan(float* qkv, float* scan, const float* f,
                     const float* g, const float* beta, const float* bias,
                     const float* decay, const float* norm, float* gated) {
    kda_detail::scan_kernel<<<kda_detail::head_count, kda_detail::head_width>>>(
        qkv, scan, f, g, beta, bias, decay, norm, gated);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

inline void kda(float* qkv, const float* conv, float* history, float* scan, const float* f,
                const float* g, const float* beta, const float* bias, const float* decay,
                const float* norm, float* gated) {
    kda_filter(qkv, conv, history);
    kda_scan(qkv, scan, f, g, beta, bias, decay, norm, gated);
}

} // namespace q4iq::glm_s24::gpu
