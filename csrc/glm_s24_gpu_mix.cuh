#pragma once
#include "glm_s24_route_order.hpp"
#include "glm_s24_rms_guard.hpp"
#include "glm_s24_scalar_exp.hpp"
// Device ports of the GLM-5.3-Flash S24 mHC mix, stream merge and router top-8.
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <stdexcept>

namespace q4iq::glm_s24::gpu {

namespace mix_detail {

constexpr int width = 4096;
constexpr int streams = 4;
constexpr int sinkhorn_steps = 20;
constexpr float hc_eps = 1e-6f;
constexpr float rms_eps = 1e-5f;

constexpr int mix_size = streams * width;
constexpr int scratch_inv = 0;
constexpr int scratch_mix = 1;
constexpr int scratch_pre = scratch_mix + 24;
constexpr int scratch_read = 32;
constexpr int route_prob = 0;

inline void check_launch() {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

__device__ __forceinline__ float sum8(const float* x) {
    return ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
}

__device__ __forceinline__ void normalize_hc(float* x, int stride) {
    float sum = hc_eps;
    for (int i = 0; i < streams; ++i) sum += x[i * stride];
    const float inv = 1.f / sum;
    for (int i = 0; i < streams; ++i) x[i * stride] *= inv;
}

__device__ __forceinline__ void sinkhorn(float* matrix) {
    for (int src = 0; src < streams; ++src) {
        float* row = matrix + src * streams;
        float peak = row[0];
        for (int j = 1; j < streams; ++j)
            if (row[j] > peak) peak = row[j];
        float sum = 0.f;
        for (int j = 0; j < streams; ++j) {
            row[j] = scalar_exp(row[j] - peak);
            sum += row[j];
        }
        const float inv = 1.f / sum;
        for (int j = 0; j < streams; ++j)
            row[j] = fmaf(row[j], inv, hc_eps);
    }
    for (int step = 0; step < sinkhorn_steps; ++step) {
        if (step != 0)
            for (int i = 0; i < streams; ++i)
                normalize_hc(matrix + streams * i, 1);
        for (int i = 0; i < streams; ++i)
            normalize_hc(matrix + i, streams);
    }
}

// One block per vector. Keep the rounded FP32 products and accept the
// parallel FP64 sum only when the serial FP32 mean is unambiguous.
// Only thread zero consumes the result. Each rank has its own stream.
template<int N>
__device__ inline float guarded_scale(const float* x, unsigned* replays) {
    __shared__ double partial[256];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256)
        sum += double(__fmul_rn(x[i], x[i]));
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid != 0) return 0.f;
    float mean;
    if (!certified_rms_mean(partial[0], N, mean)) {
        ++*replays;
        sum = 0.0;
        for (int i = 0; i < N; ++i)
            sum += double(__fmul_rn(x[i], x[i]));
        mean = float(sum / double(N));
    }
    return 1.f / sqrtf(mean + rms_eps);
}

__global__ void guarded_inv_rms_kernel(const float* residual, float* scratch, unsigned* replays) {
    const float inv = guarded_scale<mix_size>(residual, replays);
    if (threadIdx.x == 0) scratch[scratch_inv] = inv;
}

__global__ void mix_inv_rms_kernel(const float* __restrict__ residual, float* __restrict__ scratch) {
    // Coalesce residual loads and compute rounded FP32 products in parallel.
    // Preserve the GGML-compatible serial double accumulation exactly.
    constexpr int tile = 1024;
    static_assert(mix_size % tile == 0);
    __shared__ float products[tile];
    double squares = 0.0;
    for (int start = 0; start < mix_size; start += tile) {
        for (int j = threadIdx.x; j < tile; j += blockDim.x) {
            const float v = residual[start+j];
            products[j] = v*v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            #pragma unroll 16
            for (int j = 0; j < tile; ++j) squares += double(products[j]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
        scratch[scratch_inv] = 1.f / sqrtf(float(squares / double(mix_size)) + rms_eps);
}

__global__ void mix_project_kernel(const float* __restrict__ residual,
                                   const float* __restrict__ fn,
                                   const float* __restrict__ base,
                                   const float* __restrict__ scale,
                                   float* __restrict__ scratch) {
    // Keep the reference FMA chains j % 8 and the exact sum8 tree.
    // A row owns one eight-thread block, so rows can occupy different SMs.
    const int i = blockIdx.x;
    const int lane = threadIdx.x;
    const float inv = scratch[scratch_inv];
    const float* row = fn + std::size_t(i) * mix_size;
    float dot = 0.f;
    for (int j = lane; j < mix_size; j += 8)
        dot = fmaf(residual[j] * inv, row[j], dot);
    for (int offset = 4; offset; offset >>= 1)
        dot += __shfl_down_sync(0xffu, dot, offset, 8);
    if (lane != 0) return;
    const int group = i < 4 ? 0 : (i < 8 ? 1 : 2);
    const float s = scale[group];
    const float b = base[i];
    const float value = group == 2 ? fmaf(dot, s, b) : dot * s + b;
    scratch[scratch_mix + i] = value;
}

__global__ void mix_finish_kernel(float* __restrict__ scratch,
                                  float* __restrict__ post,
                                  float* __restrict__ comb) {
    float mix[24];
    for (int i = 0; i < 24; ++i) mix[i] = scratch[scratch_mix + i];
    for (int i = 0; i < streams; ++i) {
        scratch[scratch_pre + i] = 1.f / (1.f + scalar_exp(-mix[i])) + hc_eps;
        post[i] = 2.f / (1.f + scalar_exp(-mix[streams + i]));
    }
    for (int i = 0; i < streams * streams; ++i) comb[i] = mix[2 * streams + i];
    sinkhorn(comb);
}

template<bool guarded>
__global__ void mix_norm_kernel(const float* __restrict__ residual,
                                const float* __restrict__ norm,
                                float* __restrict__ scratch,
                                float* __restrict__ normalized, unsigned* replays) {
    __shared__ float values[4096];
    __shared__ float scale;
    const int tid = threadIdx.x;
    for (int j = tid; j < width; j += blockDim.x) {
        float v = 0.f;
        for (int i = 0; i < streams; ++i)
            v += scratch[scratch_pre + i] * residual[i * width + j];
        values[j] = v;
        scratch[scratch_read + j] = v;
    }
    __syncthreads();
    if constexpr (guarded) {
        const float inv = guarded_scale<width>(values, replays);
        if (tid == 0) scale = inv;
    } else if (tid == 0) {
        double squares = 0.0;
        #pragma unroll 16
        for (int j = 0; j < width; ++j)
            squares += double(values[j] * values[j]);
        scale = 1.f / sqrtf(float(squares / double(width)) + rms_eps);
    }
    __syncthreads();
    for (int j = tid; j < width; j += blockDim.x)
        normalized[j] = (scratch[scratch_read + j] * scale) * norm[j];
}

__global__ void merge_kernel(const float* __restrict__ residual,
                             const float* __restrict__ post,
                             const float* __restrict__ comb,
                             const float* __restrict__ projection,
                             float* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= streams * width) return;
    const int dst = idx / width;
    const int j = idx % width;
    float v = post[dst] * projection[j];
    for (int src = 0; src < streams; ++src)
        v += residual[src * width + j] * comb[src * streams + dst];
    out[dst * width + j] = v;
}

__global__ void route_prob_kernel(const float* __restrict__ normalized,
                                  const float* __restrict__ gate,
                                  float* __restrict__ scratch) {
    const int i = blockIdx.x;
    const int lane = threadIdx.x;
    const float* row = gate + std::size_t(i) * width;
    float sum = 0.f;
    for (int j = lane; j < width; j += 8)
        sum = fmaf(normalized[j] * 1.f, row[j], sum);
    for (int offset = 4; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffu, sum, offset, 8);
    if (lane == 0)
        scratch[route_prob + i] = 1.f / (1.f + scalar_exp(-sum));
}

__device__ inline void route_weights(const float* prob, const int* ids, float* weights) {
    double sum = 0.0;
    for (int j = 0; j < 8; ++j)
        sum += double(prob[ids[j]]);
    const float sum_float = float(sum);
    const float denominator = sum_float < 0x1p-14f ? 0x1p-14f : sum_float;
    for (int j = 0; j < 8; ++j)
        weights[j] = (prob[ids[j]] / denominator) * 2.5f;
}

__global__ void route_select_kernel(const float* __restrict__ bias,
                                    const float* __restrict__ scratch,
                                    int* __restrict__ ids,
                                    float* __restrict__ weights) {
    const float* prob = scratch + route_prob;
    __shared__ float score[288];
    __shared__ route_order::ResolveWork order_work;
    for (int i = 0; i < 288; ++i) score[i] = prob[i] + bias[i];
    route_order::select(score, ids, &order_work);
    route_weights(prob, ids, weights);
}

// One warp. Keep an immutable copy for the original resolver: a tie at
// any rank, including eighth, needs the permutation of all 288 scores.
__global__ void route_select_parallel_kernel(const float* __restrict__ bias,
                                             const float* __restrict__ scratch,
                                             int* __restrict__ ids,
                                             float* __restrict__ weights) {
    constexpr unsigned all = 0xffffffffu;
    const int lane = threadIdx.x;
    const float* prob = scratch + route_prob;
    __shared__ float score[288];
    __shared__ route_order::ResolveWork order_work;
    float remaining[9];
    bool invalid = false;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int i = lane + 32*j;
        const float x = prob[i] + bias[i];
        score[i] = remaining[j] = x;
        invalid |= !isfinite(x);
    }
    __syncwarp();
    if (__any_sync(all, invalid)) {
        // NaN comparisons in the original scan are position dependent.
        if (!lane) {
            route_order::select(score, ids, &order_work);
            route_weights(prob, ids, weights);
        }
        return;
    }

    for (int k = 0; k < 8; ++k) {
        float best = remaining[0];
        #pragma unroll
        for (int j = 1; j < 9; ++j)
            if (remaining[j] > best) best = remaining[j];
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float other = __shfl_xor_sync(all, best, d);
            if (other > best) best = other;
        }
        // Equality deliberately includes both signs of zero. Count
        // duplicates within a lane as well as across lanes.
        unsigned hits = 0;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            if (remaining[j] == best) {
                hits |= 1u << j;
                remaining[j] = -CUDART_INF_F;
            }
        }
        const unsigned winners = __ballot_sync(all, hits != 0);
        if (__popc(winners) != 1 || __any_sync(all, (hits & (hits-1)) != 0)) {
            if (!lane) route_order::resolve(score, ids, &order_work);
            break;
        }
        const int winner = __ffs(winners)-1;
        const int row = __shfl_sync(all, __ffs(hits)-1, winner);
        if (!lane) ids[k] = winner + 32*row;
    }
    if (!lane) route_weights(prob, ids, weights);
}

} // namespace mix_detail

template<class Trace>
inline void mix(Trace& trace, const float* residual, const float* fn, const float* base,
                const float* scale, const float* norm, float* post, float* comb,
                float* normalized, float* scratch, unsigned* replays) {
    if (replays)
        mix_detail::guarded_inv_rms_kernel<<<1, 256>>>(residual, scratch, replays);
    else
        mix_detail::mix_inv_rms_kernel<<<1, 256>>>(residual, scratch);
    mix_detail::check_launch();
    trace.end_phase(Trace::inv_rms);
    mix_detail::mix_project_kernel<<<24, 8>>>(residual, fn, base, scale, scratch);
    mix_detail::check_launch();
    trace.end_phase(Trace::projection);
    mix_detail::mix_finish_kernel<<<1, 1>>>(scratch, post, comb);
    mix_detail::check_launch();
    trace.end_phase(Trace::sinkhorn);
    if (replays)
        mix_detail::mix_norm_kernel<true><<<1, 256>>>(residual, norm, scratch, normalized, replays);
    else
        mix_detail::mix_norm_kernel<false><<<1, 256>>>(residual, norm, scratch, normalized, nullptr);
    mix_detail::check_launch();
    trace.end_phase(Trace::mix_norm);
}

inline void merge(const float* residual, const float* post, const float* comb,
                  const float* projection, float* out) {
    constexpr int total = mix_detail::streams * mix_detail::width;
    mix_detail::merge_kernel<<<(total + 255) / 256, 256>>>(
        residual, post, comb, projection, out);
    mix_detail::check_launch();
}

template<class Trace>
inline void route(Trace& trace, const float* normalized, const float* gate, const float* bias,
                  int* ids, float* weights, float* scratch, bool parallel_route) {
    mix_detail::route_prob_kernel<<<288, 8>>>(normalized, gate, scratch);
    mix_detail::check_launch();
    trace.end_phase(Trace::probability);
    if (parallel_route)
        mix_detail::route_select_parallel_kernel<<<1, 32>>>(bias, scratch, ids, weights);
    else
        mix_detail::route_select_kernel<<<1, 1>>>(bias, scratch, ids, weights);
    mix_detail::check_launch();
    trace.end_phase(Trace::selection);
}

} // namespace q4iq::glm_s24::gpu
