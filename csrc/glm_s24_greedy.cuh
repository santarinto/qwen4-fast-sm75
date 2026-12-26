#pragma once
#include "glm_s24_head.hpp"
#include <cuda_runtime.h>
#include <cfloat>

namespace q4iq::glm_s24::gpu {

// One checked argmax, preserving first occurrence on ties.
__global__ void greedy(const float* logits, int* token) {
    int best = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i])) { *token = -1; return; }
        if (logits[i] > logits[best]) best = i;
    }
    *token = best;
}

namespace greedy_detail {
struct Candidate {
    float value;
    int index;
    int invalid;
};

// All 32 lanes participate. Only lane zero consumes the final pair.
__device__ inline Candidate reduce(Candidate best) {
    best.invalid = __any_sync(0xffffffffu, best.invalid);
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        float v = __shfl_down_sync(0xffffffffu, best.value, offset);
        int i = __shfl_down_sync(0xffffffffu, best.index, offset);
        if (v > best.value || (v == best.value && i < best.index)) {
            best.value = v;
            best.index = i;
        }
    }
    return best;
}
} // namespace greedy_detail

// Exactly one 256-thread CTA. Empty lanes lose even to a real -FLT_MAX.
__global__ void greedy_parallel(const float* logits, int* token, int count) {
    using greedy_detail::Candidate;
    __shared__ Candidate winners[8];
    const int tid = threadIdx.x;
    const Candidate empty{-FLT_MAX, count, 0};
    Candidate best = empty;
    for (int i = tid; i < count; i += 256) {
        const float v = logits[i];
        best.invalid |= !isfinite(v);
        // This lane visits increasing indices, so keep the first equal value.
        if (best.index == count || v > best.value) {
            best.value = v;
            best.index = i;
        }
    }
    best = greedy_detail::reduce(best);
    if (tid % 32 == 0) winners[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = greedy_detail::reduce(tid < 8 ? winners[tid] : empty);
        if (tid == 0) *token = best.invalid ? -1 : best.index;
    }
}
} // namespace q4iq::glm_s24::gpu
