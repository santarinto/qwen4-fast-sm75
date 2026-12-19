#pragma once
// Turing ISA adapters. Operand order follows the existing sm_80 fragment layout.
// Native sm_75 integer MMA is m8n8k16: A row=groupID and
// col=4*threadID_in_group+byte; B is transposed; C row=groupID and
// col=2*threadID_in_group+{0,1}. The m16 wrappers run the lower/upper M=8
// halves with shared B, and the K32 wrapper accumulates a second K=16 slice.
// This is compilation/static-layout support, not a numerically validated
// inference backend. Lane-by-lane integer/FP16 comparisons remain required.
#include <cstdint>

namespace q4iq {
namespace sm75 {
#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 750)

__device__ __forceinline__ void mma_m8n8k16_s8(
    int& d0, int& d1, uint32_t a, uint32_t b
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a), "r"(b)
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    // The two M=8 halves share B. Every lane participates in both instructions.
    mma_m8n8k16_s8(d0, d1, a0, b0);
    mma_m8n8k16_s8(d2, d3, a1, b0);
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    // Accumulate the second K=16 slice into the same M halves.
    mma_m16n8k16_s8(d0, d1, d2, d3, a0, a1, b0);
    mma_m16n8k16_s8(d0, d1, d2, d3, a2, a3, b1);
}

__device__ __forceinline__ void mma_m16n8k8_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    mma_m16n8k8_f16(d0, d1, d2, d3, a0, a1, b0);
    mma_m16n8k8_f16(d0, d1, d2, d3, a2, a3, b1);
}

__device__ __forceinline__ void unsupported_bf16_mma() {
    // Never emulate BF16 by silently narrowing its exponent range to FP16.
    // Qwen4IQEngine::init rejects sm_75 before loading weights or capturing graphs.
    // S1 must route BF16 work to FP32 before that host guard can be removed.
    asm volatile("trap;");
}

#endif
} // namespace sm75
} // namespace q4iq
