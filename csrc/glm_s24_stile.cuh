#pragma once
// Standalone raw GGUF -> Qwen 16x256 STile byte permutation for the fixed
// GLM S24 routed-expert matrices: IQ2_XXS (T=16), IQ2_S (T=22), IQ3_XXS (T=18).
// Layout matches csrc/glm_s24_iq.cuh's raw/tile views and is the inverse of
// exp/glm53-sm75/repack.py::untile / kernels_iq_w4 s8tc_stile_* layouts.
// No pp2/model headers are required.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define Q4SM_STILE_HD __host__ __device__
#else
#define Q4SM_STILE_HD
#endif

namespace q4iq::glm_s24 {

template<int T> struct StileMatrix;

template<> struct StileMatrix<16> {
    static constexpr std::size_t rows = 2048;
    static constexpr std::size_t cols = 4096;
    static constexpr std::size_t block_bytes = 66;
    static constexpr std::size_t blocks_per_row = cols / 256;
    static constexpr std::size_t row_bytes = blocks_per_row * block_bytes;
    static constexpr std::size_t bytes = rows * row_bytes;
};

template<> struct StileMatrix<22> {
    static constexpr std::size_t rows = 4096;
    static constexpr std::size_t cols = 2048;
    static constexpr std::size_t block_bytes = 82;
    static constexpr std::size_t blocks_per_row = cols / 256;
    static constexpr std::size_t row_bytes = blocks_per_row * block_bytes;
    static constexpr std::size_t bytes = rows * row_bytes;
};

template<> struct StileMatrix<18> {
    static constexpr std::size_t rows = 4096;
    static constexpr std::size_t cols = 2048;
    static constexpr std::size_t block_bytes = 98;
    static constexpr std::size_t blocks_per_row = cols / 256;
    static constexpr std::size_t row_bytes = blocks_per_row * block_bytes;
    static constexpr std::size_t bytes = rows * row_bytes;
};

template<int T>
Q4SM_STILE_HD inline std::size_t stile_bytes() {
    return StileMatrix<T>::bytes;
}

// Offset inside one 16x256 STile super-tile (16 * block_bytes bytes) for a
// raw GGUF byte at row r (0..15) and offset b inside its 256-weight block.
template<int T>
Q4SM_STILE_HD inline std::size_t stile_tile_offset(std::size_t r, std::size_t b) {
    if constexpr (T == 16) {
        // d[16] | aux[8][16] (32..543) | q[8][16] (544..1055)
        if (b < 2) return 2 * r + b;
        const std::size_t j = b - 2;
        const std::size_t s = j / 8;
        const std::size_t k = j % 8;
        if (k < 4) return 544 + (s * 16 + r) * 4 + k;
        return 32 + (s * 16 + r) * 4 + (k - 4);
    } else if constexpr (T == 22) {
        // d[16] | sc[8][16] (32..159) | qh[8][16] (160..287) |
        // signs[8][16] (288..799) | q[8][16] (800..1311)
        if (b < 2) return 2 * r + b;
        if (b < 34) {
            const std::size_t j = b - 2;
            const std::size_t s = j / 4;
            return 800 + (s * 16 + r) * 4 + (j % 4);
        }
        if (b < 66) {
            const std::size_t j = b - 34;
            const std::size_t s = j / 4;
            return 288 + (s * 16 + r) * 4 + (j % 4);
        }
        if (b < 74) return 160 + (b - 66) * 16 + r;
        return 32 + (b - 74) * 16 + r;
    } else if constexpr (T == 18) {
        // d[16] | aux[8][16] (32..543) | q[8][32] (544..1567)
        if (b < 2) return 2 * r + b;
        if (b >= 66) {
            const std::size_t j = b - 66;
            const std::size_t s = j / 4;
            return 32 + (s * 16 + r) * 4 + (j % 4);
        }
        const std::size_t j = b - 2;
        const std::size_t s = j / 8;
        const std::size_t u = j % 8;
        const std::size_t lane = (r % 8) * 4 + (u % 4);
        return 544 + (s * 32 + lane) * 4 + (r / 8) * 2 + (u / 4);
    } else {
        static_assert(T == 16 || T == 18 || T == 22, "unsupported GLM S24 STile type");
        return 0;
    }
}

// Raw row-major GGUF byte offset -> STile byte offset, for the fixed matrix
// shape selected by T. Precondition: raw_offset < stile_bytes<T>().
template<int T>
Q4SM_STILE_HD inline std::size_t stile_offset(std::size_t raw_offset) {
    using M = StileMatrix<T>;
    const std::size_t row = raw_offset / M::row_bytes;
    const std::size_t within = raw_offset % M::row_bytes;
    const std::size_t kb = within / M::block_bytes;
    const std::size_t b = within % M::block_bytes;
    return ((row / 16) * M::blocks_per_row + kb) * (16 * M::block_bytes)
         + stile_tile_offset<T>(row % 16, b);
}

#if defined(__CUDACC__)
namespace gpu {

template<int T>
__global__ void pack_stile_kernel(const unsigned char* __restrict__ raw,
                                  unsigned char* __restrict__ dst) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < StileMatrix<T>::bytes)
        dst[stile_offset<T>(i)] = raw[i];
}

// Launch the fixed-shape permutation on the default stream. raw and dst must
// each cover stile_bytes<T>() bytes and must not overlap; no allocation or
// synchronization is performed.
template<int T>
inline cudaError_t pack_stile(const unsigned char* raw, unsigned char* dst) {
    static_assert(T == 16 || T == 18 || T == 22, "unsupported GLM S24 STile type");
    if (raw == nullptr || dst == nullptr) return cudaErrorInvalidValue;
    const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(raw);
    const std::uintptr_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
    constexpr std::size_t bytes = StileMatrix<T>::bytes;
    if (raw_addr < dst_addr + bytes && dst_addr < raw_addr + bytes)
        return cudaErrorInvalidValue;
    constexpr unsigned threads = 256;
    constexpr unsigned blocks = unsigned((bytes + threads - 1) / threads);
    pack_stile_kernel<T><<<blocks, threads>>>(raw, dst);
    return cudaGetLastError();
}

} // namespace gpu
#endif

} // namespace q4iq::glm_s24

#undef Q4SM_STILE_HD
