#pragma once
// Shared fixture for direct gate/up prefill probes; compare output across builds.
#include "kernels_iq_sm86.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <type_traits>

using q4iq::block_q8_1;
using q4iq::k_moe_gu_silu_q8_pf;

template<class W> static void fill_weights(W& w, std::mt19937& rng) {
    w.d = __float2half((1 + rng() % 8) * (1.0f / 4096));
    for (auto& q : w.qs) q = rng();  // full width (16-bit IQ2_XS or 8-bit IQ3_S)
    if constexpr (std::is_same_v<W, q4iq::block_iq3_s>) {
        for (auto& q : w.qh) q = static_cast<uint8_t>(rng());
        for (auto& q : w.signs) q = static_cast<uint8_t>(rng());
    }
    for (auto& q : w.scales) q = static_cast<uint8_t>(rng());
}

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T>
class DeviceBuffer {
public:
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t size) { check_cuda(cudaMalloc(&ptr, size * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& values) : DeviceBuffer(values.size()) {
        check_cuda(cudaMemcpy(ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

template<int Type, class Weight>
int prefill_probe(int argc, char** argv) {
    char* end = nullptr;
    const long batch = argc == 3 ? std::strtol(argv[1], &end, 10) : 0;
    if (batch < 1 || batch > 65 || *end != '\0') {
        std::fprintf(stderr, "usage: %s B(1..65) OUTPUT\n", argv[0]);
        return 2;
    }

    constexpr int experts = 64, blocks = 16, row_blocks = 8;
    constexpr size_t projection_blocks = blocks * 32 * row_blocks;
    constexpr size_t row_bytes = row_blocks * sizeof(Weight);
    constexpr size_t up_offset = projection_blocks * sizeof(Weight);
    std::mt19937 rng(42);
    std::vector<Weight> weights(experts * 2 * projection_blocks);
    for (auto& w : weights) fill_weights(w, rng);
    std::vector<block_q8_1> activations(batch * 64);
    for (auto& x : activations) {
        const float d = (1 + rng() % 8) * (1.0f / 1024);
        int sum = 0;
        for (auto& q : x.qs) {
            q = static_cast<int>(rng() % 255) - 127;
            sum += q;
        }
        x.ds = __floats2half2_rn(d, d * sum);
    }

    DeviceBuffer<Weight> d_weights(weights);
    DeviceBuffer<block_q8_1> d_x(activations);
    std::vector<const uint8_t*> pointers(experts);
    std::vector<int> active(experts), offsets(experts + 1), sorted(experts * batch);
    std::iota(active.begin(), active.end(), 0);
    for (int e = 0; e < experts; ++e) {
        pointers[e] = reinterpret_cast<const uint8_t*>(d_weights.ptr + e * 2 * projection_blocks);
        offsets[e + 1] = (e + 1) * batch;
        for (int t = 0; t < batch; ++t) sorted[e * batch + t] = (batch - 1 - t + e) % batch;
    }
    DeviceBuffer<const uint8_t*> d_ptrs(pointers);
    DeviceBuffer<int> d_active(active), d_n(std::vector<int>{experts}), d_offsets(offsets), d_sorted(sorted);
    std::vector<block_q8_1> output(experts * batch * blocks), serial(blocks);
    DeviceBuffer<block_q8_1> d_output(output.size()), d_serial(blocks);
    k_moe_gu_silu_q8_pf<Type><<<dim3(experts, blocks), 256>>>(
        d_ptrs.ptr, d_active.ptr, d_n.ptr, d_offsets.ptr, d_sorted.ptr, d_x.ptr,
        d_output.ptr, row_bytes, up_offset);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(output.data(), d_output.ptr, output.size() * sizeof(output[0]), cudaMemcpyDeviceToHost));

    // Compare the first expert's batched output (including the last tail) with
    // one independent launch per token through the same kernel's m == 1 path.
    const int one = 1;
    check_cuda(cudaMemcpy(d_offsets.ptr + 1, &one, sizeof(one), cudaMemcpyHostToDevice));
    for (int t = 0; t < batch; ++t) {
        k_moe_gu_silu_q8_pf<Type><<<dim3(1, blocks), 256>>>(
            d_ptrs.ptr, d_active.ptr, d_n.ptr, d_offsets.ptr, d_sorted.ptr + t, d_x.ptr,
            d_serial.ptr, row_bytes, up_offset);
        check_cuda(cudaGetLastError());
        check_cuda(cudaMemcpy(serial.data(), d_serial.ptr, blocks * sizeof(serial[0]), cudaMemcpyDeviceToHost));
        if (std::memcmp(serial.data(), output.data() + t * blocks, blocks * sizeof(serial[0])) != 0) {
            std::fprintf(stderr, "B=%ld: batched and serial Q8_1 differ at sorted token %d\n", batch, t);
            return 1;
        }
    }

    // Compare all experts against the same probe compiled with the baseline header.
    std::FILE* file = std::fopen(argv[2], "wb");
    if (!file) {
        std::perror(argv[2]);
        return 2;
    }
    const size_t written = std::fwrite(output.data(), sizeof(output[0]), output.size(), file);
    if (std::fclose(file) != 0 || written != output.size()) {
        std::fprintf(stderr, "Failed to write Q8_1 output\n");
        return 2;
    }
    std::printf("B=%ld: batched and serial Q8_1 match for the first expert\n", batch);
    return 0;
}
