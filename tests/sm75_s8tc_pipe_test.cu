// Emit exact packed-sk4 output bits for comparison across flag settings.
#include "kernels_iq_sm86.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

#define CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(1); \
    } \
} while (0)

using namespace q4iq;

template<int BT, bool F32>
void run(int n, int blocks, int batch, std::mt19937& rng) {
    std::vector<s8tc_tile_q5_K> weights(((n+15)/16)*blocks);
    std::vector<block_q8_1> activations(batch*blocks);
    for (auto& tile : weights) {
        for (auto& q : tile.ql) q = make_uint2(rng(), rng());
        for (auto& q : tile.qh) q = static_cast<uint16_t>(rng());
        for (auto& dm : tile.dm)
            dm = __floats2half2_rn((1 + rng()%64)/512.0f, (1 + rng()%64)/128.0f);
    }
    for (auto& block : activations) {
        int sum = 0;
        for (auto& q : block.qs) {
            q = static_cast<int>(rng()%255) - 127;
            sum += q;
        }
        float d = (1 + rng()%128)/1024.0f;
        block.ds = __floats2half2_rn(d, d*sum);
    }

    s8tc_tile_q5_K* w;
    block_q8_1* x;
    using Output = std::conditional_t<F32, float, __nv_bfloat16>;
    std::vector<Output> result(n*batch);
    Output* y;
    const size_t bytes = result.size()*sizeof(Output);
    CHECK(cudaMalloc(&w, weights.size()*sizeof(*w)));
    CHECK(cudaMalloc(&x, activations.size()*sizeof(*x)));
    CHECK(cudaMalloc(&y, bytes));
    CHECK(cudaMemcpy(w, weights.data(), weights.size()*sizeof(*w), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, activations.data(), activations.size()*sizeof(*x), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(y, 0xff, bytes));
    k_s8tc_packed_16r_sk4<GGML_TYPE_Q5_K, BT, F32>
        <<<dim3((n+15)/16, (batch+8*BT-1)/(8*BT)), 128>>>(
            reinterpret_cast<const uint8_t*>(w), x, y, n, blocks*32, batch);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(result.data(), y, bytes, cudaMemcpyDeviceToHost));
    for (const auto& value : result) {
        if (!std::isfinite(static_cast<float>(value))) std::exit(2);
    }
    if (std::fwrite(result.data(), sizeof(Output), result.size(), stdout) != result.size())
        std::exit(3);
    CHECK(cudaFree(w));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}

int main() {
    std::mt19937 rng(755);
    // Inactive warps, single iterations, uneven tails, and a long K loop.
    for (int blocks : {1, 4, 5, 64, 256}) {
        run<1, true>(17, blocks, 1, rng);
        run<1, false>(17, blocks, 7, rng);
        run<4, true>(17, blocks, 33, rng);
        run<4, false>(17, blocks, 64, rng);
    }
}
