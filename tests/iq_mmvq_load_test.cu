// Compile the same probe twice with -I pointing at the base/candidate csrc.
#include "kernels_iq_sm86.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace q4iq;

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}

template<int Format, class Block>
void probe(FILE* output, int sb, int offset) {
    constexpr int rows = 5, batch = 3; // Partial final CTA and token tile.
    const int stride = sb * 8;
    std::mt19937 rng(47 + sb);
    std::vector<Block> w(rows * sb);
    for (size_t i = 0; i < w.size(); ++i) {
        auto& b = w[i];
        auto* p = reinterpret_cast<uint8_t*>(&b);
        for (size_t j = 0; j < sizeof(b); ++j) p[j] = rng();
        if constexpr (Format == GGML_TYPE_IQ4_XS) {
            b.d = __float2half(i % 3 == 0 ? 0.0f : -0.125f);
        } else {
            // Set just the exponent/sign-bearing nibble to avoid NaN scales.
            b.scales[7] = (b.scales[7] & 15) | ((i % 2 ? 3 : 11) << 4);
        }
    }
    std::vector<block_q8_1> x(4 * stride);
    for (auto& b : x) {
        int sum = 0;
        for (auto& q : b.qs) { q = static_cast<int>(rng() % 255) - 127; sum += q; }
        b.ds = __floats2half2_rn(0.0625f, sum * 0.0625f);
    }
    uint8_t* dw;
    block_q8_1* dx;
    float* dy;
    size_t bytes = w.size() * sizeof(Block);
    check(cudaMalloc(&dw, offset + bytes));
    check(cudaMalloc(&dx, x.size() * sizeof(*dx)));
    check(cudaMalloc(&dy, rows * batch * sizeof(*dy)));
    check(cudaMemcpy(dw + offset, w.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(*dx), cudaMemcpyHostToDevice));
    k_ggml_mmvq_32<Format, 4, true><<<2, 128>>>(dw + offset, dx, dy, rows,
        sb * 256, sb * sizeof(Block), batch);
    check(cudaGetLastError());
    float out[rows * batch];
    check(cudaMemcpy(out, dy, sizeof(out), cudaMemcpyDeviceToHost));
    if (std::fwrite(out, sizeof(out), 1, output) != 1) std::exit(2);
    check(cudaFree(dw)); check(cudaFree(dx)); check(cudaFree(dy));
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    FILE* out = std::fopen(argv[1], "wb");
    if (!out) return 2;
    for (int sb : {1, 2, 5}) {
        for (int offset : {0, 4}) {
            probe<GGML_TYPE_IQ4_XS, block_iq4_xs>(out, sb, offset);
            probe<GGML_TYPE_IQ1_M, block_iq1_m>(out, sb, offset);
        }
    }
    return std::fclose(out) != 0;
}
