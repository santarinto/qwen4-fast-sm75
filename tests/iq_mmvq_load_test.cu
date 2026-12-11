// Compile the same probe twice with -I pointing at the base/candidate csrc.
#include "kernels_iq_sm86.cuh"
#include <cmath>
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

enum class Kernel { Warp, Subwarp8, Subwarp16, Shared, SplitK, Down };

template<int Format, class Block, Kernel Path>
void probe(FILE* output, int sb, int offset) {
    constexpr bool down = Path == Kernel::Down;
    constexpr bool subwarp = Path == Kernel::Subwarp8 || Path == Kernel::Subwarp16;
    constexpr int rows = down ? HIDDEN_SIZE : subwarp || Path == Kernel::Shared ? 20 : 5;
    constexpr int batch = down || Path == Kernel::Shared ? 8 : 3;
    constexpr int experts = down ? 2 : 1;
    constexpr size_t down_offset = down ? 8 : 0;
    const int stride = sb * 8;
    const size_t row_bytes = sb * sizeof(Block);
    std::mt19937 rng(47 + sb);
    std::vector<Block> w(experts * rows * sb);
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
    std::vector<block_q8_1> x((batch == 8 ? 8 : 4) * stride);
    for (auto& b : x) {
        int sum = 0;
        for (auto& q : b.qs) { q = static_cast<int>(rng() % 255) - 127; sum += q; }
        b.ds = __floats2half2_rn(0.0625f, sum * 0.0625f);
    }
    uint8_t* dw;
    block_q8_1* dx;
    float* dy;
    size_t bytes = w.size() * sizeof(Block);
    check(cudaMalloc(&dw, offset + down_offset + bytes));
    check(cudaMalloc(&dx, x.size() * sizeof(*dx)));
    std::vector<float> out(rows * batch);
    const size_t out_bytes = out.size() * sizeof(out[0]);
    check(cudaMalloc(&dy, out_bytes));
    // Unwritten output stays NaN and fails even when both revisions miss it.
    check(cudaMemset(dy, 0xff, out_bytes));
    const uint8_t* weight_view = dw + offset;
    check(cudaMemcpy(dw + offset + down_offset, w.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(*dx), cudaMemcpyHostToDevice));

    const uint8_t** d_experts = nullptr;
    int* d_ids = nullptr;
    float* d_weights = nullptr;
    if constexpr (down) {
        const uint8_t* expert_ptrs[] = {weight_view, weight_view + rows * row_bytes};
        const int ids[] = {1, 0, 0, 1, 0, 1, 1, 0};
        const float weights[] = {1.f, .5f, .25f, .125f, .25f, .5f, .75f, .625f};
        check(cudaMalloc(&d_experts, sizeof(expert_ptrs)));
        check(cudaMalloc(&d_ids, sizeof(ids)));
        check(cudaMalloc(&d_weights, sizeof(weights)));
        check(cudaMemcpy(d_experts, expert_ptrs, sizeof(expert_ptrs), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, ids, sizeof(ids), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_weights, weights, sizeof(weights), cudaMemcpyHostToDevice));
        k_moe_down_t1<Format><<<dim3(batch, rows / 8), 128>>>(
            d_experts, d_ids, d_weights, dx, dy, row_bytes, down_offset);
    } else if constexpr (subwarp) {
        constexpr int lanes = Path == Kernel::Subwarp8 ? 8 : 16;
        constexpr int rows_per_block = 128 / lanes;
        // An incomplete CTA still contains whole warps: the kernel uses full shuffle masks.
        k_ggml_mmvq_subwarp<Format, 4, lanes, true>
            <<<(rows + rows_per_block - 1) / rows_per_block, 128>>>(
                weight_view, dx, dy, rows, sb * 256, row_bytes, batch);
    } else if constexpr (Path == Kernel::Shared) {
        k_ggml_mmvq_32_k2048_sx<Format, 8, 4, true><<<2, 128>>>(
            weight_view, dx, dy, rows, row_bytes, batch);
    } else if constexpr (Path == Kernel::SplitK) {
        k_ggml_mmvq_1row_256<Format, 4, true><<<rows, 256>>>(
            weight_view, dx, dy, rows, sb * 256, row_bytes, batch);
    } else {
        k_ggml_mmvq_32<Format, 4, true><<<2, 128>>>(
            weight_view, dx, dy, rows, sb * 256, row_bytes, batch);
    }
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), dy, out_bytes, cudaMemcpyDeviceToHost));
    for (float value : out) {
        if (!std::isfinite(value)) {
            std::fprintf(stderr, "Unwritten or nonfinite output: kernel=%d format=%d K=%d offset=%d\n",
                         static_cast<int>(Path), Format, sb * 256, offset);
            std::exit(1);
        }
    }
    if (std::fwrite(out.data(), out_bytes, 1, output) != 1) std::exit(2);
    if constexpr (down) {
        check(cudaFree(d_experts)); check(cudaFree(d_ids)); check(cudaFree(d_weights));
    }
    check(cudaFree(dw)); check(cudaFree(dx)); check(cudaFree(dy));
}

template<Kernel Path>
void probe_formats(FILE* out, int sb) {
    for (int offset : {0, 4}) {
        probe<GGML_TYPE_IQ4_XS, block_iq4_xs, Path>(out, sb, offset);
        probe<GGML_TYPE_IQ1_M, block_iq1_m, Path>(out, sb, offset);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    FILE* out = std::fopen(argv[1], "wb");
    if (!out) return 2;
    for (int sb : {1, 2, 5}) probe_formats<Kernel::Warp>(out, sb);
    probe_formats<Kernel::Subwarp8>(out, 1);
    probe_formats<Kernel::Subwarp16>(out, 2);
    probe_formats<Kernel::Shared>(out, 8);
    probe_formats<Kernel::SplitK>(out, 33); // Cross the 32-superblock stride.
    probe_formats<Kernel::Down>(out, 2);
    return std::fclose(out) != 0;
}
