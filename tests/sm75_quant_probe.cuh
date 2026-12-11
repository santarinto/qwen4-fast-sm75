// Included by the numerical test after its CUDA error and result helpers.
template<int Format>
__global__ void probe_stile(const uint8_t* w, const q4iq::block_q8_1* x, float* y, int batch) {
    using namespace q4iq;
    constexpr int stride = 16; // K=512 in Q8_1 blocks
    const int lane = threadIdx.x, gid = lane / 4, gth = lane % 4;
    const int count = min(8, batch - 8 * int(blockIdx.x));
    const int t0 = 2 * gth, t1 = t0 + 1;
    x += blockIdx.x * 8 * stride;
    y += blockIdx.x * 8 * 16;
    float acc[4]{};
    for (int kbx = 0; kbx < 2; ++kbx)
        stile_kbx_mma_1x8<Format>(w, kbx, kbx, count, lane, gid, gth, t0, t1,
            x + min(gid, count - 1) * stride, x + min(t0, count - 1) * stride,
            x + min(t1, count - 1) * stride, acc);
    for (int i = 0; i < 4; ++i) {
        const int token = t0 + i % 2;
        if (token < count) y[token * 16 + gid + 8 * (i / 2)] = acc[i];
    }
}

template<int Format>
Result check_quant(const char* name, int n, int b, int fixture) {
    using namespace q4iq;
    constexpr bool iq3 = Format == GGML_TYPE_IQ3_S;
    constexpr bool iq4 = Format == GGML_TYPE_IQ4_NL;
    constexpr int k = 512, groups = k / 32;
    constexpr int block_bytes = iq3 ? sizeof(block_iq3_s) : sizeof(block_q4_0);
    constexpr int block_k = iq3 ? 256 : 32;
    constexpr int row_bytes = k / block_k * block_bytes;
    constexpr int guard = 32;
    std::vector<uint8_t> w(n * row_bytes);
    for (int r = 0; r < n; ++r)
        for (int g = 0; g < k / block_k; ++g) {
            uint8_t* p = w.data() + r * row_bytes + g * block_bytes;
            const uint8_t scales[] = {0x30, 0xb4, 0x38};
            p[1] = scales[(r + g) % 3];
            for (int i = 2; i < block_bytes; ++i)
                p[i] = static_cast<uint8_t>(29 * i + 13 * r + 17 * g + (i * r % 19));
        }

    // Raw MMV has a compile-time token count and reads the padded inputs.
    // Packed MMA gets a separate, exactly sized allocation to test B-tail loads.
    std::vector<block_q8_1> x(16 * groups);
    for (int t = 0; t < 16; ++t)
        for (int g = 0; g < groups; ++g) {
            auto& block = x[t * groups + g];
            const float scale = (t + g) % 2 ? 0.0625f : 0.125f;
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                // Shift the nonzero sum so Q4_0's correction is observable.
                block.qs[i] = (5 * t + 11 * i + 7 * g + (i * t % 11)) % 31 - 13;
                sum += block.qs[i];
            }
            block.ds = __floats2half2_rn(scale, scale * sum);
        }

    uint8_t *dw, *packed = nullptr;
    block_q8_1 *dx, *tail_x;
    half* decoded;
    float* y;
    CHECK_CUDA(cudaMalloc(&dw, w.size()));
    CHECK_CUDA(cudaMalloc(&dx, x.size() * sizeof(x[0])));
    CHECK_CUDA(cudaMalloc(&tail_x, b * groups * sizeof(x[0])));
    CHECK_CUDA(cudaMalloc(&decoded, (n * k + guard) * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&y, (16 * n + guard) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, x.data(), x.size() * sizeof(x[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(tail_x, dx, b * groups * sizeof(x[0]), cudaMemcpyDeviceToDevice));

    auto weight = [&](int r, int i) {
        const auto* block = w.data() + r * row_bytes + i / block_k * block_bytes;
        if constexpr (iq3) return iq3s_value(block, i % block_k);
        else return q4_value(block, i % block_k, iq4);
    };
    Result result{name};
    CHECK_CUDA(cudaMemset(decoded, 0x55, (n * k + guard) * sizeof(half)));
    k_dequant_mat_to_half<Format><<<(n * (k / 256) + 3) / 4, 128>>>(dw, decoded, n, k, row_bytes);
    CHECK_CUDA(cudaGetLastError());
    std::vector<uint16_t> halves(n * k + guard);
    CHECK_CUDA(cudaMemcpy(halves.data(), decoded, halves.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n * k + guard; ++i) {
        const double expected = i < n * k ? weight(i / k, i % k) : half_value(0x5555);
        const double actual = half_value(halves[i]);
        result.observe(fixture, i, 0, actual == expected, std::abs(actual - expected));
    }

    std::vector<double> expected(b * n);
    for (int t = 0; t < b; ++t)
        for (int r = 0; r < n; ++r)
            expected[t * n + r] = quant_dot(k, [&](int i) { return weight(r, i); }, [&](int i) {
                const auto& block = x[t * groups + i / 32];
                return double(__half2float(__low2half(block.ds))) * block.qs[i % 32];
            });
    std::vector<float> output(16 * n + guard);
    auto reset = [&] { CHECK_CUDA(cudaMemset(y, 0x55, output.size() * sizeof(float))); };
    auto compare = [&](int path) {
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(output.data(), y, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < output.size(); ++i) {
            const double want = i < expected.size() ? expected[i] : copy_bits<float>(0x55555555u);
            result.observe(fixture, int(i), path, output[i] == want, std::abs(output[i] - want));
        }
    };

    reset();
    k_ggml_mmvq_32<Format, 16, true><<<(n + 3) / 4, 128>>>(dw, dx, y, n, k, row_bytes, b);
    compare(1);
    if constexpr (iq3) {
        // The host repacker accepts full 16-row tiles. The production MMA
        // helper handles the partial token group on those tiles.
        auto repacked = w;
        repack_iq3s_matrix_to_stile_host(repacked.data(), n, k);
        CHECK_CUDA(cudaMemcpy(dw, repacked.data(), repacked.size(), cudaMemcpyHostToDevice));
        reset();
        probe_stile<Format><<<(b + 7) / 8, 32>>>(dw, tail_x, y, b);
        compare(2);
    } else if constexpr (!iq4) {
        const int tiles = ((n + 15) / 16) * groups;
        CHECK_CUDA(cudaMalloc(&packed, tiles * s8tc_tile_bytes<Format>()));
        k_repack_to_s8tc<Format><<<(tiles + 3) / 4, 128>>>(dw, packed, n, k, row_bytes);
        CHECK_CUDA(cudaGetLastError());
        reset();
        k_s8tc_packed_64r<Format, 1, true><<<dim3((n + 63) / 64, (b + 7) / 8), 128>>>(
            packed, tail_x, y, n, k, b);
        compare(2);
        CHECK_CUDA(cudaFree(packed));
    }
    CHECK_CUDA(cudaFree(y));
    CHECK_CUDA(cudaFree(decoded));
    CHECK_CUDA(cudaFree(tail_x));
    CHECK_CUDA(cudaFree(dx));
    CHECK_CUDA(cudaFree(dw));
    return result;
}
