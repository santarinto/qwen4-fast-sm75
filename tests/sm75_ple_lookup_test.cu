// Q4SM-41 Step 1: synthetic PLE lookup parity on GPU (prepared for the
// post-review gpu_run.sh stage; NOT run as part of the Step 1 patch).
//
// Fixture: tests/ple_reference.hpp mini table (4352 rows), R1 multipliers,
// reset prev = [EOS, EOS], tokens fixture_token(i). For B = 1/8/64 and each
// stored type (IQ4_NL control, Q8_0 Variant A, BF16, F16) the production
// launch_ple_lookup is run from both a VRAM-resident table and a pinned
// (zero-copy UVA) table and compared bit-for-bit against the independent
// host oracle: all 2048 BF16 outputs per token (the oracle row index is
// reported in any mismatch message; row selection itself is verified
// indirectly through the compared embeddings). The
// B=64 device outputs are also hashed and checked against the blueprint
// control constants. Exits nonzero on the first mismatch class (all
// mismatches are reported with b/h/row/d before exiting).
//
// Build (sm_75):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -Itests -arch=sm_75 \
//     -Xptxas=-v,-warn-spills tests/sm75_ple_lookup_test.cu -o ple_lookup_test
// Run: ./ple_lookup_test
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ple_reference.hpp"
#include "../csrc/kernels_iq_sm86.cuh"

using namespace q4iq;
using namespace ple_test;

#define CUDA_CHECK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    std::exit(1); } } while (0)

static uint16_t* dev_copy_u16(const std::vector<uint16_t>& v) {
    uint16_t* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return p;
}
static int64_t* dev_copy_i64(const int64_t* v, size_t n) {
    int64_t* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(int64_t)));
    CUDA_CHECK(cudaMemcpy(p, v, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    return p;
}

int main() {
    int64_t offs[16], vsz[16];
    fixture_dict(offs, vsz);
    const int64_t prev[2] = {PLE_EOS_ID, PLE_EOS_ID};
    int64_t* d_mult = dev_copy_i64(kMult, 3);
    int64_t* d_offs = dev_copy_i64(offs, 16);
    int64_t* d_vsz = dev_copy_i64(vsz, 16);
    int64_t* d_prev = dev_copy_i64(prev, 2);

    const struct { uint32_t type; const char* name; const char* hash; } cases[] = {
        {GGML_TYPE_IQ4_NL, "IQ4_NL", kExpectedHashIq4},
        {GGML_TYPE_Q8_0, "Q8_0", kExpectedHashQ8},
        {GGML_TYPE_BF16, "BF16", kExpectedHashBf16},
        {GGML_TYPE_F16, "F16", kExpectedHashF16},
    };
    int failures = 0;
    for (const auto& c : cases) {
        const std::vector<uint8_t> table = fixture_table(c.type);
        const uint32_t rb = fixture_row_bytes(c.type);
        // VRAM-resident copy.
        uint8_t* d_table_vram = nullptr;
        CUDA_CHECK(cudaMalloc(&d_table_vram, table.size()));
        CUDA_CHECK(cudaMemcpy(d_table_vram, table.data(), table.size(), cudaMemcpyHostToDevice));
        // Pinned zero-copy copy (production mapping, mini table).
        uint8_t* h_table_pin = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_table_pin), table.size(),
                                 cudaHostAllocMapped));
        std::memcpy(h_table_pin, table.data(), table.size());
        void* d_table_pin = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&d_table_pin, h_table_pin, 0));

        for (int B : {1, 8, 64}) {
            std::vector<int64_t> ids(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) ids[static_cast<size_t>(i)] = fixture_token(i);
            int64_t* d_ids = dev_copy_i64(ids.data(), static_cast<size_t>(B));
            std::vector<uint16_t> expected(static_cast<size_t>(B) * PLE_IN_DIM);
            std::vector<int64_t> want_rows(static_cast<size_t>(B) * 16);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < 16; ++h) {
                    const int64_t row = ple_row_ref(b, h, ids.data(), prev, kMult, offs, vsz);
                    want_rows[static_cast<size_t>(b) * 16 + h] = row;
                    decode_row(table.data() + static_cast<size_t>(row) * rb, c.type,
                               expected.data() + (static_cast<size_t>(b) * 16 + h) * 128);
                }
            uint16_t* d_out = dev_copy_u16(std::vector<uint16_t>(static_cast<size_t>(B) * PLE_IN_DIM, 0));

            const struct { const uint8_t* base; const char* mapping; } maps[] = {
                {d_table_vram, "vram"},
                {reinterpret_cast<const uint8_t*>(d_table_pin), "uva-pin"},
            };
            // Sentinel prefill (byte-repeated u16 absent from expected) so a
            // missed store of an expected-zero element cannot pass silently.
            uint16_t sentinel = 0xFFFF;
            for (int cand = 0x1111; cand <= 0xFFFF; cand += 0x1111) {
                if (std::find(expected.begin(), expected.end(),
                              static_cast<uint16_t>(cand)) == expected.end()) {
                    sentinel = static_cast<uint16_t>(cand);
                    break;
                }
            }
            for (const auto& m : maps) {
                CUDA_CHECK(cudaMemset(d_out, static_cast<int>(sentinel & 0xFF),
                                      static_cast<size_t>(B) * PLE_IN_DIM * 2));
                launch_ple_lookup(B, d_ids, d_prev, d_mult, d_offs, d_vsz, c.type, m.base,
                                  reinterpret_cast<__nv_bfloat16*>(d_out), nullptr, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<uint16_t> got(static_cast<size_t>(B) * PLE_IN_DIM);
                CUDA_CHECK(cudaMemcpy(got.data(), d_out,
                                      got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                size_t bad = 0;
                for (size_t i = 0; i < expected.size(); ++i) {
                    if (got[i] != expected[i]) {
                        if (bad < 5) {
                            const size_t tok = i / PLE_IN_DIM, d = i % PLE_IN_DIM;
                            std::fprintf(stderr,
                                "MISMATCH %s/%s B=%d b=%zu h=%zu row=%lld d=%zu got=%04x want=%04x\n",
                                c.name, m.mapping, B, tok, d / 128,
                                static_cast<long long>(want_rows[tok * 16 + d / 128]), d % 128,
                                got[i], expected[i]);
                        }
                        ++bad;
                    }
                }
                if (bad == 0) {
                    std::printf("PASS %s %s B=%d\n", c.name, m.mapping, B);
                    if (B == 64) {
                        Sha256 h;
                        for (uint16_t v : got) h.update_u16le(v);
                        const std::string got_hash = Sha256::hex_of(h.finish());
                        if (got_hash != c.hash) {
                            ++failures;
                            std::fprintf(stderr, "HASH MISMATCH %s/%s B=64: %s vs %s\n",
                                         c.name, m.mapping, got_hash.c_str(), c.hash);
                        } else {
                            std::printf("PASS %s %s B=64 sha256=%s\n", c.name, m.mapping,
                                        got_hash.c_str());
                        }
                    }
                } else {
                    ++failures;
                    std::fprintf(stderr, "FAIL %s/%s B=%d: %zu mismatches\n",
                                 c.name, m.mapping, B, bad);
                }
            }
            CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_out));
        }
        CUDA_CHECK(cudaFree(d_table_vram));
        CUDA_CHECK(cudaFreeHost(h_table_pin));
    }
    CUDA_CHECK(cudaFree(d_mult));
    CUDA_CHECK(cudaFree(d_offs));
    CUDA_CHECK(cudaFree(d_vsz));
    CUDA_CHECK(cudaFree(d_prev));
    if (failures == 0) std::printf("sm75_ple_lookup_test: PASS\n");
    return failures == 0 ? 0 : 1;
}
