// Q4SM-41 Step 1: PLE lookup microbenchmark (prepared for the post-review
// gpu_run.sh stage; NOT run as part of the Step 1 patch).
//
// Measures launch_ple_lookup only (hash + gather + unpack into BF16) for
// B = 1/8/64 across IQ4_NL (control), Q8_0 Variant A, BF16 and F16, from a
// VRAM-resident mini table and from pinned zero-copy host RAM (the
// production mapping), in repeat-address and deterministic-rotation ID
// modes. ID generation, allocation and checking are excluded from the
// timed region; each cell runs 20 warmup launches, then 30 event-timed
// groups of 50 launches, reporting median/p95 microseconds per lookup.
// This is a kernel-overhead diagnostic on the fixture table (4352 rows):
// TLB/NUMA sweeps over the full GGUF range belong to the Gate A stage.
//
// Build (sm_75):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -Itests -arch=sm_75 \
//     tests/sm75_ple_bench.cu -o ple_bench
// Run: ./ple_bench [--type all|iq4_nl|q8_0|bf16|f16]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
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

static int64_t* dev_copy_i64(const int64_t* v, size_t n) {
    int64_t* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(int64_t)));
    CUDA_CHECK(cudaMemcpy(p, v, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    return p;
}

static double percentile(std::vector<float> v, double q) {
    std::sort(v.begin(), v.end());
    const size_t idx = static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
    return v[idx];
}

int main(int argc, char** argv) {
    std::string only;
    // Validate each --type value as parsed (both forms): an unknown value
    // must error even if a later --type would overwrite it, and the empty
    // value means "all" in both forms.
    auto accept_type = [&](const std::string& s) -> bool {
        if (s.empty() || s == "all") { only.clear(); return true; }
        if (s == "iq4_nl" || s == "q8_0" || s == "bf16" || s == "f16") { only = s; return true; }
        return false;
    };
    for (int i = 1; i < argc; ++i) {
        bool ok = false;
        if (std::string(argv[i]) == "--type" && i + 1 < argc) ok = accept_type(argv[++i]);
        else if (std::string(argv[i]).rfind("--type=", 0) == 0) ok = accept_type(argv[i] + 7);
        if (!ok) { std::fprintf(stderr, "usage: ple_bench [--type all|iq4_nl|q8_0|bf16|f16]\n"); return 2; }
    }
    int64_t offs[16], vsz[16];
    fixture_dict(offs, vsz);
    const int64_t prev[2] = {PLE_EOS_ID, PLE_EOS_ID};
    int64_t* d_mult = dev_copy_i64(kMult, 3);
    int64_t* d_offs = dev_copy_i64(offs, 16);
    int64_t* d_vsz = dev_copy_i64(vsz, 16);
    int64_t* d_prev = dev_copy_i64(prev, 2);

    const struct { uint32_t type; const char* name; } cases[] = {
        {GGML_TYPE_IQ4_NL, "iq4_nl"}, {GGML_TYPE_Q8_0, "q8_0"},
        {GGML_TYPE_BF16, "bf16"}, {GGML_TYPE_F16, "f16"},
    };
    constexpr int kWarmup = 20, kSamples = 30, kGroup = 50;
    for (const auto& c : cases) {
        if (!only.empty() && only != "all" && only != c.name) continue;
        const std::vector<uint8_t> table = fixture_table(c.type);
        const uint32_t rb = fixture_row_bytes(c.type);
        uint8_t* d_vram = nullptr;
        CUDA_CHECK(cudaMalloc(&d_vram, table.size()));
        CUDA_CHECK(cudaMemcpy(d_vram, table.data(), table.size(), cudaMemcpyHostToDevice));
        uint8_t* h_pin = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_pin), table.size(), cudaHostAllocMapped));
        std::memcpy(h_pin, table.data(), table.size());
        void* d_pin = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&d_pin, h_pin, 0));

        for (int B : {1, 8, 64}) {
            // Repeat IDs and a deterministic rotation matrix [kGroup+B][B].
            std::vector<int64_t> rep(static_cast<size_t>(B));
            std::vector<int64_t> rot(static_cast<size_t>(kGroup + 1) * static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) rep[static_cast<size_t>(i)] = fixture_token(i);
            for (int g = 0; g <= kGroup; ++g)
                for (int i = 0; i < B; ++i)
                    rot[static_cast<size_t>(g) * static_cast<size_t>(B) + i] =
                        fixture_token(i + 64 * (g % 4));
            int64_t* d_rep = dev_copy_i64(rep.data(), rep.size());
            int64_t* d_rot = dev_copy_i64(rot.data(), rot.size());
            __nv_bfloat16* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(B) * PLE_IN_DIM * sizeof(__nv_bfloat16)));

            const struct { const uint8_t* base; const char* mapping; } maps[] = {
                {d_vram, "vram"}, {reinterpret_cast<const uint8_t*>(d_pin), "uva-pin"}};
            for (const auto& m : maps) {
                for (int mode = 0; mode < 2; ++mode) {
                    const char* mode_name = (mode == 0) ? "repeat" : "rotate";
                    auto launch = [&](const int64_t* ids) {
                        launch_ple_lookup(B, ids, d_prev, d_mult, d_offs, d_vsz, c.type,
                                          m.base, d_out, nullptr, nullptr);
                    };
                    for (int w = 0; w < kWarmup; ++w)
                        launch(mode == 0 ? d_rep
                                         : d_rot + static_cast<size_t>(w % (kGroup + 1)) * static_cast<size_t>(B));
                    CUDA_CHECK(cudaDeviceSynchronize());
                    cudaEvent_t ev0, ev1;
                    CUDA_CHECK(cudaEventCreate(&ev0));
                    CUDA_CHECK(cudaEventCreate(&ev1));
                    std::vector<float> us;
                    us.reserve(kSamples);
                    for (int s = 0; s < kSamples; ++s) {
                        CUDA_CHECK(cudaEventRecord(ev0));
                        for (int g = 0; g < kGroup; ++g)
                            launch(mode == 0 ? d_rep
                                             : d_rot + static_cast<size_t>(g % (kGroup + 1)) * static_cast<size_t>(B));
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaDeviceSynchronize());
                        float ms = 0;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        us.push_back(ms * 1000.0f / kGroup);
                    }
                    CUDA_CHECK(cudaEventDestroy(ev0));
                    CUDA_CHECK(cudaEventDestroy(ev1));
                    std::printf("bench type=%s mapping=%s mode=%s B=%d median_us=%.3f p95_us=%.3f useful_bytes=%llu\n",
                                c.name, m.mapping, mode_name, B,
                                percentile(us, 0.5), percentile(us, 0.95),
                                static_cast<unsigned long long>(B) * 16ULL * rb);
                    std::fflush(stdout);
                }
            }
            CUDA_CHECK(cudaFree(d_rep));
            CUDA_CHECK(cudaFree(d_rot));
            CUDA_CHECK(cudaFree(d_out));
        }
        CUDA_CHECK(cudaFree(d_vram));
        CUDA_CHECK(cudaFreeHost(h_pin));
    }
    CUDA_CHECK(cudaFree(d_mult));
    CUDA_CHECK(cudaFree(d_offs));
    CUDA_CHECK(cudaFree(d_vsz));
    CUDA_CHECK(cudaFree(d_prev));
    return 0;
}
