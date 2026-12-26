// Build with --ftz=false --fmad=false, no fast math. Run under two-card GPULoc.
#include "glm_s24_greedy.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

using q4iq::glm_s24::vocab;
using q4iq::glm_s24::gpu::greedy;
using q4iq::glm_s24::gpu::greedy_parallel;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

static void require(bool ok, const char* reason) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

using Vec = std::vector<float>;
static Vec load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    Vec x(vocab);
    f.read(reinterpret_cast<char*>(x.data()), vocab * sizeof(float));
    require(f.good() && f.peek() == EOF, "expected one exact FP32 vocabulary");
    return x;
}

static int reference(const Vec& x) {
    int best = 0;
    for (int i = 0; i < int(x.size()); ++i) {
        if (!std::isfinite(x[i])) return -1;
        if (x[i] > x[best]) best = i;
    }
    return best;
}

static void run(int device, const Vec& first, const Vec& second) {
    check(cudaSetDevice(device));
    float* logits;
    int* ids;
    const size_t bytes = vocab * sizeof(float);
    check(cudaMalloc(&logits, bytes));
    check(cudaMalloc(&ids, 2 * sizeof(int)));
    int cases = 0;
    auto compare = [&](Vec x) {
        const int n = int(x.size());
        require(n > 0 && n <= vocab, "invalid test length");
        const int expected = reference(x);
        // Serial always scans vocab. Appended minima cannot beat a real finite
        // value or change its first occurrence. Poison the tail for the CTA.
        x.resize(vocab, -FLT_MAX);
        check(cudaMemcpy(logits, x.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemset(ids, 0x55, 2 * sizeof(int)));
        greedy<<<1,1>>>(logits, ids);
        check(cudaGetLastError());
        if (n < vocab)
            check(cudaMemset(logits+n, 0xff, (vocab-n)*sizeof(float)));
        greedy_parallel<<<1,256>>>(logits, ids+1, n);
        check(cudaGetLastError());
        int result[2];
        check(cudaMemcpy(result, ids, sizeof(result), cudaMemcpyDeviceToHost));
        if (result[0] != expected || result[1] != expected) {
            std::fprintf(stderr, "device=%d case=%d n=%d serial=%d CTA=%d expected=%d\n",
                         device, cases, n, result[0], result[1], expected);
            std::exit(1);
        }
        ++cases;
    };
    compare(first);
    compare(second);
    compare(Vec(vocab, -FLT_MAX));
    compare(Vec(vocab, 1.f));
    const float tiny = std::numeric_limits<float>::denorm_min();
    compare({-0.f, +0.f});
    compare({+0.f, -0.f});
    compare({0.f, tiny, -tiny, tiny});
    compare({-FLT_MIN, -tiny, -2*tiny});
    compare({-FLT_MAX, FLT_MIN, FLT_MAX, FLT_MAX});
    for (int i : {1, 31, 32, 63, 255, 256, 257, vocab-257}) {
        Vec x(vocab, -1.f);
        x[i] = -0.f;
        x[i+1] = x[i+256] = +0.f;
        compare(x);
        x[i] = x[i+1] = x[i+256] = FLT_MAX;
        compare(x);
    }
    // Every lane and warp, with invalid values also after an early maximum.
    Vec bad(513, -1.f);
    bad[0] = FLT_MAX;
    for (float v : {NAN, INFINITY, -INFINITY}) {
        for (int i = 0; i < 256; ++i) {
            bad[256+i] = v;
            compare(bad);
            bad[256+i] = -1.f;
        }
        for (int i : {0, 31, 32, 255, 256, vocab/2, vocab-1}) {
            Vec x = first;
            x[i] = v;
            compare(x);
        }
    }
    std::mt19937 gen(130);
    for (int n : {1, 2, 31, 32, 33, 255, 256, 257, 511, 513, 32000,
                  50257, 128256, vocab-1, vocab}) {
        Vec x(n);
        for (float& v : x) v = float(int(gen()%257)-128);
        compare(x);
        x.back() = FLT_MAX;
        compare(x);
    }

    // Device time on the same real logits, outside any inference timing.
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (const Vec* x : {&first, &second}) {
        check(cudaMemcpy(logits, x->data(), bytes, cudaMemcpyHostToDevice));
        for (bool parallel : {false,true,true,false}) {
            auto launch = [&] {
                if (parallel) greedy_parallel<<<1,256>>>(logits, ids, vocab);
                else greedy<<<1,1>>>(logits, ids);
            };
            launch();
            check(cudaEventRecord(a));
            constexpr int repetitions = 16;
            for (int i=0; i<repetitions; ++i) launch();
            check(cudaGetLastError());
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms,a,b));
            int id;
            check(cudaMemcpy(&id, ids, sizeof(id), cudaMemcpyDeviceToHost));
            require(id == reference(*x), "timed kernel ID mismatch");
            std::printf("device=%d parallel=%d id=%d ms_per_call=%.6f\n",
                        device, int(parallel), id, ms/repetitions);
        }
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaFree(ids));
    check(cudaFree(logits));
    std::printf("PASS device=%d cases=%d real=2\n", device, cases);
}

int main(int argc, char** argv) {
    require(argc==3, "usage: test_pp2_greedy chat.bin chat2.bin");
    const auto a=load(argv[1]), b=load(argv[2]);
    require(reference(a)==154842 && reference(b)==9703, "real logit oracle mismatch");
    int n;
    check(cudaGetDeviceCount(&n));
    require(n==2, "exactly two devices required");
    for (int i=0;i<2;++i) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,i));
        require(prop.major==7 && prop.minor==5, "SM75 required");
    }
    for (int i=0;i<2;++i) run(i,a,b);
}
