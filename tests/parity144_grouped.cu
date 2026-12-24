// Q4SM-140 exactness gate: CPU pool vs accepted native GPU expert stages
// on real model slices/Q131/Q112 inputs. Run under GPULoc only.
#include "glm_s24_gpu_experts.cuh"
#include "glm_s24_warp_q8k.cuh"
#include "glm_s24_stile.cuh"
#include "glm_s24_input.hpp"
#include "glm_s24_query.hpp"
#include "glm_s24_route_order.hpp"
#include "../exp/cpu-140/cpu_lane140.h"
#include "../exp/cpu-140/sha256.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4iq;
using namespace q4iq::glm_s24;
using namespace q4iq::glm_s24::gpu;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
static void ck_launch(const char* what) { ck(cudaGetLastError(), what); }

struct CaseData {
    int pos = 0, layer = 0, down_type = 0;
    std::array<float, 4096> x{};
    std::array<float, 288> prob{};
    std::array<float, 288> bias{};
    std::array<float, 8> weights{};
    std::array<int, 8> ids{};
};

template<typename T>
static void read_vec(std::ifstream& in, T* p, size_t n, const char* what) {
    in.read(reinterpret_cast<char*>(p), std::streamsize(n * sizeof(T)));
    if (!in) throw std::runtime_error(std::string("fixture read failed: ") + what);
}

static std::vector<CaseData> load_fixture(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open fixture");
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "Q140FIX1", 8) != 0) throw std::runtime_error("bad fixture magic");
    uint32_t ncases = 0, reserved = 0;
    read_vec(in, &ncases, 1, "ncases");
    read_vec(in, &reserved, 1, "reserved");
    std::vector<CaseData> cases(ncases);
    for (uint32_t c = 0; c < ncases; ++c) {
        int hdr[4];
        read_vec(in, hdr, 4, "case header");
        cases[c].pos = hdr[0]; cases[c].layer = hdr[1]; cases[c].down_type = hdr[2];
        read_vec(in, cases[c].x.data(), 4096, "x");
        read_vec(in, cases[c].prob.data(), 288, "prob");
        read_vec(in, cases[c].bias.data(), 288, "bias");
        read_vec(in, cases[c].weights.data(), 8, "weights");
        read_vec(in, cases[c].ids.data(), 8, "ids");
    }
    return cases;
}

static void read_file_slice(const std::string& path, uint64_t off, void* dst, size_t bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    in.seekg(std::streamoff(off), std::ios::beg);
    in.read(reinterpret_cast<char*>(dst), std::streamsize(bytes));
    if (!in) throw std::runtime_error("short read " + path);
}

static void verify_q112_fixture(const std::string& dir, const CaseData& c, int verbose) {
    const uint64_t idx = uint64_t(c.pos) * 42 + uint64_t(c.layer - 3);
    std::array<int32_t, 8> ids{};
    read_file_slice(dir + "/q112_expected_ids.bin", idx * 8 * sizeof(int32_t), ids.data(), ids.size() * 4);
    if (std::memcmp(ids.data(), c.ids.data(), 8 * 4) != 0)
        throw std::runtime_error("Q112 expected ids mismatch layer " + std::to_string(c.layer));
    std::array<float, 288> prob{};
    read_file_slice(dir + "/q112_probs.bin", idx * 288 * 4, prob.data(), prob.size() * 4);
    if (std::memcmp(prob.data(), c.prob.data(), prob.size() * 4) != 0)
        throw std::runtime_error("Q112 probs mismatch layer " + std::to_string(c.layer));
    std::array<float, 288> bias{};
    read_file_slice(dir + "/q112_bias.bin", uint64_t(c.layer - 3) * 288 * 4, bias.data(), bias.size() * 4);
    if (std::memcmp(bias.data(), c.bias.data(), bias.size() * 4) != 0)
        throw std::runtime_error("Q112 bias mismatch layer " + std::to_string(c.layer));
    int native_ids[8]{};
    std::array<float, 288> score{};
    for (int i = 0; i < 288; ++i) score[i] = c.prob[i] + c.bias[i];
    q4iq::glm_s24::gpu::route_order::select(score.data(), native_ids);
    if (!std::equal(c.ids.begin(), c.ids.end(), native_ids))
        throw std::runtime_error("native route order mismatch layer " + std::to_string(c.layer));
    double sum = 0;
    for (int j = 0; j < 8; ++j) sum += double(c.prob[c.ids[j]]);
    const float sumf = float(sum);
    const float denom = sumf < 0x1p-14f ? 0x1p-14f : sumf;
    for (int j = 0; j < 8; ++j) {
        const float want = (c.prob[c.ids[j]] / denom) * 2.5f;
        if (std::memcmp(&want, &c.weights[j], 4) != 0)
            throw std::runtime_error("route weight formula mismatch");
    }
    if (verbose) std::printf("ROUTE_FIXTURE_PASS pos=%d layer=%d q112_ids_probs_bias_and_native_order\n", c.pos, c.layer);
}

struct DevBufs {
    uint8_t *gate_raw{}, *up_raw{}, *down_raw{};
    uint8_t *q8x{}, *q8h{}, *q8x_scalar{};
    uint8_t *stile_gate{}, *stile_up{}, *stile_down{};
    float *x{}, *gate_out{}, *up_out{}, *gate_sw{}, *hidden_sw{}, *down_out{};
    float *gate_stile{}, *up_stile{}, *down_stile{};
};

static void alloc_dev(DevBufs& d) {
    ck(cudaMalloc(&d.gate_raw, 2162688), "gate_raw");
    ck(cudaMalloc(&d.up_raw, 2162688), "up_raw");
    ck(cudaMalloc(&d.down_raw, 3211264), "down_raw");
    ck(cudaMalloc(&d.q8x, 16 * 292), "q8x");
    ck(cudaMalloc(&d.q8h, 8 * 292), "q8h");
    ck(cudaMalloc(&d.q8x_scalar, 16 * 292), "q8x_scalar");
    ck(cudaMalloc(&d.stile_gate, StileMatrix<16>::bytes), "stile_gate");
    ck(cudaMalloc(&d.stile_up, StileMatrix<16>::bytes), "stile_up");
    ck(cudaMalloc(&d.stile_down, std::max(StileMatrix<22>::bytes, StileMatrix<18>::bytes)), "stile_down");
    ck(cudaMalloc(&d.x, 4096 * 4), "x");
    ck(cudaMalloc(&d.gate_out, 2048 * 4), "gate_out");
    ck(cudaMalloc(&d.up_out, 2048 * 4), "up_out");
    ck(cudaMalloc(&d.gate_sw, 2048 * 4), "gate_sw");
    ck(cudaMalloc(&d.hidden_sw, 2048 * 4), "hidden_sw");
    ck(cudaMalloc(&d.down_out, 4096 * 4), "down_out");
    ck(cudaMalloc(&d.gate_stile, 2048 * 4), "gate_stile");
    ck(cudaMalloc(&d.up_stile, 2048 * 4), "up_stile");
    ck(cudaMalloc(&d.down_stile, 4096 * 4), "down_stile");
}

static void free_dev(DevBufs& d) {
    cudaFree(d.gate_raw); cudaFree(d.up_raw); cudaFree(d.down_raw);
    cudaFree(d.q8x); cudaFree(d.q8h); cudaFree(d.q8x_scalar);
    cudaFree(d.stile_gate); cudaFree(d.stile_up); cudaFree(d.stile_down);
    cudaFree(d.x); cudaFree(d.gate_out); cudaFree(d.up_out); cudaFree(d.gate_sw);
    cudaFree(d.hidden_sw); cudaFree(d.down_out);
    cudaFree(d.gate_stile); cudaFree(d.up_stile); cudaFree(d.down_stile);
}

__global__ void acc_exact(float* sum, const float* y, const float* weights, int slot) {
    int i = blockIdx.x * 256 + threadIdx.x;
    sum[i] += weights ? y[i] * weights[slot] : y[i];
}

static size_t first_diff(const void* a, const void* b, size_t bytes, const char* what,
                         int pos, int layer, int slot, int dev) {
    if (std::memcmp(a, b, bytes) == 0) return bytes;
    size_t idx = 0;
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    while (idx < bytes && pa[idx] == pb[idx]) ++idx;
    std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=%s first_byte=%zu\n",
                 pos, layer, slot, dev, what, idx);
    return idx;
}

static size_t diff_count(const void* a, const void* b, size_t bytes) {
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    size_t n = 0;
    for (size_t i = 0; i < bytes; ++i) n += pa[i] != pb[i];
    return n;
}

int main(int argc, char** argv) {
    try {
        if (argc != 8) {
            std::fprintf(stderr, "usage: %s SHARD1 SHARD2 SHARD3 FIXTURE Q112_FIXTURE_DIR Q137_FIXTURE_DIR CPUS\n", argv[0]);
            return 2;
        }
        if (std::fegetround() != FE_TONEAREST || (_mm_getcsr() & (0x6000 | 0x8000 | 0x40)) != 0)
            throw std::runtime_error("FP environment not exact");
        const std::array<const char*, 3> shards = {argv[1], argv[2], argv[3]};
        std::vector<CaseData> cases = load_fixture(argv[4]);
        const std::string q112dir = argv[5];
        const std::string q137dir = argv[6];
        const char* cpus = argv[7];

        // Model expert matrices via existing native header parser (metadata/range validation).
        struct LayerMats { ExpertMatrix gate, up, down; };
        std::map<int, LayerMats> mats_map;
        std::vector<WeightTarget> extra;
        std::set<int> layers;
        for (const auto& c : cases) layers.insert(c.layer);
        for (int layer : layers) {
            auto& lm = mats_map[layer];
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            std::vector<uint64_t> gate_shape{4096, 2048, 288};
            std::vector<uint64_t> down_shape{2048, 4096, 288};
            const bool iq2s = (layer >= 7 && layer <= 40);
            const uint32_t dtype = iq2s ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_XXS;
            const size_t gate_bytes = detail::tensor_bytes(GGML_TYPE_IQ2_XXS, gate_shape.data(), 3);
            const size_t down_bytes = detail::tensor_bytes(dtype, down_shape.data(), 3);
            extra.push_back({prefix + "ffn_gate_exps.weight", GGML_TYPE_IQ2_XXS, gate_shape, nullptr, gate_bytes, &lm.gate});
            extra.push_back({prefix + "ffn_up_exps.weight", GGML_TYPE_IQ2_XXS, gate_shape, nullptr, gate_bytes, &lm.up});
            extra.push_back({prefix + "ffn_down_exps.weight", dtype, down_shape, nullptr, down_bytes, &lm.down});
        }
        Embedding embed(shards, extra);

        int devices = 0;
        ck(cudaGetDeviceCount(&devices), "device count");
        if (devices != 2) throw std::runtime_error("expected two GPUs");
        for (int d = 0; d < 2; ++d) {
            cudaDeviceProp p{};
            ck(cudaGetDeviceProperties(&p, d), "props");
            if (p.major != 7 || p.minor != 5 || std::strcmp(p.name, "Quadro RTX 6000") != 0)
                throw std::runtime_error("unexpected GPU identity");
        }
        DevBufs devbuf[2];
        for (int d = 0; d < 2; ++d) {
            ck(cudaSetDevice(d), "set dev");
            alloc_dev(devbuf[d]);
        }

        CpuPool140* pool = cpu140_pool_create(cpus, 0);
        if (!pool) throw std::runtime_error("cpu140_pool_create failed");
        const int pool_threads = cpu140_pool_threads(pool);
        const int pool_half = cpu140_pool_half_threads(pool);
        if (!((pool_threads == 28 && pool_half == 14) ||
              (pool_threads == 48 && pool_half == 24) ||
              (pool_threads == 56 && pool_half == 28)))
            throw std::runtime_error("expected 28/14, 48/24 or 56/28 CPU pool");
        if (cpu140_pool_verify(pool) != 0) throw std::runtime_error("CPU pool pin/flag verification failed");
        std::printf("CPU_POOL_READY threads=%d half=%d cpus=%s verify=0\n",
                    pool_threads, pool_half, cpus);

        for (const auto& c : cases) {
            verify_q112_fixture(q112dir, c, 1);
            const int owner = c.layer < 24 ? 0 : 1;
            const int kind = (c.layer >= 7 && c.layer <= 40) ? 22 : 18;
            if (kind != c.down_type) throw std::runtime_error("down type mismatch");
            auto& lm = mats_map.at(c.layer);

            // Per-slot CPU stages and raw bytes.
            std::vector<std::vector<uint8_t>> raw_gate(8), raw_up(8), raw_down(8);
            std::vector<std::vector<float>> cpu_gate(8, std::vector<float>(2048));
            std::vector<std::vector<float>> cpu_up(8, std::vector<float>(2048));
            std::vector<std::vector<float>> cpu_hidden(8, std::vector<float>(2048));
            std::vector<std::vector<float>> cpu_down(8, std::vector<float>(4096));
            std::vector<std::vector<uint8_t>> cpu_xcodes(8, std::vector<uint8_t>(16 * 292));
            std::vector<std::vector<uint8_t>> cpu_hcodes(8, std::vector<uint8_t>(8 * 292));
            std::vector<CpuGroupExpert> gex(8);
            for (int s = 0; s < 8; ++s) {
                const int id = c.ids[s];
                raw_gate[s].resize(lm.gate.stride); lm.gate.pread_into(id, raw_gate[s].data(), raw_gate[s].size());
                raw_up[s].resize(lm.up.stride); lm.up.pread_into(id, raw_up[s].data(), raw_up[s].size());
                raw_down[s].resize(lm.down.stride); lm.down.pread_into(id, raw_down[s].data(), raw_down[s].size());
                gex[s] = {raw_gate[s].data(), raw_up[s].data(), raw_down[s].data()};
                cpu_xcodes[s].assign(16 * 292, 0);
            }
            std::vector<float*> gdown(8), ggate(8), gup(8), ghidden(8);
            std::vector<uint8_t*> ghc(8);
            for (int s = 0; s < 8; ++s) {
                gdown[s] = cpu_down[s].data(); ggate[s] = cpu_gate[s].data(); gup[s] = cpu_up[s].data();
                ghidden[s] = cpu_hidden[s].data(); ghc[s] = cpu_hcodes[s].data();
            }
            cpu140_compute_group_stages(pool, 8, gex.data(), c.down_type, c.x.data(), gdown.data(),
                                        ggate.data(), gup.data(), ghidden.data(), cpu_xcodes[0].data(), ghc.data());
            for (int s = 1; s < 8; ++s) cpu_xcodes[s] = cpu_xcodes[0];
            // Direct group-prefix n=1..7 checks against the same cpu arrays already proven vs raw GPU oracle.
            for (int n = 1; n <= 7; ++n) {
                std::vector<std::vector<float>> tg(n, std::vector<float>(2048)), tu(n, std::vector<float>(2048)),
                    th(n, std::vector<float>(2048)), td(n, std::vector<float>(4096));
                std::vector<std::vector<uint8_t>> thc(n, std::vector<uint8_t>(8 * 292));
                std::vector<float*> pd(n), pg(n), pu(n), ph(n); std::vector<uint8_t*> phc(n);
                for (int i = 0; i < n; ++i) { pd[i] = td[i].data(); pg[i] = tg[i].data(); pu[i] = tu[i].data(); ph[i] = th[i].data(); phc[i] = thc[i].data(); }
                std::vector<uint8_t> txc(16 * 292, 0);
                cpu140_compute_group_stages(pool, n, gex.data(), c.down_type, c.x.data(), pd.data(), pg.data(), pu.data(), ph.data(), txc.data(), phc.data());
                for (int i = 0; i < n; ++i) {
                    if (std::memcmp(tg[i].data(), cpu_gate[i].data(), 2048 * 4) ||
                        std::memcmp(tu[i].data(), cpu_up[i].data(), 2048 * 4) ||
                        std::memcmp(th[i].data(), cpu_hidden[i].data(), 2048 * 4) ||
                        std::memcmp(thc[i].data(), cpu_hcodes[i].data(), 8 * 292) ||
                        std::memcmp(td[i].data(), cpu_down[i].data(), 4096 * 4) ||
                        std::memcmp(txc.data(), cpu_xcodes[0].data(), 16 * 292))
                        throw std::runtime_error("grouped prefix stage mismatch n=" + std::to_string(n));
                }
            }
            std::printf("GROUP_PREFIX_N1_8_EXACT pos=%d layer=%d down_type=%d\n", c.pos, c.layer, c.down_type);
            // Verify Q137 exported CPU fixture for the four rows exported there.
            if (c.pos != 31 || c.layer != 37) {
                std::string tag = "pos" + std::to_string(c.pos) + "_layer" + std::to_string(c.layer);
                std::string fpath = q137dir + "/arrays_" + tag + "_avx2.bin";
                std::ifstream f0(fpath, std::ios::binary);
                if (!f0) throw std::runtime_error("cannot open Q137 fixture " + fpath);
                std::vector<uint8_t> want(514912);
                f0.read(reinterpret_cast<char*>(want.data()), want.size());
                if (!f0) throw std::runtime_error("short Q137 fixture " + fpath);
                std::vector<uint8_t> got;
                got.reserve(514912);
                auto append = [&](const void* p, size_t n) {
                    const uint8_t* q = static_cast<const uint8_t*>(p);
                    got.insert(got.end(), q, q + n);
                };
                append(c.x.data(), 4096 * 4);
                append(cpu_xcodes[0].data(), 16 * 292);
                append(c.weights.data(), 8 * 4);
                std::vector<float> contrib(8 * 4096);
                for (int s = 0; s < 8; ++s) {
                    append(cpu_gate[s].data(), 2048 * 4);
                    append(cpu_up[s].data(), 2048 * 4);
                    append(cpu_hidden[s].data(), 2048 * 4);
                    append(cpu_hcodes[s].data(), 8 * 292);
                    append(cpu_down[s].data(), 4096 * 4);
                    // contribution = down * weight (separate multiply; no FMA)
                    for (int j = 0; j < 4096; ++j) contrib[s * 4096 + j] = cpu_down[s][j] * c.weights[s];
                    append(contrib.data() + s * 4096, 4096 * 4);
                }
                std::vector<float> sum(4096, 0.0f);
                for (int s = 0; s < 8; ++s)
                    for (int j = 0; j < 4096; ++j) sum[j] = sum[j] + contrib[s * 4096 + j];
                append(sum.data(), 4096 * 4);
                if (got.size() != want.size()) throw std::runtime_error("Q137 array size mismatch");
                if (std::memcmp(got.data(), want.data(), want.size()) != 0)
                    throw std::runtime_error("Q137 array mismatch " + tag);
                std::printf("Q137_CPU_FIXTURE_PASS pos=%d layer=%d\n", c.pos, c.layer);
            }

            size_t stage_mismatches = 0;
            for (int dev = 0; dev < 2; ++dev) {
                ck(cudaSetDevice(dev), "set dev");
                DevBufs& d = devbuf[dev];
                ck(cudaMemcpy(d.x, c.x.data(), 4096 * 4, cudaMemcpyHostToDevice), "copy x");
                encode_warp_q8k<<<16, 32>>>(d.x, d.q8x, 16);
                ck_launch("encode_warp_q8k x");
                encode<false><<<1, 128>>>(d.x, d.q8x_scalar, 16);
                ck_launch("encode scalar x");
                std::vector<uint8_t> gpu_xcodes(16 * 292), gpu_xcodes_scalar(16 * 292);
                ck(cudaMemcpy(gpu_xcodes.data(), d.q8x, gpu_xcodes.size(), cudaMemcpyDeviceToHost), "q8x d2h");
                ck(cudaMemcpy(gpu_xcodes_scalar.data(), d.q8x_scalar, gpu_xcodes_scalar.size(), cudaMemcpyDeviceToHost), "q8x scalar d2h");
                if (std::memcmp(gpu_xcodes.data(), cpu_xcodes[0].data(), gpu_xcodes.size()) != 0) {
                    std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d dev=%d stage=q8k_x_cpu_vs_gpu_warp diff=%zu\n",
                                 c.pos, c.layer, dev, diff_count(gpu_xcodes.data(), cpu_xcodes[0].data(), gpu_xcodes.size()));
                    ++stage_mismatches;
                }
                if (std::memcmp(gpu_xcodes.data(), gpu_xcodes_scalar.data(), gpu_xcodes.size()) != 0) {
                    std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d dev=%d stage=q8k_x_warp_vs_scalar\n", c.pos, c.layer, dev);
                    ++stage_mismatches;
                }
                for (int s = 0; s < 8; ++s) {
                    const size_t gb = lm.gate.stride;
                    const size_t ub = lm.up.stride;
                    const size_t db = lm.down.stride;
                    ck(cudaMemcpy(d.gate_raw, raw_gate[s].data(), gb, cudaMemcpyHostToDevice), "gate raw h2d");
                    ck(cudaMemcpy(d.up_raw, raw_up[s].data(), ub, cudaMemcpyHostToDevice), "up raw h2d");
                    ck(cudaMemcpy(d.down_raw, raw_down[s].data(), db, cudaMemcpyHostToDevice), "down raw h2d");
                    ck(cudaMemset(d.gate_out, 0, 2048 * 4), "zero gate");
                    ck(cudaMemset(d.up_out, 0, 2048 * 4), "zero up");
                    ck(cudaMemset(d.down_out, 0, 4096 * 4), "zero down");
                    ::kernel<16, true><<<dim3((2048 + 3) / 4, 1), 32>>>(
                        d.gate_raw, d.q8x, d.gate_out, 2048, 16 * 66, 16, 16 * 292);
                    ck_launch("gpu gate");
                    ::kernel<16, true><<<dim3((2048 + 3) / 4, 1), 32>>>(
                        d.up_raw, d.q8x, d.up_out, 2048, 16 * 66, 16, 16 * 292);
                    ck_launch("gpu up");
                    ck(cudaMemcpy(d.gate_sw, d.gate_out, 2048 * 4, cudaMemcpyDeviceToDevice), "copy gate");
                    swiglu<<<8, 256>>>(d.gate_sw, d.up_out);
                    ck_launch("gpu swiglu");
                    encode_warp_q8k<<<8, 32>>>(d.gate_sw, d.q8h, 8);
                    ck_launch("gpu encode hidden");
                    if (c.down_type == 22) {
                        ::kernel<22, true><<<dim3((4096 + 3) / 4, 1), 32>>>(
                            d.down_raw, d.q8h, d.down_out, 4096, 8 * 82, 8, 8 * 292);
                    } else {
                        ::kernel<18, true><<<dim3((4096 + 3) / 4, 1), 32>>>(
                            d.down_raw, d.q8h, d.down_out, 4096, 8 * 98, 8, 8 * 292);
                    }
                    ck_launch("gpu down");
                    // STile packed grouped hot path.
                    {
                        constexpr unsigned th = 256;
                        constexpr unsigned bg = unsigned((StileMatrix<16>::bytes + th - 1) / th);
                        constexpr unsigned bd = unsigned((StileMatrix<22>::bytes + th - 1) / th);
                        pack_stile_kernel<16><<<bg, th>>>(d.gate_raw, d.stile_gate);
                        pack_stile_kernel<16><<<bg, th>>>(d.up_raw, d.stile_up);
                        if (c.down_type == 22) pack_stile_kernel<22><<<bd, th>>>(d.down_raw, d.stile_down);
                        else {
                            constexpr unsigned b18 = unsigned((StileMatrix<18>::bytes + th - 1) / th);
                            // stile_down buffer is 3211264 max, enough? use StileMatrix<18>::bytes 3211264
                            pack_stile_kernel<18><<<b18, th>>>(d.down_raw, d.stile_down);
                        }
                    }
                    ck_launch("pack stile");
                    ExpertBatch batch{};
                    batch.gate[0] = d.stile_gate;
                    batch.up[0] = d.stile_up;
                    batch.down[0] = d.stile_down;
                    grouped_gate_up<false, true><<<dim3(2048 / 16, 1, 2), 128>>>(
                        batch, d.q8x, d.gate_stile, d.up_stile);
                    ck_launch("grouped gate up stile");
                    if (c.down_type == 22)
                        grouped_down<22, false, true><<<dim3(4096 / 16, 1), 128>>>(
                            batch, d.q8h, d.down_stile);
                    else
                        grouped_down<18, false, true><<<dim3(4096 / 16, 1), 128>>>(
                            batch, d.q8h, d.down_stile);
                    ck_launch("grouped down stile");

                    std::vector<float> gpu_gate(2048), gpu_up(2048), gpu_hidden(2048), gpu_down(4096);
                    std::vector<float> gpu_gate_st(2048), gpu_up_st(2048), gpu_down_st(4096);
                    std::vector<uint8_t> gpu_hcodes(8 * 292);
                    ck(cudaMemcpy(gpu_gate.data(), d.gate_out, 2048 * 4, cudaMemcpyDeviceToHost), "gate d2h");
                    ck(cudaMemcpy(gpu_up.data(), d.up_out, 2048 * 4, cudaMemcpyDeviceToHost), "up d2h");
                    ck(cudaMemcpy(gpu_hidden.data(), d.gate_sw, 2048 * 4, cudaMemcpyDeviceToHost), "hidden d2h");
                    ck(cudaMemcpy(gpu_hcodes.data(), d.q8h, 8 * 292, cudaMemcpyDeviceToHost), "hcodes d2h");
                    ck(cudaMemcpy(gpu_down.data(), d.down_out, 4096 * 4, cudaMemcpyDeviceToHost), "down d2h");
                    ck(cudaMemcpy(gpu_gate_st.data(), d.gate_stile, 2048 * 4, cudaMemcpyDeviceToHost), "gate st d2h");
                    ck(cudaMemcpy(gpu_up_st.data(), d.up_stile, 2048 * 4, cudaMemcpyDeviceToHost), "up st d2h");
                    ck(cudaMemcpy(gpu_down_st.data(), d.down_stile, 4096 * 4, cudaMemcpyDeviceToHost), "down st d2h");
                    if (std::memcmp(gpu_gate.data(), cpu_gate[s].data(), 2048 * 4) != 0) {
                        std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=gate diffs=%zu first=%zu\n",
                                     c.pos, c.layer, s, dev, diff_count(gpu_gate.data(), cpu_gate[s].data(), 2048 * 4),
                                     first_diff(gpu_gate.data(), cpu_gate[s].data(), 2048 * 4, "gate", c.pos, c.layer, s, dev));
                        ++stage_mismatches;
                    }
                    if (std::memcmp(gpu_up.data(), cpu_up[s].data(), 2048 * 4) != 0) {
                        std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=up diffs=%zu\n",
                                     c.pos, c.layer, s, dev, diff_count(gpu_up.data(), cpu_up[s].data(), 2048 * 4));
                        ++stage_mismatches;
                    }
                    if (std::memcmp(gpu_hidden.data(), cpu_hidden[s].data(), 2048 * 4) != 0) {
                        std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=hidden diffs=%zu\n",
                                     c.pos, c.layer, s, dev, diff_count(gpu_hidden.data(), cpu_hidden[s].data(), 2048 * 4));
                        ++stage_mismatches;
                    }
                    if (std::memcmp(gpu_hcodes.data(), cpu_hcodes[s].data(), 8 * 292) != 0) {
                        std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=q8k_hidden diffs=%zu\n",
                                     c.pos, c.layer, s, dev, diff_count(gpu_hcodes.data(), cpu_hcodes[s].data(), 8 * 292));
                        ++stage_mismatches;
                    }
                    if (std::memcmp(gpu_down.data(), cpu_down[s].data(), 4096 * 4) != 0) {
                        std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=down diffs=%zu\n",
                                     c.pos, c.layer, s, dev, diff_count(gpu_down.data(), cpu_down[s].data(), 4096 * 4));
                        ++stage_mismatches;
                    }
                    if (std::memcmp(gpu_gate_st.data(), cpu_gate[s].data(), 2048 * 4) != 0 ||
                        std::memcmp(gpu_up_st.data(), cpu_up[s].data(), 2048 * 4) != 0 ||
                        std::memcmp(gpu_down_st.data(), cpu_down[s].data(), 4096 * 4) != 0) {
                        std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d slot=%d dev=%d stage=stile_grouped\n",
                                     c.pos, c.layer, s, dev);
                        ++stage_mismatches;
                    }
                    if (dev == owner) {
                        // Save GPU and CPU down for ordered/mixed tests below (store in vectors outside).
                    }
                }
            }

            // Ordered accumulation + mixed hot/cold on owner device (both GPUs already exercised above).
            ck(cudaSetDevice(owner), "set owner");
            DevBufs& od = devbuf[owner];
            float *d_down_gpu{}, *d_down_cpu{}, *d_down_mix{}, *d_weights{}, *d_sum_g{}, *d_sum_m{}, *d_sum_s{};
            ck(cudaMalloc(&d_down_gpu, 8 * 4096 * 4), "d_down_gpu");
            ck(cudaMalloc(&d_down_cpu, 8 * 4096 * 4), "d_down_cpu");
            ck(cudaMalloc(&d_down_mix, 8 * 4096 * 4), "d_down_mix");
            ck(cudaMalloc(&d_weights, 8 * 4), "d_weights");
            ck(cudaMalloc(&d_sum_g, 4096 * 4), "d_sum_g");
            ck(cudaMalloc(&d_sum_m, 4096 * 4), "d_sum_m");
            ck(cudaMalloc(&d_sum_s, 4096 * 4), "d_sum_s");
            std::vector<float> all_gpu_down(8 * 4096), all_cpu_down(8 * 4096);
            // Re-run just down on owner for each slot to collect GPU outputs; cheaper than storing both devices.
            for (int s = 0; s < 8; ++s) {
                const size_t gb = lm.gate.stride, ub = lm.up.stride, db = lm.down.stride;
                ck(cudaMemcpy(od.gate_raw, raw_gate[s].data(), gb, cudaMemcpyHostToDevice), "owner gate raw");
                ck(cudaMemcpy(od.up_raw, raw_up[s].data(), ub, cudaMemcpyHostToDevice), "owner up raw");
                ck(cudaMemcpy(od.down_raw, raw_down[s].data(), db, cudaMemcpyHostToDevice), "owner down raw");
                ck(cudaMemcpy(od.x, c.x.data(), 4096 * 4, cudaMemcpyHostToDevice), "owner x");
                encode_warp_q8k<<<16, 32>>>(od.x, od.q8x, 16);
                ck_launch("owner encode x");
                ::kernel<16, true><<<dim3((2048 + 3) / 4, 1), 32>>>(
                    od.gate_raw, od.q8x, od.gate_out, 2048, 16 * 66, 16, 16 * 292);
                ::kernel<16, true><<<dim3((2048 + 3) / 4, 1), 32>>>(
                    od.up_raw, od.q8x, od.up_out, 2048, 16 * 66, 16, 16 * 292);
                ck_launch("owner gate/up");
                ck(cudaMemcpy(od.gate_sw, od.gate_out, 2048 * 4, cudaMemcpyDeviceToDevice), "owner copy gate");
                swiglu<<<8, 256>>>(od.gate_sw, od.up_out);
                ck_launch("owner swiglu");
                encode_warp_q8k<<<8, 32>>>(od.gate_sw, od.q8h, 8);
                ck_launch("owner encode hidden");
                if (c.down_type == 22)
                    ::kernel<22, true><<<dim3((4096 + 3) / 4, 1), 32>>>(
                        od.down_raw, od.q8h, od.down_out, 4096, 8 * 82, 8, 8 * 292);
                else
                    ::kernel<18, true><<<dim3((4096 + 3) / 4, 1), 32>>>(
                        od.down_raw, od.q8h, od.down_out, 4096, 8 * 98, 8, 8 * 292);
                ck_launch("owner down");
                ck(cudaMemcpy(all_gpu_down.data() + s * 4096, od.down_out, 4096 * 4, cudaMemcpyDeviceToHost), "owner down d2h");
                std::copy(cpu_down[s].begin(), cpu_down[s].end(), all_cpu_down.begin() + s * 4096);
            }
            ck(cudaMemcpy(d_down_gpu, all_gpu_down.data(), 8 * 4096 * 4, cudaMemcpyHostToDevice), "down gpu h2d");
            ck(cudaMemcpy(d_down_cpu, all_cpu_down.data(), 8 * 4096 * 4, cudaMemcpyHostToDevice), "down cpu h2d");
            std::vector<float> mix_host(8 * 4096);
            for (int s = 0; s < 8; ++s)
                std::copy((s % 2 == 0 ? all_gpu_down.data() : all_cpu_down.data()) + s * 4096,
                          (s % 2 == 0 ? all_gpu_down.data() : all_cpu_down.data()) + (s + 1) * 4096,
                          mix_host.begin() + s * 4096);
            ck(cudaMemcpy(d_down_mix, mix_host.data(), 8 * 4096 * 4, cudaMemcpyHostToDevice), "down mix h2d");
            ck(cudaMemcpy(d_weights, c.weights.data(), 8 * 4, cudaMemcpyHostToDevice), "weights h2d");
            ck(cudaMemset(d_sum_g, 0, 4096 * 4), "zero sum g");
            grouped_sum<<<16, 256>>>(d_sum_g, d_down_gpu, d_weights, 8);
            ck_launch("grouped_sum gpu");
            ck(cudaMemset(d_sum_s, 0, 4096 * 4), "zero sum s");
            for (int s = 0; s < 8; ++s) {
                acc_exact<<<16, 256>>>(d_sum_s, d_down_gpu + s * 4096, d_weights, s);
                ck_launch("acc exact");
            }
            ck(cudaMemset(d_sum_m, 0, 4096 * 4), "zero sum m");
            grouped_sum<<<16, 256>>>(d_sum_m, d_down_mix, d_weights, 8);
            ck_launch("grouped_sum mixed");
            std::vector<float> sum_g(4096), sum_s(4096), sum_m(4096);
            ck(cudaMemcpy(sum_g.data(), d_sum_g, 4096 * 4, cudaMemcpyDeviceToHost), "sum_g d2h");
            ck(cudaMemcpy(sum_s.data(), d_sum_s, 4096 * 4, cudaMemcpyDeviceToHost), "sum_s d2h");
            ck(cudaMemcpy(sum_m.data(), d_sum_m, 4096 * 4, cudaMemcpyDeviceToHost), "sum_m d2h");
            std::vector<float> sum_cpu_g(4096, 0.0f), sum_cpu_all(4096, 0.0f);
            for (int s = 0; s < 8; ++s) {
                for (int j = 0; j < 4096; ++j) {
                    const float cg = all_cpu_down[s * 4096 + j] * c.weights[s];
                    const float gg = all_gpu_down[s * 4096 + j] * c.weights[s];
                    sum_cpu_all[j] = sum_cpu_all[j] + cg;
                    sum_cpu_g[j] = sum_cpu_g[j] + gg;
                }
            }
            if (std::memcmp(sum_g.data(), sum_s.data(), 4096 * 4) != 0 ||
                std::memcmp(sum_g.data(), sum_cpu_all.data(), 4096 * 4) != 0 ||
                std::memcmp(sum_g.data(), sum_m.data(), 4096 * 4) != 0 ||
                std::memcmp(sum_g.data(), sum_cpu_g.data(), 4096 * 4) != 0) {
                std::fprintf(stderr, "PARITY_MISMATCH pos=%d layer=%d stage=ordered_mixed\n", c.pos, c.layer);
                ++stage_mismatches;
            } else {
                std::printf("ORDERED_MIXED_PASS pos=%d layer=%d slots=8 formats=%d\n", c.pos, c.layer, c.down_type);
            }
            cudaFree(d_down_gpu); cudaFree(d_down_cpu); cudaFree(d_down_mix);
            cudaFree(d_weights); cudaFree(d_sum_g); cudaFree(d_sum_m); cudaFree(d_sum_s);
            if (stage_mismatches) {
                throw std::runtime_error("expert-stage mismatches=" + std::to_string(stage_mismatches));
            }
            {
                std::vector<uint8_t> blob;
                auto app = [&](const void* ptr, size_t nb) {
                    const uint8_t* q = static_cast<const uint8_t*>(ptr);
                    blob.insert(blob.end(), q, q + nb);
                };
                app(cpu_xcodes[0].data(), 16 * 292);
                for (int s = 0; s < 8; ++s) {
                    app(cpu_gate[s].data(), 2048 * 4);
                    app(cpu_up[s].data(), 2048 * 4);
                    app(cpu_hidden[s].data(), 2048 * 4);
                    app(cpu_hcodes[s].data(), 8 * 292);
                    app(cpu_down[s].data(), 4096 * 4);
                }
                app(sum_cpu_all.data(), 4096 * 4);
                std::printf("CASE_CPU_DIGEST pos=%d layer=%d down_type=%d sha=%s\n",
                            c.pos, c.layer, c.down_type, cpu137::sha256_hex(blob).c_str());
            }
            std::printf("CASE_PARITY_PASS pos=%d layer=%d down_type=%d owner_rank=%d slots=8 both_gpus=1 cpu_avx2_vs_gpu_raw_and_stile=exact\n",
                        c.pos, c.layer, c.down_type, owner + 1);
        }
        if (cpu140_pool_verify(pool) != 0) throw std::runtime_error("CPU pool verification failed after compute");
        cpu140_pool_destroy(pool);
        for (int d = 0; d < 2; ++d) free_dev(devbuf[d]);
        std::printf("PARITY144_GROUPED_PASS cases=%zu both_devices=2 cpu_threads=%d half=%d exact_stages=1 ordered_mixed=1 full_ordered_digest=1\n",
                    cases.size(), pool_threads, pool_half);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PARITY140_GROUPED_FAIL: %s\n", e.what());
        return 1;
    }
}
