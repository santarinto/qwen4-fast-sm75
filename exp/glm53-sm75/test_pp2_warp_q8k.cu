// Q4SM-129 targeted GPU byte-for-byte test: opt-in warp Q8_K vs old encode<false>.
// Compile with --fmad=false and no fast math. Runs on both SM75 GPUs only.
#include "glm_s24_gpu_experts.cuh"
#include "glm_s24_warp_q8k.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using q4iq::glm_s24::gpu::encode;
using q4iq::glm_s24::gpu::encode_warp_q8k;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static constexpr size_t Q8K_BYTES = 292;
static constexpr int Q8K_FLOATS = 256;

struct DeviceBuffers {
    float* x{};
    unsigned char* old_out{};
    unsigned char* new_out{};
    size_t float_cap{};
    size_t byte_cap{};
};

static void ensure_buffers(DeviceBuffers& b, size_t blocks) {
    const size_t floats = blocks * Q8K_FLOATS;
    const size_t bytes = blocks * Q8K_BYTES;
    if (floats > b.float_cap) {
        if (b.x) ck(cudaFree(b.x), "free x");
        ck(cudaMalloc(&b.x, floats * sizeof(float)), "malloc x");
        b.float_cap = floats;
    }
    if (bytes > b.byte_cap) {
        if (b.old_out) ck(cudaFree(b.old_out), "free old");
        if (b.new_out) ck(cudaFree(b.new_out), "free new");
        ck(cudaMalloc(&b.old_out, bytes), "malloc old");
        ck(cudaMalloc(&b.new_out, bytes), "malloc new");
        b.byte_cap = bytes;
    }
}

static void free_buffers(DeviceBuffers& b) {
    if (b.x) ck(cudaFree(b.x), "free x final");
    if (b.old_out) ck(cudaFree(b.old_out), "free old final");
    if (b.new_out) ck(cudaFree(b.new_out), "free new final");
    b = {};
}

static bool compare_case(int dev, DeviceBuffers& b, const std::vector<float>& x,
                         int blocks, const char* label, bool actual_geometry=false) {
    if (blocks <= 0 || x.size() != size_t(blocks) * Q8K_FLOATS) {
        std::fprintf(stderr, "bad case %s blocks=%d x=%zu\n", label, blocks, x.size());
        return false;
    }
    ensure_buffers(b, blocks);
    ck(cudaMemcpy(b.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemset(b.new_out, 0x5A, size_t(blocks) * Q8K_BYTES), "memset new");
    encode_warp_q8k<<<blocks, 32>>>(b.x, b.new_out, blocks);
    ck(cudaGetLastError(), "warp kernel launch");
    ck(cudaDeviceSynchronize(), "warp sync");
    std::vector<unsigned char> new_h(size_t(blocks) * Q8K_BYTES);
    ck(cudaMemcpy(new_h.data(), b.new_out, new_h.size(), cudaMemcpyDeviceToHost), "copy new");
    const size_t out_bytes = new_h.size();
    auto check_geometry = [&](const char* geometry, int grid, int threads) {
        ck(cudaMemset(b.old_out, 0xA5, out_bytes), "memset old");
        encode<false><<<grid, threads>>>(b.x, b.old_out, blocks);
        ck(cudaGetLastError(), "scalar kernel launch");
        ck(cudaDeviceSynchronize(), "scalar sync");
        std::vector<unsigned char> old_h(out_bytes);
        ck(cudaMemcpy(old_h.data(), b.old_out, out_bytes, cudaMemcpyDeviceToHost), "copy old");
        for (size_t i = 0; i < old_h.size(); ++i) {
            if (old_h[i] != new_h[i]) {
                std::fprintf(stderr,
                             "FAIL dev=%d case=%s blocks=%d geometry=%s byte=%zu old=0x%02x new=0x%02x\n",
                             dev, label, blocks, geometry, i, unsigned(old_h[i]), unsigned(new_h[i]));
                return false;
            }
        }
        std::printf("PASS dev=%d %s blocks=%d geometry=%s bytes=%zu\n",
                    dev, label, blocks, geometry, out_bytes);
        return true;
    };
    const int grid_old = (blocks + 127) / 128;
    if (!check_geometry("scalar-128", grid_old, 128)) return false;
    if (actual_geometry && blocks <= 64) {
        // Exercise the other real PP2 call-site launch geometries independently:
        // <<<1,32>>> for grouped normalized (only valid when blocks <= 32) and
        // <<<1,64>>> for grouped gate (valid through 64 blocks).
        if (blocks <= 32 && !check_geometry("scalar-32", 1, 32)) return false;
        if (!check_geometry("scalar-64", 1, 64)) return false;
    }
    return true;
}

static void fill_random_block(std::vector<float>& x, int blocks, uint64_t seed) {
    x.resize(size_t(blocks) * Q8K_FLOATS);
    uint64_t s = seed;
    for (size_t i = 0; i < x.size(); ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        uint32_t u = uint32_t(s >> 32);
        int32_t signed_u = int32_t(u);
        // Varied finite range with peaks > 0 and signed values.
        x[i] = float(signed_u) * (1.0f / 2147483648.0f) * 31.25f;
    }
}

static std::vector<float> special_blocks() {
    // 48 blocks covering zeros, NaNs, infinities, signed ties, subnormals,
    // rounding ties, lane/chunk boundaries, max tails.
    const int blocks = 48;
    std::vector<float> x(size_t(blocks) * Q8K_FLOATS, 0.0f);
    auto block = [&](int b) { return x.data() + size_t(b) * Q8K_FLOATS; };
    auto fill = [&](int b, float v) {
        for (int i = 0; i < Q8K_FLOATS; ++i) block(b)[i] = v;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float min_sub = 0x1p-149f;
    // 0: +0, 1: -0, 2: mixed zeros, 3: NaN only, 4: zeros + NaNs
    fill(0, 0.0f); fill(1, -0.0f);
    for (int i = 0; i < Q8K_FLOATS; ++i) block(2)[i] = (i & 1) ? -0.0f : 0.0f;
    fill(3, nan);
    for (int i = 0; i < Q8K_FLOATS; ++i) block(4)[i] = (i % 3 == 0) ? nan : ((i & 1) ? -0.0f : 0.0f);
    // 5-12: signed tie order at low/high index and lane boundaries.
    block(5)[0] = 5.0f; block(5)[1] = -5.0f;
    block(6)[0] = -5.0f; block(6)[1] = 5.0f;
    block(7)[255] = 5.0f; block(7)[0] = -5.0f;
    block(8)[7] = 9.0f; block(8)[8] = -9.0f;
    block(9)[8] = -9.0f; block(9)[7] = 9.0f;
    block(10)[0] = nan; block(10)[31] = -7.25f; block(10)[100] = 7.25f;
    block(11)[100] = 7.25f; block(11)[200] = -7.25f;
    block(12)[255] = -13.5f; block(12)[254] = 13.5f;
    // 13-16: infinities and NaN-influenced peaks (old scalar semantics).
    block(13)[10] = inf; block(13)[20] = -inf;
    block(14)[10] = -inf; block(14)[20] = inf;
    block(15)[0] = nan; block(15)[1] = -3.25f; block(15)[255] = 3.25f;
    block(16)[0] = 1.0f; block(16)[1] = nan; block(16)[2] = -1.0f;
    // 17-22: rounding ties with positive and negative signed peaks.
    for (int i = 0; i < Q8K_FLOATS; ++i) {
        block(17)[i] = (i == 0) ? 127.0f : (float(i & 31) - 15.5f);
        block(18)[i] = (i == 0) ? -127.0f : (float(i & 31) - 15.5f);
        block(19)[i] = (i == 0) ? 1.0f : 0.5f;
        block(20)[i] = (i == 0) ? -1.0f : 0.5f;
        block(21)[i] = float((i & 1) ? 1 : -1) * (0.5f + float(i % 17) * 0.25f);
        block(22)[i] = float((i & 1) ? 1 : -1) * (1.0f / 127.0f) * float(i - 127);
    }
    // 23-30: subnormals, tiny peaks, large equal magnitudes, zeros+signed.
    fill(23, min_sub);
    fill(24, -min_sub);
    for (int i = 0; i < Q8K_FLOATS; ++i) block(25)[i] = (i == 5) ? 2.0f * min_sub : -min_sub;
    for (int i = 0; i < Q8K_FLOATS; ++i) block(26)[i] = (i == 200) ? -1.0e30f : 1.0e-30f;
    for (int i = 0; i < Q8K_FLOATS; ++i) block(27)[i] = (i == 17) ? 3.0e30f : -1.0e-30f;
    for (int i = 0; i < Q8K_FLOATS; ++i) block(28)[i] = (i == 128) ? -0.0f : 0.0f;
    for (int i = 0; i < Q8K_FLOATS; ++i) block(29)[i] = (i == 128) ? nan : 0.0f;
    for (int i = 0; i < Q8K_FLOATS; ++i) block(30)[i] = (i == 0) ? 1.0f : nan;
    // 31-47: varied deterministic tie/rounding patterns across lanes.
    for (int b = 31; b < blocks; ++b) {
        float peak = float(b - 30) * ((b & 1) ? -1.0f : 1.0f);
        for (int i = 0; i < Q8K_FLOATS; ++i) {
            float v = float(((i * 37 + b * 19) % 511) - 255) * 0.5f;
            if (i == (b * 13) % Q8K_FLOATS) v = peak;
            if (i == (b * 17 + 7) % Q8K_FLOATS) v = -peak;
            block(b)[i] = v;
        }
    }
    return x;
}

static bool test_real_router(int dev, DeviceBuffers& b, const char* path) {
    constexpr size_t records = 6048;
    constexpr size_t record_floats = 16384 + 4096 + 288 + 8 + 16384;
    constexpr size_t record_bytes = record_floats * sizeof(float);
    constexpr size_t offset_floats = 16384;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open router.bin %s\n", path);
        return false;
    }
    in.seekg(0, std::ios::end);
    const size_t file_bytes = size_t(in.tellg());
    if (file_bytes != records * record_bytes) {
        std::fprintf(stderr, "router.bin size mismatch %zu != %zu\n", file_bytes, records * record_bytes);
        return false;
    }
    std::vector<float> x(records * 4096);
    std::vector<float> rec(record_floats);
    for (size_t r = 0; r < records; ++r) {
        in.seekg(std::streamoff(r * record_bytes), std::ios::beg);
        in.read(reinterpret_cast<char*>(rec.data()), record_bytes);
        if (!in) {
            std::fprintf(stderr, "router.bin read failed record %zu\n", r);
            return false;
        }
        std::memcpy(x.data() + r * 4096, rec.data() + offset_floats, 4096 * sizeof(float));
    }
    const int blocks = int(records) * 16;  // 96,768 Q8_K blocks, 28,257,? bytes
    ensure_buffers(b, size_t(blocks));
    ck(cudaMemcpy(b.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "real copy x");
    encode<false><<<(blocks + 127) / 128, 128>>>(b.x, b.old_out, blocks);
    encode_warp_q8k<<<blocks, 32>>>(b.x, b.new_out, blocks);
    ck(cudaGetLastError(), "real launch");
    ck(cudaDeviceSynchronize(), "real sync");
    const size_t out_bytes = size_t(blocks) * Q8K_BYTES;
    std::vector<unsigned char> old_h(out_bytes), new_h(out_bytes);
    ck(cudaMemcpy(old_h.data(), b.old_out, out_bytes, cudaMemcpyDeviceToHost), "real copy old");
    ck(cudaMemcpy(new_h.data(), b.new_out, out_bytes, cudaMemcpyDeviceToHost), "real copy new");
    if (std::memcmp(old_h.data(), new_h.data(), out_bytes) != 0) {
        for (size_t i = 0; i < out_bytes; ++i) {
            if (old_h[i] != new_h[i]) {
                std::fprintf(stderr,
                             "FAIL real dev=%d records=6048 blocks=%d byte=%zu old=0x%02x new=0x%02x\n",
                             dev, blocks, i, unsigned(old_h[i]), unsigned(new_h[i]));
                return false;
            }
        }
    }
    uint64_t h = 1469598103934665603ull;
    for (unsigned char v : old_h) { h ^= v; h *= 1099511628211ull; }
    std::printf("PASS dev=%d real_router records=6048 blocks=%d bytes=%zu fnv64=%016llx\n",
                dev, blocks, out_bytes, static_cast<unsigned long long>(h));
    return true;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s ROUTER_DUMP\n", argv[0]);
        return 2;
    }
    const char* router_path = argv[1];
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "device count");
    if (devices != 2) {
        std::fprintf(stderr, "expected exactly 2 visible GPUs, got %d\n", devices);
        return 2;
    }
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        cudaDeviceProp p{};
        ck(cudaGetDeviceProperties(&p, d), "props");
        std::printf("GPU%d %s SM%d.%d\n", d, p.name, p.major, p.minor);
        if (p.major != 7 || p.minor != 5) {
            std::fprintf(stderr, "GPU%d not SM75\n", d);
            return 2;
        }
        int can = 0;
        ck(cudaDeviceCanAccessPeer(&can, d, 1 - d), "peer access query");
        if (!can) {
            std::fprintf(stderr, "GPU%d cannot peer GPU%d (need both SM75/NV2)\n", d, 1 - d);
            return 2;
        }
    }
    bool ok = true;
    const std::vector<float> special = special_blocks();
    for (int d = 0; d < 2 && ok; ++d) {
        ck(cudaSetDevice(d), "set device test");
        DeviceBuffers b{};
        // Shapes from PP2 call sites and tails.
        for (int blocks : {1, 2, 3, 6, 8, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 256}) {
            std::vector<float> x;
            fill_random_block(x, blocks, 0x1290000ull + uint64_t(blocks) + uint64_t(d) * 17);
            char label[64];
            std::snprintf(label, sizeof(label), "random");
            if (!compare_case(d, b, x, blocks, label, blocks <= 64)) { ok = false; break; }
        }
        if (ok && !compare_case(d, b, special, 48, "special", true)) ok = false;
        if (ok && !test_real_router(d, b, router_path)) ok = false;
        free_buffers(b);
    }
    if (ok) {
        std::printf("WARP_Q8K_ALL_PASS devices=2 fmad=false no_fastmath\n");
        return 0;
    }
    std::fprintf(stderr, "WARP_Q8K_FAIL\n");
    return 1;
}
