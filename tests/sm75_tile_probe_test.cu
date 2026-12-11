// Run on a single visible Turing GPU. Stdout is a JSON result; diagnostics go to stderr.
#include <cuda_runtime.h>

#include "kernels_iq_sm86.cuh"
#include "sm75_quant_reference.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

extern "C" __global__ void probe_sm75_int8_k16(const uint32_t*, int*);
extern "C" __global__ void probe_sm75_int8_k32(const uint32_t*, int*);
extern "C" __global__ void probe_sm75_fp16(const uint32_t*, float*);
extern "C" __global__ void probe_sm75_bf16_storage(const float2*, float2*, unsigned short*);

namespace {

using namespace sm75_test;

#define CHECK_CUDA(expr) do {                                                 \
    const cudaError_t error = (expr);                                         \
    if (error != cudaSuccess) {                                               \
        std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(error));   \
        std::exit(2);                                                         \
    }                                                                        \
} while (0)

struct Result {
    const char* name;
    unsigned checks = 0, failures = 0;
    double max_abs_error = 0;
    int first_case = -1, first_lane = -1, first_register = -1;

    void observe(int fixture, int lane, int reg, bool match, double error) {
        ++checks;
        if (std::isfinite(error) && error > max_abs_error) max_abs_error = error;
        if (!match && failures++ == 0) {
            first_case = fixture;
            first_lane = lane;
            first_register = reg;
        }
    }

    void print() const {
        std::printf("    {\"name\":\"%s\",\"checks\":%u,\"failures\":%u,"
                    "\"max_finite_abs_error\":%.9g,\"first_failure\":",
                    name, checks, failures, max_abs_error);
        if (failures)
            std::printf("{\"case\":%d,\"lane\":%d,\"register\":%d}}",
                        first_case, first_lane, first_register);
        else
            std::printf("null}");
    }
};

template <typename T, int K>
Tile<T, K> impulse(int k) {
    Tile<T, K> tile;
    // One active K per A row and B column; shift across all K so every
    // register byte/half is exercised, with distinguishable output rows.
    for (int m = 0; m < rows; ++m) {
        const int at = (k + m % columns) % K;
        if constexpr (sizeof(T) == 1) tile.a[m][at] = static_cast<T>(-2 * m - 1);
        else tile.a[m][at] = static_cast<T>(0xb800 + 47 * m);
    }
    for (int n = 0; n < columns; ++n) {
        const int at = (k + n) % K;
        if constexpr (sizeof(T) == 1) tile.b[n][at] = static_cast<T>(3 * n + 1);
        else tile.b[n][at] = static_cast<T>(0x3c00 + 37 * n);
    }
    return tile;
}

template <int K>
Tile<int8_t, K> int_fixture(int test) {
    if (test < K) return impulse<int8_t, K>(test);
    Tile<int8_t, K> tile;
    for (int m = 0; m < rows; ++m)
        for (int k = 0; k < K; ++k) {
            if (test == K) tile.a[m][k] = -128;
            if (test == K + 1) tile.a[m][k] = (53 * m + 7 * k) % 256 - 128;
            if (test == K + 2 && m < 13 && k < K - 3)
                tile.a[m][k] = (17 * m + 31 * k) % 256 - 128;
        }
    for (int n = 0; n < columns; ++n)
        for (int k = 0; k < K; ++k) {
            if (test == K) tile.b[n][k] = n % 2 ? 127 : -128;
            if (test == K + 1) tile.b[n][k] = (113 * n + 23 * k) % 256 - 128;
            if (test == K + 2 && n < 5 && k < K - 3)
                tile.b[n][k] = (29 * n + 43 * k) % 256 - 128;
        }
    return tile;
}

Tile<uint16_t, 16> fp_fixture(int test) {
    if (test < 16) return impulse<uint16_t, 16>(test);
    Tile<uint16_t, 16> tile;
    for (int m = 0; m < rows; ++m)
        for (int k = 0; k < 16; ++k)
            tile.a[m][k] = ((m + k) % 2 ? 0x8000 : 0) | (0x2400 + (321 * m + 237 * k) % 0x2800);
    for (int n = 0; n < columns; ++n)
        for (int k = 0; k < 16; ++k)
            tile.b[n][k] = 0x2800 + (197 * n + 415 * k) % 0x2000;
    return tile;
}

template <typename T, int K>
Result check_tile(const char* name) {
    constexpr bool integer = sizeof(T) == 1;
    using Output = std::conditional_t<integer, int, float>;
    Result result{name};
    uint32_t* device_in;
    Output* device_out;
    std::array<Output, rows * columns> output{};
    CHECK_CUDA(cudaMalloc(&device_in, sizeof(pack(Tile<T, K>{}))));
    CHECK_CUDA(cudaMalloc(&device_out, sizeof(output)));

    for (int test = 0; test < (integer ? K + 3 : K + 1); ++test) {
        const auto tile = [&] {
            if constexpr (integer) return int_fixture<K>(test);
            else return fp_fixture(test);
        }();
        const auto expected = [&] {
            if constexpr (integer) return integer_reference(tile);
            else return float_reference(tile);
        }();
        const auto packed = pack(tile);
        CHECK_CUDA(cudaMemcpy(device_in, packed.data(), sizeof(packed), cudaMemcpyHostToDevice));
        // Detect unwritten registers with an out-of-range int or a float NaN.
        CHECK_CUDA(cudaMemset(device_out, integer ? 0x80 : 0xff, sizeof(output)));
        if constexpr (!integer) probe_sm75_fp16<<<1, lanes>>>(device_in, device_out);
        else if constexpr (K == 16) probe_sm75_int8_k16<<<1, lanes>>>(device_in, device_out);
        else probe_sm75_int8_k32<<<1, lanes>>>(device_in, device_out);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(output.data(), device_out, sizeof(output), cudaMemcpyDeviceToHost));
        for (int lane = 0; lane < lanes; ++lane) {
            for (int reg = 0; reg < 4; ++reg) {
                const int index = output_index(lane, reg);
                const double actual = output[4 * lane + reg];
                const double error = std::abs(actual - expected[index]);
                double tolerance = 0;
                if constexpr (!integer) tolerance = fp16_tolerance(tile, index / columns, index % columns);
                const bool match = std::isfinite(actual) && error <= tolerance;
                if (!match && result.failures == 0)
                    std::fprintf(stderr, "%s case %d lane %d register %d: expected %.9g, "
                                         "got %.9g (tolerance %.9g)\n",
                                 name, test, lane, reg, double(expected[index]), actual, tolerance);
                result.observe(test, lane, reg, match, error);
            }
        }
    }
    CHECK_CUDA(cudaFree(device_out));
    CHECK_CUDA(cudaFree(device_in));
    return result;
}

Result check_bf16() {
    // Explicit IEEE inputs, with round-to-nearest-even expected bits.
    constexpr uint32_t inputs[] = {
        0x00000000, 0x80000000, 0x3f808000, 0x3f818000,
        0xbf818000, 0xbf807fff, 0x7f7f0000, 0x7f7fffff,
        0x7f800000, 0xff800000, 0x7fc12345, 0xffc12345,
    };
    constexpr uint16_t expected[] = {
        0x0000, 0x8000, 0x3f80, 0x3f82,
        0xbf82, 0xbf80, 0x7f7f, 0x7f80,
        0x7f80, 0xff80, 0x7fc0, 0x7fc0,
    };
    constexpr int pairs = sizeof(inputs) / sizeof(inputs[0]) / 2;
    float2 in[pairs], out[pairs], *device_in, *device_out;
    uint16_t bits[pairs], *device_bits;
    for (int i = 0; i < pairs; ++i)
        in[i] = make_float2(copy_bits<float>(inputs[2 * i]), copy_bits<float>(inputs[2 * i + 1]));
    CHECK_CUDA(cudaMalloc(&device_in, sizeof(in)));
    CHECK_CUDA(cudaMalloc(&device_out, sizeof(out)));
    CHECK_CUDA(cudaMalloc(&device_bits, sizeof(bits)));
    CHECK_CUDA(cudaMemcpy(device_in, in, sizeof(in), cudaMemcpyHostToDevice));
    probe_sm75_bf16_storage<<<1, pairs>>>(device_in, device_out, device_bits);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(bits, device_bits, sizeof(bits), cudaMemcpyDeviceToHost));

    Result result{"bf16_storage"};
    for (int i = 0; i < pairs; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int index = 2 * i + j;
            const float actual = j ? out[i].y : out[i].x;
            const bool nan = (inputs[index] & 0x7fffffffU) > 0x7f800000U;
            const bool match = nan ? std::isnan(actual)
                : copy_bits<uint32_t>(actual) == (uint32_t(expected[index]) << 16);
            result.observe(0, i, j, match, bf16_abs_error(actual, expected[index]));
        }
        const bool scalar_match = (inputs[2 * i] & 0x7fffffffU) > 0x7f800000U
            ? (bits[i] & 0x7fffU) > 0x7f80U : bits[i] == expected[2 * i];
        result.observe(0, i, 2, scalar_match, bf16_abs_error(bf16_value(bits[i]), expected[2 * i]));
    }
    CHECK_CUDA(cudaFree(device_bits));
    CHECK_CUDA(cudaFree(device_out));
    CHECK_CUDA(cudaFree(device_in));
    return result;
}

#include "sm75_quant_probe.cuh"

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 5) {
        std::fprintf(stderr, "Expected sm_75 on CUDA device 0, found sm_%d%d\n", prop.major, prop.minor);
        return 2;
    }
    CHECK_CUDA(cudaSetDevice(0));
    const Result results[] = {
        check_tile<int8_t, 16>("int8_k16"), check_tile<int8_t, 32>("int8_k32"),
        check_tile<uint16_t, 16>("fp16_k16"), check_bf16(),
        check_quant<q4iq::GGML_TYPE_IQ3_S>("iq3_s_raw_and_repacked", 16, 9, 0),
        check_quant<q4iq::GGML_TYPE_IQ4_NL>("iq4_nl_raw", 17, 5, 0),
        check_quant<q4iq::GGML_TYPE_Q4_0>("q4_0_corrected_tail", 19, 9, 0),
    };
    bool pass = true;
    for (const auto& result : results) pass = pass && result.failures == 0;
    std::printf("{\n  \"schema\":1,\n  \"sm\":75,\n  \"pass\":%s,\n  \"tests\":[\n", pass ? "true" : "false");
    for (int i = 0; i < int(sizeof(results) / sizeof(results[0])); ++i) {
        if (i) std::printf(",\n");
        results[i].print();
    }
    std::puts("\n  ]\n}");
    return pass ? 0 : 1;
}
