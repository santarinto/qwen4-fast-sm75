// CPU differential tests for the mHC RMS mean certification guard.
#include "glm_s24_rms_guard.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using q4iq::glm_s24::gpu::certified_rms_mean;

namespace {

constexpr float kSentinel = 42.25f;

uint64_t next_random(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

float from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t to_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

double serial_sum(const std::vector<float>& values) {
    double sum = 0.0;
    for (float value : values) sum += double(value);
    return sum;
}

double parallel_sum(const std::vector<float>& values) {
    constexpr int lanes = 256;
    double partial[lanes] = {};
    for (std::size_t i = 0; i < values.size(); ++i)
        partial[i % lanes] += double(values[i]);
    for (int width = lanes; width > 1; width /= 2)
        for (int i = 0; i < width / 2; ++i)
            partial[i] += partial[i + width / 2];
    return partial[0];
}

struct Counts {
    long certified = 0;
    long fallback = 0;
};

void check_differential(const std::vector<float>& squares, Counts& counts) {
    const int n = static_cast<int>(squares.size());
    assert(n == 4096 || n == 16384);
    for (float value : squares)
        assert(value >= 0.0f && std::isfinite(value));
    const double serial = serial_sum(squares);
    const double parallel = parallel_sum(squares);
    const float expected = static_cast<float>(serial / double(n));
    float mean = kSentinel;
    if (certified_rms_mean(parallel, n, mean)) {
        assert(to_bits(mean) == to_bits(expected));
        ++counts.certified;
    } else {
        assert(to_bits(mean) == to_bits(kSentinel));
        ++counts.fallback;
    }
}

std::vector<float> realistic_squares(int n, uint64_t& rng) {
    std::vector<float> squares(n);
    for (int i = 0; i < n; ++i) {
        // Approximate normal residuals with occasional larger values.
        const double u1 = double(next_random(rng) >> 11) * 0x1p-53;
        const double u2 = double(next_random(rng) >> 11) * 0x1p-53;
        const double gaussian = std::sqrt(-2.0 * std::log(u1 + 0x1p-53)) *
                                std::cos(6.283185307179586 * u2);
        float x = static_cast<float>(gaussian * (i % 17 == 0 ? 3.0 : 0.7));
        float square = x * x;
        if (square == 0.0f && (i & 1)) square = 0x1p-149f;
        squares[i] = square;
    }
    return squares;
}

std::vector<float> extreme_squares(int n, uint64_t& rng, int mode) {
    std::vector<float> squares(n);
    for (int i = 0; i < n; ++i) {
        uint32_t random = static_cast<uint32_t>(next_random(rng));
        if (mode == 0) {
            // Uniform positive finite/zero FP32 bit patterns, including subnormals.
            uint32_t exponent = random % 255u; // all except NaN/Inf exponent
            uint32_t mantissa = (random >> 8) & 0x7fffffu;
            squares[i] = from_bits((exponent << 23) | mantissa);
        } else if (mode == 1) {
            // Full range including subnormals, concentrated around small normal.
            const int exponent = -149 + int((random >> 8) % 276u);
            const float mantissa = 1.0f + float((random >> 16) & 0xffffu) * 0x1p-16f;
            squares[i] = std::ldexp(mantissa, exponent);
        } else if (mode == 2) {
            // One huge square and many tiny subnormal squares.
            squares[i] = (i == n / 2) ? 0x1.fffffep+127f : 0x1p-149f;
        } else {
            // Alternating finite extremes to stress order differences.
            squares[i] = (i & 1) ? from_bits(0x7f7fffffu - (random & 0x3ffu))
                                 : from_bits(random & 0x7fffffu);
        }
        assert(squares[i] >= 0.0f && std::isfinite(squares[i]));
    }
    return squares;
}

} // namespace

int main() {
    // Realistic residual magnitudes and both mHC lengths, including zero.
    Counts realistic;
    uint64_t rng = 0x123456789abcdef0ull;
    for (int n : {4096, 16384})
        for (int trial = 0; trial < 80; ++trial)
            check_differential(realistic_squares(n, rng), realistic);
    {
        std::vector<float> zeros(4096, 0.0f);
        check_differential(zeros, realistic);
        zeros.assign(16384, 0.0f);
        check_differential(zeros, realistic);
    }

    // Extreme exponents, subnormal FP32 squares, and very large ratios.
    Counts extreme;
    for (int n : {4096, 16384})
        for (int mode = 0; mode < 4; ++mode)
            for (int trial = 0; trial < 12; ++trial)
                check_differential(extreme_squares(n, rng, mode), extreme);

    // Dedicated FP32 subnormal means, including exact subnormal values.
    {
        std::vector<float> subnormal(4096);
        for (std::size_t i = 0; i < subnormal.size(); ++i)
            subnormal[i] = float(1 + int(i % 7)) * 0x1p-149f;
        Counts sub_counts;
        check_differential(subnormal, sub_counts);
        std::vector<float> tiny(16384, 0x1p-149f);
        check_differential(tiny, sub_counts);
        assert(sub_counts.certified > 0);
    }

    // Constructed midpoint between 1.0f and nextafter(1.0f, 2.0f):
    // bounds straddle the rounding tie, so certification must fail.
    for (int n : {4096, 16384}) {
        const double midpoint = 1.0 + 0x1p-24;
        float mean = kSentinel;
        assert(!certified_rms_mean(midpoint * double(n), n, mean));
        assert(to_bits(mean) == to_bits(kSentinel));

        const double below = midpoint * (1.0 - 8.0 * 0x1p-36);
        const double above = midpoint * (1.0 + 8.0 * 0x1p-36);
        assert(certified_rms_mean(below * double(n), n, mean));
        assert(mean == 1.0f);
        assert(certified_rms_mean(above * double(n), n, mean));
        assert(mean == std::nextafter(1.0f, 2.0f));
    }

    // Constructed subnormal float midpoint between 2^-149 and 2^-148.
    {
        const double midpoint = 0x1.8p-149;
        float mean = kSentinel;
        assert(!certified_rms_mean(midpoint * 4096.0, 4096, mean));
        assert(to_bits(mean) == to_bits(kSentinel));
        const double below = midpoint * (1.0 - 8.0 * 0x1p-36);
        const double above = midpoint * (1.0 + 8.0 * 0x1p-36);
        assert(certified_rms_mean(below * 4096.0, 4096, mean));
        assert(to_bits(mean) == to_bits(0x1p-149f));
        assert(certified_rms_mean(above * 4096.0, 4096, mean));
        assert(to_bits(mean) == to_bits(0x1p-148f));
    }

    // Zero, invalid lengths, invalid/nonfinite/out-of-range sums, and double
    // subnormals must be handled conservatively without changing mean.
    {
        float mean = kSentinel;
        assert(certified_rms_mean(0.0, 4096, mean));
        assert(to_bits(mean) == 0u);
        mean = kSentinel;
        assert(certified_rms_mean(-0.0, 16384, mean));
        assert(to_bits(mean) == 0u);

        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const double max = std::numeric_limits<double>::max();
        const double min_normal = std::numeric_limits<double>::min();
        const double min_subnormal = std::numeric_limits<double>::denorm_min();
        for (int bad_n : {0, 1, 4095, 8192, 16385, -4096}) {
            mean = kSentinel;
            assert(!certified_rms_mean(1.0, bad_n, mean));
            assert(to_bits(mean) == to_bits(kSentinel));
        }
        for (double bad : {nan, inf, -inf, -1.0, -min_subnormal, max,
                           min_normal, min_subnormal, 1e-300}) {
            mean = kSentinel;
            assert(!certified_rms_mean(bad, 4096, mean));
            assert(to_bits(mean) == to_bits(kSentinel));
        }
    }

    std::printf("rms_guard PASS realistic(cert=%ld fallback=%ld) extreme(cert=%ld fallback=%ld)\n",
                realistic.certified, realistic.fallback, extreme.certified, extreme.fallback);
    return 0;
}
