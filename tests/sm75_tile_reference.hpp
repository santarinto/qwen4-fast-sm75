#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace sm75_test {

constexpr int rows = 16, columns = 8, lanes = 32;

template <typename To, typename From>
To copy_bits(From source) {
    static_assert(sizeof(To) == sizeof(From));
    To dest;
    std::memcpy(&dest, &source, sizeof(dest));
    return dest;
}

inline float bf16_value(uint16_t bits) {
    return copy_bits<float>(uint32_t(bits) << 16);
}

inline double bf16_abs_error(float actual, uint16_t expected_bits) {
    const float expected = bf16_value(expected_bits);
    if (!std::isfinite(actual) || !std::isfinite(expected))
        return std::numeric_limits<double>::quiet_NaN();
    return std::abs(double(actual) - double(expected));
}

template <typename T, int K>
struct Tile {
    // A is M x K row-major; B is K x N column-major.
    std::array<std::array<T, K>, rows> a{};
    std::array<std::array<T, K>, columns> b{};
};

template <typename Out, typename T, int K, typename Convert>
std::array<Out, rows * columns> reference(const Tile<T, K>& tile, Convert value) {
    std::array<Out, rows * columns> result{};
    for (int m = 0; m < rows; ++m)
        for (int n = 0; n < columns; ++n)
            for (int k = 0; k < K; ++k)
                result[m * columns + n] += value(tile.a[m][k]) * value(tile.b[n][k]);
    return result;
}

template <int K>
auto integer_reference(const Tile<int8_t, K>& tile) {
    // Even 32 copies of (-128)*(-128) fit in signed int32.
    return reference<int32_t>(tile, [](int8_t x) { return int32_t(x); });
}

inline double half_value(uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    const double magnitude = exponent == 31
        ? (fraction ? std::numeric_limits<double>::quiet_NaN()
                    : std::numeric_limits<double>::infinity())
        : std::ldexp(exponent ? 1024 + fraction : fraction, exponent ? exponent - 25 : -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

template <int K>
auto float_reference(const Tile<uint16_t, K>& tile) {
    return reference<double>(tile, half_value);
}

// The oracle never uses these helpers. They translate the logical tile to/from
// the Ampere register layout consumed by the production Turing adapters.
template <typename T, int K>
auto pack(const Tile<T, K>& tile) {
    constexpr int per_word = sizeof(uint32_t) / sizeof(T);
    constexpr int slices = K / (4 * per_word);
    static_assert(K == slices * 4 * per_word);
    std::array<uint32_t, lanes * 3 * slices> words{};
    for (int slice = 0; slice < slices; ++slice) {
        for (int lane = 0; lane < lanes; ++lane) {
            const int group = lane / 4;
            for (int i = 0; i < per_word; ++i) {
                const int k = (slice * 4 + lane % 4) * per_word + i;
                const auto bits = [](T x) -> uint32_t {
                    if constexpr (sizeof(T) == 1) return static_cast<uint8_t>(x);
                    else return static_cast<uint16_t>(x);
                };
                const int shift = i * sizeof(T) * 8;
                words[(2 * slice) * lanes + lane] |= bits(tile.a[group][k]) << shift;
                words[(2 * slice + 1) * lanes + lane] |= bits(tile.a[group + 8][k]) << shift;
                words[(2 * slices + slice) * lanes + lane] |= bits(tile.b[group][k]) << shift;
            }
        }
    }
    return words;
}

constexpr int output_index(int lane, int reg) {
    return (lane / 4 + (reg / 2) * 8) * columns + (lane % 4) * 2 + reg % 2;
}

// The FP16 fixture uses finite normal halves or zero. The absolute term
// handles zeros; scale by sum(|products|) so cancellation cannot make the
// tolerance arbitrarily small. Do not apply this budget to model logits.
inline double fp16_tolerance(const Tile<uint16_t, 16>& tile, int m, int n) {
    double magnitude = 0;
    for (int k = 0; k < 16; ++k)
        magnitude += std::abs(half_value(tile.a[m][k]) * half_value(tile.b[n][k]));
    return 1e-6 + 2e-6 * magnitude;
}

}  // namespace sm75_test
