#include "sm75_tile_reference.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>

using namespace sm75_test;

int main() {
    Tile<int8_t, 32> integer{};
    integer.a[11][3] = -128;
    integer.a[11][27] = 127;
    integer.b[6][3] = -1;
    integer.b[6][27] = -2;
    const auto dots = integer_reference(integer);
    assert(dots[11 * columns + 6] == -126);
    assert(std::count(dots.begin(), dots.end(), 0) == rows * columns - 1);
    for (auto& row : integer.a) row.fill(-128);
    for (auto& col : integer.b) col.fill(-128);
    for (auto dot : integer_reference(integer)) assert(dot == 524288);

    Tile<uint16_t, 16> half{};
    half.a[9][0] = 0x3800;   // +0.5
    half.b[7][0] = 0x4000;   // +2
    half.a[9][15] = 0xc000;  // -2
    half.b[7][15] = 0x3a00;  // +0.75
    const auto floats = float_reference(half);
    assert(floats[9 * columns + 7] == -0.5);
    assert(std::count(floats.begin(), floats.end(), 0.0) == rows * columns - 1);
    assert(half_value(1) == std::ldexp(1.0, -24));
    assert(half_value(0x7bff) == 65504.0);
    assert(std::signbit(half_value(0x8000)));
    assert(std::isinf(half_value(0x7c00)));
    assert(std::isnan(half_value(0x7e00)));

    // A bad packed conversion of 1.0 to +0.0 must report an error of 1.0.
    assert(bf16_abs_error(0.0f, 0x3f80) == 1.0);
    // The scalar path decodes the stored BF16 bits before measuring error.
    assert(bf16_abs_error(bf16_value(0xbf80), 0x3f80) == 2.0);
    assert(std::isfinite(bf16_abs_error(bf16_value(0xff7f), 0x7f7f)));
    assert(bf16_abs_error(-0.0f, 0x0000) == 0.0);
    assert(!std::isfinite(bf16_abs_error(bf16_value(0x7fc0), 0x3f80)));
    assert(!std::isfinite(bf16_abs_error(1.0f, 0x7f80)));

    // Spot-check signed byte order and high-row/high-K register placement.
    integer = {};
    integer.a[9][20] = -128;
    integer.a[9][21] = 127;
    integer.a[9][22] = -1;
    integer.a[9][23] = 42;
    integer.b[1][23] = -2;
    auto words = pack(integer);
    assert(words[3 * lanes + 5] == 0x2aff7f80);
    assert(words[5 * lanes + 5] == 0xfe000000);
    assert(pack(half)[5 * lanes + 31] == 0x3a000000);

    std::array<int, rows * columns> seen{};
    for (int lane = 0; lane < lanes; ++lane)
        for (int reg = 0; reg < 4; ++reg)
            ++seen.at(output_index(lane, reg));
    assert(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }));
    assert(output_index(29, 2) == 15 * columns + 2);
    std::puts("sm_75 CPU tile reference tests passed");
}
