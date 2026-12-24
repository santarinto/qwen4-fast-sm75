// Host-only differential fixture for packed Q4_K dot against the scalar
// dot<12,true> reference, lane by lane.
#include "glm_s24_q4k.cuh"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using q4iq::glm_s24::gpu::q4k_dot;

namespace {

uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void put_u16(unsigned char* p, uint16_t value) {
    std::memcpy(p, &value, sizeof(value));
}

void put_i16(unsigned char* p, int16_t value) {
    std::memcpy(p, &value, sizeof(value));
}

void put_f32(unsigned char* p, float value) {
    std::memcpy(p, &value, sizeof(value));
}

uint16_t finite_half_bits(std::mt19937& rng) {
    // Exponent 0..30 excludes Inf/NaN; include negative/subnormal values.
    uint32_t bits = rng();
    return static_cast<uint16_t>(((bits >> 16) & 0x83ffu) |
                                 (((bits >> 5) % 31u) << 10));
}

float finite_float(std::mt19937& rng, int trial) {
    static const float edge[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.125f, 3.25f, -7.5f,
        std::numeric_limits<float>::denorm_min(),
        -std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::min(),
        -std::numeric_limits<float>::min(),
    };
    if (trial < int(sizeof(edge) / sizeof(edge[0]))) return edge[trial];
    const int exponent = int(rng() % 31u) - 15;
    const float mantissa = 1.0f + float(rng() & 0xffffu) / 65536.0f;
    const float sign = (rng() & 1u) ? -1.0f : 1.0f;
    return sign * std::ldexp(mantissa, exponent);
}

void make_q4k_block(unsigned char* p, std::mt19937& rng, int mode, int trial) {
    assert(p);
    if (mode == 0) {
        const uint16_t d = finite_half_bits(rng);
        const uint16_t dmin = finite_half_bits(rng);
        put_u16(p + 0, d);
        put_u16(p + 2, dmin);
        for (int i = 4; i < 144; ++i)
            p[i] = static_cast<unsigned char>(rng() & 0xffu);
        return;
    }
    // Edge nibble and packed scale/min patterns.
    const uint16_t d_edges[] = {0x0000, 0x8000, 0x0001, 0x03ff,
                                0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff};
    const uint16_t dm_edges[] = {0x0000, 0x8000, 0x0001, 0x0400,
                                 0x3c00, 0xbc00, 0x7bff, 0xfbff};
    put_u16(p + 0, d_edges[trial % 9]);
    put_u16(p + 2, dm_edges[trial % 8]);
    static const unsigned char scales[8][12] = {
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
        {0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f},
        {0xc0, 0x80, 0x40, 0x00, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x0f, 0x0f, 0x0f},
        {0x00, 0x00, 0x00, 0x00, 0xc0, 0xc0, 0xc0, 0xc0, 0xff, 0xff, 0xff, 0xff},
        {0x7f, 0xbf, 0x3f, 0xff, 0x40, 0x80, 0xc0, 0x00, 0xf0, 0x0f, 0x55, 0xaa},
        {0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55},
        {0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa},
    };
    std::memcpy(p + 4, scales[trial % 8], 12);
    const unsigned char nibbles[] = {0x00, 0xff, 0x55, 0xaa,
                                     0x0f, 0xf0, 0x7f, 0x80};
    const unsigned char edge = nibbles[(trial / 8) % 8];
    for (int i = 16; i < 144; ++i)
        p[i] = edge;
}

void make_q8k_block(unsigned char* p, std::mt19937& rng, int mode, int trial) {
    assert(p);
    const float d = finite_float(rng, mode == 0 ? 100 : trial);
    put_f32(p, d);
    if (mode == 0) {
        for (int i = 4; i < 292; ++i)
            p[i] = static_cast<unsigned char>(rng() & 0xffu);
    } else {
        static const unsigned char patterns[6] = {0x00, 0xff, 0x80, 0x7f,
                                                  0x55, 0xaa};
        const unsigned char pat = patterns[trial % 6];
        for (int i = 4; i < 260; ++i) {
            if (trial % 6 < 2) p[i] = pat;
            else if (trial % 6 == 2) p[i] = (i & 1) ? 0x7f : 0x80;
            else if (trial % 6 == 3) p[i] = (i & 1) ? 0x80 : 0x7f;
            else if (trial % 6 == 4)
                p[i] = static_cast<unsigned char>((i * 37 + 11) & 0xff);
            else p[i] = static_cast<unsigned char>(rng() & 0xffu);
        }
    }
    // Valid Q8_K block sums: each int16 is the sum of 16 int8 activations.
    const auto* values = reinterpret_cast<const int8_t*>(p + 4);
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int j = 0; j < 16; ++j)
            sum += int(values[16 * g + j]);
        put_i16(p + 260 + 2 * g, static_cast<int16_t>(sum));
    }
}

void check_blocks(const std::vector<unsigned char>& w,
                  const std::vector<unsigned char>& x, int blocks,
                  float init_acc, float init_bias, long long& checks) {
    assert(w.size() == size_t(blocks) * 144);
    assert(x.size() == size_t(blocks) * 292);
    for (int lane = 0; lane < 8; ++lane) {
        float ref_acc = init_acc;
        float ref_bias = init_bias;
        dot<12, true>(w.data(), x.data(), 0, blocks * 144, blocks, lane,
                      ref_acc, ref_bias);
        float acc = init_acc;
        float bias = init_bias;
        q4k_dot(w.data(), x.data(), blocks, lane, acc, bias);
        if (float_bits(acc) != float_bits(ref_acc) ||
            float_bits(bias) != float_bits(ref_bias) ||
            float_bits(acc + bias) != float_bits(ref_acc + ref_bias)) {
            std::fprintf(stderr,
                         "FAIL blocks=%d lane=%d acc=%08x/%08x bias=%08x/%08x "
                         "acc+bias=%08x/%08x\n",
                         blocks, lane,
                         float_bits(acc), float_bits(ref_acc),
                         float_bits(bias), float_bits(ref_bias),
                         float_bits(acc + bias), float_bits(ref_acc + ref_bias));
            std::abort();
        }
        ++checks;
    }
}

void run_blocks(int blocks, long long& checks) {
    std::mt19937 rng(0x117u + unsigned(blocks));
    for (int trial = 0; trial < 96; ++trial) {
        std::vector<unsigned char> w(size_t(blocks) * 144);
        std::vector<unsigned char> x(size_t(blocks) * 292);
        for (int b = 0; b < blocks; ++b) {
            const int mode = (trial < 24) ? 1 : 0;
            make_q4k_block(w.data() + size_t(b) * 144, rng, mode,
                           trial + b * 17);
            make_q8k_block(x.data() + size_t(b) * 292, rng, mode,
                           trial + b * 13);
        }
        check_blocks(w, x, blocks, 0.0f, 0.0f, checks);
    }
    // Exercise non-zero initial accumulators once per size.
    {
        std::vector<unsigned char> w(size_t(blocks) * 144);
        std::vector<unsigned char> x(size_t(blocks) * 292);
        make_q4k_block(w.data(), rng, 0, 0);
        make_q8k_block(x.data(), rng, 0, 0);
        for (int b = 1; b < blocks; ++b) {
            make_q4k_block(w.data() + size_t(b) * 144, rng, 0, b);
            make_q8k_block(x.data() + size_t(b) * 292, rng, 0, b);
        }
        check_blocks(w, x, blocks, 0.25f, -0.5f, checks);
    }
}

} // namespace

int main() {
    long long checks = 0;
    for (int blocks : {6, 8, 16, 32, 64})
        run_blocks(blocks, checks);
    std::printf("q4k_dot PASS blocks=6,8,16,32,64 checks=%lld\n", checks);
    return 0;
}
