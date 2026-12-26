// CPU-only differential test for packed_iq_dot against scalar iq_code sums.
#include "glm_s24_dp4a.cuh"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using q4iq::glm_s24::gpu::packed_iq_dot;

namespace {

template<int T>
constexpr int block_bytes() {
    return T == 16 ? 66 : T == 22 ? 82 : 98;
}

template<int T>
int scalar_dot(const unsigned char* tile, const unsigned char* q, int r, int lane) {
    int sum = 0;
    for (int g = 0; g < 8; ++g) {
        for (int j = 4 * lane; j < 4 * lane + 4; ++j) {
            const int w = iq_code<T, false>(tile, block_bytes<T>(), r, 32 * g + j);
            sum += w * int(int8_t(q[4 + 32 * g + j]));
        }
    }
    return sum;
}

template<int T>
void check_all(const std::vector<unsigned char>& tile,
               const std::vector<unsigned char>& q, long long& checks) {
    assert(tile.size() == size_t(16 * block_bytes<T>()));
    assert(q.size() == 292);
    for (int r = 0; r < 16; ++r) {
        for (int lane = 0; lane < 8; ++lane) {
            const int expected = scalar_dot<T>(tile.data(), q.data(), r, lane);
            const int actual = packed_iq_dot<T>(tile.data(), q.data(), r, lane);
            if (actual != expected) {
                std::fprintf(stderr,
                             "FAIL T=%d r=%d lane=%d expected=%d actual=%d\n",
                             T, r, lane, expected, actual);
                assert(false);
            }
            ++checks;
        }
    }
}

template<int T>
void run_type(long long& checks) {
    constexpr int bb = block_bytes<T>();
    constexpr int tile_bytes = 16 * bb;
    std::mt19937 rng(0x51a7u + T);

    // Constructed extreme tile patterns: zero, all-ones, high sign/scale
    // words, alternating sign/code bytes, and byte ramps.
    for (int pattern = 0; pattern < 8; ++pattern) {
        std::vector<unsigned char> tile(tile_bytes, 0);
        for (int i = 0; i < tile_bytes; ++i) {
            switch (pattern) {
                case 0: tile[i] = 0x00; break;
                case 1: tile[i] = 0xFF; break;
                case 2: tile[i] = 0x7F; break;
                case 3: tile[i] = 0x80; break;
                case 4: tile[i] = (i & 1) ? 0xAA : 0x55; break;
                case 5: tile[i] = static_cast<unsigned char>(i); break;
                case 6: tile[i] = static_cast<unsigned char>(0xFF - i); break;
                case 7: tile[i] = static_cast<unsigned char>((i * 73 + 19) & 0xFF); break;
            }
        }
        if (pattern == 2 || pattern == 3) {
            // Force every IQ sign field to all-negative / all-positive while
            // keeping scales/codes separately at extremes.
            if constexpr (T == 16 || T == 18) {
                for (int r = 0; r < 16; ++r)
                    for (int g = 0; g < 8; ++g) {
                        const int field = 16 * g + r;
                        const uint32_t aux = pattern == 2 ? 0xFFFFFFFFu : 0x00000000u;
                        std::memcpy(tile.data() + 32 + 4 * field, &aux, 4);
                    }
            } else {
                for (int r = 0; r < 16; ++r)
                    for (int g = 0; g < 8; ++g) {
                        const int field = 16 * g + r;
                        std::memset(tile.data() + 288 + 4 * field,
                                    pattern == 2 ? 0xFF : 0x00, 4);
                    }
            }
        }
        for (int qp = 0; qp < 5; ++qp) {
            std::vector<unsigned char> q(292, 0);
            for (int i = 0; i < 292; ++i) {
                switch (qp) {
                    case 0: q[i] = 0x00; break;
                    case 1: q[i] = 0xFF; break;
                    case 2: q[i] = (i & 1) ? 0x7F : 0x80; break;
                    case 3: q[i] = static_cast<unsigned char>((i * 37 + 11) & 0xFF); break;
                    case 4: q[i] = (i & 2) ? 0x80 : 0x7F; break;
                }
            }
            check_all<T>(tile, q, checks);
        }
    }

    // Random tiles and Q8_K bytes, including extreme int8 pairs.
    for (int trial = 0; trial < 96; ++trial) {
        std::vector<unsigned char> tile(tile_bytes);
        std::vector<unsigned char> q(292);
        for (auto& b : tile) b = static_cast<unsigned char>(rng() & 0xFFu);
        for (auto& b : q) b = static_cast<unsigned char>(rng() & 0xFFu);
        if (trial < 16) {
            for (int i = 0; i < 292; ++i)
                q[i] = (i & 1) ? 0x7F : 0x80;
        }
        check_all<T>(tile, q, checks);
    }
}

} // namespace

int main() {
    long long checks = 0;
    run_type<16>(checks);
    run_type<22>(checks);
    run_type<18>(checks);
    std::printf("packed_iq_dot PASS T=16,22,18 checks=%lld\n", checks);
    return 0;
}
