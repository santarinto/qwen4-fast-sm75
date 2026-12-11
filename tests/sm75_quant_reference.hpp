#pragma once

#include "sm75_tile_reference.hpp"
#ifndef __CUDACC__
namespace q4iq { constexpr int NGRID_IQ1S = 2048; }
#endif
#include "../csrc/ggml_iq_tables_host.hpp"

namespace sm75_test {

// Decode the wire format in logical K order, independent of warp and repack layout.
inline double iq3s_value(const uint8_t* block, int k) {
    const int group = k / 32;
    const int code = block[2 + k / 4] + 256 * ((block[66 + group] >> (k / 4 % 8)) & 1);
    const int magnitude = (q4iq::h_iq3s_grid[code] >> (8 * (k % 4))) & 255;
    const int sign = (block[74 + k / 8] >> (k % 8)) & 1 ? -1 : 1;
    const int scale = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
    return half_value(block[0] + 256 * block[1]) * (2 * scale + 1) * sign * magnitude;
}

inline double q4_value(const uint8_t* block, int k, bool nonlinear) {
    constexpr int codebook[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const int code = (block[2 + k % 16] >> (4 * (k / 16))) & 15;
    return half_value(block[0] + 256 * block[1]) * (nonlinear ? codebook[code] : code - 8);
}

template<class Weight, class Activation>
double quant_dot(int k, Weight w, Activation x) {
    double result = 0;
    for (int i = 0; i < k; ++i) result += w(i) * x(i);
    return result;
}

}  // namespace sm75_test
