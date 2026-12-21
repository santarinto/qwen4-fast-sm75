#pragma once
#include "ggml_iq_tables.cuh"
#include "ggml_iq_tables_host.hpp"

// STile and native GGUF have the same codes, in different byte positions.
template<int T, bool GGUF=false> HD int iq_code(const Byte *w, int pitch, int row, int i) {
    constexpr int size = T == 16 ? 66 : T == 18 ? 98 : 82;
    const Byte *tile = GGUF ? w + row*pitch + (i/256)*size
                            : w + (row/16)*16*pitch + (i/256)*16*size;
    const int r = row%16, g = i/32%8, part = i/8%4;
    const int field = g*16 + r;
    int signs, magnitude;
    int scale;
#ifdef __CUDA_ARCH__
    const auto *sign_table = q4iq::ksigns_iq2xs;
    const auto *grid2 = q4iq::iq2xxs_grid;
    const auto *grid3 = q4iq::iq3xxs_grid;
    const auto *grid_s = q4iq::iq2s_grid;
#else
    const auto *sign_table = q4iq::h_ksigns_iq2xs;
    const auto *grid2 = q4iq::h_iq2xxs_grid;
    const auto *grid3 = q4iq::h_iq3xxs_grid;
    const auto *grid_s = q4iq::h_iq2s_grid;
#endif
    if constexpr (T == 22) {
        // IQ2_S: d, low codes[32], signs[32], high bits[8], scales[8].
        scale = 1 + 2*((tile[GGUF ? 74+g : 32+field] >> (part/2*4)) & 15);
        signs = tile[(GGUF ? 34+4*g : 288+4*field)+part];
        int code = tile[(GGUF ? 2+4*g : 800+4*field)+part]
                 + 256*((tile[GGUF ? 66+g : 160+field] >> (2*part)) & 3);
        magnitude = (grid_s[code] >> (8*(i%8))) & 255;
    } else {
        // IQ2_XXS interleaves four codes and one aux word. IQ3_XXS stores aux last.
        const auto *a = tile + (GGUF ? (T == 16 ? 6+8*g : 66+4*g) : 32+field*4);
        uint32_t aux = a[0] | (a[1]<<8) | (a[2]<<16) | (uint32_t(a[3])<<24);
        signs = sign_table[(aux >> (7*part)) & 127];
        scale = 1 + 2*(aux >> 28);
        if constexpr (T == 16) {
            int code = tile[(GGUF ? 2+8*g : 544+4*field)+part];
            magnitude = (grid2[code] >> (8*(i%8))) & 255;
        } else {
            int c = i/4%8;
            int lane = (r%8)*4 + c%4;
            int code = tile[GGUF ? 2+8*g+c : 544 + 128*g + 4*lane + 2*(r/8) + c/4];
            magnitude = (grid3[code] >> (8*(i%4))) & 255;
        }
    }
    return scale*((signs >> (i%8)) & 1 ? -magnitude : magnitude);
}

template<int T> HD float iq_weight(const Byte *w, int pitch, int row, int i) {
    constexpr int size = T == 16 ? 66 : T == 18 ? 98 : 82;
    const Byte *tile = w + (row/16)*16*pitch + (i/256)*16*size;
    return fp16(tile+2*(row%16))*(T == 18 ? 0.25f : 0.125f)*iq_code<T>(w,pitch,row,i);
}
