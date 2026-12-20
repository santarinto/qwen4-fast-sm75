// Only host repackers are called. The source header also defines CUDA kernels.
#include <algorithm>
#include <vector>
#include "ggml_iq_common.cuh"
#include "kernels_iq_sm86.cuh"

// Grids along K are contiguous inside each 16-row tile. The Qwen helper
// has scratch for at most eight 256-element blocks, so never pass K=4096.
extern "C" int repack(int kind, int rows, int cols, const uint8_t *src, uint8_t *dst) {
    if ((kind != 16 && kind != 18 && kind != 22) || rows <= 0 || rows%16 ||
        (cols != 2048 && cols != 4096)) return -1;
    const size_t pitch = (cols/256)*q4iq::ggml_type_size(kind);
    const size_t chunk = pitch/(cols/2048);
    for (int i = 0; i < rows; i += 16) {
        for (size_t off = 0; off < pitch; off += chunk) {
            uint8_t *tile = dst + i*pitch + off*16;
            for (int j = 0; j < 16; ++j)
                memcpy(tile + j*chunk, src + (i+j)*pitch + off, chunk);
            q4iq::repack_moe_matrix_to_stile_host(kind, tile, 16, 2048);
        }
    }
    return 0;
}
