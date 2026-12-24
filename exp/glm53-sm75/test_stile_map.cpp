// CPU-only tests for csrc/glm_s24_stile.cuh:
//  - byte permutation is a full bijection for types 16, 22, 18
//  - permutation matches every pp105 fixture raw/tile pair
//  - raw/tile views agree with csrc/glm_s24_iq.cuh's iq_code addressing
#include "glm_s24_stile.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// iq.cuh expects these host definitions before inclusion; tables_host.hpp
// supplies the host codebooks and the plain host build ignores __device__.
using Byte = unsigned char;
#define HD inline
inline float fp16(const Byte*) { return 0.0f; }
#define __device__
#include "glm_s24_iq.cuh"
#undef __device__
#undef HD

namespace {

namespace fs = std::filesystem;
using q4iq::glm_s24::stile_bytes;
using q4iq::glm_s24::stile_offset;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

std::vector<unsigned char> read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) fail("cannot open " + path.string());
    input.seekg(0, std::ios::end);
    const std::streamoff length = input.tellg();
    if (length < 0) fail("cannot size " + path.string());
    input.seekg(0, std::ios::beg);
    std::vector<unsigned char> data(static_cast<std::size_t>(length));
    if (!data.empty() &&
        !input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())))
        fail("cannot read " + path.string());
    return data;
}

template<int T>
void test_bijection() {
    const std::size_t total = stile_bytes<T>();
    std::vector<unsigned char> seen(total, 0);
    for (std::size_t raw = 0; raw < total; ++raw) {
        const std::size_t tile = stile_offset<T>(raw);
        if (tile >= total) fail("type " + std::to_string(T) + " offset out of range");
        if (seen[tile]) fail("type " + std::to_string(T) + " duplicate STile offset");
        seen[tile] = 1;
    }
    for (std::size_t i = 0; i < total; ++i)
        if (!seen[i]) fail("type " + std::to_string(T) + " missing STile byte");
    std::printf("BIJECTION type=%d bytes=%zu PASS\n", T, total);
}

template<int T>
std::vector<unsigned char> pack_cpu(const unsigned char* raw) {
    const std::size_t total = stile_bytes<T>();
    std::vector<unsigned char> dst(total);
    for (std::size_t i = 0; i < total; ++i)
        dst[stile_offset<T>(i)] = raw[i];
    return dst;
}

template<int T>
void check_iq_code() {
    using M = q4iq::glm_s24::StileMatrix<T>;
    const std::size_t total = stile_bytes<T>();
    std::vector<Byte> raw(total, 0), tile(total, 0);
    // Populate two row bands, block 0, with deterministic nonconstant bytes.
    for (std::size_t row = 0; row < 32; ++row)
        for (std::size_t b = 0; b < M::block_bytes; ++b)
            raw[row * M::row_bytes + b] = Byte((row * 131 + b * 17 + 3) & 0xff);
    for (std::size_t i = 0; i < total; ++i)
        tile[stile_offset<T>(i)] = raw[i];
    const int pitch = static_cast<int>(M::row_bytes);
    for (int row = 0; row < 32; ++row) {
        for (int i = 0; i < 256; ++i) {
            const int g = iq_code<T, true>(raw.data(), pitch, row, i);
            const int s = iq_code<T, false>(tile.data(), pitch, row, i);
            if (g != s)
                fail("type " + std::to_string(T) + " iq_code mismatch row " +
                     std::to_string(row) + " i " + std::to_string(i));
        }
    }
    std::printf("IQ_CODE type=%d rows=32 cols=256 PASS\n", T);
}

template<int T>
std::size_t check_projection(const std::vector<unsigned char>& raw,
                             const std::vector<unsigned char>& tile,
                             std::size_t offset, unsigned layer, unsigned expert,
                             const char* name) {
    const std::size_t size = stile_bytes<T>();
    const std::vector<unsigned char> packed = pack_cpu<T>(raw.data() + offset);
    if (std::memcmp(packed.data(), tile.data() + offset, size) != 0) {
        for (std::size_t i = 0; i < size; ++i) {
            if (packed[i] != tile[offset + i])
                fail("fixture mismatch layer " + std::to_string(layer) + " expert " +
                     std::to_string(expert) + " " + name + " byte " + std::to_string(i));
        }
    }
    return size;
}

void test_fixtures(const fs::path& directory) {
    if (!fs::is_directory(directory)) fail("fixture directory not found: " + directory.string());
    std::vector<std::pair<unsigned, fs::path>> raws;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".raw") continue;
        const std::string stem = entry.path().stem().string();
        if (stem.empty()) continue;
        char* end = nullptr;
        const unsigned long layer = std::strtoul(stem.c_str(), &end, 10);
        if (!end || *end != '\0') continue;
        raws.emplace_back(static_cast<unsigned>(layer), entry.path());
    }
    std::sort(raws.begin(), raws.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    if (raws.empty()) fail("no .raw fixtures found in " + directory.string());

    const std::size_t gate_bytes = stile_bytes<16>();
    std::size_t layer_count = 0;
    std::size_t matrix_count = 0;
    std::size_t byte_count = 0;
    for (const auto& [layer, raw_path] : raws) {
        fs::path tile_path = raw_path;
        tile_path.replace_extension(".tile");
        const auto raw = read_file(raw_path);
        const auto tile = read_file(tile_path);
        const unsigned down_type = (layer < 7 || layer >= 41) ? 18 : 22;
        const std::size_t down_bytes = down_type == 22 ? stile_bytes<22>() : stile_bytes<18>();
        const std::size_t expert_bytes = 2 * gate_bytes + down_bytes;
        const std::size_t expected = 8 * expert_bytes;
        if (raw.size() != expected || tile.size() != expected)
            fail("fixture layer " + std::to_string(layer) + " size mismatch");
        for (unsigned expert = 0; expert < 8; ++expert) {
            const std::size_t base = expert * expert_bytes;
            byte_count += check_projection<16>(raw, tile, base, layer, expert, "gate");
            byte_count += check_projection<16>(raw, tile, base + gate_bytes, layer, expert, "up");
            if (down_type == 22)
                byte_count += check_projection<22>(raw, tile, base + 2 * gate_bytes,
                                                   layer, expert, "down");
            else
                byte_count += check_projection<18>(raw, tile, base + 2 * gate_bytes,
                                                   layer, expert, "down");
            matrix_count += 3;
        }
        ++layer_count;
        std::printf("FIXTURE layer=%u experts=8 down_type=%u bytes=%zu PASS\n",
                    layer, down_type, expected);
    }
    std::printf("FIXTURE_ALL layers=%zu matrices=%zu bytes=%zu PASS\n",
                layer_count, matrix_count, byte_count);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <pp105-fixtures-dir>\n", argv[0]);
        return 2;
    }
    try {
        test_bijection<16>();
        test_bijection<22>();
        test_bijection<18>();
        check_iq_code<16>();
        check_iq_code<22>();
        check_iq_code<18>();
        test_fixtures(argv[1]);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    return 0;
}
