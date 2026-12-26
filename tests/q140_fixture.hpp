#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Q140Case {
    int pos = 0, layer = 0, down_type = 0;
    std::array<float, 4096> x{};
    std::array<float, 288> prob{};
    std::array<float, 288> bias{};
    std::array<float, 8> weights{};
    std::array<int, 8> ids{};
};

template<typename T>
inline void q140_read_vec(std::ifstream& in, T* p, size_t n, const char* what) {
    in.read(reinterpret_cast<char*>(p), std::streamsize(n * sizeof(T)));
    if (!in) throw std::runtime_error(std::string("fixture read failed: ") + what);
}

inline std::vector<Q140Case> load_q140_fixture(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open fixture");
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "Q140FIX1", 8) != 0)
        throw std::runtime_error("bad fixture magic");
    uint32_t ncases = 0, reserved = 0;
    q140_read_vec(in, &ncases, 1, "ncases");
    q140_read_vec(in, &reserved, 1, "reserved");
    if (ncases == 0) throw std::runtime_error("empty fixture");
    std::vector<Q140Case> cases(ncases);
    for (uint32_t c = 0; c < ncases; ++c) {
        int hdr[4];
        q140_read_vec(in, hdr, 4, "case header");
        cases[c].pos = hdr[0];
        cases[c].layer = hdr[1];
        cases[c].down_type = hdr[2];
        q140_read_vec(in, cases[c].x.data(), 4096, "x");
        q140_read_vec(in, cases[c].prob.data(), 288, "prob");
        q140_read_vec(in, cases[c].bias.data(), 288, "bias");
        q140_read_vec(in, cases[c].weights.data(), 8, "weights");
        q140_read_vec(in, cases[c].ids.data(), 8, "ids");
    }
    return cases;
}
