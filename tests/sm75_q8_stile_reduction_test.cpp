// Host model of the raw Q8_0 shuffle reductions and the TP2 stile helper tree.
// This checks floating-point association only; it does not emulate MMA fragments.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

float add_rn(float a, float b) {
    volatile float c = a + b;
    return c;
}

uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

uint32_t rng_state = 0x75a8u;

uint32_t next_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

float random_term() {
    const uint32_t r = next_u32();
    if ((r & 31u) == 0) return 0.0f;
    if ((r & 31u) == 1) return -0.0f;
    const uint32_t sign = (r & 0x80000000u);
    const uint32_t exponent = 97u + ((r >> 8) % 61u); // 2^-30 .. 2^30
    const uint32_t mantissa = next_u32() & 0x7fffffu;
    const uint32_t u = sign | (exponent << 23) | mantissa;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

float raw_gu(const std::array<std::array<float, 8>, 8>& t) {
    std::array<float, 32> lane{};
    for (int l = 0; l < 32; ++l) {
        const int sb0 = l >> 3, sub8 = l & 7;
        float acc = 0.0f;
        acc = add_rn(acc, t[sb0][sub8]);
        acc = add_rn(acc, t[sb0 + 4][sub8]);
        lane[l] = acc;
    }
    for (int off = 16; off > 0; off >>= 1) {
        const auto old = lane;
        for (int l = 0; l < 32; ++l) lane[l] = add_rn(old[l], old[l ^ off]);
    }
    return lane[0]; // The raw GU epilogue consumes lane zero only.
}

float stile_gu(const std::array<std::array<float, 8>, 8>& t) {
    float p[4][8]{};
    for (int sub8 = 0; sub8 < 8; ++sub8) {
        for (int sb0 = 0; sb0 < 4; ++sb0) {
            p[sb0][sub8] = add_rn(0.0f, t[sb0][sub8]);
            p[sb0][sub8] = add_rn(p[sb0][sub8], t[sb0 + 4][sub8]);
        }
    }
    float b[8]{};
    for (int sub8 = 0; sub8 < 8; ++sub8) {
        const float lo = add_rn(p[0][sub8], p[2][sub8]);
        const float hi = add_rn(p[1][sub8], p[3][sub8]);
        b[sub8] = add_rn(lo, hi);
    }
    float r[4]{};
    for (int j = 0; j < 4; ++j) r[j] = add_rn(b[j], b[j + 4]);
    const float lo = add_rn(r[0], r[2]);
    const float hi = add_rn(r[1], r[3]);
    return add_rn(lo, hi);
}

float generic_gu(const std::array<std::array<float, 8>, 8>& t) {
    // Negative control: the generic stile mapping accumulates four kbx values
    // in each K half, then adds the two halves. It is not bit-associated with
    // the raw 32-lane butterfly for general finite inputs.
    float halves[2] = {};
    for (int kbx = 0; kbx < 8; ++kbx)
        for (int sub8 = 0; sub8 < 8; ++sub8)
            halves[kbx >> 2] = add_rn(halves[kbx >> 2], t[kbx][sub8]);
    return add_rn(halves[0], halves[1]);
}

float raw_dn(const std::array<std::array<float, 8>, 2>& t) {
    std::array<float, 16> lane{};
    for (int l = 0; l < 16; ++l) {
        float acc = 0.0f;
        acc = add_rn(acc, t[l >> 3][l & 7]);
        lane[l] = acc;
    }
    for (int off = 8; off > 0; off >>= 1) {
        const auto old = lane;
        for (int l = 0; l < 16; ++l) lane[l] = add_rn(old[l], old[l ^ off]);
    }
    return lane[0]; // Each raw 16-lane row group consumes its local lane zero.
}

float stile_dn(const std::array<std::array<float, 8>, 2>& t) {
    float b[8]{};
    for (int sub8 = 0; sub8 < 8; ++sub8) {
        const float p0 = add_rn(0.0f, t[0][sub8]);
        const float p1 = add_rn(0.0f, t[1][sub8]);
        b[sub8] = add_rn(p0, p1);
    }
    float r[4]{};
    for (int j = 0; j < 4; ++j) r[j] = add_rn(b[j], b[j + 4]);
    const float lo = add_rn(r[0], r[2]);
    const float hi = add_rn(r[1], r[3]);
    return add_rn(lo, hi);
}

float generic_dn(const std::array<std::array<float, 8>, 2>& t) {
    float acc = 0.0f;
    for (int kbx = 0; kbx < 2; ++kbx)
        for (int sub8 = 0; sub8 < 8; ++sub8)
            acc = add_rn(acc, t[kbx][sub8]);
    return acc;
}

bool check(const char* kind, int iteration, float raw, float stile) {
    if (bits(raw) == bits(stile)) return true;
    std::fprintf(stderr, "FAIL %s iteration=%d raw=%08x stile=%08x (%.9g vs %.9g)\n",
                 kind, iteration, bits(raw), bits(stile), raw, stile);
    return false;
}

} // namespace

int main() {
    std::array<std::array<float, 8>, 8> gu{};
    std::array<std::array<float, 8>, 2> dn{};

    // Directed zero/signed-zero and single-term cases exercise every position.
    for (int pos = -1; pos < 64; ++pos) {
        for (auto& row : gu) row.fill(0.0f);
        for (auto& row : dn) row.fill(0.0f);
        if (pos >= 0) {
            gu[pos / 8][pos % 8] = (pos & 1) ? -3.25f : 7.5f;
            dn[pos % 2][(pos / 2) % 8] = (pos & 1) ? -0.0f : 11.0f;
        }
        if (!check("GU directed", pos, raw_gu(gu), stile_gu(gu)) ||
            !check("DN directed", pos, raw_dn(dn), stile_dn(dn))) return 1;
    }

    int gu_sensitive = 0, dn_sensitive = 0;
    for (int iteration = 0; iteration < 100000; ++iteration) {
        for (auto& row : gu) for (float& x : row) x = random_term();
        for (auto& row : dn) for (float& x : row) x = random_term();
        const float raw_g = raw_gu(gu), stile_g = stile_gu(gu);
        const float raw_d = raw_dn(dn), stile_d = stile_dn(dn);
        if (!check("GU random", iteration, raw_g, stile_g) ||
            !check("DN random", iteration, raw_d, stile_d)) return 1;
        gu_sensitive += bits(raw_g) != bits(generic_gu(gu));
        dn_sensitive += bits(raw_d) != bits(generic_dn(dn));
    }
    if (gu_sensitive == 0 || dn_sensitive == 0) {
        std::fprintf(stderr, "FAIL negative control is insensitive (GU=%d DN=%d)\n",
                     gu_sensitive, dn_sensitive);
        return 1;
    }
    std::printf("PASS: Q8_0 raw/stile reduction association (directed + 100000 random cases; "
                "sequential-K negative control differs in GU=%d DN=%d cases)\n",
                gu_sensitive, dn_sensitive);
    return 0;
}
