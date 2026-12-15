#pragma once
// Q4SM-41 synthetic PLE fixture + independent host oracle (CPU only).
//
// The oracle decodes rows with plain scalar code and never calls the
// production device helpers, so a GPU/CPU-built kernel can be checked
// against it bit-for-bit. The fixture follows CODEX-RESEARCH.md section 6:
// R1 multipliers, vsz[h] = 257+2h, off[h] = h*(256+h) (4352 rows),
// z = SHAKE256("Q4SM-41" || LE32(r), 128 B), D-word scales/patterns.
// Production code always requires the full 160003584-row shape; the mini
// table exists only in this test generator/validator parameters.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../csrc/model_format_iq.hpp"

namespace ple_test {

using namespace q4iq;

template <typename To, typename From>
inline To copy_bits(From source) {
    static_assert(sizeof(To) == sizeof(From));
    To dest;
    std::memcpy(&dest, &source, sizeof(dest));
    return dest;
}

inline uint16_t rd16le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline void wr16le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

// Exact half -> float via double (every half value is exactly representable
// in float, so the final cast is exact, subnormals included).
inline float half_to_float(uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    const double magnitude = exponent == 31
        ? (fraction ? std::nan("") : std::ldexp(1.0, 128))
        : std::ldexp(exponent ? 1024 + fraction : fraction, exponent ? exponent - 25 : -24);
    return static_cast<float>(bits & 0x8000 ? -magnitude : magnitude);
}

// IEEE RN-even float32 -> BF16 bits (same formula as
// tools/pack_gguf_iq.py f32_to_bf16_bytes, NaN canonicalised likewise).
inline uint16_t float_to_bf16_rn(float x) {
    const uint32_t u = copy_bits<uint32_t>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>(((u >> 16) | 0x40u) & 0xffffu);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline uint16_t bf16_value_bits(uint16_t bits) { return bits; }

// IQ4_NL codebook (csrc/ggml_iq_tables.cuh kvalues_iq4nl).
constexpr int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Decode one 128-wide PLE row to BF16 bits. `row` points at the raw stored
// bytes for the type (72/136/256/256 bytes).
inline void decode_row(const uint8_t* row, uint32_t ggml_type, uint16_t out_bf16[128]) {
    switch (ggml_type) {
        case GGML_TYPE_IQ4_NL:
            for (int g = 0; g < 4; ++g) {
                const uint8_t* blk = row + g * 18;
                const float scale = half_to_float(rd16le(blk));
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blk[2 + j];
                    out_bf16[g * 32 + j] =
                        float_to_bf16_rn(scale * static_cast<float>(kIq4NlValues[byte & 0x0f]));
                    out_bf16[g * 32 + 16 + j] =
                        float_to_bf16_rn(scale * static_cast<float>(kIq4NlValues[byte >> 4]));
                }
            }
            return;
        case GGML_TYPE_Q8_0:
            for (int g = 0; g < 4; ++g) {
                const uint8_t* blk = row + g * 34;
                const float scale = half_to_float(rd16le(blk));
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = copy_bits<int8_t>(blk[2 + j]);
                    out_bf16[g * 32 + j] = float_to_bf16_rn(scale * static_cast<float>(q));
                }
            }
            return;
        case GGML_TYPE_BF16:
            for (int i = 0; i < 128; ++i) out_bf16[i] = rd16le(row + 2 * i);
            return;
        case GGML_TYPE_F16:
            for (int i = 0; i < 128; ++i)
                out_bf16[i] = float_to_bf16_rn(half_to_float(rd16le(row + 2 * i)));
            return;
        default:
            for (int i = 0; i < 128; ++i) out_bf16[i] = 0;
            return;
    }
}

// Linear-path row hash (spec formula shared with the kernels by design;
// the oracle independence is in the decode above). Tree indices are
// exercised by Gate A on real runs, not by this fixture.
inline int64_t ple_row_ref(int b, int h, const int64_t* ids, const int64_t* prev,
                           const int64_t* mult, const int64_t* offs, const int64_t* vsz) {
    const int64_t t0 = ids[b];
    const int64_t t1 = (b >= 1) ? ids[b - 1] : prev[1];
    const int64_t t2 = (b >= 2) ? ids[b - 2] : ((b == 1) ? prev[1] : prev[0]);
    const int64_t t2_fixed = (t1 == PLE_EOS_ID) ? PLE_EOS_ID : t2;
    int64_t mixed = (t0 * mult[0]) ^ (t1 * mult[1]);
    if (h >= 8) mixed ^= (t2_fixed * mult[2]);
    const int64_t vs = vsz[h];
    int64_t rem = mixed % vs;
    if (rem < 0) rem += vs;
    return rem + offs[h];
}

// ---- Fixture constants (CODEX-RESEARCH.md section 6) --------------------
constexpr int64_t kMult[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
constexpr int kFixtureRows = 4352;
constexpr uint16_t kD[11] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3555,
                              0x3c00, 0xbc00, 0x3c04, 0x3c0c, 0x7bff};
inline void fixture_dict(int64_t offs[16], int64_t vsz[16]) {
    for (int h = 0; h < 16; ++h) {
        vsz[h] = 257 + 2 * h;
        offs[h] = static_cast<int64_t>(h) * (256 + h);
    }
}
inline int64_t fixture_token(int i) {
    return (i == 0 || i == 5 || i == 6 || i == 31 || i == 62) ? PLE_EOS_ID : 198 + 31 * i;
}
// B=64 control hashes (row IDs + per-type BF16 outputs). IQ4_NL/Q8_0 are
// the blueprint section-6 values; BF16/F16 reflect the row-id encoding in
// fixture_row (review #8) and intentionally differ from the blueprint.
constexpr const char* kExpectedRowHash =
    "7ca3f27d38788d7e6827f1a083d3f5a0a78f4b92bb1dfcd9e162a786acb11ac2";
constexpr const char* kExpectedHashIq4 =
    "652caa7b4cdc03458c14b81a5b304fded906c3086fb2bfd475ba9c4ef0e2f3be";
constexpr const char* kExpectedHashQ8 =
    "07f0bdf8b26bebadc315da47f7e0926de0b1ad1aa42f9bf8ee06898f0f3a84e0";
constexpr const char* kExpectedHashBf16 =
    "ef3a44e2602b5fed6c94ace60dbad8eb565b999d96056701513a74848c90d109";
constexpr const char* kExpectedHashF16 =
    "7d5addcd7dca77a01c0df86ea822d164f7cae3033f578d4e0f1e2ed926db83bc";

// ---- SHA-256 (test-only, for the control hashes above) ------------------
struct Sha256 {
    uint32_t h[8]{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total = 0;
    uint8_t block[64]{};
    size_t used = 0;

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void compress(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
                   (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6],
                 hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const uint8_t* p, size_t n) {
        total += n;
        while (n > 0) {
            const size_t take = std::min(n, 64 - used);
            std::memcpy(block + used, p, take);
            used += take; p += take; n -= take;
            if (used == 64) { compress(block); used = 0; }
        }
    }
    void update_u16le(uint16_t v) { uint8_t b[2]; wr16le(b, v); update(b, 2); }
    void update_i64le(int64_t v) {
        uint8_t b[8];
        const uint64_t u = copy_bits<uint64_t>(v);
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(u >> (8 * i));
        update(b, 8);
    }
    std::array<uint8_t, 32> finish() {
        const uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (used != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        // `total` moved during padding; feed the length block directly.
        std::memcpy(block + used, len, 8);
        compress(block);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j)
                out[4 * i + j] = static_cast<uint8_t>(h[i] >> (24 - 8 * j));
        return out;
    }
    static std::string hex_of(const std::array<uint8_t, 32>& d) {
        static constexpr char digits[] = "0123456789abcdef";
        std::string s;
        s.resize(64);
        for (int i = 0; i < 32; ++i) {
            s[2 * i] = digits[d[i] >> 4];
            s[2 * i + 1] = digits[d[i] & 15];
        }
        return s;
    }
};

// ---- SHAKE256 (test-only fixture stream) --------------------------------
inline uint64_t keccak_rotl(uint64_t x, int n) {
    if (n == 0) return x;  // avoid the UB shift x >> 64
    return (x << n) | (x >> (64 - n));
}
inline void keccak_f1600(uint64_t a[25]) {
    static constexpr uint64_t RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
        0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
        0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
        0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
        0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
        0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
        0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
    // Rotation offsets by lane index x + 5*y.
    static constexpr int R[25] = {0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43,
                                  25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14};
    for (int round = 0; round < 24; ++round) {
        uint64_t c[5], d[5], b[25];
        for (int x = 0; x < 5; ++x)
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        for (int x = 0; x < 5; ++x)
            d[x] = c[(x + 4) % 5] ^ keccak_rotl(c[(x + 1) % 5], 1);
        for (int x = 0; x < 5; ++x)
            for (int y = 0; y < 5; ++y) a[x + 5 * y] ^= d[x];
        for (int x = 0; x < 5; ++x)
            for (int y = 0; y < 5; ++y)
                b[y + 5 * ((2 * x + 3 * y) % 5)] = keccak_rotl(a[x + 5 * y], R[x + 5 * y]);
        for (int x = 0; x < 5; ++x)
            for (int y = 0; y < 5; ++y)
                a[x + 5 * y] = b[x + 5 * y] ^ ((~b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
        a[0] ^= RC[round];
    }
}

inline void shake256(const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len) {
    constexpr size_t rate = 136;  // SHAKE256: r = 1088 bits
    uint64_t state[25]{};
    size_t off = 0;
    while (in_len - off >= rate) {
        for (size_t i = 0; i < rate; ++i) {
            const size_t lane = i / 8, sh = 8 * (i % 8);
            state[lane] ^= static_cast<uint64_t>(in[off + i]) << sh;
        }
        keccak_f1600(state);
        off += rate;
    }
    uint8_t block[136]{};
    std::memcpy(block, in + off, in_len - off);
    block[in_len - off] = 0x1f;  // SHAKE suffix 1111 + pad10*1
    block[rate - 1] |= 0x80;
    for (size_t i = 0; i < rate; ++i) {
        const size_t lane = i / 8, sh = 8 * (i % 8);
        state[lane] ^= static_cast<uint64_t>(block[i]) << sh;
    }
    keccak_f1600(state);
    size_t produced = 0;
    while (produced < out_len) {
        const size_t take = std::min(out_len - produced, rate);
        for (size_t i = 0; i < take; ++i) {
            const size_t lane = i / 8, sh = 8 * (i % 8);
            out[produced + i] = static_cast<uint8_t>(state[lane] >> sh);
        }
        produced += take;
        if (produced < out_len) keccak_f1600(state);
    }
}

// Fixture stream z for row r: SHAKE256("Q4SM-41" || LE32(r)), 128 bytes.
inline void fixture_z(int r, uint8_t z[128]) {
    uint8_t seed[11];
    std::memcpy(seed, "Q4SM-41", 7);
    const uint32_t ru = static_cast<uint32_t>(r);
    for (int i = 0; i < 4; ++i) seed[7 + i] = static_cast<uint8_t>(ru >> (8 * i));
    shake256(seed, sizeof(seed), z, 128);
}

inline uint32_t fixture_row_bytes(uint32_t ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_IQ4_NL: return 72;
        case GGML_TYPE_Q8_0: return 136;
        case GGML_TYPE_BF16: case GGML_TYPE_F16: return 256;
        default: return 0;
    }
}

// Write one fixture row (row_bytes bytes at `out`).
inline void fixture_row(int r, uint32_t ggml_type, uint8_t* out) {
    if (ggml_type == GGML_TYPE_BF16 || ggml_type == GGML_TYPE_F16) {
        for (int i = 0; i < 128; ++i) wr16le(out + 2 * i, kD[(r + i) % 11]);
        // Encode the row id in words 0..3 (4 bits each in the top fraction
        // bits): the plain D pattern repeats every 11 rows, which would
        // hide an off-by-11-row kernel bug from both the element checks
        // and the B=64 hash. After BF16 conversion (direct for BF16,
        // half->float->BF16 for F16) all four chunks survive distinctly
        // (values 1+chunk/16), so all 4352 fixture rows are unique while
        // words 4..127 keep the edge-value patterns.
        for (int j = 0; j < 4; ++j) {
            const uint16_t chunk = static_cast<uint16_t>((r >> (4 * j)) & 0xf);
            const uint16_t bits = (ggml_type == GGML_TYPE_BF16)
                ? static_cast<uint16_t>(0x3f80u | (chunk << 3))
                : static_cast<uint16_t>(0x3c00u | (chunk << 6));
            wr16le(out + 2 * j, bits);
        }
        return;
    }
    uint8_t z[128];
    fixture_z(r, z);
    if (ggml_type == GGML_TYPE_IQ4_NL) {
        for (int g = 0; g < 4; ++g) {
            wr16le(out + g * 18, kD[(r + 3 * g) % 11]);
            std::memcpy(out + g * 18 + 2, z + g * 16, 16);
        }
    } else {  // Q8_0
        for (int g = 0; g < 4; ++g) {
            wr16le(out + g * 34, kD[(r + 3 * g) % 11]);
            std::memcpy(out + g * 34 + 2, z + g * 32, 32);
        }
    }
}

inline std::vector<uint8_t> fixture_table(uint32_t ggml_type) {
    const uint32_t rb = fixture_row_bytes(ggml_type);
    std::vector<uint8_t> table(static_cast<size_t>(kFixtureRows) * rb);
    for (int r = 0; r < kFixtureRows; ++r)
        fixture_row(r, ggml_type, table.data() + static_cast<size_t>(r) * rb);
    return table;
}

}  // namespace ple_test
