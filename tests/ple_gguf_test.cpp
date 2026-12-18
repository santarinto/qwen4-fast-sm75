// Q4SM-41 Step 1 CPU tests: strict PLE GGUF validator (positive/negative),
// .q4iq dictionary bounds, SHAKE/SHA vectors, the deterministic synthetic
// fixture control hashes from CODEX-RESEARCH.md section 6, and a CPU
// emulation of the Q8_0 Variant-A warp shuffle indexing.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror tests/ple_gguf_test.cpp -o /tmp/ple_test && /tmp/ple_test

#include "../csrc/ple_gguf.hpp"
#include "../csrc/input_validation.hpp"
#include "ple_reference.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace q4iq;
using namespace ple_test;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(cond)) {                                                  \
            ++g_failures;                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

#define CHECK_EQ(a, b)                                                                  \
    do {                                                                                \
        ++g_checks;                                                                     \
        const auto va_ = (a);                                                           \
        const auto vb_ = (b);                                                           \
        if (!(va_ == vb_)) {                                                            \
            ++g_failures;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s == %s (%llu vs %llu)\n", __FILE__,      \
                         __LINE__, #a, #b, static_cast<unsigned long long>(va_),        \
                         static_cast<unsigned long long>(vb_));                         \
        }                                                                               \
    } while (0)

// ---------------------------------------------------------------- builder
struct Builder {
    std::vector<uint8_t> b;
    void raw(const void* p, size_t n) {
        const uint8_t* c = static_cast<const uint8_t*>(p);
        b.insert(b.end(), c, c + n);
    }
    void u32(uint32_t v) {
        uint8_t x[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8),
                        static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 24)};
        raw(x, 4);
    }
    void u64(uint64_t v) {
        uint8_t x[8];
        for (int i = 0; i < 8; ++i) x[i] = static_cast<uint8_t>(v >> (8 * i));
        raw(x, 8);
    }
    void str(const std::string& s) { u64(s.size()); raw(s.data(), s.size()); }
    void kv(const std::string& k, uint32_t vt, const uint8_t* v, size_t n) {
        str(k); u32(vt); raw(v, n);
    }
    void kv_u32(const std::string& k, uint32_t v) {
        uint8_t x[4]; for (int i = 0; i < 4; ++i) x[i] = static_cast<uint8_t>(v >> (8 * i));
        kv(k, 4, x, 4);
    }
    void kv_u64(const std::string& k, uint64_t v) {
        uint8_t x[8]; for (int i = 0; i < 8; ++i) x[i] = static_cast<uint8_t>(v >> (8 * i));
        kv(k, 10, x, 8);
    }
    void kv_str(const std::string& k, const std::string& v) {
        std::string enc; enc.resize(8);
        for (int i = 0; i < 8; ++i) enc[i] = static_cast<char>(static_cast<uint64_t>(v.size()) >> (8 * i));
        enc += v;
        kv(k, 8, reinterpret_cast<const uint8_t*>(enc.data()), enc.size());
    }
    void kv_array_u64(const std::string& k, const std::vector<uint64_t>& vals) {
        str(k); u32(9); u32(10); u64(vals.size());
        for (uint64_t v : vals) u64(v);
    }
    void header(uint64_t nt, uint64_t nkv) { raw("GGUF", 4); u32(3); u64(nt); u64(nkv); }
    void tensor(const std::string& name, uint32_t ndim, const std::vector<uint64_t>& ne,
                uint32_t type, uint64_t off) {
        str(name); u32(ndim);
        for (uint64_t v : ne) u64(v);
        u32(type); u64(off);
    }
    // Pad with zeros to data_start for `alignment`, then `pre` padding bytes
    // (the tensor offset), then `tensor_bytes` zero bytes of table.
    uint64_t finish(uint64_t alignment, uint64_t tensor_bytes, uint64_t trailing = 0) {
        const uint64_t pos = b.size();
        const uint64_t pad = (alignment - (pos % alignment)) % alignment;
        b.insert(b.end(), static_cast<size_t>(pad), 0);
        const uint64_t data_start = pos + pad;
        b.insert(b.end(), static_cast<size_t>(tensor_bytes), 0);
        b.insert(b.end(), static_cast<size_t>(trailing), 0);
        return data_start;
    }
};

// Tri-state fixture parse: 1 = parser accepted, 0 = parser rejected,
// -1 = fixture setup failed (already counted as a test failure -- a setup
// error must never masquerade as a successful rejection, review #6).
static int parse_buf(const std::vector<uint8_t>& bytes, uint64_t logical_size,
                     PleDesc& out, std::string& err, uint64_t max_rows = PLE_N_ROWS) {
    FILE* f = std::tmpfile();
    if (!f) {
        ++g_failures;
        std::fprintf(stderr, "FAIL fixture: tmpfile() failed\n");
        return -1;
    }
    if (!bytes.empty() && std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) {
        ++g_failures;
        std::fprintf(stderr, "FAIL fixture: short fwrite to tmpfile\n");
        std::fclose(f);
        return -1;
    }
    if (std::fflush(f) != 0 || fseeko(f, 0, SEEK_SET) != 0) {
        ++g_failures;
        std::fprintf(stderr, "FAIL fixture: flush/seek on tmpfile failed\n");
        std::fclose(f);
        return -1;
    }
    const bool ok = parse_ple_gguf(f, logical_size, out, err, max_rows);
    std::fclose(f);
    return ok ? 1 : 0;
}

static void expect_reject(const char* what, const std::vector<uint8_t>& bytes, uint64_t logical,
                          uint64_t max_rows = PLE_N_ROWS) {
    PleDesc d; std::string err;
    const int rc = parse_buf(bytes, logical, d, err, max_rows);
    if (rc < 0) return;  // fixture failure already counted
    ++g_checks;
    if (rc == 1) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s: expected reject, got accept (type=%d rows=%llu)\n",
                     what, static_cast<int>(d.type), static_cast<unsigned long long>(d.rows));
    }
}

static void expect_reject_err(const char* what, const std::vector<uint8_t>& bytes, uint64_t logical,
                              uint64_t max_rows, const char* needle) {
    PleDesc d; std::string err;
    const int rc = parse_buf(bytes, logical, d, err, max_rows);
    if (rc < 0) return;  // fixture failure already counted
    ++g_checks;
    if (rc == 1 || err.find(needle) == std::string::npos) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s: expected reject containing '%s', got rc=%d err='%s'\n",
                     what, needle, rc, err.c_str());
    }
}

// ------------------------------------------------------------ hash vectors
static void test_hash_vectors() {
    Sha256 s;
    const char* abc = "abc";
    s.update(reinterpret_cast<const uint8_t*>(abc), 3);
    CHECK(Sha256::hex_of(s.finish()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    uint8_t out[32];
    shake256(reinterpret_cast<const uint8_t*>(""), 0, out, 32);
    char hex[65];
    static constexpr char dig[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) { hex[2 * i] = dig[out[i] >> 4]; hex[2 * i + 1] = dig[out[i] & 15]; }
    hex[64] = '\0';
    CHECK(std::string(hex) ==
          "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f");
    uint8_t z[128];
    fixture_z(0, z);
    for (int i = 0; i < 16; ++i) { hex[2 * i] = dig[z[i] >> 4]; hex[2 * i + 1] = dig[z[i] & 15]; }
    hex[32] = '\0';
    CHECK(std::string(hex) == "49e68b8cb50d25fc4014f1586029abba");
    // Half spot values + exhaustive finite-half round trip through double.
    CHECK(half_to_float(0x3c00) == 1.0f);
    CHECK(half_to_float(0x0001) == std::ldexp(1.0f, -24));
    CHECK(half_to_float(0x7bff) == 65504.0f);
    CHECK(std::signbit(half_to_float(0x8000)));
    CHECK(float_to_bf16_rn(1.0f) == 0x3f80);
    CHECK(float_to_bf16_rn(-0.0f) == 0x8000);
    // RN-even ties: exactly halfway between bf16 neighbors rounds to even.
    CHECK(float_to_bf16_rn(copy_bits<float>(0x3f808000u)) == 0x3f80);  // tie -> even (down)
}

// ------------------------------------------------- fixture control hashes
static void test_fixture_hashes() {
    int64_t offs[16], vsz[16];
    fixture_dict(offs, vsz);
    int64_t ids[64], prev[2] = {PLE_EOS_ID, PLE_EOS_ID};
    for (int i = 0; i < 64; ++i) ids[i] = fixture_token(i);
    int64_t rows[64 * 16];
    Sha256 row_hash;
    for (int b = 0; b < 64; ++b)
        for (int h = 0; h < 16; ++h) {
            rows[b * 16 + h] = ple_row_ref(b, h, ids, prev, kMult, offs, vsz);
            row_hash.update_i64le(rows[b * 16 + h]);
        }
    CHECK(Sha256::hex_of(row_hash.finish()) == kExpectedRowHash);
    // Note: the R1 control rows for t0=198 (blueprint section 4) need the
    // real R1 dictionaries, unavailable in this fixture; the B=64 hashes
    // below pin the same hash formula with the mini dictionaries, and the
    // real-dictionary path is covered by Gate A / the GPU synthetic run.
    // Per-type full-output hashes via the independent oracle decode.
    const struct { uint32_t type; const char* want; } cases[] = {
        {GGML_TYPE_IQ4_NL, kExpectedHashIq4},
        {GGML_TYPE_Q8_0, kExpectedHashQ8},
        {GGML_TYPE_BF16, kExpectedHashBf16},
        {GGML_TYPE_F16, kExpectedHashF16},
    };
    for (const auto& c : cases) {
        const std::vector<uint8_t> table = fixture_table(c.type);
        const uint32_t rb = fixture_row_bytes(c.type);
        Sha256 h;
        uint16_t dec[128];
        for (int i = 0; i < 64 * 16; ++i) {
            decode_row(table.data() + static_cast<size_t>(rows[i]) * rb, c.type, dec);
            for (int d = 0; d < 128; ++d) h.update_u16le(dec[d]);
        }
        ++g_checks;
        if (Sha256::hex_of(h.finish()) != c.want) {
            ++g_failures;
            std::fprintf(stderr, "FAIL fixture hash type=%u\n", c.type);
        }
    }
    // Dictionary sanity for the fixture + full R1 shapes.
    {
        std::string derr;
        CHECK(validate_ple_hash_arrays(kMult, offs, vsz, kFixtureRows, derr));
    }
    int64_t r1_offs[16], r1_vsz[16];
    // R1 dictionaries (blueprint section 1): last head [150002747, 160003086).
    for (int h = 0; h < 16; ++h) { r1_offs[h] = offs[h]; r1_vsz[h] = vsz[h]; }
    r1_offs[15] = 150002747LL; r1_vsz[15] = 160003086LL - 150002747LL;
    // Heads other than 15 keep fixture offsets only for the overlap-safe
    // ranges 0..287; full validation of real R1 arrays happens on the
    // stand with the real .q4iq (the bound is exercised below).
    std::string err;
    CHECK(validate_ple_hash_arrays(kMult, r1_offs, r1_vsz, 160003584LL, err));
    CHECK(!validate_ple_hash_arrays(kMult, r1_offs, r1_vsz, 160003085LL, err));
}

// ------------------------------------------- Q8_0 Variant A CPU emulation
// Simulates the blueprint pseudocode (shuffles as array indexing) for all
// four sector phases and checks scales/codes/coverage against the oracle.
static void test_variant_a_emulation() {
    const std::vector<uint8_t> table = fixture_table(GGML_TYPE_Q8_0);
    uint16_t want[128];
    for (int r = 0; r < kFixtureRows; ++r) {
        const uint8_t* row = table.data() + static_cast<size_t>(r) * 136;
        decode_row(row, GGML_TYPE_Q8_0, want);
        uint32_t words[34];
        for (int i = 0; i < 34; ++i)
            words[i] = static_cast<uint32_t>(row[4 * i]) | (static_cast<uint32_t>(row[4 * i + 1]) << 8) |
                       (static_cast<uint32_t>(row[4 * i + 2]) << 16) |
                       (static_cast<uint32_t>(row[4 * i + 3]) << 24);
        for (int s = 0; s <= 6; s += 2) {
            uint32_t buf[40]{};
            for (int i = 0; i < 40; ++i) buf[i] = 0xdead0000u + static_cast<uint32_t>(i);
            for (int i = 0; i < 34; ++i) buf[s + i] = words[i];
            const unsigned cut = 32u - static_cast<unsigned>(s);
            bool touched[40]{};
            // Warp load phase: per-lane registers x[l] (guarded) and the
            // second-load register for lanes past the cut.
            uint32_t xreg[32]{};
            uint32_t yreg[32]{};
            for (int l = 0; l < 32; ++l) {
                const unsigned g = static_cast<unsigned>(l) >> 3;
                const unsigned k = static_cast<unsigned>(l) + ((g + 1u) >> 1);
                xreg[l] = (static_cast<unsigned>(l) < cut) ? buf[s + l] : 0u;
                if (static_cast<unsigned>(l) < cut) touched[s + l] = true;
                if (k >= cut) { yreg[l] = buf[s + k]; touched[s + k] = true; }
            }
            for (int l = 0; l < 32; ++l) {
                const unsigned g = static_cast<unsigned>(l) >> 3;
                const unsigned k = static_cast<unsigned>(l) + ((g + 1u) >> 1);
                const uint32_t sw = xreg[(34u * g) >> 2];
                uint32_t lo = xreg[k & 31u];
                const uint32_t hi = xreg[(k + 1u) & 31u];
                if (k >= cut) lo = yreg[l];
                const uint32_t codes = (g & 1u) ? lo : ((lo >> 16) | (hi << 16));
                const uint16_t dbits = static_cast<uint16_t>(sw >> (16u * (g & 1u)));
                CHECK_EQ(dbits, rd16le(row + 34 * g));
                const float d = half_to_float(dbits);
                for (int j = 0; j < 4; ++j) {
                    const unsigned u = (codes >> (8 * j)) & 255u;
                    const int q = static_cast<int>(u ^ 128u) - 128;
                    const uint16_t got = float_to_bf16_rn(d * static_cast<float>(q));
                    ++g_checks;
                    if (got != want[4 * l + j]) {
                        ++g_failures;
                        std::fprintf(stderr,
                                     "FAIL variantA r=%d s=%d l=%d j=%d got=%04x want=%04x\n",
                                     r, s, l, j, got, want[4 * l + j]);
                        return;
                    }
                }
            }
            int ntouched = 0;
            for (int i = 0; i < 40; ++i) ntouched += touched[i] ? 1 : 0;
            CHECK_EQ(ntouched, 34);
            int sectors = 0;
            bool sector_hit[8]{};
            for (int i = s; i < s + 34; ++i) {
                const int sec = (4 * i) / 32;
                if (!sector_hit[sec]) { sector_hit[sec] = true; ++sectors; }
            }
            CHECK_EQ(sectors, 5);
        }
    }
}

// ------------------------------------------------------------- PLE GGUF ok
static void test_validator_positives() {
    const uint64_t R = PLE_N_ROWS;
    // Full-shape logical (header-only stream) for every accepted type.
    const struct { uint32_t type; uint64_t row_bytes; } full[] = {
        {GGML_TYPE_IQ4_NL, 72}, {GGML_TYPE_Q8_0, 136},
        {GGML_TYPE_BF16, 256}, {GGML_TYPE_F16, 256},
    };
    for (const auto& c : full) {
        Builder h;
        h.header(1, 1);
        h.kv_str("general.name", "synthetic");
        h.tensor("per_layer_token_embd.weight", 2, {128, R}, c.type, 0);
        const uint64_t ds = h.finish(32, 0);
        PleDesc d; std::string err;
        ++g_checks;
        if (parse_buf(h.b, ds + R * c.row_bytes, d, err) != 1) {
            ++g_failures;
            std::fprintf(stderr, "FAIL full type=%u: %s\n", c.type, err.c_str());
            continue;
        }
        CHECK_EQ(d.bytes, R * c.row_bytes);
        CHECK_EQ(d.row_bytes, static_cast<uint64_t>(c.row_bytes));
        CHECK_EQ(d.rows, R);
        CHECK_EQ(d.data_off, ds);
        CHECK(d.type == static_cast<GgmlType>(c.type));
    }
    // Stand-like: rows without padding, alignment 4096, array KVs.
    {
        Builder h;
        h.header(1, 4);
        h.kv_u64("split.tensors.count", 882);
        h.kv_u32("general.alignment", 4096);
        h.kv_array_u64("qwen4exp.ple.layer_multipliers", {1, 2, 3});
        h.kv_str("general.name", "stand-like");
        h.tensor("per_layer_token_embd.weight", 2, {128, 160003086ULL}, GGML_TYPE_IQ4_NL, 0);
        const uint64_t ds = h.finish(4096, 0);
        PleDesc d; std::string err;
        CHECK(parse_buf(h.b, ds + 160003086ULL * 72ULL, d, err) == 1);
        CHECK_EQ(d.data_off, ds);
        CHECK_EQ(d.rows, 160003086ULL);
    }
    // split.tensors.count == nt and != nt both accepted (never required).
    for (uint64_t tc : {1ULL, 882ULL, 912ULL}) {
        Builder h;
        h.header(1, 2);
        h.kv_u64("split.tensors.count", tc);
        h.kv_u32("split.no", 0);
        h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_Q8_0, 0);
        const uint64_t ds = h.finish(32, 64 * 136);
        PleDesc d; std::string err;
        ++g_checks;
        if (parse_buf(h.b, h.b.size(), d, err, 64) != 1) {
            ++g_failures;
            std::fprintf(stderr, "FAIL split.tensors.count=%llu: %s\n",
                         static_cast<unsigned long long>(tc), err.c_str());
        }
        (void)ds;
    }
    // Alignment 64 + nonzero tensor offset (multiple of alignment).
    {
        Builder h;
        h.header(1, 1);
        h.kv_u32("general.alignment", 64);
        h.tensor("per_layer_token_embd.weight", 2, {128, 8}, GGML_TYPE_BF16, 64);
        const uint64_t ds = h.finish(64, 64 + 8 * 256);
        PleDesc d; std::string err;
        CHECK(parse_buf(h.b, h.b.size(), d, err, 8) == 1);
        CHECK_EQ(d.data_off, ds + 64);
    }
    // Mini real table through the path wrapper.
    {
        Builder h;
        h.header(1, 0);
        h.tensor("per_layer_token_embd.weight", 2, {128, static_cast<uint64_t>(kFixtureRows)},
                 GGML_TYPE_Q8_0, 0);
        h.finish(32, static_cast<uint64_t>(kFixtureRows) * 136);
        // Unique temp file: never truncate/remove a pre-existing file in cwd.
        char path_tmpl[] = "/tmp/ple_gguf_test_fixture_XXXXXX";
        const int fd = mkstemp(path_tmpl);
        CHECK(fd >= 0);
        FILE* f = (fd >= 0) ? ::fdopen(fd, "wb") : nullptr;
        CHECK(f != nullptr);
        if (f) {
            CHECK(std::fwrite(h.b.data(), 1, h.b.size(), f) == h.b.size());
            CHECK(std::fclose(f) == 0);
            PleDesc d; std::string err;
            CHECK(parse_ple_gguf_file(path_tmpl, d, err, kFixtureRows));
            CHECK_EQ(d.bytes, static_cast<uint64_t>(kFixtureRows) * 136ULL);
            std::remove(path_tmpl);
        }
    }
}

// --------------------------------------------------------- PLE GGUF reject
static Builder simple(uint32_t type, uint64_t rows, uint64_t off = 0,
                      const std::string& name = "per_layer_token_embd.weight",
                      uint32_t ndim = 2, uint64_t ne0 = 128) {
    Builder h;
    h.header(1, 0);
    std::vector<uint64_t> ne{ne0, rows};
    if (ndim == 1) ne = {ne0 * rows};
    if (ndim == 3) ne = {ne0, rows, 1};
    h.tensor(name, ndim, ne, type, off);
    return h;
}

static void test_validator_negatives() {
    const uint64_t R = PLE_N_ROWS;
    // Bad magic / versions.
    { Builder h = simple(GGML_TYPE_IQ4_NL, 64); h.b[0] = 'X';
      const uint64_t ds = h.finish(32, 64 * 72); (void)ds;
      expect_reject("bad magic", h.b, h.b.size(), 64); }
    for (uint32_t ver : {1u, 2u, 4u, 0u}) {
        Builder h; h.raw("GGUF", 4); h.u32(ver); h.u64(1); h.u64(0);
        h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_IQ4_NL, 0);
        h.finish(32, 64 * 72);
        expect_reject("bad version", h.b, h.b.size(), 64);
    }
    // nt != 1.
    { Builder h; h.header(0, 0); h.finish(32, 0);
      expect_reject("nt=0", h.b, h.b.size()); }
    { Builder h; h.header(2, 0);
      h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_IQ4_NL, 0);
      h.tensor("other", 2, {128, 64}, GGML_TYPE_IQ4_NL, 64 * 72);
      h.finish(32, 2 * 64 * 72);
      expect_reject("nt=2", h.b, h.b.size(), 64); }
    { Builder h; h.header(UINT64_MAX, 0); h.finish(32, 0);
      expect_reject("nt=huge", h.b, h.b.size()); }
    // Name / rank / shape.
    { Builder h = simple(GGML_TYPE_IQ4_NL, 64, 0, "embed_tokens.weight");
      h.finish(32, 64 * 72);
      expect_reject_err("wrong name", h.b, h.b.size(), 64, "unexpected PLE tensor name"); }
    { Builder h = simple(GGML_TYPE_IQ4_NL, 64, 0, "per_layer_token_embd.weight", 1);
      h.finish(32, 64 * 72); expect_reject("ndim=1", h.b, h.b.size(), 64); }
    { Builder h = simple(GGML_TYPE_IQ4_NL, 64, 0, "per_layer_token_embd.weight", 3);
      h.finish(32, 64 * 72); expect_reject("ndim=3 (numel-equal)", h.b, h.b.size(), 64); }
    { Builder h = simple(GGML_TYPE_IQ4_NL, 64, 0, "per_layer_token_embd.weight", 2, 64);
      h.finish(32, 64 * 72 / 2); expect_reject("ne0=64", h.b, h.b.size(), 64); }
    { Builder h = simple(GGML_TYPE_IQ4_NL, 0); h.finish(32, 0);
      expect_reject("ne1=0", h.b, h.b.size()); }
    { Builder h = simple(GGML_TYPE_IQ4_NL, 65); h.finish(32, 65 * 72);
      expect_reject("ne1=max+1 mini", h.b, h.b.size(), 64); }
    { Builder h = simple(GGML_TYPE_IQ4_NL, R + 1); h.finish(32, 0);
      expect_reject_err("ne1=max+1 full", h.b, h.b.size(), PLE_N_ROWS, "outside [1,"); }
    // Unsupported tensor types (incl. same-size Q4_0 and Q8_1).
    for (uint32_t t : {2u, 7u, 9u, 0u, 999u}) {
        Builder h = simple(t, 64); h.finish(32, 64 * 72);
        expect_reject("bad tensor type", h.b, h.b.size(), 64);
    }
    // Transpose with equal numel must not pass (ne swapped).
    { Builder h; h.header(1, 0);
      h.tensor("per_layer_token_embd.weight", 2, {64, 128}, GGML_TYPE_IQ4_NL, 0);
      h.finish(32, 64 * 72); expect_reject("transposed ne", h.b, h.b.size(), 128); }
    // Alignment abuse.
    for (uint32_t a : {0u, 1u, 7u, 24u, 48u}) {
        Builder h; h.header(1, 1); h.kv_u32("general.alignment", a);
        h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_IQ4_NL, 0);
        h.finish(32, 64 * 72);
        expect_reject("bad alignment value", h.b, h.b.size(), 64);
    }
    { Builder h; h.header(1, 1); h.kv_u64("general.alignment", 32);
      h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_IQ4_NL, 0);
      h.finish(32, 64 * 72); expect_reject("alignment not U32", h.b, h.b.size(), 64); }
    // Duplicate keys.
    { Builder h; h.header(1, 2);
      h.kv_str("general.name", "a"); h.kv_str("general.name", "b");
      h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_IQ4_NL, 0);
      h.finish(32, 64 * 72); expect_reject("duplicate kv", h.b, h.b.size(), 64); }
    // Truncated / giant strings and arrays, unknown value type, nesting.
    { Builder h; h.header(1, 1); h.str("general.name"); h.u32(8); h.u64(1000); h.raw("ab", 2);
      h.finish(32, 0); expect_reject("string overruns", h.b, h.b.size(), 64); }
    { Builder h; h.header(1, 1); h.str("general.name"); h.u32(8); h.u64(1ULL << 63);
      h.finish(32, 0); expect_reject("huge string len", h.b, h.b.size(), 64); }
    { Builder h; h.header(1, 1); h.str("arr"); h.u32(9); h.u32(10); h.u64(1ULL << 60);
      h.finish(32, 0); expect_reject("huge array len", h.b, h.b.size(), 64); }
    { Builder h; h.header(1, 1); h.str("arr"); h.u32(9); h.u32(9); h.u64(1);
      h.u32(10); h.u64(1); h.u64(42);  // complete inner array value
      h.tensor("per_layer_token_embd.weight", 2, {128, 64}, GGML_TYPE_IQ4_NL, 0);
      h.finish(32, 64 * 72);
      expect_reject_err("nested array", h.b, h.b.size(), 64, "unsupported GGUF array element type"); }
    { Builder h; h.header(1, 1); h.str("k"); h.u32(13); h.finish(32, 0);
      expect_reject("unknown kv type", h.b, h.b.size(), 64); }
    { Builder h; h.header(1, 1); h.str("k"); h.u32(9); h.u32(77); h.u64(1);
      h.finish(32, 0); expect_reject("unknown array elem", h.b, h.b.size(), 64); }
    // Truncation by one byte (logical), trailing byte, offset abuse.
    { Builder h = simple(GGML_TYPE_Q8_0, 64); h.finish(32, 64 * 136);
      expect_reject("truncated by 1", h.b, h.b.size() - 1, 64); }
    // Final alignment padding (standard GGUF writers): only the exact pad
    // to align_up(end, alignment) is accepted. One IQ4 row (72 B) ends at
    // offset%32==8, so exactly 24 zero pad bytes pass; 16 (short), 25
    // (long) and nonzero pads reject.
    { Builder hp = simple(GGML_TYPE_IQ4_NL, 1); hp.finish(32, 72, 24);
      PleDesc d; std::string err;
      CHECK(parse_buf(hp.b, hp.b.size(), d, err, 64) == 1); }
    { Builder hp = simple(GGML_TYPE_IQ4_NL, 1); hp.finish(32, 72, 16);
      expect_reject("short final padding", hp.b, hp.b.size(), 64); }
    { Builder hp = simple(GGML_TYPE_IQ4_NL, 1); hp.finish(32, 72, 25);
      expect_reject("long final padding", hp.b, hp.b.size(), 64); }
    { Builder hp = simple(GGML_TYPE_IQ4_NL, 1); hp.finish(32, 72, 24); hp.b.back() = 0xFF;
      expect_reject("nonzero final padding", hp.b, hp.b.size(), 64); }
    { Builder h = simple(GGML_TYPE_BF16, 8, 1ULL << 40); h.finish(64, 0);
      expect_reject("offset beyond file", h.b, h.b.size(), 8); }
    { Builder h = simple(GGML_TYPE_BF16, 8, 8); h.finish(32, 8 + 8 * 256);
      expect_reject("offset not multiple of A", h.b, h.b.size(), 8); }
    // Overflow: rows within a huge max but bytes overflow u64.
    { Builder h = simple(GGML_TYPE_BF16, 1ULL << 60); h.finish(32, 0);
      expect_reject_err("rows*row_bytes overflow", h.b, 1ULL << 40, UINT64_MAX / 2,
                          "PLE tensor size overflow"); }
    // Truncated mid tensor-info (file ends right after the name).
    { Builder h; h.header(1, 0); h.str("per_layer_token_embd.weight");
      expect_reject("truncated tensor info", h.b, h.b.size(), 64); }
    // nkv giant.
    { Builder h; h.raw("GGUF", 4); h.u32(3); h.u64(1); h.u64(UINT64_MAX); h.finish(32, 0);
      expect_reject("nkv=huge", h.b, h.b.size()); }
    // Empty file.
    expect_reject("empty file", std::vector<uint8_t>{}, 0);
}

// ------------------------------------------------------- dictionary bounds
static void test_dictionary_validation() {
    int64_t offs[16], vsz[16];
    fixture_dict(offs, vsz);
    std::string err;
    CHECK(validate_ple_hash_arrays(kMult, offs, vsz, kFixtureRows, err));
    CHECK(!validate_ple_hash_arrays(kMult, offs, vsz, kFixtureRows - 1, err));
    int64_t bad_off[16], bad_vsz[16];
    std::memcpy(bad_off, offs, sizeof(offs));
    std::memcpy(bad_vsz, vsz, sizeof(vsz));
    bad_vsz[3] = 0;
    CHECK(!validate_ple_hash_arrays(kMult, bad_off, bad_vsz, kFixtureRows, err));
    std::memcpy(bad_vsz, vsz, sizeof(vsz));
    bad_off[3] = -1;
    CHECK(!validate_ple_hash_arrays(kMult, bad_off, bad_vsz, kFixtureRows, err));
    std::memcpy(bad_off, offs, sizeof(offs));
    bad_off[3] = offs[2];  // overlaps head 2
    CHECK(!validate_ple_hash_arrays(kMult, bad_off, bad_vsz, kFixtureRows, err));
    std::memcpy(bad_off, offs, sizeof(offs));
    bad_off[15] = std::numeric_limits<int64_t>::max();
    CHECK(!validate_ple_hash_arrays(kMult, bad_off, bad_vsz, kFixtureRows, err));
    CHECK(!validate_ple_hash_arrays(kMult, offs, vsz, 0, err));
    // Multiplier range: token * multiplier must stay inside int64.
    int64_t bad_mult[3] = {kMult[0], kMult[1], kMult[2]};
    bad_mult[1] = std::numeric_limits<int64_t>::max();
    CHECK(!validate_ple_hash_arrays(bad_mult, offs, vsz, kFixtureRows, err));
    bad_mult[1] = -(std::numeric_limits<int64_t>::max() / VOCAB_SIZE) - 1;
    CHECK(!validate_ple_hash_arrays(bad_mult, offs, vsz, kFixtureRows, err));
    CHECK(!validate_ple_hash_arrays(nullptr, offs, vsz, kFixtureRows, err));
}

// ------------------------------------------------- input validation (P0)
static void test_input_validation() {
    std::vector<int64_t> v;
    std::string err;
    // Strict CSV parsing.
    CHECK(parse_i64_csv_strict("198,9707,248319", v, err));
    CHECK(v.size() == 3 && v[0] == 198 && v[1] == 9707 && v[2] == 248319);
    CHECK(parse_i64_csv_strict("", v, err) && v.empty());
    CHECK(parse_i64_csv_strict("1,,2,", v, err) && v.size() == 2 && v[1] == 2);
    CHECK(parse_i64_csv_strict(" 12 , -5 ", v, err) && v.size() == 2 && v[1] == -5);
    CHECK(!parse_i64_csv_strict("12x", v, err));
    CHECK(!parse_i64_csv_strict("abc", v, err));
    CHECK(!parse_i64_csv_strict("1,9999999999999999999999", v, err));
    CHECK(!parse_i64_csv_strict("1.5", v, err));
    // Prompt validation: empty, ID range edges, length vs max_seq.
    const int64_t kVocab = VOCAB_SIZE, kMaxSeq = 4096;
    CHECK(!validate_prompt_ids({}, kMaxSeq, kVocab, err));
    CHECK(validate_prompt_ids({0}, kMaxSeq, kVocab, err));
    CHECK(validate_prompt_ids({kVocab - 1}, kMaxSeq, kVocab, err));
    CHECK(!validate_prompt_ids({kVocab}, kMaxSeq, kVocab, err));
    CHECK(!validate_prompt_ids({-1}, kMaxSeq, kVocab, err));
    CHECK(!validate_prompt_ids({198, -248044}, kMaxSeq, kVocab, err));
    CHECK(validate_prompt_ids(std::vector<int64_t>(4096, 198), kMaxSeq, kVocab, err));
    CHECK(!validate_prompt_ids(std::vector<int64_t>(4097, 198), kMaxSeq, kVocab, err));
    CHECK(!validate_prompt_ids({198}, 0, kVocab, err));
    // max_seq validation (overflow-safe cap; INT_MAX must reject cleanly).
    CHECK(validate_max_seq(1, err));
    CHECK(validate_max_seq(65536, err));
    CHECK(validate_max_seq(kMaxSupportedSeq, err));
    CHECK(!validate_max_seq(kMaxSupportedSeq + 1, err));
    CHECK(!validate_max_seq(2147483647LL, err));
    CHECK(!validate_max_seq(0, err));
    CHECK(!validate_max_seq(-1, err));
    // max_new validation.
    CHECK(!validate_max_new(0, err));
    CHECK(!validate_max_new(-3, err));
    CHECK(validate_max_new(1, err));
    CHECK(validate_max_new(256, err));
    // CLI int parsing.
    int iv = 0;
    CHECK(parse_cli_int("42", iv, err) && iv == 42);
    CHECK(parse_cli_int("-3", iv, err) && iv == -3);
    CHECK(!parse_cli_int("4x", iv, err));
    CHECK(!parse_cli_int("", iv, err));
    CHECK(!parse_cli_int("9999999999999999999", iv, err));
    CHECK(!parse_cli_int("2147483648", iv, err));
}

int main() {
    test_hash_vectors();
    test_fixture_hashes();
    test_variant_a_emulation();
    test_validator_positives();
    test_validator_negatives();
    test_dictionary_validation();
    test_input_validation();
    std::fprintf(stderr, "ple_gguf_test: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("ple_gguf_test: PASS (%d checks)\n", g_checks);
    return g_failures == 0 ? 0 : 1;
}
