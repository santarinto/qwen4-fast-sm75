#pragma once
// Q4SM-41 Step 1: strict GGUF v3 (little-endian) validator for the dedicated
// single-tensor PLE (per-layer token embedding) table, plus the pure-CPU
// checks of the hash dictionaries that address it. No CUDA here: the engine
// runs this before the multi-GiB pinned allocation so a truncated or
// unsupported table fails cheaply instead of as a bad cast or a div-by-zero
// deep inside the loader (the old find_gguf_first_tensor_offset behaviour).
//
// Accepted tables (explicit switch before any ggml_blck_size call):
//   IQ4_NL (20, default/control), Q8_0 (8), BF16 (30), F16 (1), rank 2,
//   ne = [128, rows]. `rows` may be PLE_N_ROWS (includes the 498 physical
//   padding rows past the dictionaries) or the dictionary end
//   (PLE_N_ROWS - 498 for R1, as in the stand's Q4 file); the joint bound
//   rows >= last dictionary end is enforced by validate_ple_hash_arrays
//   against the .q4iq dictionaries, not here. split.* metadata is parsed
//   but never required to match this file (split.tensors.count counts the
//   whole split/chapter, e.g. 882/912 while nt == 1 here).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "model_format_iq.hpp"

#if defined(_WIN32) && !defined(fseeko)
#define fseeko _fseeki64
#define ftello _ftelli64
#endif

namespace q4iq {

struct PleDesc {
    GgmlType type     = GGML_TYPE_IQ4_NL;
    uint64_t data_off = 0;  // absolute file offset of the tensor bytes
    uint64_t bytes    = 0;  // rows * row_bytes (checked)
    uint64_t rows     = 0;  // ne[1] as stored in the file
    uint32_t row_bytes = 0; // (ne[0]/blck) * type_size
};

inline bool ple_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool ple_checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    out = a + b;
    return out >= a;
}

// Checked 64-bit file size; leaves the stream positioned at offset 0.
inline bool ple_file_size(FILE* f, uint64_t& out, std::string& error) {
    if (!f) { error = "ple_file_size: null FILE*"; return false; }
    if (fseeko(f, 0, SEEK_END) != 0) { error = "ple_file_size: seek-to-end failed"; return false; }
    const int64_t end = ftello(f);
    if (end < 0) { error = "ple_file_size: tell failed"; return false; }
    if (fseeko(f, 0, SEEK_SET) != 0) { error = "ple_file_size: seek-to-start failed"; return false; }
    out = static_cast<uint64_t>(end);
    return true;
}

namespace ple_detail {

constexpr uint64_t kMaxHeaderBytes = 1ULL << 20;  // dedicated PLE headers are ~1 KiB
constexpr uint64_t kMaxKvCount     = 4096;         // dedicated PLE files carry a handful
constexpr uint64_t kMaxStringBytes = 1ULL << 20;

// GGUF metadata value kinds (gguf.md); 9 = ARRAY.
struct Reader {
    FILE* f = nullptr;
    uint64_t size = 0;   // logical file size used for every bounds check
    uint64_t pos = 0;
    std::string error;

    bool fail(const std::string& what) {
        if (error.empty()) error = what;
        return false;
    }
    uint64_t remaining() const { return size - pos; }

    bool read_exact(void* dst, uint64_t n) {
        if (n > remaining()) return fail("unexpected end of file");
        if (n == 0) return true;
        if (std::fread(dst, 1, static_cast<size_t>(n), f) != static_cast<size_t>(n))
            return fail("short read");
        pos += n;
        return true;
    }
    bool skip(uint64_t n) {
        if (n > remaining()) return fail("unexpected end of file");
        if (n == 0) return true;
        if (fseeko(f, static_cast<int64_t>(n), SEEK_CUR) != 0) return fail("seek failed");
        pos += n;
        return true;
    }
    bool u32(uint32_t& v) {
        uint8_t b[4];
        if (!read_exact(b, 4)) return false;
        v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
            (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
        return true;
    }
    bool u64(uint64_t& v) {
        uint8_t b[8];
        if (!read_exact(b, 8)) return false;
        v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<uint64_t>(b[i]);
        return true;
    }
    bool str(std::string& s) {
        uint64_t len = 0;
        if (!u64(len)) return false;
        if (len > kMaxStringBytes) return fail("string length exceeds header budget");
        if (len > remaining()) return fail("string overruns file");
        s.assign(static_cast<size_t>(len), '\0');
        return read_exact(s.empty() ? nullptr : &s[0], len);
    }
};

// Fixed byte width of a scalar GGUF value kind; 0 = variable/unsupported.
inline uint64_t scalar_bytes(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;   // UINT8 INT8 BOOL
        case 2: case 3: return 2;           // UINT16 INT16
        case 4: case 5: case 6: return 4;   // UINT32 INT32 FLOAT32
        case 10: case 11: case 12: return 8;  // UINT64 INT64 FLOAT64
        default: return 0;                  // 8 STRING, 9 ARRAY, others: no
    }
}

inline bool skip_value(Reader& r, uint32_t vt, int depth, uint64_t header_limit = kMaxHeaderBytes) {
    if (vt == 8) {  // STRING
        std::string s;
        return r.str(s);
    }
    if (vt == 9) {  // ARRAY: no nesting (GGUF forbids array-of-array)
        if (depth > 0) return r.fail("nested GGUF array");
        uint32_t et = 0;
        uint64_t n = 0;
        if (!r.u32(et) || !r.u64(n)) return false;
        if (et == 9 || et > 12) return r.fail("unsupported GGUF array element type");
        const uint64_t esz = scalar_bytes(et);
        if (esz != 0) {
            uint64_t bytes = 0;
            if (!ple_checked_mul_u64(n, esz, bytes)) return r.fail("GGUF array size overflow");
            if (bytes > r.remaining()) return r.fail("GGUF array overruns file");
            return r.skip(bytes);
        }
        for (uint64_t i = 0; i < n; ++i) {
            if (!skip_value(r, et, depth + 1, header_limit)) return false;  // STRING elements
            if (r.pos > header_limit) return r.fail("GGUF header exceeds budget");
        }
        return true;
    }
    const uint64_t sz = scalar_bytes(vt);
    if (sz == 0) return r.fail("unsupported GGUF value type");
    return r.skip(sz);
}

inline const char* type_name(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F16: return "F16";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        case GGML_TYPE_BF16: return "BF16";
        default: return "?";
    }
}

}  // namespace ple_detail

// Parse and validate a dedicated PLE GGUF. `file_size` is the logical size
// used for all bounds arithmetic (production: ple_file_size of the same
// stream; tests may pass a logical full size with a header-only stream).
// `max_rows` bounds ne[1] (production: PLE_N_ROWS; synthetic fixtures pass
// their mini-table row count). On failure `error` names the type, dims and
// the expected interval vs the actual file size; nothing is allocated for
// the table itself here.
inline bool parse_ple_gguf(FILE* f, uint64_t file_size, PleDesc& out,
                           std::string& error, uint64_t max_rows = PLE_N_ROWS) {
    using namespace ple_detail;
    Reader r;
    r.f = f;
    r.size = file_size;
    auto fail = [&](const std::string& what) {
        error = r.error.empty() ? what : r.error;
        return false;
    };

    char magic[4]{};
    if (!r.read_exact(magic, 4)) return fail("truncated GGUF header");
    if (std::memcmp(magic, "GGUF", 4) != 0) return fail("bad magic (not a GGUF file)");
    uint32_t version = 0;
    if (!r.u32(version)) return fail("truncated GGUF header");
    if (version != 3)
        return fail("unsupported GGUF version " + std::to_string(version) +
                    " (only v3 little-endian is supported)");
    uint64_t nt = 0, nkv = 0;
    if (!r.u64(nt) || !r.u64(nkv)) return fail("truncated GGUF header");
    if (nt != 1)
        return fail("PLE GGUF must contain exactly one tensor (nt=" + std::to_string(nt) +
                    "); multi-tensor containers are unsupported");
    if (nkv > kMaxKvCount || nkv > r.remaining() / 13)
        return fail("implausible GGUF metadata count nkv=" + std::to_string(nkv));

    uint64_t alignment = 32;  // GGUF default
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(nkv));
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string key;
        if (!r.str(key)) return fail("truncated GGUF key at end of header");
        for (const std::string& seen : keys)
            if (seen == key) return fail("duplicate GGUF metadata key '" + key + "'");
        keys.push_back(key);
        uint32_t vt = 0;
        if (!r.u32(vt)) return fail("truncated GGUF value type for key '" + key + "'");
        if (key == "general.alignment") {
            if (vt != 4)
                return fail("general.alignment must be UINT32");
            uint32_t a = 0;
            if (!r.u32(a)) return fail("truncated general.alignment");
            if (a < 8 || (a & (a - 1)) != 0)
                return fail("general.alignment must be a power of two >= 8, got " +
                            std::to_string(a));
            alignment = a;
        } else if (!skip_value(r, vt, 0)) {
            return fail("bad GGUF value for key '" + key + "'");
        }
        if (r.pos > kMaxHeaderBytes) return fail("GGUF header exceeds budget");
    }

    std::string name;
    if (!r.str(name)) return fail("truncated tensor name");
    if (name != "per_layer_token_embd.weight")
        return fail("unexpected PLE tensor name '" + name +
                    "' (expected per_layer_token_embd.weight)");
    uint32_t ndim = 0;
    if (!r.u32(ndim)) return fail("truncated tensor ndim");
    if (ndim != 2)
        return fail("PLE tensor must be rank 2, got ndim=" + std::to_string(ndim));
    uint64_t ne0 = 0, ne1 = 0;
    if (!r.u64(ne0) || !r.u64(ne1)) return fail("truncated tensor shape");
    if (ne0 != static_cast<uint64_t>(PLE_HEAD_DIM))
        return fail("PLE tensor ne[0] must be 128, got " + std::to_string(ne0));
    if (ne1 == 0 || ne1 > max_rows)
        return fail("PLE tensor ne[1]=" + std::to_string(ne1) +
                    " outside [1, " + std::to_string(max_rows) + "]");
    uint32_t ttype = 0;
    uint64_t toff = 0;
    if (!r.u32(ttype) || !r.u64(toff)) return fail("truncated tensor type/offset");
    if (r.pos > kMaxHeaderBytes) return fail("GGUF header exceeds budget");

    // Explicit type switch BEFORE ggml_blck_size: unknown types never reach
    // the size tables (the old loader divided by a zero blck_size there).
    uint32_t blck = 0, tsize = 0;
    switch (ttype) {
        case GGML_TYPE_IQ4_NL: blck = 32; tsize = 18; break;  // 72 B/row
        case GGML_TYPE_Q8_0:   blck = 32; tsize = 34; break;  // 136 B/row
        case GGML_TYPE_BF16:   blck = 1;  tsize = 2;  break;  // 256 B/row
        case GGML_TYPE_F16:    blck = 1;  tsize = 2;  break;  // 256 B/row
        default:
            return fail("unsupported PLE tensor type id " + std::to_string(ttype) +
                        " (only IQ4_NL=20, Q8_0=8, BF16=30, F16=1)");
    }
    if (ne0 % blck != 0)
        return fail("PLE ne[0] not a multiple of the block size");
    uint64_t row_bytes64 = 0, bytes = 0;
    if (!ple_checked_mul_u64(ne0 / blck, tsize, row_bytes64) || row_bytes64 > UINT32_MAX ||
        !ple_checked_mul_u64(ne1, row_bytes64, bytes))
        return fail("PLE tensor size overflow");
    if (toff % alignment != 0)
        return fail("PLE tensor offset " + std::to_string(toff) +
                    " is not a multiple of general.alignment " + std::to_string(alignment));

    const uint64_t pad = (alignment - (r.pos % alignment)) % alignment;
    uint64_t data_start = 0;
    if (!ple_checked_add_u64(r.pos, pad, data_start))
        return fail("PLE data offset overflow");
    uint64_t data_off = 0, end = 0;
    if (!ple_checked_add_u64(data_start, toff, data_off) ||
        !ple_checked_add_u64(data_off, bytes, end))
        return fail("PLE interval overflow");
    const std::string where = "type=" + std::to_string(ttype) + "(" + type_name(ttype) +
        ") ne=[" + std::to_string(ne0) + "," + std::to_string(ne1) + "]";
    if (end > file_size)
        return fail("PLE table truncated: " + where + " needs interval [" +
                    std::to_string(data_off) + ", " + std::to_string(end) +
                    ") but file_size=" + std::to_string(file_size));
    if (file_size != end) {
        // Standard GGUF writers pad the final tensor with zeros exactly to
        // the alignment boundary; accept only that exact pad (file_size ==
        // align_up(end, alignment)) and keep rejecting truncation and any
        // shorter/longer/unrelated trailing data.
        const uint64_t pad = (alignment - (end % alignment)) % alignment;
        uint64_t aligned_end = 0;
        if (!ple_checked_add_u64(end, pad, aligned_end) || file_size != aligned_end)
            return fail("PLE table size mismatch: " + where + " ends at " +
                        std::to_string(end) + " but file_size=" + std::to_string(file_size) +
                        " (expected exact end or zero padding to " +
                        std::to_string(aligned_end) + ")");
        if (fseeko(f, static_cast<int64_t>(end), SEEK_SET) != 0)
            return fail("cannot seek to final padding");
        uint8_t chunk[4096];
        uint64_t left = pad;
        while (left > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(left, sizeof(chunk)));
            if (std::fread(chunk, 1, want, f) != want)
                return fail("short read in final padding");
            for (size_t i = 0; i < want; ++i)
                if (chunk[i] != 0) return fail("non-zero final alignment padding");
            left -= want;
        }
    }

    out.type = static_cast<GgmlType>(ttype);
    out.data_off = data_off;
    out.bytes = bytes;
    out.rows = ne1;
    out.row_bytes = static_cast<uint32_t>(row_bytes64);
    return true;
}

// Path convenience wrapper (open + size + parse + close) for tests/tools.
inline bool parse_ple_gguf_file(const std::string& path, PleDesc& out,
                                std::string& error, uint64_t max_rows = PLE_N_ROWS) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { error = "cannot open PLE GGUF '" + path + "'"; return false; }
    uint64_t size = 0;
    bool ok = ple_file_size(f, size, error) && parse_ple_gguf(f, size, out, error, max_rows);
    std::fclose(f);
    return ok;
}

// Validate the .q4iq hash dictionaries against a table row count:
// every head needs 0 <= off and 0 < vsz with off+vsz <= rows, and the
// dictionary intervals must not overlap. Padding rows past the last
// dictionary end (up to PLE_N_ROWS) are allowed. Multipliers are
// range-checked so token*multiplier cannot overflow int64 for any token
// id below VOCAB_SIZE (the device hash uses signed 64-bit products; R1
// multipliers ~2.4e13 sit well inside the ~3.7e13 bound).
inline bool validate_ple_hash_arrays(const int64_t* multipliers, const int64_t* offsets,
                                     const int64_t* vocab_sizes, int64_t n_rows,
                                     std::string& error) {
    if (!multipliers || !offsets || !vocab_sizes) {
        error = "PLE dictionaries: null array";
        return false;
    }
    constexpr int64_t kMaxMultiplier = std::numeric_limits<int64_t>::max() / VOCAB_SIZE;
    for (int i = 0; i < 3; ++i) {
        if (multipliers[i] > kMaxMultiplier || multipliers[i] < -kMaxMultiplier) {
            error = "PLE multiplier " + std::to_string(i) + " out of range: " +
                    std::to_string(multipliers[i]);
            return false;
        }
    }
    if (n_rows <= 0) { error = "PLE dictionaries: non-positive row count"; return false; }
    for (int h = 0; h < PLE_NUM_HEADS; ++h) {
        const int64_t off = offsets[h], vsz = vocab_sizes[h];
        if (vsz <= 0) {
            error = "PLE dictionary head " + std::to_string(h) + ": vocab_size <= 0";
            return false;
        }
        if (off < 0 || off > n_rows - vsz) {
            error = "PLE dictionary head " + std::to_string(h) + ": [off=" +
                    std::to_string(off) + ", vsz=" + std::to_string(vsz) +
                    ") outside [0, " + std::to_string(n_rows) + ")";
            return false;
        }
    }
    for (int a = 0; a < PLE_NUM_HEADS; ++a)
        for (int b = a + 1; b < PLE_NUM_HEADS; ++b) {
            const int64_t a0 = offsets[a], a1 = a0 + vocab_sizes[a];
            const int64_t b0 = offsets[b], b1 = b0 + vocab_sizes[b];
            if (a0 < b1 && b0 < a1) {
                error = "PLE dictionaries: heads " + std::to_string(a) + " and " +
                        std::to_string(b) + " overlap";
                return false;
            }
        }
    return true;
}

}  // namespace q4iq
