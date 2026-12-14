#pragma once
// Q4SM-41 review fix (audit F1 / P0): strict CPU-side validation of
// user-supplied prompt token IDs and generation lengths, shared by every
// engine entry path (CLI --ids/--ids-file/--ids-list, --dump-logits,
// serve-stdin). The GPU kernels index embedding/KV buffers with these
// values unchecked, so an out-of-vocab ID or an over-long prompt is an
// OOB access, not a soft error. Pure C++17, no CUDA; unit-tested in
// tests/ple_gguf_test.cpp.
//
// Contract (CLI paths reject, serve-stdin reports ERR and skips):
//   max_seq: 1..kMaxSupportedSeq (documented contexts are <= 1M; the cap
//     keeps max_seq+3 and friends overflow-free in int32/int64)
//   prompt: non-empty, len <= max_seq, every id in [0, vocab_size)
//   max_new: >= 1 (no token is emitted for max_new == 0)
// Len == max_seq is accepted (boundary-valid): prefill fills the KV
// exactly and decode then emits only the first token, as the existing
// cur_pos < max_seq guards already dictate.

#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <vector>

namespace q4iq {

// Strict CSV integer list: trims surrounding whitespace per item, skips
// empty items (trailing commas / blank fields, matching the historical
// parser), and rejects any non-empty item that is not one whole integer
// (trailing junk, overflow). An empty input yields an empty vector;
// emptiness is a prompt-validation concern, not a parse error.
inline bool parse_i64_csv_strict(const std::string& s, std::vector<int64_t>& out,
                                 std::string& error) {
    out.clear();
    size_t begin = 0;
    while (begin <= s.size()) {
        const size_t comma = s.find(',', begin);
        const std::string item =
            s.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
        const size_t b = item.find_first_not_of(" \t\r");
        if (b != std::string::npos) {
            const size_t e = item.find_last_not_of(" \t\r");
            const std::string tok = item.substr(b, e - b + 1);
            try {
                size_t pos = 0;
                const long long v = std::stoll(tok, &pos);
                if (pos != tok.size()) {
                    error = "malformed integer '" + tok + "' in CSV list";
                    return false;
                }
                out.push_back(static_cast<int64_t>(v));
            } catch (const std::exception&) {
                error = "malformed integer '" + tok + "' in CSV list";
                return false;
            }
        }
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    return true;
}

inline bool validate_prompt_ids(const std::vector<int64_t>& ids, int64_t max_seq,
                                int64_t vocab_size, std::string& error) {
    if (max_seq < 1) { error = "max_seq must be >= 1"; return false; }
    if (vocab_size < 1) { error = "vocab_size must be >= 1"; return false; }
    if (ids.empty()) { error = "empty prompt"; return false; }
    if (static_cast<int64_t>(ids.size()) > max_seq) {
        error = "prompt length " + std::to_string(ids.size()) +
                " exceeds max_seq " + std::to_string(max_seq);
        return false;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= vocab_size) {
            error = "token id " + std::to_string(ids[i]) + " at position " +
                    std::to_string(i) + " outside [0, " + std::to_string(vocab_size) + ")";
            return false;
        }
    }
    return true;
}

inline constexpr int64_t kMaxSupportedSeq = 4194304;

inline bool validate_max_seq(int64_t max_seq, std::string& error) {
    if (max_seq < 1) {
        error = "max_seq must be >= 1, got " + std::to_string(max_seq);
        return false;
    }
    if (max_seq > kMaxSupportedSeq) {
        error = "max_seq " + std::to_string(max_seq) +
                " exceeds supported maximum " + std::to_string(kMaxSupportedSeq);
        return false;
    }
    return true;
}

inline bool validate_max_new(int64_t max_new, std::string& error) {
    if (max_new < 1) {
        error = "max_new must be >= 1, got " + std::to_string(max_new);
        return false;
    }
    return true;
}

// Whole-string int parse for CLI flags (std::stoi throwing on garbage or
// overflow becomes a clean diagnostic instead of an uncaught exception).
inline bool parse_cli_int(const std::string& s, int& out, std::string& error) {
    try {
        size_t pos = 0;
        const long long v = std::stoll(s, &pos);
        if (pos != s.size() || v < std::numeric_limits<int>::min() ||
            v > std::numeric_limits<int>::max()) {
            error = "invalid integer '" + s + "'";
            return false;
        }
        out = static_cast<int>(v);
        return true;
    } catch (const std::exception&) {
        error = "invalid integer '" + s + "'";
        return false;
    }
}

}  // namespace q4iq
