#pragma once
#include "glm_s24_head.hpp"
#include "input_validation.hpp"
#include <stdexcept>
#include <string_view>

namespace q4iq::glm_s24::gpu {
// PP2 only. The first output is predicted at the final prompt position.
#ifdef Q4IQ_S24_LONG
constexpr int pp2_positions = 512;
constexpr int pp2_outputs = 64;
#else
constexpr int pp2_positions = 144;
constexpr int pp2_outputs = 17;
#endif
static_assert(pp2_positions % 8 == 0 && pp2_positions <= 512);
static_assert(pp2_positions / 4 <= 512, "requires sparse indexer selection");

inline int token_count(std::string_view text) {
    int count = 0;
    if (!text.empty() && text.size() <= 2 && text.front() != '0') {
        for (char c : text) {
            if (c < '0' || c > '9') throw std::runtime_error("invalid greedy count");
            count = count*10 + (c-'0');
        }
        if (count <= pp2_outputs) return count;
    }
    throw std::runtime_error("expected 1 to " + std::to_string(pp2_outputs) + " greedy tokens");
}

inline std::vector<int64_t> prompt_ids(const std::string& csv, int count) {
    std::vector<int64_t> ids;
    std::string error;
    if (count < 1 || count > pp2_outputs) throw std::runtime_error("invalid greedy count");
    if (!parse_i64_csv_strict(csv,ids,error) ||
        !validate_prompt_ids(ids,pp2_positions-(count-1),vocab,error))
        throw std::runtime_error(error);
    return ids;
}

inline std::vector<int64_t> parse_request(const std::string& line, int& count) {
    const auto end = line.find(' ',4);
    if (line.compare(0,4,"GEN ") || end == std::string::npos)
        throw std::runtime_error("expected GEN count CSV");
    count = token_count(std::string_view(line).substr(4,end-4));
    return prompt_ids(line.substr(end+1),count);
}
} // namespace q4iq::glm_s24::gpu
