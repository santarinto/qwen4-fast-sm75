#include "glm_s24_pp2_input.hpp"
#include <cassert>

int main() {
    using namespace q4iq::glm_s24::gpu;
    int count = 0;
    std::string prompt = "154879";
    for (int i=1; i<128; ++i) prompt += ",1";
    assert(parse_request("GEN 17 "+prompt,count).size()==128 && count==17);
    assert(parse_request("GEN 6 1,2",count).size()==2 && count==6);
#ifdef Q4IQ_S24_LONG
    static_assert(pp2_positions == 512 && pp2_outputs == 64);
    for (int i=128; i<449; ++i) prompt += ",1";
    assert(parse_request("GEN 64 "+prompt,count).size()==449 && count==64);
    for (const auto& bad : std::vector<std::string>{"GEN 64 "+prompt+",1","GEN 65 1",
#else
    static_assert(pp2_positions == 144 && pp2_outputs == 17);
    for (const auto& bad : std::vector<std::string>{"GEN 17 "+prompt+",1","GEN 18 1",
#endif
             "GEN 0 1","GEN 01 1","GEN 1x 1","GEN 17 ","GEN 1 -1","GEN 1 154880",
             "GEN +1 2","GEN 100 1","GEN 1","GEN  1","BAD 1 1"}) {
        try { parse_request(bad,count); assert(false); }
        catch (const std::runtime_error&) {}
    }
}
