#include "glm_s24_pp2_input.hpp"
#include <cassert>

int main() {
    using namespace q4iq::glm_s24::gpu;
    int count = 0;
    std::string prompt = "154879";
    for (int i=1; i<128; ++i) prompt += ",1";
    assert(parse_request("GEN 17 "+prompt,count).size()==128 && count==17);
    assert(parse_request("GEN 6 1,2",count).size()==2 && count==6);
    for (const auto& bad : std::vector<std::string>{"GEN 17 "+prompt+",1","GEN 18 1",
             "GEN 0 1","GEN 01 1","GEN 1x 1","GEN 17 ","GEN 1 -1","GEN 1 154880",
             "GEN +1 2","GEN 100 1","GEN 1","GEN  1","BAD 1 1"}) {
        try { parse_request(bad,count); assert(false); }
        catch (const std::runtime_error&) {}
    }
}
