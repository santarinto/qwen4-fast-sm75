#include "glm_s24_cache.hpp"
#include "glm_s24_placement.hpp"
#include <cassert>
#include <random>

using namespace q4iq::glm_s24;
int main() {
    ExpertPlacement p;
    for (int i=0; i<16; ++i) assert(p.locate(i,false,true)==i);
    assert(p.locate(16,false,true)==-1);
    assert(p.locate(3,true,false)==3);
    assert(p.locate(3,false,false)==-1);
    assert(p.locate(19,false,true)==3);

    // Verify persistent cache contents across repeated prefill/decode
    // transitions including immediate reuse of a logical or physical slot.
    p = {};
    ExpertSlots slots;
    slots.configure(96,true);
    int home[96]{}, peer[16]{};
    std::mt19937 rng(118);
    for (int step=0; step<10000; ++step) {
        int misses = 0;
        for (int k=0; k<8; ++k) {
            int id = rng()%288;
            auto [slot,hit] = slots.access(id);
            int remote = p.locate(slot,hit,step%16>=4 && !hit && misses++%2==0);
            int& where = remote<0 ? home[slot] : peer[remote];
            if (hit) assert(where==id);
            else where=id;
        }
        unsigned mask = 0;
        for (auto x : p.remote) if (x) {
            unsigned bit = 1u<<(x-1);
            assert(!(mask & bit));
            mask |= bit;
        }
        assert(mask==p.used);
    }
}
