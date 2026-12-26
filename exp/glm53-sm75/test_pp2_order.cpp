#include "glm_s24_mla.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>

// CPU differential check for the same inline code compiled into the SM75
// selector. Use the pinned oracle's libstdc++ sorting convention.
int main() {
    std::mt19937 rng(112);
    float scores[288];
    auto check = [&] {
        int order[288], got[8];
        std::iota(order,order+288,0);
        std::sort(order,order+288,[&](int i, int j) { return scores[i]>scores[j]; });
        q4iq::glm_s24::gpu::route_order::select(scores,got);
        assert(std::equal(got,got+8,order));
    };
    for (int k=0; k<10; ++k) {
        std::iota(scores,scores+288,0.f);
        scores[287-k]=scores[286-k];
        check();
        std::reverse(scores,scores+288);
        check();
    }
    // Explicit constructed tie where stable expert-ID order differs from the
    // pinned libstdc++ unstable permutation (including outside the top eight).
    std::fill(scores,scores+288,0.f);
    scores[5]=scores[7]=scores[9]=scores[11]=1.f;
    check();
    {
        int got[8];
        q4iq::glm_s24::gpu::route_order::select(scores,got);
        const int pinned[8]={5,7,9,11,198,201,197,196};
        for (int i=0;i<8;++i) assert(got[i]==pinned[i]);
    }
    // The CPU route helper (used by probes and --glm-s24-greedy) must take the
    // same tie resolver, not stable_sort.
    {
        std::array<float,288> prob{};
        std::array<float,288> bias{};
        prob[5]=prob[7]=prob[9]=prob[11]=1.f;
        int ids[8]{};
        q4iq::glm_s24::select_router(prob,bias.data(),ids);
        const int pinned[8]={5,7,9,11,198,201,197,196};
        for (int i=0;i<8;++i) assert(ids[i]==pinned[i]);
    }
    // All-equal scores exercise the full unstable permutation too.
    std::fill(scores,scores+288,1.f);
    check();
    for (int levels : {1,2,5,32,128,512,4096,1000000}) {
        for (int j=0; j<2000; ++j) {
            for (float& s : scores) s = float(rng()%levels);
            check();
        }
    }
}
