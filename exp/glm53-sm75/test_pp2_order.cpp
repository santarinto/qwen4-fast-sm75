#include "glm_s24_route_order.hpp"

#include <algorithm>
#include <cassert>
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
    for (int levels : {1,2,5,32,128,512,4096,1000000}) {
        for (int j=0; j<2000; ++j) {
            for (float& s : scores) s = float(rng()%levels);
            check();
        }
    }
}
