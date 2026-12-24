#include "glm_s24_scalar_exp.hpp"
#include <cstdio>
#include <random>
int main(){
    std::mt19937 gen(12);
    std::uniform_real_distribution<float> sample(-85.f,85.f);
    int diff=0;
    for(int i=0;i<10000000;++i) {
        float x=sample(gen);
        diff+=expf(x)!=q4iq::glm_s24::gpu::scalar_exp(x);
    }
    printf("mismatches %d\n",diff);
    return diff!=0;
}
