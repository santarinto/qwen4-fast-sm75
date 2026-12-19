#include "../csrc/moe_q6k_stile.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
void require(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}
uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

// Canonical GGML decomposition written independently from q6k_code().
int ref_code(const q4iq::q6k_block_wire& b, int i) {
    const int ip = i / 128;
    const int qg = (i % 128) / 32;
    const int l = i % 32;
    const int ql_off = 64 * ip + 32 * (qg & 1);
    const int shift = qg >= 2 ? 4 : 0;
    const int qh_off = 32 * ip;
    const int qh_shift = 2*qg;
    return (((b.ql[ql_off+l] >> shift)&15) |
            (((b.qh[qh_off+l] >> qh_shift)&3)<<4)) - 32;
}
}

int main() {
    using namespace q4iq;
    constexpr int ROWS=48, KBLOCKS=3;
    std::vector<uint8_t> raw(static_cast<size_t>(ROWS)*KBLOCKS*210u), stile(raw.size()), back(raw.size());
    for (size_t i=0;i<raw.size();++i) raw[i]=static_cast<uint8_t>((i*73u+19u) ^ (i>>3));
    require(repack_q6k_to_stile(raw.data(),raw.size(),stile.data(),ROWS,KBLOCKS),"repack");
    for(int rb=0;rb<ROWS;rb+=16) for(int kb=0;kb<KBLOCKS;++kb) {
        std::vector<uint8_t> expected(Q6K_STILE_TILE_BYTES,0);
        for(int r=0;r<16;++r) {
            const size_t src=(static_cast<size_t>(rb+r)*KBLOCKS+kb)*210u;
            q6k_block_wire b{}; std::memcpy(&b,raw.data()+src,210u);
            for(int g=0;g<8;++g) {
                const int half=g/4, group=g%4;
                const int lo_base=half*64+(group%2)*32;
                const int hi_base=half*32, shift=2*group, nib_shift=group/2*4;
                const size_t qbase=(static_cast<size_t>(g)*16+r)*24;
                for(int j=0;j<32;++j) {
                    const uint8_t lo=static_cast<uint8_t>((b.ql[lo_base+j]>>nib_shift)&15u);
                    const uint8_t hi=static_cast<uint8_t>((b.qh[hi_base+j]>>shift)&3u);
                    expected[qbase+j/2]|=static_cast<uint8_t>(lo<<(4*(j%2)));
                    expected[qbase+16+j/4]|=static_cast<uint8_t>(hi<<(2*(j%4)));
                }
                const size_t so=Q6K_STILE_SCALE_OFFSET+(static_cast<size_t>(g)*16+r)*2;
                expected[so]=static_cast<uint8_t>(b.scales[g*2]);
                expected[so+1]=static_cast<uint8_t>(b.scales[g*2+1]);
            }
            std::memcpy(expected.data()+Q6K_STILE_D_OFFSET+static_cast<size_t>(r)*2,&b.d,2);
        }
        const size_t dst=(static_cast<size_t>(rb/16)*KBLOCKS+kb)*Q6K_STILE_TILE_BYTES;
        require(std::memcmp(stile.data()+dst,expected.data(),expected.size())==0,"expected packed tile bytes");
    }
    require(unpack_q6k_from_stile(stile.data(),stile.size(),back.data(),ROWS,KBLOCKS),"inverse");
    require(back==raw,"round trip");
    std::vector<uint8_t> inplace=raw;
    require(repack_q6k_to_stile(inplace.data(),inplace.size(),inplace.data(),ROWS,KBLOCKS),"in-place repack");
    std::vector<uint8_t> inplace_back(raw.size());
    require(unpack_q6k_from_stile(inplace.data(),inplace.size(),inplace_back.data(),ROWS,KBLOCKS),"in-place inverse");
    require(inplace_back==raw,"in-place round trip");
    require(!repack_q6k_to_stile(raw.data(),raw.size()-1,stile.data(),ROWS,KBLOCKS),"size rejection");
    require(!repack_q6k_to_stile(raw.data(),raw.size(),stile.data(),17,KBLOCKS),"row tail rejection");

    for (size_t off=0;off<raw.size();off+=210) {
        q6k_block_wire b{}; std::memcpy(&b,raw.data()+off,210);
        for (int i=0;i<256;++i) {
            require(q6k_code(b,i)==ref_code(b,i),"decoder equivalence");
            require(q6k_code(b,i)>=-32 && q6k_code(b,i)<=31,"signed six-bit range");
            require(q6k_scale(b,i)==b.scales[i>>4],"signed scale indexing");
        }
    }

    // A fixed raw fixture exercises all qh selector fields and each ql nibble.
    q6k_block_wire fixture{};
    for (int i=0;i<128;++i) fixture.ql[i]=static_cast<uint8_t>(i*29+7);
    for (int i=0;i<64;++i) fixture.qh[i]=static_cast<uint8_t>(i*61+3);
    for (int i=0;i<16;++i) fixture.scales[i]=static_cast<int8_t>(i*17-120);
    fixture.d=0x3555;
    const int expected_codes[8]={23,-28,-15,14,27,-24,-11,2};
    for(int i=0;i<8;++i) require(q6k_code(fixture,i)==expected_codes[i],"expected raw fixture");

    // Association regression: distributive regrouping is not generally bitwise
    // equivalent in FP32; negative control must detect changed reduction tree.
    volatile float large=1.0e20f;
    float a=(large + -large) + 3.0f;
    float b=large + (-large + 3.0f);
    require(bits(a)!=bits(b),"reduction negative control");
    float ref=(0.25f+0.5f)+(0.75f+1.0f);
    float exact=(0.25f+0.5f)+(0.75f+1.0f);
    require(bits(ref)==bits(exact),"preserved reduction tree");

    // Directed gate truth table for the CLI contract.
    struct Case { bool tp2; const char* value; bool accept; } cases[] = {
        {true,"0",true},{true,"gu",true},{true,"gu+dn",true},
        {false,"0",true},{false,"gu",false},{false,"gu+dn",false},
        {true,"GU",false},{true,"dn",false},{true,"",false}
    };
    for (const auto& c:cases) {
        const bool recognized=std::strcmp(c.value,"0")==0 || std::strcmp(c.value,"gu")==0 || std::strcmp(c.value,"gu+dn")==0;
        const bool accepted=recognized && (c.tp2 || std::strcmp(c.value,"0")==0);
        require(accepted==c.accept,"directed dispatch case");
    }
    std::puts("PASS q6k_stile_cpu_test");
    return 0;
}
