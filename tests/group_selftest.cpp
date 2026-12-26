#include <algorithm>
#include "glm_s24_input.hpp"
#include "cpu_lane140.h"
#include "q8k.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
using namespace q4iq; using namespace q4iq::glm_s24;

template<typename T>
static void rv(std::ifstream& f, T* p, size_t n){ f.read((char*)p, std::streamsize(n*sizeof(T))); if(!f) throw std::runtime_error("short fixture"); }
struct Case { int pos, layer, down_type; std::array<float,4096> x; std::array<int,8> ids; };
static std::vector<Case> load(const char* path){
    std::ifstream f(path, std::ios::binary); char magic[8]; f.read(magic,8);
    if (!f || std::memcmp(magic,"Q140FIX1",8)) throw std::runtime_error("magic");
    uint32_t nc,res; rv(f,&nc,1); rv(f,&res,1);
    if (!nc || nc>1024) throw std::runtime_error("invalid fixture count");
    std::vector<Case> v(nc);
    std::array<float,288> prob{},bias{}; std::array<float,8> w{};
    for(uint32_t i=0;i<nc;i++){
        int h[4]; rv(f,h,4); v[i].pos=h[0]; v[i].layer=h[1]; v[i].down_type=h[2];
        if (h[1]<3 || h[1]>=45 || h[2]!=((h[1]>=7 && h[1]<=40) ? 22 : 18))
            throw std::runtime_error("invalid layer or down format");
        rv(f,v[i].x.data(),4096); rv(f,prob.data(),288); rv(f,bias.data(),288); rv(f,w.data(),8); rv(f,v[i].ids.data(),8);
    }
    return v;
}
int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s SHARD1 SHARD2 SHARD3 FIXTURE\n", argv[0]);
        return 2;
    }
    try {
        auto cases=load(argv[4]);
        std::set<int> layers; for(auto&c:cases) layers.insert(c.layer);
        std::vector<WeightTarget> extra;
        std::map<int,ExpertMatrix> gates, ups, downs;
        for(int l: layers){
            bool iq2s = (l>=7 && l<=40);
            uint32_t dt = iq2s ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_XXS;
            std::vector<uint64_t> gs{4096,2048,288}, ds{2048,4096,288};
            std::string pfx="blk."+std::to_string(l)+".";
            extra.push_back({pfx+"ffn_gate_exps.weight",GGML_TYPE_IQ2_XXS,gs,nullptr,detail::tensor_bytes(GGML_TYPE_IQ2_XXS,gs.data(),3),&gates[l]});
            extra.push_back({pfx+"ffn_up_exps.weight",GGML_TYPE_IQ2_XXS,gs,nullptr,detail::tensor_bytes(GGML_TYPE_IQ2_XXS,gs.data(),3),&ups[l]});
            extra.push_back({pfx+"ffn_down_exps.weight",dt,ds,nullptr,detail::tensor_bytes(dt,ds.data(),3),&downs[l]});
        }
        std::array<const char*,3> sh={argv[1],argv[2],argv[3]};
        Embedding emb(sh,extra);
        CpuPool140* pool=cpu140_pool_create("0,2,4,6",4);
        if(!pool){ puts("pool fail"); return 2; }
        int bad=0;
        for(const auto& c:cases){
            const int prior_bad = bad;
            int dt=c.down_type;
            int stride_g=gates[c.layer].stride, stride_u=ups[c.layer].stride, stride_d=downs[c.layer].stride;
            std::vector<std::vector<uint8_t>> rg(8),ru(8),rd(8);
            for(int i=0;i<8;i++){
                rg[i].resize(stride_g); ru[i].resize(stride_u); rd[i].resize(stride_d);
                gates[c.layer].pread_into(c.ids[i],rg[i].data(),rg[i].size());
                ups[c.layer].pread_into(c.ids[i],ru[i].data(),ru[i].size());
                downs[c.layer].pread_into(c.ids[i],rd[i].data(),rd[i].size());
                for (const auto* bytes : {&rg[i], &ru[i], &rd[i]}) {
                    if (std::all_of(bytes->begin(), bytes->end(), [](uint8_t b){ return b==0; })) {
                        cpu140_pool_destroy(pool);
                        std::fprintf(stderr, "empty expert slice at layer %d position %d, check sparse shard coverage\n",
                                     c.layer, c.pos);
                        return 2;
                    }
                }
            }
            // sequential reference stage bytes for each eligible expert
            std::vector<std::vector<float>> sg(8,std::vector<float>(2048)), su(8,std::vector<float>(2048)),
                shid(8,std::vector<float>(2048)), sdn(8,std::vector<float>(4096));
            std::vector<std::vector<uint8_t>> shc(8,std::vector<uint8_t>(8*sizeof(cpu137::Q8KBlock)));
            std::vector<uint8_t> sxc(16*sizeof(cpu137::Q8KBlock));
            for(int i=0;i<8;i++){
                cpu140_compute_stages(pool,rg[i].data(),ru[i].data(),rd[i].data(),dt,c.x.data(),
                    sg[i].data(),su[i].data(),shid[i].data(),i==0?sxc.data():nullptr,shc[i].data(),sdn[i].data());
            }
            for(int n=1;n<=8;n++){
                std::vector<CpuGroupExpert> ex(n);
                std::vector<std::vector<float>> dg(n,std::vector<float>(2048)),du(n,std::vector<float>(2048)),
                    dh(n,std::vector<float>(2048)),dd(n,std::vector<float>(4096));
                std::vector<float*> dgp(n),dup(n),dhp(n),ddp(n);
                std::vector<std::vector<uint8_t>> dhc(n,std::vector<uint8_t>(8*sizeof(cpu137::Q8KBlock)));
                std::vector<uint8_t*> dhcp(n);
                for(int i=0;i<n;i++){ ex[i]={rg[i].data(),ru[i].data(),rd[i].data()};
                    dgp[i]=dg[i].data(); dup[i]=du[i].data(); dhp[i]=dh[i].data(); ddp[i]=dd[i].data(); dhcp[i]=dhc[i].data(); }
                std::vector<uint8_t> gxc(16*sizeof(cpu137::Q8KBlock));
                cpu140_compute_group_stages(pool,n,ex.data(),dt,c.x.data(),ddp.data(),dgp.data(),dup.data(),dhp.data(),gxc.data(),dhcp.data());
                for(int i=0;i<n;i++){
                    if(std::memcmp(gxc.data(),sxc.data(),gxc.size())!=0) { printf("xcode mismatch case %d n=%d\n",c.layer,n); bad++; break; }
                    if(std::memcmp(dg[i].data(),sg[i].data(),2048*4)||std::memcmp(du[i].data(),su[i].data(),2048*4)||
                       std::memcmp(dh[i].data(),shid[i].data(),2048*4)||std::memcmp(dhc[i].data(),shc[i].data(),dhc[i].size())||
                       std::memcmp(dd[i].data(),sdn[i].data(),4096*4)){
                        printf("stage mismatch layer=%d pos=%d dt=%d n=%d j=%d\n",c.layer,c.pos,dt,n,i); bad++; i=n; break;
                    }
                }
            }
            if (prior_bad == bad) printf("CASE_GROUP_EXACT layer=%d pos=%d type=%d n1..8=exact\n",c.layer,c.pos,dt);
        }
        cpu140_pool_destroy(pool);
        printf("GROUP_SELFTEST bad=%d\n",bad);
        return bad!=0;
    } catch(const std::exception& e){ fprintf(stderr,"GROUP_SELFTEST_FAIL: %s\n",e.what()); return 1; }
}
