#include <algorithm>
#include "glm_s24_input.hpp"
#include "expert137.hpp"
#include "cpu_lane140.h"
#include <fstream>
#include <map>
#include <vector>
#include <cstdio>
#include <cstring>
using namespace q4iq; using namespace q4iq::glm_s24; using namespace cpu137;
int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s SHARD1 SHARD2 SHARD3 FIXTURE\n", argv[0]);
        return 2;
    }
  std::ifstream f(argv[4],std::ios::binary);
  char magic[8]; f.read(magic,8); uint32_t nc,res; f.read((char*)&nc,4); f.read((char*)&res,4);
  if (!f || std::memcmp(magic,"Q140FIX1",8) || !nc || nc>1024) return 2;
  std::array<float,4096> x{}; std::array<int,8> ids{}; std::array<float,8> w{};
  std::array<float,288> prob{},bias{};
  bool found=false;
  for(uint32_t c=0;c<nc;c++){
    int h[4]; f.read((char*)h,16);
    f.read((char*)x.data(),4096*4); f.read((char*)prob.data(),288*4); f.read((char*)bias.data(),288*4); f.read((char*)w.data(),8*4); f.read((char*)ids.data(),8*4);
    if (!f) return 2;
    if (h[1]==4 && h[2]==18) { found=true; break; }
  }
  if (!found) return 2;
  std::array<const char*,3> sh={argv[1],argv[2],argv[3]};
  ExpertMatrix gate,up,down; std::vector<WeightTarget> extra;
  std::vector<uint64_t> gs{4096,2048,288}, ds{2048,4096,288};
  extra.push_back({"blk.4.ffn_gate_exps.weight",GGML_TYPE_IQ2_XXS,gs,nullptr,detail::tensor_bytes(GGML_TYPE_IQ2_XXS,gs.data(),3),&gate});
  extra.push_back({"blk.4.ffn_up_exps.weight",GGML_TYPE_IQ2_XXS,gs,nullptr,detail::tensor_bytes(GGML_TYPE_IQ2_XXS,gs.data(),3),&up});
  extra.push_back({"blk.4.ffn_down_exps.weight",GGML_TYPE_IQ3_XXS,ds,nullptr,detail::tensor_bytes(GGML_TYPE_IQ3_XXS,ds.data(),3),&down});
  Embedding emb(sh,extra);
  int id=ids[4];
  std::vector<uint8_t> rg(gate.stride),ru(up.stride),rd(down.stride);
  gate.pread_into(id,rg.data(),rg.size()); up.pread_into(id,ru.data(),ru.size()); down.pread_into(id,rd.data(),rd.size());
  for (const auto* bytes : {&rg, &ru, &rd}) {
    if (std::all_of(bytes->begin(), bytes->end(), [](uint8_t b){ return b==0; })) {
      std::fprintf(stderr, "empty expert slice, check sparse shard coverage\n");
      return 2;
    }
  }
  std::vector<float> g1(2048),u1(2048),h1(2048),d1(4096),g2(2048),u2(2048),h2(2048),d2(4096);
  std::vector<uint8_t> xc1(16*292),hc1(8*292),xc2(16*292),hc2(8*292);
  Q8KBlock xq[16],hq[8];
  q8k_encode_avx2(x.data(),16,xq);
  project_avx2<16,16,2048>(rg.data(),rg.size(),xq,g1.data());
  project_avx2<16,16,2048>(ru.data(),ru.size(),xq,u1.data());
  swiglu_avx2(g1.data(),u1.data(),h1.data(),2048);
  q8k_encode_avx2(h1.data(),8,hq);
  project_avx2<18,8,4096>(rd.data(),rd.size(),hq,d1.data());
  CpuPool140* p=cpu140_pool_create("0,2,4,6",4);
  if(!p){puts("pool create fail");return 2;}
  const int verified=cpu140_pool_verify(p);
  printf("threads=%d half=%d verify=%d\n",cpu140_pool_threads(p),cpu140_pool_half_threads(p),verified);
  cpu140_compute_stages(p,rg.data(),ru.data(),rd.data(),18,x.data(),g2.data(),u2.data(),h2.data(),xc2.data(),hc2.data(),d2.data());
  memcpy(xc1.data(),xq,sizeof(xq)); memcpy(hc1.data(),hq,sizeof(hq));
  int bad=0;
  auto chk=[&](const char* n,const void*a,const void*b,size_t bytes){size_t d=0,fd=bytes;const unsigned char*pa=(const unsigned char*)a,*pb=(const unsigned char*)b;for(size_t i=0;i<bytes;i++){if(pa[i]!=pb[i]){if(fd==bytes)fd=i;d++;}} if(d){printf("%s bad diffs=%zu first=%zu\n",n,d,fd);bad++;}};
  chk("gate",g1.data(),g2.data(),2048*4);
  chk("up",u1.data(),u2.data(),2048*4);
  chk("hidden",h1.data(),h2.data(),2048*4);
  chk("down",d1.data(),d2.data(),4096*4);
  chk("xcodes",xc1.data(),xc2.data(),16*292);
  chk("hcodes",hc1.data(),hc2.data(),8*292);
  cpu140_pool_destroy(p);
  printf("CPU_POOL_SELFTEST bad=%d verify=%d\n",bad,verified);
  return bad!=0 || verified!=0;
}
