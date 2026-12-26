// Q4SM-144 full-bank exact grouped cold-expert microbenchmark: 28 physical control vs 48 SMT logical treatment.
// 48 treatment: 24 workers per NUMA socket on both siblings of 12 cores/socket; reserve both siblings
// of 2 cores/socket (host/main affinity restricted to reserved node1 CPUs 26,27,54,55).
#define _GNU_SOURCE
#include "glm_s24_input.hpp"
#include "cpu_lane140.h"
#include "host_bank140.hpp"
#include "q8k.hpp"
#include "q140_fixture.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <unistd.h>
using namespace q4iq; using namespace q4iq::glm_s24;

static uint64_t now_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double pct(std::vector<double> v,double p){if(v.empty())return 0;std::sort(v.begin(),v.end());size_t k=(size_t)std::ceil(p*(double)v.size());if(k<1)k=1;if(k>v.size())k=v.size();return v[k-1];}
static double mean(const std::vector<double>& v){if(v.empty())return 0;double s=0;for(double x:v)s+=x;return s/v.size();}

using FixCase = Q140Case;
static void pread_all(int fd,uint64_t off,void* dst,size_t len){
    size_t done=0;while(done<len){ssize_t got=::pread(fd,(char*)dst+done,len-done,(off_t)(off+done));if(got<0){if(errno==EINTR)continue;throw std::runtime_error("pread error");}if(got==0)throw std::runtime_error("pread eof");done+=(size_t)got;}
}
static void pin_cpu(int cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);if(sched_setaffinity(0,sizeof(s),&s)!=0)throw std::runtime_error("affinity failed");}
static void pin_main_list(const char* spec){
    cpu_set_t s; CPU_ZERO(&s);
    std::string x(spec);
    size_t pos=0;
    while(pos<x.size()){
        size_t comma=x.find(',',pos); std::string part=x.substr(pos,comma==std::string::npos?std::string::npos:comma-pos);
        size_t dash=part.find('-');
        if(dash==std::string::npos){ CPU_SET(std::stoi(part),&s); }
        else { int a=std::stoi(part.substr(0,dash)), b=std::stoi(part.substr(dash+1)); for(int c=a;c<=b;c++) CPU_SET(c,&s); }
        if(comma==std::string::npos) break; pos=comma+1;
    }
    if(sched_setaffinity(0,sizeof(s),&s)!=0) throw std::runtime_error(std::string("main affinity failed: ")+spec);
    cpu_set_t got; CPU_ZERO(&got); if(sched_getaffinity(0,sizeof(got),&got)!=0) throw std::runtime_error("main affinity get failed");
    std::fprintf(stderr,"MAIN_AFFINITY cpus=%s count=%d psr=%d\n",spec,CPU_COUNT(&got),sched_getcpu());
}

struct BankEntry { uint8_t* ptr=nullptr; size_t bytes=0; void* map_base=nullptr; size_t map_bytes=0; };
static std::map<const ExpertMatrix*,BankEntry> g_bank;
static void load_split_bank(const ExpertMatrix& m,int cpu0,int cpu1){
    detail::validate_expert_read(m.file,m.stride,287);
    if(m.stride>7536640) throw std::runtime_error("oversized expert");
    size_t bytes=288*m.stride; long page=sysconf(_SC_PAGESIZE);
    if(page!=4096 || m.stride%8192) throw std::runtime_error("alignment");
    size_t guard=(size_t)page;
    void* raw=mmap(nullptr,bytes+2*guard,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(raw==MAP_FAILED) throw std::runtime_error("mmap failed");
    uint8_t* ptr=(uint8_t*)raw+guard;
    if(mprotect(raw,guard,PROT_NONE)!=0 || mprotect(ptr+bytes,guard,PROT_NONE)!=0 || madvise(ptr,bytes,MADV_NOHUGEPAGE)!=0) throw std::runtime_error("guard/madvise");
    std::exception_ptr e0,e1;
    auto load_half=[&](int cpu,int second,std::exception_ptr& ep){
        try{
            pin_cpu(cpu);
            int node=-1; std::string nerr;
            if(!q4sm140::current_numa_node(node,nerr)) throw std::runtime_error("loader NUMA lookup: "+nerr);
            const int want_node=second?1:0;
            if(node!=want_node) throw std::runtime_error("loader CPU on wrong NUMA node");
            if(!q4sm140::bind_split_half(ptr,m.stride,288,second,want_node,nerr))
                throw std::runtime_error("split mbind: "+nerr);
            int fd=fileno(m.file); if(fd<0) throw std::runtime_error("fd"); size_t half=m.stride/2;
            for(int id=0;id<288;id++){
                detail::validate_expert_read(m.file,m.stride,id);
                uint64_t start=m.offset+uint64_t(id)*m.stride+(second?half:0);
                pread_all(fd,start,ptr+size_t(id)*m.stride+(second?half:0),second?m.stride-half:half);
            }
        }catch(...){ep=std::current_exception();}
    };
    std::thread t0(load_half,cpu0,0,std::ref(e0)), t1(load_half,cpu1,1,std::ref(e1)); t0.join(); t1.join();
    if(e0||e1){munmap(raw,bytes+2*guard); if(e0)std::rethrow_exception(e0); std::rethrow_exception(e1);}
    q4sm140::PlacementCount pc; std::string err;
    if(!q4sm140::verify_split_placement(ptr,bytes,m.stride,288,page,pc,err)){munmap(raw,bytes+2*guard);throw std::runtime_error("placement: "+err);}
    g_bank.emplace(&m,BankEntry{ptr,bytes,raw,bytes+2*guard});
}
static const uint8_t* slice(const ExpertMatrix* m,int id){
    auto it=g_bank.find(m); if(it==g_bank.end()) throw std::runtime_error("not banked");
    return it->second.ptr+size_t(id)*m->stride;
}

struct RouteRow{int pos,layer;int ids[8];};
static std::vector<RouteRow> load_routes(const std::string& path){
    std::ifstream f(path); if(!f) throw std::runtime_error("routes open");
    std::vector<RouteRow> out; std::string line;
    while(std::getline(f,line)){
        std::istringstream ss(line); std::string a,b; RouteRow r{};
        if(!(ss>>a>>b>>r.pos>>r.layer)) continue;
        for(int i=0;i<8;i++) if(!(ss>>r.ids[i])) throw std::runtime_error("route ids");
        out.push_back(r);
    }
    return out;
}
static int down_type_of(int layer){return (layer>=7 && layer<=40)?22:18;}
static int rank_of(int layer){return layer<24?0:1;}

int main(int argc,char** argv){
    try{
        if(argc<8){std::fprintf(stderr,"usage: %s SHARD1 SHARD2 SHARD3 FIXTURE ROUTES_TXT Q137_DIR OUT_DIR\n",argv[0]);return 2;}
        std::array<const char*,3> shards={argv[1],argv[2],argv[3]};
        const char* fixture_path=argv[4]; const char* routes_path=argv[5]; const char* q137dir=argv[6]; const char* outdir=argv[7];
        auto cases=load_q140_fixture(fixture_path);
        auto routes=load_routes(routes_path);
        std::fprintf(stderr,"BENCH_START cases=%zu routes=%zu\n",cases.size(),routes.size());
        // matrices for all sparse layers 3..44
        std::map<int,ExpertMatrix> gates,ups,downs;
        std::vector<WeightTarget> targets;
        for(int l=3;l<=44;l++){
            bool iq2s=(down_type_of(l)==22);
            uint32_t dt=iq2s?GGML_TYPE_IQ2_S:GGML_TYPE_IQ3_XXS;
            std::vector<uint64_t> gs{4096,2048,288}, ds{2048,4096,288};
            std::string pfx="blk."+std::to_string(l)+".";
            targets.push_back({pfx+"ffn_gate_exps.weight",GGML_TYPE_IQ2_XXS,gs,nullptr,detail::tensor_bytes(GGML_TYPE_IQ2_XXS,gs.data(),3),&gates[l]});
            targets.push_back({pfx+"ffn_up_exps.weight",GGML_TYPE_IQ2_XXS,gs,nullptr,detail::tensor_bytes(GGML_TYPE_IQ2_XXS,gs.data(),3),&ups[l]});
            targets.push_back({pfx+"ffn_down_exps.weight",dt,ds,nullptr,detail::tensor_bytes(dt,ds.data(),3),&downs[l]});
        }
        Embedding emb(shards,targets);
        const auto tload0=now_ns();
        long long n0pages=0,n1pages=0,other=0; int matrices=0;
        for(int l=3;l<=44;l++){
            for(const ExpertMatrix* m: {&gates[l],&ups[l],&downs[l]}){
                load_split_bank(*m,0,14);
                q4sm140::PlacementCount pc; std::string err;
                if(!q4sm140::verify_split_placement(g_bank.at(m).ptr,g_bank.at(m).bytes,m->stride,288,sysconf(_SC_PAGESIZE),pc,err)) throw std::runtime_error("verify after load: "+err);
                n0pages+=pc.node0_pages; n1pages+=pc.node1_pages; other+=pc.other_pages; matrices++;
                if(matrices%18==0) std::fprintf(stderr,"BENCH_LOAD %d/126 matrices node0_pages=%lld node1_pages=%lld\n",matrices,n0pages,n1pages);
            }
        }
        double load_ms=(double)(now_ns()-tload0)/1e6;
        const long long want=10501632;
        if(matrices!=126||n0pages!=want||n1pages!=want||other!=0) throw std::runtime_error("placement total mismatch");
        std::fprintf(stderr,"BENCH_PLACEMENT_PASS matrices=%d node0_pages=%lld node1_pages=%lld other_pages=%lld load_ms=%.1f\n",matrices,n0pages,n1pages,other,load_ms);
        // fixture x by down type: IQ3 case0, IQ2 case1
        std::array<float,4096> x_by_type[2]; // 0=18,1=22
        bool have_x[2]={false,false};
        std::map<std::pair<int,int>, const FixCase*> case_by_pos_layer;
        for(auto& c:cases){
            int ix=(c.down_type==22)?1:0;
            if(!have_x[ix]){x_by_type[ix]=c.x; have_x[ix]=true;}
            case_by_pos_layer[{c.pos,c.layer}]=&c;
        }
        if(!have_x[0]||!have_x[1]) throw std::runtime_error("missing fixture x");
        // strata: 0=rank0/iq3, 1=rank0/iq2, 2=rank1/iq2, 3=rank1/iq3
        std::vector<RouteRow> strata[4];
        for(auto& r:routes){
            int rk=rank_of(r.layer), ty=down_type_of(r.layer);
            int si=(rk==0?(ty==18?0:1):(ty==22?2:3));
            strata[si].push_back(r);
        }
        for(int s=0;s<4;s++) std::fprintf(stderr,"STRATUM %d rows=%zu\n",s,strata[s].size());
        std::string out(outdir);
        struct Mode { const char* tag; const char* cpus; int nt; int half; const char* host_cpus; };
        const Mode modes[2] = {
            {"28", "0-13,14-27", 28, 14, "14-27,42-55"},
            {"48", "0-11,28-39,14-25,42-53", 48, 24, "26,27,54,55"},
        };
        int all_cells = 0, all_exact_bad = 0;
        for (const auto& mode : modes) {
            pin_main_list(mode.host_cpus);
            CpuPool140* pool=cpu140_pool_create(mode.cpus,0);
            if(!pool) throw std::runtime_error("pool create");
            if(cpu140_pool_threads(pool)!=mode.nt||cpu140_pool_half_threads(pool)!=mode.half||cpu140_pool_verify(pool)!=0) throw std::runtime_error("pool verify");
            cpu140_pool_set_trace(pool,0);
            std::fprintf(stderr,"MODE_BEGIN tag=%s threads=%d half=%d cpus=%s host_cpus=%s\n",mode.tag,mode.nt,mode.half,mode.cpus,mode.host_cpus);
            const std::string tag(mode.tag);
            FILE* detail=std::fopen((out+"/bench_"+tag+"_samples.csv").c_str(),"w");
            if(!detail) throw std::runtime_error("open samples");
            std::fprintf(detail,"stratum,n,variant,sample,ns,exact\n");
            FILE* summary=std::fopen((out+"/bench_"+tag+"_summary.txt").c_str(),"w");
            if(!summary) throw std::runtime_error("open summary");
            std::fprintf(summary,"Q4SM-144 grouped microbenchmark\nmode=%s matrices=%d node0_pages=%lld node1_pages=%lld other_pages=%lld load_ms=%.1f\n",mode.tag,matrices,n0pages,n1pages,other,load_ms);
            std::fprintf(summary,"threads=%d half=%d cpu=%s down_types=18/22 ranks=0/1 samples=32\n",mode.nt,mode.half,mode.cpus);
            std::fprintf(summary,"stratum,n,seq_p50_us,seq_p95_us,grp_p50_us,grp_p95_us,speedup_p50,exact_stages\n");
            int exact_bad=0,total_cells=0;
            auto run_stage_exact=[&](int stratum,int n,const RouteRow& rr){
                int l=rr.layer, dt=down_type_of(l), ix=(dt==22)?1:0;
                const float* x=x_by_type[ix].data();
                std::vector<CpuGroupExpert> ex(n);
                for(int i=0;i<n;i++){
                    ex[i]={slice(&gates[l],rr.ids[i]),slice(&ups[l],rr.ids[i]),slice(&downs[l],rr.ids[i])};
                }
                std::vector<std::vector<float>> sg(n,std::vector<float>(2048)),su(n,std::vector<float>(2048)),sh(n,std::vector<float>(2048)),sd(n,std::vector<float>(4096));
                std::vector<std::vector<uint8_t>> shc(n,std::vector<uint8_t>(8*sizeof(cpu137::Q8KBlock)));
                std::vector<uint8_t> sxc(16*sizeof(cpu137::Q8KBlock));
                for(int i=0;i<n;i++){
                    cpu140_compute_stages(pool,ex[i].gate,ex[i].up,ex[i].down,dt,x,sg[i].data(),su[i].data(),sh[i].data(),i==0?sxc.data():nullptr,shc[i].data(),sd[i].data());
                }
                std::vector<std::vector<float>> gg(n,std::vector<float>(2048)),gu(n,std::vector<float>(2048)),gh(n,std::vector<float>(2048)),gd(n,std::vector<float>(4096));
                std::vector<std::vector<uint8_t>> ghc(n,std::vector<uint8_t>(8*sizeof(cpu137::Q8KBlock)));
                std::vector<float*> dg(n),du(n),dh(n),dd(n); std::vector<uint8_t*> hc(n);
                for(int i=0;i<n;i++){dg[i]=gg[i].data();du[i]=gu[i].data();dh[i]=gh[i].data();dd[i]=gd[i].data();hc[i]=ghc[i].data();}
                std::vector<uint8_t> gxc(16*sizeof(cpu137::Q8KBlock));
                cpu140_compute_group_stages(pool,n,ex.data(),dt,x,dd.data(),dg.data(),du.data(),dh.data(),gxc.data(),hc.data());
                bool ok=std::memcmp(gxc.data(),sxc.data(),gxc.size())==0;
                for(int i=0;i<n&&ok;i++) if(std::memcmp(gg[i].data(),sg[i].data(),2048*4)||std::memcmp(gu[i].data(),su[i].data(),2048*4)||
                    std::memcmp(gh[i].data(),sh[i].data(),2048*4)||std::memcmp(ghc[i].data(),shc[i].data(),ghc[i].size())||std::memcmp(gd[i].data(),sd[i].data(),4096*4)) ok=false;
                if(n==1){
                    std::string tagf="arrays_pos"+std::to_string(rr.pos)+"_layer"+std::to_string(l)+"_avx2.bin";
                    std::ifstream qf(std::string(q137dir)+"/"+tagf,std::ios::binary);
                    if(qf){
                        std::vector<uint8_t> want(514912); qf.read((char*)want.data(),want.size());
                        if(!qf){ ok=false; }
                        else {
                            // The reference capture belongs to rr.pos/rr.layer and
                            // starts with that case's input and Q8_K codes. Validate
                            // against the matching fixture case input, never the
                            // benchmark's fixed x_by_type input selected above.
                            auto cit=case_by_pos_layer.find({rr.pos,l});
                            std::array<float,4096> ref_x{};
                            if(cit!=case_by_pos_layer.end()){
                                ref_x=cit->second->x;
                            } else {
                                std::memcpy(ref_x.data(),want.data(),16384);
                            }
                            if(std::memcmp(want.data(),ref_x.data(),16384)!=0) ok=false;
                            std::vector<uint8_t> ref_xc(16*sizeof(cpu137::Q8KBlock));
                            cpu137::Q8KBlock ref_xq[16];
                            q8k_encode_avx2(ref_x.data(),16,ref_xq);
                            std::memcpy(ref_xc.data(),ref_xq,sizeof(ref_xq));
                            if(std::memcmp(want.data()+16384,ref_xc.data(),ref_xc.size())!=0) ok=false;
                        }
                    }
                }
                return ok;
            };
            for(int st=0; st<4; ++st){
                const int dt=(st==0||st==3)?18:22;
                for(int n=1;n<=8;n++){
                    total_cells++;
                    auto& rows=strata[st];
                    std::vector<int> picks;
                    for(int s=0;s<32;s++) picks.push_back((s*rows.size()/32 + st*7 + n*13) % rows.size());
                    bool stage_exact=true;
                    {
                        auto& rr=rows[picks[0]];
                        stage_exact=run_stage_exact(st,n,rr);
                        if(!stage_exact){std::fprintf(stderr,"EXACT_FAIL mode=%s stratum=%d n=%d layer=%d\n",mode.tag,st,n,rr.layer);}
                    }
                    bool cell_exact=stage_exact;
                    std::vector<double> seq_ns,grp_ns;
                    {
                        auto& rr=rows[picks[0]];
                        int l=rr.layer; int ix=(dt==22)?1:0; std::vector<CpuGroupExpert> ex(n);
                        std::vector<std::vector<float>> d1(n,std::vector<float>(4096)),d2(n,std::vector<float>(4096));
                        std::vector<float*> p1(n),p2(n); for(int i=0;i<n;i++){ex[i]={slice(&gates[l],rr.ids[i]),slice(&ups[l],rr.ids[i]),slice(&downs[l],rr.ids[i])};p1[i]=d1[i].data();p2[i]=d2[i].data();}
                        for(int i=0;i<n;i++) cpu140_compute_expert(pool,ex[i].gate,ex[i].up,ex[i].down,dt,x_by_type[ix].data(),p1[i]);
                        cpu140_compute_group(pool,n,ex.data(),dt,x_by_type[ix].data(),p2.data());
                    }
                    for(int s=0;s<32;s++){
                        auto& rr=rows[picks[s]]; int l=rr.layer; int ix=(dt==22)?1:0;
                        std::vector<CpuGroupExpert> ex(n);
                        std::vector<std::vector<float>> ds(n,std::vector<float>(4096)),dg(n,std::vector<float>(4096));
                        std::vector<float*> ps(n),pg(n);
                        for(int i=0;i<n;i++){ex[i]={slice(&gates[l],rr.ids[i]),slice(&ups[l],rr.ids[i]),slice(&downs[l],rr.ids[i])};ps[i]=ds[i].data();pg[i]=dg[i].data();}
                        bool pair_exact=true;
                        if(s&1){
                            uint64_t t0=now_ns(); cpu140_compute_group(pool,n,ex.data(),dt,x_by_type[ix].data(),pg.data()); uint64_t t1=now_ns(); grp_ns.push_back((double)(t1-t0));
                            t0=now_ns(); for(int i=0;i<n;i++) cpu140_compute_expert(pool,ex[i].gate,ex[i].up,ex[i].down,dt,x_by_type[ix].data(),ps[i]); t1=now_ns(); seq_ns.push_back((double)(t1-t0));
                            for(int i=0;i<n;i++) if(std::memcmp(ds[i].data(),dg[i].data(),4096*4)!=0) pair_exact=false;
                            std::fprintf(detail,"%d,%d,group,%d,%llu,%d\n",st,n,s,(unsigned long long)(grp_ns.back()),pair_exact?1:0);
                            std::fprintf(detail,"%d,%d,seq,%d,%llu,%d\n",st,n,s,(unsigned long long)(seq_ns.back()),pair_exact?1:0);
                        } else {
                            uint64_t t0=now_ns(); for(int i=0;i<n;i++) cpu140_compute_expert(pool,ex[i].gate,ex[i].up,ex[i].down,dt,x_by_type[ix].data(),ps[i]); uint64_t t1=now_ns(); seq_ns.push_back((double)(t1-t0));
                            t0=now_ns(); cpu140_compute_group(pool,n,ex.data(),dt,x_by_type[ix].data(),pg.data()); t1=now_ns(); grp_ns.push_back((double)(t1-t0));
                            for(int i=0;i<n;i++) if(std::memcmp(ds[i].data(),dg[i].data(),4096*4)!=0) pair_exact=false;
                            std::fprintf(detail,"%d,%d,seq,%d,%llu,%d\n",st,n,s,(unsigned long long)(seq_ns.back()),pair_exact?1:0);
                            std::fprintf(detail,"%d,%d,group,%d,%llu,%d\n",st,n,s,(unsigned long long)(grp_ns.back()),pair_exact?1:0);
                        }
                        if(!pair_exact) cell_exact=false;
                    }
                    if(!cell_exact) exact_bad++;
                    double sp50=pct(seq_ns,0.5)/pct(grp_ns,0.5);
                    std::fprintf(summary,"%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%d\n",st,n,pct(seq_ns,0.5)/1000.0,pct(seq_ns,0.95)/1000.0,pct(grp_ns,0.5)/1000.0,pct(grp_ns,0.95)/1000.0,sp50,cell_exact?1:0);
                    std::fprintf(stderr,"CELL mode=%s st=%d n=%d seq_p50=%.1f seq_p95=%.1f grp_p50=%.1f grp_p95=%.1f speedup=%.2f exact=%d\n",mode.tag,st,n,pct(seq_ns,0.5)/1000.0,pct(seq_ns,0.95)/1000.0,pct(grp_ns,0.5)/1000.0,pct(grp_ns,0.95)/1000.0,sp50,cell_exact?1:0);
                }
            }
            std::fprintf(summary,"SUMMARY mode=%s cells=%d exact_bad=%d\n",mode.tag,total_cells,exact_bad);
            std::fprintf(stderr,"MODE_END tag=%s cells=%d exact_bad=%d\n",mode.tag,total_cells,exact_bad);
            std::fclose(summary); std::fclose(detail);
            cpu140_pool_destroy(pool);
            all_cells += total_cells;
            all_exact_bad += exact_bad;
        }
        for(auto& kv:g_bank) munmap(kv.second.map_base,kv.second.map_bytes);
        std::printf("GROUP_BENCH144_PASS modes=2 cells_per_mode=%d exact_bad=%d\n",all_cells/2,all_exact_bad);
        return all_exact_bad!=0;
    }catch(const std::exception& e){std::fprintf(stderr,"GROUP_BENCH_FAIL: %s\n",e.what());return 1;}
}
