// Q4SM-42: routed-MoE prefill replay bench (plain stile vs pf stile).
//
// Replays captured per-layer routing traces (counts, ordered token/slot maps,
// route weights, Q8_1 codes/ds of the mixed input) through the two routed
// kernel families of csrc/kernels_iq_w4.cuh:
//   plain: k_moe_gu_silu_s8tc_stile / k_moe_down_s8tc_stile   (5184-5337)
//   pf:    k_moe_gu_silu_s8tc_pf_stile / k_moe_down_s8tc_pf_stile (5341-5529)
// Expert weights are loaded from a .q4iq pack (same host repack to stile tiles
// as the engine) one layer at a time. No engine state, PLE, KV or drafter is
// involved; all paths are command-line arguments.
//
// Trace format (little-endian, produced by an instrumented capture run):
//   u64 magic 0x3152543234534D51
//   per record: i32 layer, pos, B, n_act, has_q8, gu_type, dn_type,
//               i64 up_off, dn_off, i32 exp_off[257], i32 act_exp[n_act],
//               i32 sorted_tok[8*B], i32 sorted_slot[8*B], f32 topk_w[8*B],
//               u8 q8[B*64*36] if has_q8
//
// Timing: CUDA events, warmup + >=30 samples per cell (median reported),
// variants alternated AB/BA. Merged rows (M=128/256/512) add a device-side
// list-merge kernel (256-expert scan + stable segment copy, single block)
// and, for pf, a tile-list build kernel; those list costs are timed with
// events and included in the merged totals; pf variants additionally pay the
// tile-list build (pf kernels consume tile lists, plain kernels do not).
// The router/group kernel that produces the per-slice lists exists in every
// variant and is excluded.
//
// Build (sm_75 example):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
//     tests/sm75_moe_replay_bench.cu -o moe_replay
// Run:
//   ./moe_replay --pack model.q4iq --trace trace.bin [--samples 30] [--json out.json]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <fstream>
#include <sstream>

#include "../csrc/kernels_iq_sm86.cuh" // brings model_format_iq, ggml tables, kernels_iq_w4

using namespace q4iq;

#define CUDA_CHECK(call) do { cudaError_t _e=(call); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA ERROR %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); std::exit(1);} } while(0)
static size_t align256(size_t x){ return (x+255ULL)&~255ULL; }

// Minimal .q4iq reader (same layout as engine_iq.cu Q4IQFile).
struct Q4IQReader {
    FILE* fp=nullptr; std::unordered_map<std::string,Q4IQTensorEntry> map;
    void open(const std::string& p){
        fp=fopen(p.c_str(),"rb"); if(!fp){fprintf(stderr,"Cannot open %s\n",p.c_str()); std::exit(1);}
        Q4IQHeader hdr{}; if(fread(&hdr,sizeof(hdr),1,fp)!=1||hdr.magic!=Q4IQ_MAGIC){fprintf(stderr,"Bad .q4iq %s\n",p.c_str()); std::exit(1);}
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if(fread(ents.data(),sizeof(Q4IQTensorEntry),hdr.n_tensors,fp)!=hdr.n_tensors){fprintf(stderr,"Truncated .q4iq table\n"); std::exit(1);}
        for(auto& e:ents) map[std::string(e.name)]=e;
    }
    const Q4IQTensorEntry& entry(const std::string& n) const { auto it=map.find(n); if(it==map.end()){fprintf(stderr,"Missing %s\n",n.c_str()); std::exit(1);} return it->second; }
    void read_tensor(const std::string& n, void* dst, size_t capacity){
        const auto& e=entry(n);
        if(e.nbytes!=capacity){fprintf(stderr,"Tensor %s size mismatch: pack has %llu bytes, expected %zu\n",n.c_str(),(unsigned long long)e.nbytes,capacity); std::exit(1);}
        fseeko(fp,(int64_t)e.offset,SEEK_SET);
        if(fread(dst,1,e.nbytes,fp)!=e.nbytes){fprintf(stderr,"Short read %s\n",n.c_str()); std::exit(1);}
    }
    void close(){ if(fp){fclose(fp); fp=nullptr;} }
};

struct SliceRec {
    int layer=0,pos=0,B=0,n_act=0,has_q8=0,gu_type=0,dn_type=0;
    int64_t up_off=0,dn_off=0;
    std::vector<int> exp_off, act, stok, sslot;
    std::vector<float> tw;
    std::vector<uint8_t> q8; // B*64*36 if has_q8
};

static std::vector<SliceRec> read_trace(const std::string& path){
    FILE* f=fopen(path.c_str(),"rb"); if(!f){fprintf(stderr,"Cannot open trace %s\n",path.c_str()); std::exit(1);}
    uint64_t mg=0; if(fread(&mg,8,1,f)!=1||mg!=0x3152543234534D51ULL){fprintf(stderr,"Bad trace magic\n"); std::exit(1);}
    std::vector<SliceRec> out;
    for(;;){
        int32_t hdr[7];
        size_t hdr_bytes = fread(hdr,1,sizeof(hdr),f);
        if(hdr_bytes==0) break; // clean EOF only at a record boundary
        if(hdr_bytes!=sizeof(hdr)){fprintf(stderr,"Trace truncated: partial record header (%zu of %zu bytes)\n",hdr_bytes,sizeof(hdr)); std::exit(1);}
        SliceRec r; r.layer=hdr[0]; r.pos=hdr[1]; r.B=hdr[2]; r.n_act=hdr[3]; r.has_q8=hdr[4]; r.gu_type=hdr[5]; r.dn_type=hdr[6];
        int64_t offs[2];
        if(fread(offs,1,sizeof(offs),f)!=sizeof(offs)){fprintf(stderr,"Trace truncated: partial offset pair layer=%d pos=%d\n",r.layer,r.pos); std::exit(1);}
        r.up_off=offs[0]; r.dn_off=offs[1];
        if(r.B<=0||r.B>512||r.n_act<0||r.n_act>256){fprintf(stderr,"Trace record out of range: B=%d n_act=%d\n",r.B,r.n_act); std::exit(1);}
        r.exp_off.assign(257,0); r.act.assign(r.n_act>0?r.n_act:0,0);
        r.stok.assign((size_t)r.B*8,0); r.sslot.assign((size_t)r.B*8,0); r.tw.assign((size_t)r.B*8,0.0f);
        auto rd=[&](void* d,size_t n){ if(n&&fread(d,1,n,f)!=n){fprintf(stderr,"Trace truncated\n"); std::exit(1);} };
        rd(r.exp_off.data(),257*4); rd(r.act.data(),(size_t)r.n_act*4);
        if(r.exp_off[0]<0 || r.exp_off[256]>8*r.B){fprintf(stderr,"Trace exp_off out of range layer=%d pos=%d exp_off[0]=%d exp_off[256]=%d B=%d\n",r.layer,r.pos,r.exp_off[0],r.exp_off[256],r.B); std::exit(1);}
        for(int e=0;e<256;++e) if(r.exp_off[e+1]<r.exp_off[e]){fprintf(stderr,"Trace exp_off non-monotonic layer=%d pos=%d\n",r.layer,r.pos); std::exit(1);}
        rd(r.stok.data(),(size_t)r.B*8*4); rd(r.sslot.data(),(size_t)r.B*8*4); rd(r.tw.data(),(size_t)r.B*8*4);
        if(r.has_q8){ r.q8.assign((size_t)r.B*64*36,0); rd(r.q8.data(),r.q8.size()); }
        out.push_back(std::move(r));
    }
    fclose(f); return out;
}

// ---- device list builders (timed; included in merged/pf totals) ----
// Single-block scan over <=8 slices x 256 experts + stable segment copy.
__global__ void merge_lists_kernel(const int* __restrict__ slice_off, // [S][257]
                                   const int* __restrict__ slice_tok, // [S][512] slice-local
                                   const int* __restrict__ slice_slot,
                                   const int* __restrict__ slice_base, // [S] window token base
                                   int S,
                                   int* __restrict__ m_off,   // [257]
                                   int* __restrict__ m_act,   // [256]
                                   int* __restrict__ m_nact,  // [1]
                                   int* __restrict__ m_tok,   // [8*M]
                                   int* __restrict__ m_slot) {
    __shared__ int s_seg[8*256];
    __shared__ int s_cnt[8*256];
    int tid = threadIdx.x;
    if (tid == 0) {
        int run = 0, na = 0;
        for (int e = 0; e < 256; ++e) {
            m_off[e] = run;
            int eoff = run;
            for (int s = 0; s < S; ++s) {
                int c = slice_off[s*257+e+1] - slice_off[s*257+e];
                s_cnt[s*256+e] = c;
                s_seg[s*256+e] = eoff;
                eoff += c;
            }
            if (eoff > run) m_act[na++] = e;
            run = eoff;
        }
        m_off[256] = run;
        m_nact[0] = na;
    }
    __syncthreads();
    // 8 warps walk (slice,expert) segments; each segment <=512 entries, warp copies.
    int wid = tid >> 5, lane = tid & 31;
    for (int seg = wid; seg < S*256; seg += 8) {
        int s = seg >> 8, e = seg & 255;
        int c = s_cnt[seg];
        if (c <= 0) continue;
        int src = slice_off[s*257+e], dst = s_seg[seg], base = slice_base[s];
        for (int i = lane; i < c; i += 32) {
            m_tok[dst+i]   = slice_tok[s*512+src+i] + base;
            m_slot[dst+i]  = slice_slot[s*512+src+i];
        }
    }
}

// Tile list (<=64 assignments per tile) from merged offsets. Single block.
__global__ void build_tiles_kernel(const int* __restrict__ m_off,
                                   int* __restrict__ tile_exp, int* __restrict__ tile_start,
                                   int* __restrict__ tile_cnt, int* __restrict__ n_tiles) {
    if (threadIdx.x == 0) {
        int n = 0;
        for (int e = 0; e < 256; ++e) {
            int st = m_off[e], c = m_off[e+1] - st;
            for (int o = 0; o < c; o += 64) {
                tile_exp[n] = e; tile_start[n] = st + o; tile_cnt[n] = min(64, c - o); ++n;
            }
        }
        n_tiles[0] = n;
    }
}

// ---- kernel launch dispatchers ----
static int g_num_sms = 72;
template<int GT>
static void launch_plain_gu_t(const uint8_t* const* p, const int* act, const int* nact,
                              const int* off, const int* stok, const block_q8_1* x,
                              block_q8_1* inter, size_t up_off, cudaStream_t st){
    int grid = g_num_sms * 4;
    k_moe_gu_silu_s8tc_stile<GT><<<grid,256,0,st>>>(p,act,nact,off,stok,x,inter,up_off);
}
template<int GT>
static void launch_plain_dn_t(const uint8_t* const* p, const int* act, const int* nact,
                              const int* off, const int* stok, const int* sslot, const float* tw,
                              const block_q8_1* inter, float* part, size_t dn_off, cudaStream_t st){
    int grid = g_num_sms * 8;
    k_moe_down_s8tc_stile<GT><<<grid,128,0,st>>>(p,act,nact,off,stok,sslot,tw,inter,part,dn_off);
}
template<int GT>
static void launch_pf_gu_t(const uint8_t* const* p, const int* te, const int* ts, const int* tc,
                           const int* nt, const int* stok, const block_q8_1* x,
                           block_q8_1* inter, size_t up_off, cudaStream_t st){
    k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(384,16),256,0,st>>>(p,te,ts,tc,nt,stok,x,inter,up_off);
}
template<int GT>
static void launch_pf_dn_t(const uint8_t* const* p, const int* te, const int* ts, const int* tc,
                           const int* nt, const int* stok, const int* sslot, const float* tw,
                           const block_q8_1* inter, float* part, size_t dn_off, cudaStream_t st){
    k_moe_down_s8tc_pf_stile<GT><<<dim3(384,64),256,0,st>>>(p,te,ts,tc,nt,stok,sslot,tw,inter,part,dn_off);
}
static void launch_plain_gu(int gt, const uint8_t* const* p, const int* a, const int* n, const int* o,
                            const int* t, const block_q8_1* x, block_q8_1* i, size_t uo, cudaStream_t st){
    switch(gt){
        case GGML_TYPE_IQ4_XS: launch_plain_gu_t<GGML_TYPE_IQ4_XS>(p,a,n,o,t,x,i,uo,st); break;
        case GGML_TYPE_Q4_K:   launch_plain_gu_t<GGML_TYPE_Q4_K>(p,a,n,o,t,x,i,uo,st); break;
        case GGML_TYPE_IQ3_XXS:launch_plain_gu_t<GGML_TYPE_IQ3_XXS>(p,a,n,o,t,x,i,uo,st); break;
        case GGML_TYPE_IQ3_S:  launch_plain_gu_t<GGML_TYPE_IQ3_S>(p,a,n,o,t,x,i,uo,st); break;
        case GGML_TYPE_IQ2_S:  launch_plain_gu_t<GGML_TYPE_IQ2_S>(p,a,n,o,t,x,i,uo,st); break;
        case GGML_TYPE_IQ2_XS: launch_plain_gu_t<GGML_TYPE_IQ2_XS>(p,a,n,o,t,x,i,uo,st); break;
        case GGML_TYPE_IQ2_XXS:launch_plain_gu_t<GGML_TYPE_IQ2_XXS>(p,a,n,o,t,x,i,uo,st); break;
        default: fprintf(stderr,"plain GU unsupported gu_type %d\n",gt); std::exit(1);
    }
}
static void launch_plain_dn(int gt, const uint8_t* const* p, const int* a, const int* n, const int* o,
                            const int* t, const int* s, const float* w, const block_q8_1* i,
                            float* part, size_t dno, cudaStream_t st){
    switch(gt){
        case GGML_TYPE_IQ4_XS: launch_plain_dn_t<GGML_TYPE_IQ4_XS>(p,a,n,o,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_Q4_K:   launch_plain_dn_t<GGML_TYPE_Q4_K>(p,a,n,o,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ3_XXS:launch_plain_dn_t<GGML_TYPE_IQ3_XXS>(p,a,n,o,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ3_S:  launch_plain_dn_t<GGML_TYPE_IQ3_S>(p,a,n,o,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ2_S:  launch_plain_dn_t<GGML_TYPE_IQ2_S>(p,a,n,o,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ2_XS: launch_plain_dn_t<GGML_TYPE_IQ2_XS>(p,a,n,o,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ2_XXS:launch_plain_dn_t<GGML_TYPE_IQ2_XXS>(p,a,n,o,t,s,w,i,part,dno,st); break;
        default: fprintf(stderr,"plain DN unsupported dn_type %d\n",gt); std::exit(1);
    }
}
static void launch_pf_gu(int gt, const uint8_t* const* p, const int* te, const int* ts, const int* tc,
                         const int* nt, const int* t, const block_q8_1* x, block_q8_1* i,
                         size_t uo, cudaStream_t st){
    switch(gt){
        case GGML_TYPE_IQ4_XS: launch_pf_gu_t<GGML_TYPE_IQ4_XS>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        case GGML_TYPE_Q4_K:   launch_pf_gu_t<GGML_TYPE_Q4_K>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        case GGML_TYPE_IQ3_XXS:launch_pf_gu_t<GGML_TYPE_IQ3_XXS>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        case GGML_TYPE_IQ3_S:  launch_pf_gu_t<GGML_TYPE_IQ3_S>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        case GGML_TYPE_IQ2_S:  launch_pf_gu_t<GGML_TYPE_IQ2_S>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        case GGML_TYPE_IQ2_XS: launch_pf_gu_t<GGML_TYPE_IQ2_XS>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        case GGML_TYPE_IQ2_XXS:launch_pf_gu_t<GGML_TYPE_IQ2_XXS>(p,te,ts,tc,nt,t,x,i,uo,st); break;
        default: fprintf(stderr,"pf GU unsupported gu_type %d\n",gt); std::exit(1);
    }
}
static void launch_pf_dn(int gt, const uint8_t* const* p, const int* te, const int* ts, const int* tc,
                         const int* nt, const int* t, const int* s, const float* w, const block_q8_1* i,
                         float* part, size_t dno, cudaStream_t st){
    switch(gt){
        case GGML_TYPE_IQ4_XS: launch_pf_dn_t<GGML_TYPE_IQ4_XS>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_Q4_K:   launch_pf_dn_t<GGML_TYPE_Q4_K>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ3_XXS:launch_pf_dn_t<GGML_TYPE_IQ3_XXS>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ3_S:  launch_pf_dn_t<GGML_TYPE_IQ3_S>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ2_S:  launch_pf_dn_t<GGML_TYPE_IQ2_S>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ2_XS: launch_pf_dn_t<GGML_TYPE_IQ2_XS>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        case GGML_TYPE_IQ2_XXS:launch_pf_dn_t<GGML_TYPE_IQ2_XXS>(p,te,ts,tc,nt,t,s,w,i,part,dno,st); break;
        default: fprintf(stderr,"pf DN unsupported dn_type %d\n",gt); std::exit(1);
    }
}

static float median_ms(std::vector<float> v){
    if(v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    size_t n=v.size();
    return (n%2)? v[n/2] : 0.5f*(v[n/2-1]+v[n/2]);
}
template<size_t N>
struct DevBuf {
    void* p=nullptr;
    DevBuf(){ CUDA_CHECK(cudaMalloc(&p, N)); }
    ~DevBuf(){ if(p) cudaFree(p); }
    template<typename T> T* get() const { return reinterpret_cast<T*>(p); }
};

int main(int argc, char** argv){
    std::string pack_path, trace_path, json_path;
    int samples = 30, layer_begin = 0, layer_end = NUM_LAYERS;
    bool do_carveout = true;
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto need=[&](){ if(i+1>=argc){fprintf(stderr,"missing value for %s\n",a.c_str()); std::exit(2);} return std::string(argv[++i]); };
        if(a=="--pack") pack_path=need();
        else if(a=="--trace") trace_path=need();
        else if(a=="--json") json_path=need();
        else if(a=="--samples") samples=std::atoi(need().c_str());
        else if(a=="--layers") { std::string v=need(); auto d=v.find('-'); layer_begin=std::atoi(v.substr(0,d).c_str()); layer_end=std::atoi(v.substr(d+1).c_str()); }
        else if(a=="--no-carveout") do_carveout=false;
        else if(a=="--help"||a=="-h"){ printf("Usage: %s --pack P.q4iq --trace T.bin [--samples N] [--layers A-B] [--json F] [--no-carveout]\n",argv[0]); return 0; }
        else { fprintf(stderr,"unknown arg %s\n",a.c_str()); return 2; }
    }
    if(pack_path.empty()||trace_path.empty()){ fprintf(stderr,"--pack and --trace required\n"); return 2; }
    if(samples<1) samples=1;
    if(samples<30) fprintf(stderr,"WARN: --samples=%d < 30 (spec cell minimum); numbers are smoke-grade\n",samples);

    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    g_num_sms = prop.multiProcessorCount;
    printf("device=%s sms=%d\n", prop.name, g_num_sms);
    cudaStream_t stream=nullptr; CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0,ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    std::vector<SliceRec> recs = read_trace(trace_path);
    printf("trace records=%zu\n", recs.size());

    // ---- global device buffers (max M=512) ----
    const size_t MAXA = 4096;
    DevBuf<512*64*36> d_xq8;                 // window Q8_1 mixed input
    DevBuf<512*8*sizeof(float)> d_tw;
    DevBuf<MAXA*16*36> d_inter, d_inter2;
    DevBuf<512*8*HIDDEN_SIZE*sizeof(float)> d_part, d_part2;
    DevBuf<257*sizeof(int)> d_off;
    DevBuf<256*sizeof(int)> d_act;
    DevBuf<sizeof(int)> d_nact;
    DevBuf<MAXA*sizeof(int)> d_stok, d_sslot;
    // per-slice raw lists for merge kernel: S<=8
    DevBuf<8*257*sizeof(int)> d_slice_off;
    DevBuf<8*512*sizeof(int)> d_slice_tok, d_slice_slot;
    DevBuf<8*sizeof(int)> d_slice_base;
    // per-slice plain lists [S]
    DevBuf<8*256*sizeof(int)> d_sact;
    DevBuf<8*sizeof(int)> d_snact;
    DevBuf<8*512*sizeof(int)> d_sstok, d_ssslot;
    // tiles
    DevBuf<4096*sizeof(int)> d_tile_exp, d_tile_start, d_tile_cnt;
    DevBuf<sizeof(int)> d_ntiles;
    // scratch tiles for per-slice tile-build timing (must NOT clobber merged lists)
    DevBuf<4096*sizeof(int)> d_tile2_exp, d_tile2_start, d_tile2_cnt;
    DevBuf<sizeof(int)> d_ntiles2;
    DevBuf<8*4096*sizeof(int)> d_stile_exp, d_stile_start, d_stile_cnt; // per-slice tiles (orig pf)
    DevBuf<8*sizeof(int)> d_sntiles;
    DevBuf<256*8*sizeof(uint8_t*)> d_exp_ptrs;

    struct Agg {
        double tok=0, assignments=0;
        double orig_plain_ms=0, orig_pf_ms=0, merged_plain_ms=0, merged_pf_ms=0;
        double merge_ms=0, tile_ms=0;
        double gu_only_ms=0, dn_only_ms=0, joined_ms=0; // merged M context (plain), per window summed-guess
        long long t8_orig=0, t8_merged=0;
        long long par_inter_bytes=0, par_inter_blocks=0, par_inter_total_blocks=0;
        long long par_part_mismatch=0, par_part_total=0;
        long long par_dnonly_mismatch=0;
        long long par_merge_mismatch=0, par_merge_total=0;
        double part_maxdiff=0, merge_maxdiff=0;
        int windows=0;
    };
    const int Ms[4] = {64,128,256,512};
    std::unordered_map<int,Agg> agg;
    for(int M:Ms) agg[M]=Agg{};

    // carveout aggregates (pf GU+DN joined, window0 of each layer)
    struct Carve { double ms_32=0, ms_64=0; long long tok=0; int occ_gu_32=-1, occ_gu_64=-1, occ_dn_32=-1, occ_dn_64=-1; };
    std::unordered_map<int,Carve> carve;

    Q4IQReader mf; mf.open(pack_path);

    auto launch_timed = [&](auto&& fn, int reps)->float{
        // returns median ms per rep over `samples` event samples
        std::vector<float> v; v.reserve(samples);
        for(int s=0;s<samples;++s){
            CUDA_CHECK(cudaEventRecord(ev0,stream));
            for(int r=0;r<reps;++r) fn();
            CUDA_CHECK(cudaEventRecord(ev1,stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
            v.push_back(ms/(float)reps);
        }
        return median_ms(v);
    };

    for(int L=layer_begin; L<layer_end; ++L){
        // slices for this layer with q8
        std::vector<const SliceRec*> sl;
        for(auto& r:recs) if(r.layer==L && r.has_q8 && r.B==64) sl.push_back(&r);
        std::sort(sl.begin(), sl.end(), [](const SliceRec* a, const SliceRec* b){return a->pos<b->pos;});
        if(sl.empty()){ printf("layer %d: no q8 slices, skip\n",L); continue; }
        int gu_type = sl[0]->gu_type, dn_type = sl[0]->dn_type;
        int64_t meta[7]; mf.read_tensor("L"+std::to_string(L)+".moe.meta", meta, sizeof(meta));
        size_t up_off=(size_t)meta[4], dn_off=(size_t)meta[5], blob=(size_t)meta[6];
        if((int)meta[0]!=gu_type || (int)meta[1]!=dn_type){
            fprintf(stderr,"ERROR layer %d quant types differ: pack gu=%lld dn=%lld, trace gu=%d dn=%d\n",L,(long long)meta[0],(long long)meta[1],gu_type,dn_type);
            std::exit(1);
        }
        // load experts for this layer
        std::vector<uint8_t> blobs((size_t)NUM_EXPERTS*blob);
        mf.read_tensor("L"+std::to_string(L)+".moe.blobs", blobs.data(), (size_t)NUM_EXPERTS*blob);
        for(int e=0;e<NUM_EXPERTS;++e){
            uint8_t* ptr = blobs.data()+(size_t)e*blob;
            repack_moe_matrix_to_stile_host((uint32_t)gu_type, ptr, MOE_INTER, HIDDEN_SIZE);
            repack_moe_matrix_to_stile_host((uint32_t)gu_type, ptr+up_off, MOE_INTER, HIDDEN_SIZE);
            repack_moe_matrix_to_stile_host((uint32_t)dn_type, ptr+dn_off, HIDDEN_SIZE, MOE_INTER);
        }
        uint8_t* d_blobs=nullptr; size_t blob_a=align256(blob);
        CUDA_CHECK(cudaMalloc(&d_blobs, blob_a*NUM_EXPERTS));
        {
            std::vector<const uint8_t*> hptrs(NUM_EXPERTS);
            for(int e=0;e<NUM_EXPERTS;++e){
                uint8_t* dst=d_blobs+(size_t)e*blob_a;
                CUDA_CHECK(cudaMemcpy(dst, blobs.data()+(size_t)e*blob, blob, cudaMemcpyHostToDevice));
                hptrs[e]=dst;
            }
            CUDA_CHECK(cudaMemcpy(d_exp_ptrs.p, hptrs.data(), NUM_EXPERTS*sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        const uint8_t* const* exp_ptrs = reinterpret_cast<const uint8_t* const*>(d_exp_ptrs.p);

        for(int mi=0; mi<4; ++mi){
            int M = Ms[mi]; int S = M/64;
            Agg& A = agg[M];
            for(int w0=0; w0+ M <= (int)sl.size()*64; w0 += M){
                int widx = (int)(sl[w0/64]->pos); (void)widx;
                // window slices: consecutive records starting at token w0
                std::vector<const SliceRec*> win;
                for(int s=0;s<S;++s){
                    const SliceRec* r = sl[w0/64 + s];
                    if(r->pos != w0 + s*64){ win.clear(); break; }
                    win.push_back(r);
                }
                if((int)win.size()!=S) continue;
                // upload window x_q8 + topk_w
                {
                    std::vector<uint8_t> xq((size_t)M*64*36);
                    std::vector<float> tw((size_t)M*8);
                    for(int s=0;s<S;++s){
                        memcpy(xq.data()+(size_t)s*64*64*36, win[s]->q8.data(), (size_t)64*64*36);
                        memcpy(tw.data()+(size_t)s*64*8, win[s]->tw.data(), (size_t)64*8*sizeof(float));
                    }
                    CUDA_CHECK(cudaMemcpy(d_xq8.get<void>(), xq.data(), xq.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_tw.get<void>(), tw.data(), tw.size()*sizeof(float), cudaMemcpyHostToDevice));
                }
                // per-slice plain lists (window-remapped tok) + raw lists for merge
                {
                    std::vector<int> soff(8*257), sact(8*256), snact(8,0), sbase(8,0);
                    std::vector<int> stoks(8*512), sslots(8*512), rtoks(8*512);
                    for(int s=0;s<S;++s){
                        auto* r=win[s];
                        memcpy(&soff[s*257], r->exp_off.data(), 257*sizeof(int));
                        memcpy(&sact[s*256], r->act.data(), (size_t)r->n_act*sizeof(int));
                        snact[s]=r->n_act; sbase[s]=s*64;
                        for(int i=0;i<512;++i){
                            stoks[s*512+i]=r->stok[i]+s*64; sslots[s*512+i]=r->sslot[i];
                            rtoks[s*512+i]=r->stok[i];
                        }
                    }
                    CUDA_CHECK(cudaMemcpy(d_slice_off.get<void>(), soff.data(), (size_t)S*257*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_slice_tok.get<void>(), rtoks.data(), (size_t)S*512*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_slice_slot.get<void>(), sslots.data(), (size_t)S*512*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_slice_base.get<void>(), sbase.data(), (size_t)S*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_sact.get<void>(), sact.data(), (size_t)S*256*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_snact.get<void>(), snact.data(), (size_t)S*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_sstok.get<void>(), stoks.data(), (size_t)S*512*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ssslot.get<void>(), sslots.data(), (size_t)S*512*sizeof(int), cudaMemcpyHostToDevice));
                    // per-slice tiles on host
                    std::vector<int> ste(8*4096,0), sts(8*4096,0), stc(8*4096,0), snt(8,0);
                    for(int s=0;s<S;++s){
                        auto* r=win[s]; int n=0;
                        for(int e=0;e<256;++e){ int st=r->exp_off[e], c=r->exp_off[e+1]-st;
                            for(int o=0;o<c;o+=64){ ste[s*4096+n]=e; sts[s*4096+n]=st+o; stc[s*4096+n]=std::min(64,c-o); ++n; } }
                        snt[s]=n;
                    }
                    CUDA_CHECK(cudaMemcpy(d_stile_exp.get<void>(), ste.data(), (size_t)S*4096*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_stile_start.get<void>(), sts.data(), (size_t)S*4096*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_stile_cnt.get<void>(), stc.data(), (size_t)S*4096*sizeof(int), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_sntiles.get<void>(), snt.data(), (size_t)S*sizeof(int), cudaMemcpyHostToDevice));
                }
                // T8 accounting
                {
                    long long t8o=0; std::vector<int> merged_cnt(256,0);
                    for(auto* r:win) for(int e=0;e<256;++e){ int c=r->exp_off[e+1]-r->exp_off[e]; merged_cnt[e]+=c; if(c>0) t8o+=(c+7)/8; }
                    long long t8m=0; for(int e=0;e<256;++e) if(merged_cnt[e]>0) t8m+=(merged_cnt[e]+7)/8;
                    A.t8_orig+=t8o; A.t8_merged+=t8m; A.assignments += (double)M*8; A.tok += M; A.windows++;
                }
                int* slice_off_p = d_slice_off.get<int>();
                int* slice_tok_p = d_slice_tok.get<int>();
                int* slice_slot_p = d_slice_slot.get<int>();
                int* slice_base_p = d_slice_base.get<int>();
                auto do_merge = [&](){
                    merge_lists_kernel<<<1,256,0,stream>>>(slice_off_p, slice_tok_p, slice_slot_p, slice_base_p, S,
                        d_off.get<int>(), d_act.get<int>(), d_nact.get<int>(), d_stok.get<int>(), d_sslot.get<int>());
                };
                auto do_tiles_merged = [&](){
                    build_tiles_kernel<<<1,256,0,stream>>>(d_off.get<int>(), d_tile_exp.get<int>(), d_tile_start.get<int>(), d_tile_cnt.get<int>(), d_ntiles.get<int>());
                };
                auto do_tiles_slice = [&](int s){
                    build_tiles_kernel<<<1,256,0,stream>>>(slice_off_p + s*257, d_tile2_exp.get<int>(), d_tile2_start.get<int>(), d_tile2_cnt.get<int>(), d_ntiles2.get<int>());
                };
                (void)do_tiles_slice;
                // merged lists once (untimed upload of results for plain/pf kernels)
                do_merge(); CUDA_CHECK(cudaStreamSynchronize(stream));
                do_tiles_merged(); CUDA_CHECK(cudaStreamSynchronize(stream));
                if(w0==0 && L<layer_begin+2){
                    int na=0, nt=0;
                    CUDA_CHECK(cudaMemcpy(&na, d_nact.get<void>(), sizeof(int), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&nt, d_ntiles.get<void>(), sizeof(int), cudaMemcpyDeviceToHost));
                    printf("  diag layer=%d M=%d n_act=%d n_tiles=%d\n", L, M, na, nt);
                }
                int A_cnt = M*8;

                auto plain_gu_merged = [&](){ launch_plain_gu(gu_type, exp_ptrs, d_act.get<int>(), d_nact.get<int>(), d_off.get<int>(), d_stok.get<int>(), d_xq8.get<block_q8_1>(), d_inter.get<block_q8_1>(), up_off, stream); };
                auto plain_dn_merged = [&](){ launch_plain_dn(dn_type, exp_ptrs, d_act.get<int>(), d_nact.get<int>(), d_off.get<int>(), d_stok.get<int>(), d_sslot.get<int>(), d_tw.get<float>(), d_inter.get<block_q8_1>(), d_part.get<float>(), dn_off, stream); };
                auto pf_gu_merged = [&](){ launch_pf_gu(gu_type, exp_ptrs, d_tile_exp.get<int>(), d_tile_start.get<int>(), d_tile_cnt.get<int>(), d_ntiles.get<int>(), d_stok.get<int>(), d_xq8.get<block_q8_1>(), d_inter2.get<block_q8_1>(), up_off, stream); };
                auto pf_dn_merged = [&](){ launch_pf_dn(dn_type, exp_ptrs, d_tile_exp.get<int>(), d_tile_start.get<int>(), d_tile_cnt.get<int>(), d_ntiles.get<int>(), d_stok.get<int>(), d_sslot.get<int>(), d_tw.get<float>(), d_inter2.get<block_q8_1>(), d_part.get<float>(), dn_off, stream); };
                // orig slices loops
                auto plain_orig = [&](){
                    for(int s=0;s<S;++s){
                        launch_plain_gu(gu_type, exp_ptrs, d_sact.get<int>()+s*256, d_snact.get<int>()+s, slice_off_p+s*257, d_sstok.get<int>()+s*512, d_xq8.get<block_q8_1>(), d_inter.get<block_q8_1>(), up_off, stream);
                        launch_plain_dn(dn_type, exp_ptrs, d_sact.get<int>()+s*256, d_snact.get<int>()+s, slice_off_p+s*257, d_sstok.get<int>()+s*512, d_ssslot.get<int>()+s*512, d_tw.get<float>(), d_inter.get<block_q8_1>(), d_part.get<float>(), dn_off, stream);
                    }
                };
                auto pf_orig = [&](){
                    for(int s=0;s<S;++s){
                        launch_pf_gu(gu_type, exp_ptrs, d_stile_exp.get<int>()+s*4096, d_stile_start.get<int>()+s*4096, d_stile_cnt.get<int>()+s*4096, d_sntiles.get<int>()+s, d_sstok.get<int>()+s*512, d_xq8.get<block_q8_1>(), d_inter2.get<block_q8_1>(), up_off, stream);
                        launch_pf_dn(dn_type, exp_ptrs, d_stile_exp.get<int>()+s*4096, d_stile_start.get<int>()+s*4096, d_stile_cnt.get<int>()+s*4096, d_sntiles.get<int>()+s, d_sstok.get<int>()+s*512, d_ssslot.get<int>()+s*512, d_tw.get<float>(), d_inter2.get<block_q8_1>(), d_part.get<float>(), dn_off, stream);
                    }
                };
                // warmup
                plain_gu_merged(); plain_dn_merged(); pf_gu_merged(); pf_dn_merged();
                plain_orig(); pf_orig();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaGetLastError());

                // list-build timings
                float merge_ms = launch_timed([&](){ do_merge(); }, 5);
                float tile_ms = launch_timed([&](){ do_tiles_merged(); }, 5);
                float tile_slice_ms = 0;
                if(S>0) tile_slice_ms = launch_timed([&](){ for(int s=0;s<S;++s) do_tiles_slice(s); }, 5);
                // defensive: merged lists/tiles must be intact before AB/BA timing
                do_merge(); do_tiles_merged(); CUDA_CHECK(cudaStreamSynchronize(stream));

                // AB/BA interleaved variant timing (samples rounds)
                {
                    std::vector<float> v_op,v_opf,v_mp,v_mpf;
                    auto one = [&](auto&& fn)->float{
                        CUDA_CHECK(cudaEventRecord(ev0,stream));
                        fn(); fn(); fn();
                        CUDA_CHECK(cudaEventRecord(ev1,stream)); CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1)); return ms/3.0f;
                    };
                    auto merged_plain = [&](){ plain_gu_merged(); plain_dn_merged(); };
                    auto merged_pf = [&](){ pf_gu_merged(); pf_dn_merged(); };
                    for(int s=0;s<samples;++s){
                        if(s%2==0){
                            v_op.push_back(one(plain_orig)); v_opf.push_back(one(pf_orig));
                            v_mp.push_back(one(merged_plain)); v_mpf.push_back(one(merged_pf));
                        } else {
                            v_mpf.push_back(one(merged_pf)); v_mp.push_back(one(merged_plain));
                            v_opf.push_back(one(pf_orig)); v_op.push_back(one(plain_orig));
                        }
                    }
                    A.orig_plain_ms += median_ms(v_op);
                    A.orig_pf_ms += median_ms(v_opf) ;
                    // S==1 (M=64): merged list is the slice list itself; charging merge_ms
                    // would double-count a step the orig path never pays.
                    double merge_charge = (S==1) ? 0.0 : merge_ms;
                    A.merged_plain_ms += median_ms(v_mp) + merge_charge;
                    A.merged_pf_ms += median_ms(v_mpf) + merge_charge + tile_ms;
                    A.merge_ms += merge_ms; A.tile_ms += tile_ms;
                    if(S>0) A.orig_pf_ms += tile_slice_ms; // pf orig needs tile lists too
                }
                // GU-only / DN-only / joined (merged plain context, informative)
                if(w0==0){
                    float gu_ms = launch_timed([&](){ plain_gu_merged(); }, 3);
                    float dn_ms = launch_timed([&](){ plain_dn_merged(); }, 3);
                    float j_ms = launch_timed([&](){ plain_gu_merged(); plain_dn_merged(); }, 3);
                    A.gu_only_ms += gu_ms; A.dn_only_ms += dn_ms; A.joined_ms += j_ms;
                    if(L<layer_begin+2){
                        float pgu = launch_timed([&](){ pf_gu_merged(); }, 3);
                        float pdn = launch_timed([&](){ pf_dn_merged(); }, 3);
                        float pj = launch_timed([&](){ pf_gu_merged(); pf_dn_merged(); }, 3);
                        printf("  diag layer=%d M=%d plainGU=%.1f plainDN=%.1f plainJ=%.1f pfGU=%.1f pfDN=%.1f pfJ=%.1f ns/tok\n",
                               L,M,gu_ms*1e6/M,dn_ms*1e6/M,j_ms*1e6/M,pgu*1e6/M,pdn*1e6/M,pj*1e6/M);
                    }
                }
                // parity on first window of each (layer,M)
                if(w0==0){
                    do_merge(); do_tiles_merged(); CUDA_CHECK(cudaStreamSynchronize(stream));
                    // plain and pf DN both write d_part; capture each into host vectors in turn
                    size_t inter_bytes = (size_t)A_cnt*16*36;
                    size_t part_n = (size_t)M*8*HIDDEN_SIZE;
                    std::vector<uint8_t> hi(inter_bytes), hi2(inter_bytes);
                    std::vector<float> hp(part_n), hp2(part_n);
                    CUDA_CHECK(cudaMemset(d_part.get<void>(),0,part_n*sizeof(float)));
                    plain_gu_merged(); plain_dn_merged(); CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(hi.data(), d_inter.get<void>(), inter_bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(hp.data(), d_part.get<void>(), part_n*sizeof(float), cudaMemcpyDeviceToHost));
                    // merge-kernel validation: plain over original slices must reproduce
                    // merged-plain part8 token/slot-for-token/slot bit-for-bit.
                    {
                        std::vector<float> hp_orig(part_n);
                        CUDA_CHECK(cudaMemset(d_part.get<void>(),0,part_n*sizeof(float)));
                        plain_orig(); CUDA_CHECK(cudaStreamSynchronize(stream));
                        CUDA_CHECK(cudaMemcpy(hp_orig.data(), d_part.get<void>(), part_n*sizeof(float), cudaMemcpyDeviceToHost));
                        long long mm=0; double mmx=0;
                        for(size_t i=0;i<part_n;++i){
                            uint32_t a,b; memcpy(&a,&hp[i],4); memcpy(&b,&hp_orig[i],4);
                            if(a!=b){ ++mm; mmx=std::max(mmx,(double)std::fabs(hp[i]-hp_orig[i])); }
                        }
                        A.par_merge_mismatch += mm; A.par_merge_total += (long long)part_n;
                        A.merge_maxdiff = std::max(A.merge_maxdiff, mmx);
                        if(mm>0) fprintf(stderr,"WARN layer %d M=%d plain_orig vs merged_plain part mismatches=%lld maxdiff=%.3g\n",L,M,mm,mmx);
                    }
                    CUDA_CHECK(cudaMemset(d_part.get<void>(),0,part_n*sizeof(float)));
                    pf_gu_merged(); pf_dn_merged(); CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(hi2.data(), d_inter2.get<void>(), inter_bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(hp2.data(), d_part.get<void>(), part_n*sizeof(float), cudaMemcpyDeviceToHost));
                    long long ib=0, iblocks=0;
                    for(size_t i=0;i<inter_bytes;++i) if(hi[i]!=hi2[i]) ++ib;
                    for(int b=0;b<A_cnt*16;++b) if(memcmp(&hi[(size_t)b*36],&hi2[(size_t)b*36],36)!=0) ++iblocks;
                    A.par_inter_bytes += ib; A.par_inter_blocks += iblocks; A.par_inter_total_blocks += (long long)A_cnt*16;
                    long long pm=0; double mx=0;
                    for(size_t i=0;i<part_n;++i){
                        uint32_t a,b; memcpy(&a,&hp[i],4); memcpy(&b,&hp2[i],4);
                        if(a!=b){ ++pm; mx=std::max(mx,(double)std::fabs(hp[i]-hp2[i])); }
                    }
                    A.par_part_mismatch += pm; A.par_part_total += (long long)part_n; A.part_maxdiff=std::max(A.part_maxdiff,mx);
                    // DN-only parity: pf DN on plain inter (writes d_part)
                    CUDA_CHECK(cudaMemcpy(d_inter2.get<void>(), hi.data(), inter_bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemset(d_part.get<void>(),0,part_n*sizeof(float)));
                    pf_dn_merged(); CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(hp2.data(), d_part.get<void>(), part_n*sizeof(float), cudaMemcpyDeviceToHost));
                    long long dm=0;
                    for(size_t i=0;i<part_n;++i){ uint32_t a,b; memcpy(&a,&hp[i],4); memcpy(&b,&hp2[i],4); if(a!=b) ++dm; }
                    A.par_dnonly_mismatch += dm;
                }
                // carveout study on first window
                if(do_carveout && w0==0 && (M==64||M==512)){
                    Carve& C = carve[M];
                    // function pointers for this layer types (R1: IQ4_XS GU, Q4_K DN)
                    const void* fn_gu=nullptr; const void* fn_dn=nullptr; int thr_gu=256, thr_dn=256;
                    if(gu_type==GGML_TYPE_IQ4_XS){ fn_gu=(const void*)k_moe_gu_silu_s8tc_pf_stile<GGML_TYPE_IQ4_XS>; }
                    if(dn_type==GGML_TYPE_Q4_K){ fn_dn=(const void*)k_moe_down_s8tc_pf_stile<GGML_TYPE_Q4_K>; }
                    if(fn_gu&&fn_dn){
                        // occupancy + timing per carveout
                        for(int ci=0; ci<2; ++ci){
                            int pct = ci==0?33:100;
                            cudaFuncSetAttribute(fn_gu, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
                            cudaFuncSetAttribute(fn_dn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
                            int occg=0, occd=0;
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occg, fn_gu, thr_gu, 0);
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occd, fn_dn, thr_dn, 0);
                            if(ci==0){ C.occ_gu_32=occg; C.occ_dn_32=occd; } else { C.occ_gu_64=occg; C.occ_dn_64=occd; }
                            float t = launch_timed([&](){ pf_gu_merged(); pf_dn_merged(); }, 2);
                            if(ci==0) C.ms_32+=t; else C.ms_64+=t;
                        }
                        cudaFuncSetAttribute(fn_gu, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutDefault);
                        cudaFuncSetAttribute(fn_dn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutDefault);
                        if(L<layer_begin+2){
                            int occg=0,occd=0;
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occg, fn_gu, thr_gu, 0);
                            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occd, fn_dn, thr_dn, 0);
                            float tdef = launch_timed([&](){ pf_gu_merged(); pf_dn_merged(); }, 2);
                            printf("  diag carveout layer=%d M=%d default occGU=%d occDN=%d pf=%.1fns/tok\n", L, M, occg, occd, tdef*1e6/(float)M);
                        }
                        C.tok += M;
                    }
                }
            } // windows
            printf("layer %d M=%d done (tok so far %.0f)\n", L, M, agg[M].tok);
        } // M
        CUDA_CHECK(cudaFree(d_blobs));
    } // layers
    mf.close();

    std::ostringstream js;
    js.setf(std::ios::fixed); js.precision(6);
    printf("\n=== Q4SM-42 replay summary (medians summed over layers*windows; ns/token) ===\n");
    js << "{\n  \"device\": \"" << prop.name << "\", \"sms\": " << g_num_sms << ", \"samples\": " << samples << ",\n  \"cells\": [\n";
    bool first=true;
    for(int M:Ms){
        Agg& A=agg[M];
        double op = A.tok? A.orig_plain_ms*1e6/A.tok : 0;
        double opf = A.tok? A.orig_pf_ms*1e6/A.tok : 0;
        double mp = A.tok? A.merged_plain_ms*1e6/A.tok : 0;
        double mpf = A.tok? A.merged_pf_ms*1e6/A.tok : 0;
        double useful_o = (A.t8_orig&&A.assignments)? A.assignments/(8.0*(double)A.t8_orig):0;
        double useful_m = (A.t8_merged&&A.assignments)? A.assignments/(8.0*(double)A.t8_merged):0;
        printf("M=%d windows=%d tok=%.0f orig_plain=%.1fns/tok orig_pf=%.1f merged_plain=%.1f merged_pf=%.1f | ratios op/mp=%.3f op/mpf=%.3f op/opf=%.3f | T8 o=%lld m=%lld useful o=%.3f m=%.3f | merge=%.3fus tile=%.3fus\n",
            M,A.windows,A.tok,op,opf,mp,mpf, (mp>0?op/mp:0),(mpf>0?op/mpf:0),(opf>0?op/opf:0),
            A.t8_orig,A.t8_merged,useful_o,useful_m, A.windows?1000*A.merge_ms/A.windows:0, A.windows?1000*A.tile_ms/A.windows:0);
        printf("  parity(first window/layer): inter_blocks_mismatch=%lld/%lld bytes=%lld part_mismatch=%lld/%lld maxdiff=%.3g dnonly_mismatch=%lld merge_mismatch=%lld/%lld merge_maxdiff=%.3g\n",
            A.par_inter_blocks,A.par_inter_total_blocks,A.par_inter_bytes,A.par_part_mismatch,A.par_part_total,A.part_maxdiff,A.par_dnonly_mismatch,A.par_merge_mismatch,A.par_merge_total,A.merge_maxdiff);
        if(!first) js<<",\n"; first=false;
        js<<"    {\"M\": "<<M<<", \"windows\": "<<A.windows<<", \"tokens\": "<<(long long)A.tok
          <<", \"orig_plain_ns_per_tok\": "<<op<<", \"orig_pf_ns_per_tok\": "<<opf
          <<", \"merged_plain_ns_per_tok\": "<<mp<<", \"merged_pf_ns_per_tok\": "<<mpf
          <<", \"ratio_merged_plain_vs_orig\": "<<(mp>0?op/mp:0)
          <<", \"ratio_merged_pf_vs_orig\": "<<(mpf>0?op/mpf:0)
          <<", \"ratio_orig_pf_vs_orig\": "<<(opf>0?op/opf:0)
          <<", \"t8_orig\": "<<A.t8_orig<<", \"t8_merged\": "<<A.t8_merged
          <<", \"useful_orig\": "<<useful_o<<", \"useful_merged\": "<<useful_m
          <<", \"merge_us_per_window\": "<<(A.windows?1000*A.merge_ms/A.windows:0)
          <<", \"tile_us_per_window\": "<<(A.windows?1000*A.tile_ms/A.windows:0)
          <<", \"parity_inter_blocks_mismatch\": "<<A.par_inter_blocks
          <<", \"parity_inter_blocks_total\": "<<A.par_inter_total_blocks
          <<", \"parity_inter_bytes_mismatch\": "<<A.par_inter_bytes
          <<", \"parity_part_mismatch\": "<<A.par_part_mismatch
          <<", \"parity_part_total\": "<<A.par_part_total
          <<", \"parity_part_maxdiff\": "<<A.part_maxdiff
          <<", \"parity_dnonly_mismatch\": "<<A.par_dnonly_mismatch
          <<", \"parity_merge_mismatch\": "<<A.par_merge_mismatch
          <<", \"parity_merge_total\": "<<A.par_merge_total
          <<", \"parity_merge_maxdiff\": "<<A.merge_maxdiff<<"}";
    }
    js<<"\n  ],\n  \"carveout\": [\n";
    first=true;
    for(auto& kv: carve){
        int M=kv.first; Carve& C=kv.second;
        printf("carveout M=%d pf joined: 32KiB=%.1fns/tok occGU=%d occDN=%d | 64KiB=%.1fns/tok occGU=%d occDN=%d\n",
            M, C.tok?C.ms_32*1e6/C.tok:0, C.occ_gu_32,C.occ_dn_32, C.tok?C.ms_64*1e6/C.tok:0, C.occ_gu_64,C.occ_dn_64);
        if(!first) js<<",\n"; first=false;
        js<<"    {\"M\": "<<M<<", \"tokens\": "<<C.tok
          <<", \"pf_ns_per_tok_32k\": "<<(C.tok?C.ms_32*1e6/C.tok:0)
          <<", \"pf_ns_per_tok_64k\": "<<(C.tok?C.ms_64*1e6/C.tok:0)
          <<", \"occ_gu_32k\": "<<C.occ_gu_32<<", \"occ_gu_64k\": "<<C.occ_gu_64
          <<", \"occ_dn_32k\": "<<C.occ_dn_32<<", \"occ_dn_64k\": "<<C.occ_dn_64<<"}";
    }
    js<<"\n  ]\n}\n";
    if(!json_path.empty()){
        std::ofstream o(json_path);
        if(!o){fprintf(stderr,"ERROR: cannot open json output %s\n",json_path.c_str()); return 1;}
        o<<js.str();
        o.flush();
        o.close();
        if(!o){fprintf(stderr,"ERROR: failed writing json output %s\n",json_path.c_str()); return 1;}
        printf("json -> %s\n",json_path.c_str());
    }
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1)); CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
