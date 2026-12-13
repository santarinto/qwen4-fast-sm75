// Q4SM-44: packed SK4 (k_s8tc_packed_16r_sk4) full-tile specialization bench.
//
// Times the baseline masked BT4 kernel against full-tile variants
// (address hoisting, lossless Q8_1 panel incl. transform, adjacent B=64
// tile pairs, shared-epilogue column XOR, BT8) on deterministic wire-format
// weights for every active s8tc format. Variant outputs are compared
// bit-for-bit against the baseline (float output) before timing is trusted.
//
// Build (sm_75):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 -Xptxas=-v,-warn-spills \
//     tests/sm75_packed_sk4_bench.cu -o packed_sk4_bench
// Run:
//   ./packed_sk4_bench [--format Q5_K|all] [--B 32|64|both] [--N 12288] [--K 2048]
//                      [--samples 7] [--reps 50]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <random>

#include "../csrc/kernels_iq_sm86.cuh" // brings model_format_iq, ggml tables, kernels_iq_w4

using namespace q4iq;

#define CUDA_CHECK(call) do { cudaError_t _e=(call); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA ERROR %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); std::exit(1);} } while(0)

template<class T> static T* dev_alloc(size_t count){
    T* p=nullptr; CUDA_CHECK(cudaMalloc(&p, count*sizeof(T))); return p;
}

// Lane-tagged Q8_1 fill: qs byte depends on (token, blk, byte) so any
// token/quarter/half permutation in a variant changes its output.
__global__ void fill_q8_lane_tagged(block_q8_1* __restrict__ X, int B, int n_blks){
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int total = B*n_blks;
    if (idx>=total) return;
    int tok = idx / n_blks, blk = idx % n_blks;
    block_q8_1 b;
    for (int q=0;q<32;++q)
        b.qs[q] = (int8_t)((tok*131 + blk*17 + q*29 + 7) & 0xff);
    float dsx = 0.005f*(1 + (tok%5)) + 0.0001f*(blk%13);
    float dsy = 0.01f*((int)((tok*3+blk)%11) - 5);
    b.ds = __floats2half2_rn(dsx, dsy);
    X[idx]=b;
}

static size_t raw_block_bytes(int gt){
    switch(gt){
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
        case GGML_TYPE_Q4_0: return sizeof(block_q4_0);
        case GGML_TYPE_IQ4_XS: return sizeof(block_iq4_xs);
        case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K: return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
        default: return 0;
    }
}

// Random wire bytes with sane scale fields (first half2 = small finite d/dm).
static void fill_raw_format(std::vector<uint8_t>& raw, int gt, size_t bs, std::mt19937& gen){
    for (auto& b : raw) b = (uint8_t)(gen() & 0xff);
    half h1 = __float2half(0.01f), h2 = __float2half(0.002f);
    uint16_t u1,u2; memcpy(&u1,&h1,2); memcpy(&u2,&h2,2);
    for (size_t i=0;i<raw.size();i+=bs){
        auto put16=[&](size_t off,uint16_t v){ raw[i+off]=(uint8_t)v; raw[i+off+1]=(uint8_t)(v>>8); };
        if (gt==GGML_TYPE_Q8_0 || gt==GGML_TYPE_Q4_0 || gt==GGML_TYPE_IQ4_XS) put16(0,u1);
        else if (gt==GGML_TYPE_Q4_K || gt==GGML_TYPE_Q5_K){ put16(0,u1); put16(2,u2); }
        else if (gt==GGML_TYPE_Q6_K){ put16(bs-2,u1); }
    }
}

struct BenchCtx {
    int N=12288, K=2048;
    int samples=7, reps=50;
};

static size_t parity_failures = 0;

template<int GT>
static void run_format(int gt, const char* fmt_name, BenchCtx& ctx, const std::vector<int>& Bs){
    // K % 256 == 0 and N % 16 == 0 are validated in main before any launch.
    const int N=ctx.N, K=ctx.K, n_blks=K>>5, n_tiles=(N+15)>>4;
    constexpr size_t TB = s8tc_tile_bytes<GT>();
    size_t bs = raw_block_bytes(gt);
    // Raw row bytes: Q4_0/Q8_0 blocks hold 32 elements, the K-quants and
    // IQ4_XS blocks hold 256 (bench requires K % 256 == 0, see main).
    size_t rb = (size_t)(K / ((gt == GGML_TYPE_Q4_0 || gt == GGML_TYPE_Q8_0) ? 32 : 256)) * bs;
    std::vector<uint8_t> raw((size_t)N*rb);
    std::mt19937 gen(1234+gt);
    fill_raw_format(raw, gt, bs, gen);
    uint8_t* w = dev_alloc<uint8_t>(raw.size());
    CUDA_CHECK(cudaMemcpy(w, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    uint8_t* packed = dev_alloc<uint8_t>((size_t)n_tiles*n_blks*TB);
    int total_warps = n_tiles*n_blks;
    k_repack_to_s8tc<GT><<<(total_warps+3)/4,128>>>(w, packed, N, K, rb);
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t ev0,ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    for (int B : Bs){
        block_q8_1* X = dev_alloc<block_q8_1>((size_t)B*n_blks);
        fill_q8_lane_tagged<<<(B*n_blks+255)/256,256>>>(X,B,n_blks);
        float* y_ref = dev_alloc<float>((size_t)B*N);
        float* y_alt = dev_alloc<float>((size_t)B*N);
        // panel scratch
        int bt4_groups = B/8;
        uint32_t* pwords = dev_alloc<uint32_t>((size_t)n_blks*bt4_groups*64);
        half2* pds = dev_alloc<half2>((size_t)n_blks*bt4_groups*8);

        auto launch_base = [&]{
            int gy=(B+31)/32;
            k_s8tc_packed_16r_sk4<GT,4,true><<<dim3(n_tiles,gy),128>>>(packed,X,y_ref,N,K,B);
        };
        launch_base(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> href((size_t)B*N), halt((size_t)B*N);
        CUDA_CHECK(cudaMemcpy(href.data(), y_ref, href.size()*4, cudaMemcpyDeviceToHost));

        struct Variant { const char* name; int kind; }; // kind encodes run below
        // 0 base BT4 masked, 1 hoist, 2 panel, 3 hoist+pair, 4 panel+pair,
        // 5 hoist+xor, 6 panel+xor, 7 panel+pair+xor, 8 base BT8, 9 panel BT8, 10 hoist BT8
        std::vector<Variant> vars = {
            {"base_bt4",0},{"hoist_bt4",1},{"panel_bt4",2},
            {"hoist_pair",3},{"panel_pair",4},
            {"hoist_xor",5},{"panel_xor",6},{"panel_pair_xor",7},
            {"base_bt8",8},{"panel_bt8",9},{"hoist_bt8",10},
        };
        auto launch_variant = [&](int kind, float* y){
            int gy4=(B+31)/32;
            switch(kind){
                case 0: k_s8tc_packed_16r_sk4<GT,4,true><<<dim3(n_tiles,gy4),128>>>(packed,X,y,N,K,B); break;
                case 1: k_s8tc_packed_16r_sk4_full<GT,4,true,0><<<dim3(n_tiles,gy4),128>>>(packed,X,nullptr,nullptr,y,N,K,B); break;
                case 2: {
                    int warps=n_blks*(B/8);
                    k_s8tc_q8_panel<<<(warps+3)/4,128>>>(X,pwords,pds,n_blks,B);
                    k_s8tc_packed_16r_sk4_full<GT,4,true,1><<<dim3(n_tiles,gy4),128>>>(packed,nullptr,pwords,pds,y,N,K,B);
                    break; }
                case 3: k_s8tc_packed_16r_sk4_full<GT,4,true,2><<<dim3(n_tiles,gy4),128>>>(packed,X,nullptr,nullptr,y,N,K,B); break;
                case 4: {
                    int warps=n_blks*(B/8);
                    k_s8tc_q8_panel<<<(warps+3)/4,128>>>(X,pwords,pds,n_blks,B);
                    k_s8tc_packed_16r_sk4_full<GT,4,true,3><<<dim3(n_tiles,gy4),128>>>(packed,nullptr,pwords,pds,y,N,K,B);
                    break; }
                case 5: k_s8tc_packed_16r_sk4_full<GT,4,true,4><<<dim3(n_tiles,gy4),128>>>(packed,X,nullptr,nullptr,y,N,K,B); break;
                case 6: {
                    int warps=n_blks*(B/8);
                    k_s8tc_q8_panel<<<(warps+3)/4,128>>>(X,pwords,pds,n_blks,B);
                    k_s8tc_packed_16r_sk4_full<GT,4,true,5><<<dim3(n_tiles,gy4),128>>>(packed,nullptr,pwords,pds,y,N,K,B);
                    break; }
                case 7: {
                    int warps=n_blks*(B/8);
                    k_s8tc_q8_panel<<<(warps+3)/4,128>>>(X,pwords,pds,n_blks,B);
                    k_s8tc_packed_16r_sk4_full<GT,4,true,7><<<dim3(n_tiles,gy4),128>>>(packed,nullptr,pwords,pds,y,N,K,B);
                    break; }
                case 8: {
                    int gy8=(B+63)/64;
                    k_s8tc_packed_16r_sk4<GT,8,true><<<dim3(n_tiles,gy8),128>>>(packed,X,y,N,K,B);
                    break; }
                case 9: {
                    int warps=n_blks*(B/8);
                    k_s8tc_q8_panel<<<(warps+3)/4,128>>>(X,pwords,pds,n_blks,B);
                    int gy8=(B+63)/64;
                    k_s8tc_packed_16r_sk4_full<GT,8,true,1><<<dim3(n_tiles,gy8),128>>>(packed,nullptr,pwords,pds,y,N,K,B);
                    break; }
                case 10: {
                    int gy8=(B+63)/64;
                    k_s8tc_packed_16r_sk4_full<GT,8,true,0><<<dim3(n_tiles,gy8),128>>>(packed,X,nullptr,nullptr,y,N,K,B);
                    break; }
            }
        };

        printf("== %s N=%d K=%d B=%d ==\n", fmt_name, N, K, B);
        // panel transform alone (B=32: one BT4 group; also useful at 64)
        {
            int warps=n_blks*(B/8);
            auto tf=[&]{ k_s8tc_q8_panel<<<(warps+3)/4,128>>>(X,pwords,pds,n_blks,B); };
            tf(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for(int i=0;i<ctx.reps;++i) tf();
            CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaDeviceSynchronize());
            float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
            printf("  %-16s %9.2f us  (transform only)\n", "panel_transform", ms*1000.0/ctx.reps);
        }

        std::vector<double> base_samples;
        for (auto& v : vars){
            if (B!=64 && (v.kind==3||v.kind==4||v.kind==7)) continue; // pair is identity at B=32
            if (B<64 && (v.kind==8||v.kind==9||v.kind==10)) continue; // BT8 needs 64 tokens for this grid spec
            // parity vs baseline (float bitwise)
            CUDA_CHECK(cudaMemset(y_alt,0,(size_t)B*N*4));
            launch_variant(v.kind, y_alt);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(halt.data(), y_alt, halt.size()*4, cudaMemcpyDeviceToHost));
            size_t mism=0; double maxdiff=0;
            for (size_t i=0;i<href.size();++i){
                if (memcmp(&href[i],&halt[i],4)!=0){ mism++; maxdiff=std::max(maxdiff,(double)fabsf(href[i]-halt[i])); }
            }
            // timing: AB/BA by sample parity across variants is approximated by
            // repeating samples and taking median; variants run back-to-back per sample round below.
            std::vector<double> samples;
            for (int s=0;s<ctx.samples;++s){
                auto run_once=[&]{
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for(int i=0;i<ctx.reps;++i) launch_variant(v.kind,y_alt);
                    CUDA_CHECK(cudaEventRecord(ev1));
                };
                run_once(); CUDA_CHECK(cudaDeviceSynchronize());
                float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
                samples.push_back(ms*1000.0/ctx.reps);
            }
            std::sort(samples.begin(), samples.end());
            double med=samples[samples.size()/2];
            if (v.kind==0) base_samples=samples;
            // vs_base is always against base_bt4 (kind 0), BT8 kinds included.
            double ratio = !base_samples.empty()
                ? base_samples[base_samples.size()/2]/med : 1.0;
            printf("  %-16s %9.2f us  vs_base %6.3fx  mismatches=%zu maxdiff=%g\n",
                   v.name, med, ratio, mism, maxdiff);
            if (mism){ fprintf(stderr,"  !! PARITY FAIL %s\n", v.name); parity_failures += mism; }
        }
        CUDA_CHECK(cudaFree(X)); CUDA_CHECK(cudaFree(y_ref)); CUDA_CHECK(cudaFree(y_alt));
        CUDA_CHECK(cudaFree(pwords)); CUDA_CHECK(cudaFree(pds));
    }
    CUDA_CHECK(cudaFree(w)); CUDA_CHECK(cudaFree(packed));
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
}

int main(int argc,char**argv){
    std::string fmt="Q5_K"; std::string bsel="both"; BenchCtx ctx;
    auto parse_int=[&](const char* arg, const std::string& s)->int{
        char* end=nullptr; errno=0;
        long v=std::strtol(s.c_str(), &end, 10);
        if (errno!=0 || end==s.c_str() || *end!='\0'){
            fprintf(stderr,"invalid integer for %s: '%s'\n", arg, s.c_str()); std::exit(1);
        }
        return (int)v;
    };
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto need=[&]{ if(i+1>=argc){fprintf(stderr,"missing value for %s\n",a.c_str()); std::exit(1);} return std::string(argv[++i]); };
        if(a=="--format") fmt=need();
        else if(a=="--B") bsel=need();
        else if(a=="--N") ctx.N=parse_int("--N", need());
        else if(a=="--K") ctx.K=parse_int("--K", need());
        else if(a=="--samples") ctx.samples=parse_int("--samples", need());
        else if(a=="--reps") ctx.reps=parse_int("--reps", need());
        else { fprintf(stderr,"unknown arg %s\n",a.c_str()); return 1; }
    }
    // Validate everything before any CUDA query, allocation or launch.
    if (fmt!="all" && fmt!="Q5_K" && fmt!="Q6_K" && fmt!="Q4_K" && fmt!="IQ4_XS" && fmt!="Q4_0" && fmt!="Q8_0"){
        fprintf(stderr,"unknown format '%s' (expected all|Q5_K|Q6_K|Q4_K|IQ4_XS|Q4_0|Q8_0)\n",fmt.c_str()); return 1;
    }
    std::vector<int> Bs;
    if      (bsel=="both") Bs={32,64};
    else if (bsel=="32")   Bs={32};
    else if (bsel=="64")   Bs={64};
    else { fprintf(stderr,"unsupported --B '%s' (expected 32|64|both)\n",bsel.c_str()); return 1; }
    if (ctx.N<=0 || ctx.K<=0 || ctx.samples<=0 || ctx.reps<=0){
        fprintf(stderr,"N, K, samples and reps must be positive (got N=%d K=%d samples=%d reps=%d)\n",
                ctx.N, ctx.K, ctx.samples, ctx.reps); return 1;
    }
    if (ctx.N%16!=0){ fprintf(stderr,"--N must be a multiple of 16 (got %d)\n",ctx.N); return 1; }
    if (ctx.K%256!=0){ fprintf(stderr,"--K must be a multiple of 256 (got %d)\n",ctx.K); return 1; }
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    printf("GPU %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    if (prop.major!=7 || prop.minor!=5){ fprintf(stderr,"Expected sm_75\n"); return 1; }
    auto run_one=[&](int gt,const char* name){ 
        switch(gt){
            case GGML_TYPE_Q8_0: run_format<GGML_TYPE_Q8_0>(gt,name,ctx,Bs); break;
            case GGML_TYPE_Q4_0: run_format<GGML_TYPE_Q4_0>(gt,name,ctx,Bs); break;
            case GGML_TYPE_IQ4_XS: run_format<GGML_TYPE_IQ4_XS>(gt,name,ctx,Bs); break;
            case GGML_TYPE_Q4_K: run_format<GGML_TYPE_Q4_K>(gt,name,ctx,Bs); break;
            case GGML_TYPE_Q5_K: run_format<GGML_TYPE_Q5_K>(gt,name,ctx,Bs); break;
            case GGML_TYPE_Q6_K: run_format<GGML_TYPE_Q6_K>(gt,name,ctx,Bs); break;
        } };
    if (fmt=="all" || fmt=="Q5_K") run_one(GGML_TYPE_Q5_K,"Q5_K");
    if (fmt=="all" || fmt=="Q6_K") run_one(GGML_TYPE_Q6_K,"Q6_K");
    if (fmt=="all" || fmt=="Q4_K") run_one(GGML_TYPE_Q4_K,"Q4_K");
    if (fmt=="all" || fmt=="IQ4_XS") run_one(GGML_TYPE_IQ4_XS,"IQ4_XS");
    if (fmt=="all" || fmt=="Q4_0") run_one(GGML_TYPE_Q4_0,"Q4_0");
    if (fmt=="all" || fmt=="Q8_0") run_one(GGML_TYPE_Q8_0,"Q8_0");
    if (parity_failures){
        fprintf(stderr,"PARITY FAILURES: %zu mismatched floats\n", parity_failures);
        return 1;
    }
    return 0;
}
