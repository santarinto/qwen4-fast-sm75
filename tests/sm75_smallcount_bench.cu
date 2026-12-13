// Q4SM-46: small-count routed MoE replay bench (GU/DN stile at c=1,2,4,8).
//
// Replays synthetic small-count routing mixes through the plain stile
// kernels of csrc/kernels_iq_w4.cuh (GU IQ4_XS + DN Q4_K, the UD-IQ4_XS
// routed formats) at the exact launch configurations under test:
//   GU: grid 144/288 (current) vs 128, shared stride 32 vs 36
//   DN: grid 432/576 (current) vs 256, warp-per-output DP4A control
// Outputs are compared bit-for-bit against the current-configuration
// baseline (stride 32, current grids) before timing is trusted; the bench
// exits nonzero on any parity mismatch.
//
// Mixes: uniform 8 experts x c tokens for c=1,2,4,8 (T=c tokens), plus a
// realistic T=8 verify mix (64 experts x 1 token). Stile weights are
// deterministic pseudo-random blobs with sane scale fields.
//
// Build (sm_75):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 -Xptxas=-v,-warn-spills \
//     tests/sm75_smallcount_bench.cu -o smallcount_bench
// Run:
//   ./smallcount_bench [--samples 7] [--reps 200] [--isolated|--graph]
// Timing modes: default queued launches; --isolated syncs per launch;
// --graph captures the launches into a CUDA graph and times replays (no CPU
// submission gaps inside the timed window, as in graphed production decode).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <random>
#include <functional>

#include "../csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

#define CUDA_CHECK(call) do { cudaError_t _e=(call); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA ERROR %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); std::exit(1);} } while(0)

template<class T> static T* dev_alloc(size_t count){
    T* p=nullptr; CUDA_CHECK(cudaMalloc(&p, count*sizeof(T))); return p;
}
template<class T> static T* dev_copy(const std::vector<T>& v){
    T* p=dev_alloc<T>(v.size());
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

static size_t parity_failures = 0;

// Lane-tagged Q8_1 fill: bytes depend on (token, blk, byte) so wrong-token or
// wrong-block reads change outputs. n_rhs blocks per token (16 inter / 64 x).
__global__ void fill_q8_lane_tagged(block_q8_1* __restrict__ X, int T, int n_rhs, int seed){
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx>=T*n_rhs) return;
    int tok = idx / n_rhs, blk = idx % n_rhs;
    block_q8_1 b;
    for (int q=0;q<32;++q)
        b.qs[q] = (int8_t)((tok*131 + blk*17 + q*29 + seed*7 + 3) & 0xff);
    float dsx = 0.005f*(1 + ((tok+blk)%5)) + 0.0001f*(blk%13);
    float dsy = 0.01f*((int)((tok*3+blk)%11) - 5);
    b.ds = __floats2half2_rn(dsx, dsy);
    X[idx]=b;
}

static void fix_gu_scales(std::vector<uint8_t>& blob, size_t stile_bytes, size_t n_stiles){
    half h = __float2half(0.01f); uint16_t u; memcpy(&u,&h,2);
    for (size_t s=0;s<n_stiles;++s)
        for (int r=0;r<16;++r){
            size_t off = s*stile_bytes + r*2;
            blob[off]=(uint8_t)u; blob[off+1]=(uint8_t)(u>>8);
        }
}
static void fix_dn_scales(std::vector<uint8_t>& blob, size_t stile_bytes, size_t n_stiles){
    half h1=__float2half(0.01f), h2=__float2half(0.002f);
    uint16_t u1,u2; memcpy(&u1,&h1,2); memcpy(&u2,&h2,2);
    for (size_t s=0;s<n_stiles;++s)
        for (int r=0;r<16;++r){
            size_t off = s*stile_bytes + r*4;
            blob[off]=(uint8_t)u1; blob[off+1]=(uint8_t)(u1>>8);
            blob[off+2]=(uint8_t)u2; blob[off+3]=(uint8_t)(u2>>8);
        }
}

// GU IQ4_XS DP4A control: warp = one 32-output block of one assignment,
// lane = output row. Per 32-element sub-block the integer dot is formed with
// __dp4a; FP updates run in (kbx, sub8) order per K half, halves summed as
// acc_lo + acc_hi (the MMA path's association), then the identical
// silu/quantize epilogue. Bit-identical to k_moe_gu_silu_s8tc_stile.
__global__ void __launch_bounds__(256) k_gu_dp4a_thread_iq4xs(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off
) {
    int n_act = n_active_ptr[0];
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    // total_assign is recovered as exp_offsets[last active + 1] via the last expert
    int total_assign = exp_offsets[active_exps[n_act - 1] + 1];
    if (gw >= total_assign * 16) return;
    int blk32  = gw & 15;
    int assign = gw >> 4;
    int exp_id = active_exps[n_act - 1];
    for (int a = 0; a < n_act; ++a){
        int e = active_exps[a];
        if (assign < exp_offsets[e + 1]){ exp_id = e; break; }
    }
    int tok = sorted_tok[assign];
    int row = blk32 * 32 + lane;
    int tile_row = row >> 4, row_in = row & 15, hi = row_in >> 3, gid_r = row_in & 7;
    const block_q8_1* xq = x_q8 + (size_t)tok * 64;
    float acc_g_lo = 0.0f, acc_g_hi = 0.0f, acc_u_lo = 0.0f, acc_u_hi = 0.0f;
    #pragma unroll
    for (int kbx = 0; kbx < 8; ++kbx) {
        const s8tc_stile_iq4_xs* stg = reinterpret_cast<const s8tc_stile_iq4_xs*>(exp_ptrs[exp_id]) + tile_row * 8 + kbx;
        const s8tc_stile_iq4_xs* stu = reinterpret_cast<const s8tc_stile_iq4_xs*>(exp_ptrs[exp_id] + up_off) + tile_row * 8 + kbx;
        float dg = __half2float(stg->d[row_in]), du = __half2float(stu->d[row_in]);
        uint32_t shg = stg->sh[row_in], shu = stu->sh[row_in];
        uint32_t slg = stg->sl[row_in], slu = stu->sl[row_in];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            float dx = __low2float(xq[blk_k].ds);
            int lsg = ((slg >> (sub8 * 4)) & 0x0F) | (((shg >> (2 * sub8)) & 0x03) << 4);
            int lsu = ((slu >> (sub8 * 4)) & 0x0F) | (((shu >> (2 * sub8)) & 0x03) << 4);
            float dwg = dg * (float)(lsg - 32), dwu = du * (float)(lsu - 32);
            int isum_g = 0, isum_u = 0;
            #pragma unroll
            for (int c4 = 0; c4 < 8; ++c4) {
                uint2 qg = stg->q[sub8][gid_r * 4 + (c4 & 3)];
                uint2 qu = stu->q[sub8][gid_r * 4 + (c4 & 3)];
                uint32_t wg = hi ? qg.y : qg.x, wu = hi ? qu.y : qu.x;
                uint32_t bw = (uint32_t)get_int_b4(xq[blk_k].qs, c4);
                // Word-wise table expansion: .x = signed bytes of the low
                // nibbles (elements 0..15 chunk), .y = high nibbles (16..31).
                int2 tg = get_int_from_table_16((int)wg);
                int2 tu = get_int_from_table_16((int)wu);
                uint32_t awg = (uint32_t)(c4 < 4 ? tg.x : tg.y);
                uint32_t awu = (uint32_t)(c4 < 4 ? tu.x : tu.y);
                isum_g = __dp4a((int)awg, (int)bw, isum_g);
                isum_u = __dp4a((int)awu, (int)bw, isum_u);
            }
            if (kbx < 4){
                acc_g_lo = fmaf((float)isum_g, dwg * dx, acc_g_lo);
                acc_u_lo = fmaf((float)isum_u, dwu * dx, acc_u_lo);
            } else {
                acc_g_hi = fmaf((float)isum_g, dwg * dx, acc_g_hi);
                acc_u_hi = fmaf((float)isum_u, dwu * dx, acc_u_hi);
            }
        }
    }
    float g = acc_g_lo + acc_g_hi;
    float u = acc_u_lo + acc_u_hi;
    float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
    float amax = warp_reduce_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    block_q8_1* dst = inter_q8 + (size_t)assign * 16 + blk32;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
}

struct Mix {
    const char* name;
    int T;                 // tokens
    int n_exp;             // active experts
    std::vector<int> toks; // sorted_tok, size total_assign
    std::vector<int> slots;// sorted_slot
    std::vector<int> exp_off; // [257] offsets indexed by expert id
};

static Mix make_uniform(int c){
    Mix m; m.name = c==1?"T1_c1":(c==2?"T2_c2":(c==4?"T4_c4":"T8_c8"));
    m.T=c; m.n_exp=8;
    m.exp_off.assign(257,0);
    for (int e=0;e<8;++e){
        m.exp_off[e+1] = m.exp_off[e] + c;
        for (int j=0;j<c;++j){ m.toks.push_back(j); m.slots.push_back(e); }
    }
    for (int e=8;e<256;++e) m.exp_off[e+1]=m.exp_off[e];
    return m;
}
static Mix make_verify8(){
    Mix m; m.name="T8_verify"; m.T=8; m.n_exp=64;
    m.exp_off.assign(257,0);
    for (int e=0;e<64;++e){
        m.exp_off[e+1]=m.exp_off[e]+1;
        m.toks.push_back(e/8); m.slots.push_back(e%8);
    }
    for (int e=64;e<256;++e) m.exp_off[e+1]=m.exp_off[e];
    return m;
}

struct Ctx { int samples=7, reps=200; bool isolated=false; bool graph=false; };

// Q4SM-46 controls (bench-local): DN Q4_K DP4A replacements for the MMA
// stile path at tiny counts. Both keep per-sub-block integer subgroup sums
// and the exact FP32 update order of stile_kbx_mma_1x8, writing the same
// separate weighted moe_part8 slots, so outputs are bit-identical.
// (a) warp-per-output: lane = element in sub-block, xor-reduce integer sum.
// (b) thread-per-output: lane = output row, __dp4a over 4-element chunks.
// GU control: thread-per-output-row IQ4_XS DP4A (lane = row in 32-block),
// retaining the two K halves (acc_lo += kbx<4, acc_hi += kbx>=4, then
// g = acc_lo + acc_hi) exactly as the MMA path's shared reduction does.
__global__ void __launch_bounds__(256) k_dn_dp4a_warp_q4k(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_off
) {
    int n_act = n_active_ptr[0];
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (gw >= n_act * HIDDEN_SIZE) return;
    int act_idx = gw / HIDDEN_SIZE;
    int row     = gw % HIDDEN_SIZE;
    int exp_id  = active_exps[act_idx];
    int start   = exp_offsets[exp_id];
    int cnt     = exp_offsets[exp_id + 1] - start;
    const uint8_t* base = exp_ptrs[exp_id] + dn_off;
    int tile_row = row >> 4, row_in = row & 15, hi = row_in >> 3, gid_r = row_in & 7;
    int e_word_lane = gid_r * 4 + ((lane & 15) >> 2);
    int e_shift     = 8 * (lane & 3) + 4 * (lane >> 4);
    for (int j = 0; j < cnt; ++j) {
        int pos  = start + j;
        int tok  = sorted_tok[pos], sl = sorted_slot[pos];
        float tw = topk_w[(size_t)tok * TOP_K + sl];
        const block_q8_1* xq = inter_q8 + (size_t)pos * 16;
        float accf = 0.0f;
        #pragma unroll
        for (int kbx = 0; kbx < 2; ++kbx) {
            const s8tc_stile_q4_K* st = reinterpret_cast<const s8tc_stile_q4_K*>(base) + tile_row * 2 + kbx;
            float2 dmv = __half22float2(st->dm[row_in]);
            uint32_t sw0 = st->sc0[row_in], sw1 = st->sc1[row_in], sw2 = st->sc2[row_in];
            #pragma unroll
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                int sc, mn;
                get_scale_min_k4_u32(sub8, sw0, sw1, sw2, sc, mn);
                float dw = dmv.x * (float)sc, dmin = dmv.y * (float)mn;
                uint2 qv = st->q[sub8][e_word_lane];
                uint32_t w = hi ? qv.y : qv.x;
                int sub = (int)((w >> e_shift) & 0xFu) * (int)xq[kbx * 8 + sub8].qs[lane];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sub += __shfl_xor_sync(0xFFFFFFFFu, sub, off);
                float2 ds = __half22float2(xq[kbx * 8 + sub8].ds);
                accf = fmaf((float)sub, dw * ds.x, fmaf(-dmin, ds.y, accf));
            }
        }
        if (lane == 0) moe_part8[((size_t)tok * TOP_K + sl) * HIDDEN_SIZE + row] = accf * tw;
    }
}

__global__ void __launch_bounds__(256) k_dn_dp4a_thread_q4k(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_off
) {
    int n_act = n_active_ptr[0];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_act * HIDDEN_SIZE) return;
    int act_idx = tid / HIDDEN_SIZE;
    int row     = tid % HIDDEN_SIZE;
    int exp_id  = active_exps[act_idx];
    int start   = exp_offsets[exp_id];
    int cnt     = exp_offsets[exp_id + 1] - start;
    const uint8_t* base = exp_ptrs[exp_id] + dn_off;
    int tile_row = row >> 4, row_in = row & 15, hi = row_in >> 3, gid_r = row_in & 7;
    for (int j = 0; j < cnt; ++j) {
        int pos  = start + j;
        int tok  = sorted_tok[pos], sl = sorted_slot[pos];
        float tw = topk_w[(size_t)tok * TOP_K + sl];
        const block_q8_1* xq = inter_q8 + (size_t)pos * 16;
        float accf = 0.0f;
        #pragma unroll
        for (int kbx = 0; kbx < 2; ++kbx) {
            const s8tc_stile_q4_K* st = reinterpret_cast<const s8tc_stile_q4_K*>(base) + tile_row * 2 + kbx;
            float2 dmv = __half22float2(st->dm[row_in]);
            uint32_t sw0 = st->sc0[row_in], sw1 = st->sc1[row_in], sw2 = st->sc2[row_in];
            #pragma unroll
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                int sc, mn;
                get_scale_min_k4_u32(sub8, sw0, sw1, sw2, sc, mn);
                float dw = dmv.x * (float)sc, dmin = dmv.y * (float)mn;
                int isum = 0;
                #pragma unroll
                for (int c4 = 0; c4 < 8; ++c4) {
                    uint2 qv = st->q[sub8][gid_r * 4 + (c4 & 3)];
                    uint32_t w = hi ? qv.y : qv.x;
                    uint32_t aw = (c4 < 4) ? (w & 0x0F0F0F0Fu) : ((w >> 4) & 0x0F0F0F0Fu);
                    uint32_t bw = (uint32_t)get_int_b4(xq[kbx * 8 + sub8].qs, c4);
                    isum = __dp4a((int)aw, (int)bw, isum);
                }
                float2 ds = __half22float2(xq[kbx * 8 + sub8].ds);
                accf = fmaf((float)isum, dw * ds.x, fmaf(-dmin, ds.y, accf));
            }
        }
        moe_part8[((size_t)tok * TOP_K + sl) * HIDDEN_SIZE + row] = accf * tw;
    }
}

static void run_mix(const Mix& mix, Ctx& ctx, cudaEvent_t ev0, cudaEvent_t ev1){
    const int T=mix.T, n_exp=mix.n_exp;
    const int total_assign=(int)mix.toks.size();
    std::mt19937 gen(777);

    // ---- GU expert blobs (gate+up), DN expert blobs ----
    constexpr size_t GU_STILE = sizeof(s8tc_stile_iq4_xs);
    constexpr size_t DN_STILE = sizeof(s8tc_stile_q4_K);
    const size_t gu_half_stiles = 32*8;                  // 32 row-tiles x 8 kbx-tiles (all the kernel addresses)
    const size_t gu_half_bytes  = gu_half_stiles*GU_STILE;
    const size_t dn_stiles      = 128*2;                 // [2048,512] / (16x256)

    std::vector<uint8_t*> gu_host_ptrs(n_exp), dn_host_ptrs(n_exp);
    std::vector<uint8_t*> gu_devs, dn_devs;
    for (int e=0;e<n_exp;++e){
        std::vector<uint8_t> blob(2*gu_half_bytes);
        for (auto& b: blob) b=(uint8_t)(gen()&0xff);
        fix_gu_scales(blob, GU_STILE, 2*gu_half_stiles);
        uint8_t* d = dev_copy<uint8_t>(blob);
        gu_devs.push_back(d); gu_host_ptrs[e]=d;
    }
    for (int e=0;e<n_exp;++e){
        std::vector<uint8_t> blob(dn_stiles*DN_STILE);
        for (auto& b: blob) b=(uint8_t)(gen()&0xff);
        fix_dn_scales(blob, DN_STILE, dn_stiles);
        uint8_t* d = dev_copy<uint8_t>(blob);
        dn_devs.push_back(d); dn_host_ptrs[e]=d;
    }
    const uint8_t* const* d_gu_ptrs = (const uint8_t* const*)dev_copy<uint8_t*>(gu_host_ptrs);
    const uint8_t* const* d_dn_ptrs = (const uint8_t* const*)dev_copy<uint8_t*>(dn_host_ptrs);

    std::vector<int> act(n_exp); for (int e=0;e<n_exp;++e) act[e]=e;
    int* d_act = dev_copy<int>(act);
    int* d_exp_off = dev_copy<int>(mix.exp_off);
    int* d_nact = dev_alloc<int>(1);
    { int v=n_exp; CUDA_CHECK(cudaMemcpy(d_nact,&v,4,cudaMemcpyHostToDevice)); }
    int* d_tok = dev_copy<int>(mix.toks);
    int* d_slot = dev_copy<int>(mix.slots);
    std::vector<float> hw((size_t)T*8);
    for (size_t i=0;i<hw.size();++i) hw[i]=0.05f*(1+(i%7));
    float* d_tw = dev_copy<float>(hw);

    block_q8_1* d_x = dev_alloc<block_q8_1>((size_t)T*64);
    fill_q8_lane_tagged<<<(T*64+255)/256,256>>>(d_x,T,64,1);
    // inter_q8 is indexed by sorted assignment position, not token id.
    block_q8_1* d_inter_ref = dev_alloc<block_q8_1>((size_t)total_assign*16);
    block_q8_1* d_inter_alt = dev_alloc<block_q8_1>((size_t)total_assign*16);
    block_q8_1* d_inter_in  = dev_alloc<block_q8_1>((size_t)total_assign*16);
    fill_q8_lane_tagged<<<(total_assign*16+255)/256,256>>>(d_inter_in,total_assign,16,2);
    float* d_part_ref = dev_alloc<float>((size_t)T*8*HIDDEN_SIZE);
    float* d_part_alt = dev_alloc<float>((size_t)T*8*HIDDEN_SIZE);
    CUDA_CHECK(cudaGetLastError());

    size_t up_off = gu_half_bytes;
    const int gu_base_grid = (T==1)?144:288;
    const int dn_base_grid = (T==1)?432:576;

    auto launch_gu = [&](int grid, int stride36, block_q8_1* out, cudaStream_t st=0){
        if (stride36==2){
            int blocks=(total_assign*16+7)/8;
            k_gu_dp4a_thread_iq4xs<<<blocks,256,0,st>>>(d_gu_ptrs,d_act,d_nact,d_exp_off,d_tok,d_x,out,up_off);
        }
        else if (stride36) k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS,36><<<grid,256,0,st>>>(d_gu_ptrs,d_act,d_nact,d_exp_off,d_tok,d_x,out,up_off);
        else          k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS,32><<<grid,256,0,st>>>(d_gu_ptrs,d_act,d_nact,d_exp_off,d_tok,d_x,out,up_off);
    };
    auto launch_dn = [&](int kind, float* out, cudaStream_t st=0){
        if (kind==0)      k_moe_down_s8tc_stile<GGML_TYPE_Q4_K><<<dn_base_grid,128,0,st>>>(d_dn_ptrs,d_act,d_nact,d_exp_off,d_tok,d_slot,d_tw,d_inter_in,out,0);
        else if (kind==1) k_moe_down_s8tc_stile<GGML_TYPE_Q4_K><<<256,128,0,st>>>(d_dn_ptrs,d_act,d_nact,d_exp_off,d_tok,d_slot,d_tw,d_inter_in,out,0);
        else if (kind==2) {
            int blocks=(n_exp*HIDDEN_SIZE+7)/8;
            k_dn_dp4a_warp_q4k<<<blocks,256,0,st>>>(d_dn_ptrs,d_act,d_nact,d_exp_off,d_tok,d_slot,d_tw,d_inter_in,out,0);
        } else {
            int blocks=(n_exp*HIDDEN_SIZE+255)/256;
            k_dn_dp4a_thread_q4k<<<blocks,256,0,st>>>(d_dn_ptrs,d_act,d_nact,d_exp_off,d_tok,d_slot,d_tw,d_inter_in,out,0);
        }
    };

    auto time_it = [&](const char* label, const std::function<void(cudaStream_t)>& fn)->double{
        const int reps = ctx.isolated ? 1 : ctx.reps;
        std::vector<double> ss;
        if (ctx.graph){
            // PR #28 (Greptile P2): capture `reps` launches into a CUDA graph
            // and time graph replays, so CPU submission gaps between launches
            // cannot be counted as kernel time. This mirrors production
            // single-token decode, which runs inside a CUDA graph.
            cudaStream_t cs=nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
            fn(cs); CUDA_CHECK(cudaStreamSynchronize(cs)); // warmup outside capture
            cudaGraph_t graph=nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
            for (int i=0;i<reps;++i) fn(cs);
            CUDA_CHECK(cudaStreamEndCapture(cs, &graph));
            cudaGraphExec_t exec=nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int s=0;s<ctx.samples;++s){
                CUDA_CHECK(cudaEventRecord(ev0, cs));
                CUDA_CHECK(cudaGraphLaunch(exec, cs));
                CUDA_CHECK(cudaEventRecord(ev1, cs));
                CUDA_CHECK(cudaStreamSynchronize(cs));
                float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
                ss.push_back(ms*1000.0/reps);
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(cs));
        } else {
            fn(0); CUDA_CHECK(cudaDeviceSynchronize());
            for (int s=0;s<ctx.samples;++s){
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int i=0;i<reps;++i) fn(0);
                CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaDeviceSynchronize());
                float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
                ss.push_back(ms*1000.0/reps);
            }
        }
        std::sort(ss.begin(), ss.end());
        double med=ss[ss.size()/2];
        printf("  %-22s %9.2f us\n", label, med);
        return med;
    };

    printf("== %s (T=%d n_exp=%d assigns=%d) ==\n", mix.name, T, n_exp, total_assign);
    std::vector<uint8_t> href((size_t)total_assign*16*sizeof(block_q8_1)), halt(href.size());
    std::vector<char> fref((size_t)T*8*HIDDEN_SIZE*4), falt(fref.size());

    // GU baseline (current grid, stride 32)
    CUDA_CHECK(cudaMemset(d_inter_ref,0,href.size()));
    launch_gu(gu_base_grid,0,d_inter_ref); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(href.data(),d_inter_ref,href.size(),cudaMemcpyDeviceToHost));
    double gu_base_us=0, dn_base_us=0;
    struct GuVar{const char* name; int grid; int s36; bool is_base;};
    const int gu128 = 128;
    std::vector<GuVar> gu_vars={
        {"gu_base",gu_base_grid,0,true},{"gu_g128_s32",gu128,0,false},
        {"gu_g128_s36",gu128,1,false},{"gu_g144_s36",144,1,false},
        {"gu_g288_s32",288,0,false},{"gu_g288_s36",288,1,false},
        {"gu_dp4a",0,2,false},
    };
    for (auto& v: gu_vars){
        CUDA_CHECK(cudaMemset(d_inter_alt,0,href.size()));
        launch_gu(v.grid,v.s36,d_inter_alt); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(halt.data(),d_inter_alt,href.size(),cudaMemcpyDeviceToHost));
        size_t mism=0;
        for (size_t i=0;i<href.size();++i) if (href[i]!=halt[i]) mism++;
        char lab[64]; snprintf(lab,sizeof(lab),"%s mism=%zu",v.name,mism);
        if (mism) parity_failures+=mism;
        double med=time_it(lab,[&](cudaStream_t st){ launch_gu(v.grid,v.s36,d_inter_alt,st); });
        if (v.is_base) gu_base_us=med;
        else printf("    -> vs gu_base %.3fx\n", gu_base_us/med);
    }

    CUDA_CHECK(cudaMemset(d_part_ref,0,fref.size()));
    launch_dn(0,d_part_ref); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(fref.data(),d_part_ref,fref.size(),cudaMemcpyDeviceToHost));
    struct DnVar{const char* name; int kind;};
    std::vector<DnVar> dn_vars={{"dn_base",0},{"dn_g256",1},{"dn_dp4a_warp",2},{"dn_dp4a_thread",3}};
    for (auto& v: dn_vars){
        CUDA_CHECK(cudaMemset(d_part_alt,0,fref.size()));
        launch_dn(v.kind,d_part_alt); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(falt.data(),d_part_alt,fref.size(),cudaMemcpyDeviceToHost));
        size_t mism=0;
        for (size_t i=0;i<fref.size();i+=4) if (memcmp(&fref[i],&falt[i],4)!=0) mism++;
        char lab[64]; snprintf(lab,sizeof(lab),"%s mism=%zu",v.name,mism);
        if (mism) parity_failures+=mism;
        double med=time_it(lab,[&](cudaStream_t st){ launch_dn(v.kind,d_part_alt,st); });
        if (v.kind==0) dn_base_us=med;
        else printf("    -> vs dn_base %.3fx\n", dn_base_us/med);
    }

    for (auto* p: gu_devs) CUDA_CHECK(cudaFree(p));
    for (auto* p: dn_devs) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree((void*)d_gu_ptrs)); CUDA_CHECK(cudaFree((void*)d_dn_ptrs));
    CUDA_CHECK(cudaFree(d_act)); CUDA_CHECK(cudaFree(d_exp_off)); CUDA_CHECK(cudaFree(d_nact));
    CUDA_CHECK(cudaFree(d_tok)); CUDA_CHECK(cudaFree(d_slot)); CUDA_CHECK(cudaFree(d_tw));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_inter_ref)); CUDA_CHECK(cudaFree(d_inter_alt));
    CUDA_CHECK(cudaFree(d_inter_in)); CUDA_CHECK(cudaFree(d_part_ref)); CUDA_CHECK(cudaFree(d_part_alt));
}

int main(int argc,char**argv){
    Ctx ctx;
    auto parse_int=[&](const char* arg, const std::string& s)->int{
        char* end=nullptr; errno=0;
        long v=std::strtol(s.c_str(), &end, 10);
        if (errno!=0 || end==s.c_str() || *end!='\0' || v<INT_MIN || v>INT_MAX){
            fprintf(stderr,"invalid integer for %s: '%s'\n", arg, s.c_str()); std::exit(1);
        }
        return (int)v;
    };
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto need=[&]{ if(i+1>=argc){fprintf(stderr,"missing value for %s\n",a.c_str()); std::exit(1);} return std::string(argv[++i]); };
        if(a=="--samples") ctx.samples=parse_int("--samples", need());
        else if(a=="--reps") ctx.reps=parse_int("--reps", need());
        else if(a=="--isolated") ctx.isolated=true;
        else if(a=="--graph") ctx.graph=true;
        else { fprintf(stderr,"unknown arg %s\n",a.c_str()); return 1; }
    }
    if (ctx.samples<=0 || ctx.reps<=0){
        fprintf(stderr,"samples and reps must be positive (got samples=%d reps=%d)\n",ctx.samples,ctx.reps); return 1;
    }
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    printf("GPU %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    if (prop.major!=7 || prop.minor!=5){ fprintf(stderr,"Expected sm_75\n"); return 1; }
    cudaEvent_t ev0,ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    run_mix(make_uniform(1), ctx, ev0, ev1);
    run_mix(make_uniform(2), ctx, ev0, ev1);
    run_mix(make_uniform(4), ctx, ev0, ev1);
    run_mix(make_uniform(8), ctx, ev0, ev1);
    run_mix(make_verify8(), ctx, ev0, ev1);
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    if (parity_failures){
        fprintf(stderr,"PARITY FAILURES: %zu mismatched units\n", parity_failures);
        return 1;
    }
    return 0;
}
