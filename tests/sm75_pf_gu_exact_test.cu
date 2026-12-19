// Q4SM-45: bit-exactness test for the pf GU kernel
// (k_moe_gu_silu_s8tc_pf_stile) against the plain GU reference
// (k_moe_gu_silu_s8tc_stile), over per-expert counts
// 1,2,4,7,8,9,12,16,17,24,32,48,63,64,65,256.
//
// Stages compared bit-for-bit (D = exact pf: split-K halves + exact
// epilogue, i.e. the production kernel):
//   1. K-half accumulators (lo/hi, gate+up), the summed FP32 gate/up and
//      the BF16 product -- diagnostic pf copy with dumps vs a
//      thread-per-output DP4A oracle that accumulates in the plain
//      kernel's association (kbx<4 / kbx>=4, FMA per sub8).
//   2. Inter Q8_1 blocks (all 36 bytes: 32 codes + ds half2) -- production
//      pf GU vs plain GU, and the A/B/C/D diagnostic variants vs plain:
//        A: single chain kbx0..7 + fast epilogue (silu_f32, 127/amax)
//        B: split-K halves + fast epilogue
//        C: single chain + exact epilogue (silu_bitexact_f32, __fdiv_rn)
//        D: split-K halves + exact epilogue (test-local copy; must also
//           match the production kernel byte-for-byte)
//   3. Final part8 slots -- plain DN on plain inter vs pf DN on pf inter
//      (Q4_K down, incl. the minimum correction term).
//
// Inputs are synthetic: deterministic pseudo-random IQ4_XS stile blobs
// (sane scale fields) and lane-tagged Q8_1 x blocks at several ds scales
// (normal / tiny / huge / zero). Exits nonzero iff any D-stage or the
// production pf GU mismatches plain, or the oracle disagrees with plain
// (test-setup sanity). A/B/C mismatch counts are reported, not gated.
//
// Build (sm_75):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
//     -Xptxas=-v,-warn-spills tests/sm75_pf_gu_exact_test.cu \
//     -o pf_gu_exact_test
// Run: ./pf_gu_exact_test
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "../csrc/kernels_iq_sm86.cuh" // brings model_format_iq, ggml tables, kernels_iq_w4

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
static uint32_t fbits(float f){ uint32_t u; memcpy(&u,&f,4); return u; }

// Lane-tagged Q8_1 fill: bytes depend on (token, blk, byte, seed) so a
// wrong-token/wrong-block read changes outputs. ds_scale < 0 => all-zero x.
__global__ void fill_q8_lane_tagged(block_q8_1* __restrict__ X, int T, int n_rhs,
                                    int seed, float ds_scale){
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx>=T*n_rhs) return;
    int tok = idx / n_rhs, blk = idx % n_rhs;
    block_q8_1 b;
    for (int q=0;q<32;++q)
        b.qs[q] = (int8_t)((tok*131 + blk*17 + q*29 + seed*7 + 3) & 0xff);
    if (ds_scale < 0.0f){
        for (int q=0;q<32;++q) b.qs[q]=0;
        b.ds = __floats2half2_rn(0.0f, 0.0f);
    } else {
        float dsx = (0.005f*(1 + ((tok+blk)%5)) + 0.0001f*(blk%13)) * ds_scale;
        float dsy = 0.01f*((int)((tok*3+blk)%11) - 5) * ds_scale;
        b.ds = __floats2half2_rn(dsx, dsy);
    }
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

// ---- Diagnostic pf GU copy (test-local): SPLIT selects the two-half
// accumulation, EXACT the production epilogue helper vs the old fast one.
// DUMP additionally writes lo/hi fragment accumulators and the epilogue
// BF16 products to global buffers indexed [assign][512]. ----
template<int GTYPE, bool SPLIT, bool EXACT, bool DUMP=false>
__global__ void __launch_bounds__(256, 2) k_pf_gu_diag(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off,
    float* __restrict__ d_glo=nullptr, float* __restrict__ d_ghi=nullptr,
    float* __restrict__ d_ulo=nullptr, float* __restrict__ d_uhi=nullptr,
    float* __restrict__ d_vbf=nullptr,
    float* __restrict__ d_gsum=nullptr, float* __restrict__ d_usum=nullptr
) {
    int n_tiles = n_tiles_ptr[0];
    int blk     = blockIdx.y;
    int tid     = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid     = lane >> 2, gth = lane & 3;
    int rt      = wid & 1;
    int bt_w    = wid >> 1;
    int tb0     = bt_w * 16;

    __shared__ int   sXq[64][65];
    __shared__ half2 sXds[64][9];
    __shared__ int   s_tok[64];

    for (int tidx = blockIdx.x; tidx < n_tiles; tidx += gridDim.x) {
        int exp_id = tile_exp[tidx];
        int start  = tile_start[tidx];
        int m      = tile_cnt[tidx];
        if (m <= 0) continue;

        if (tid < m) s_tok[tid] = sorted_tok[start + tid];
        __syncthreads();

        const uint8_t* base_g = exp_ptrs[exp_id];
        const uint8_t* base_u = base_g + up_off;
        int st0 = (blk * 2 + rt) * 8;

        bool do0 = (tb0 < m), do1 = (tb0 + 8 < m);
        float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
        float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;
        float bg00=0,bg01=0,bg02=0,bg03=0, bg10=0,bg11=0,bg12=0,bg13=0;
        float bu00=0,bu01=0,bu02=0,bu03=0, bu10=0,bu11=0,bu12=0,bu13=0;

        if constexpr (SPLIT) {
            #pragma unroll 1
            for (int kbx = 0; kbx < 4; ++kbx) {
                pf_gu_stage_x(x_q8, s_tok, tid, m, kbx, sXq, sXds);
                __syncthreads();
                stile_kbx_mma_2x8_smem<GTYPE>(base_g, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
                stile_kbx_mma_2x8_smem<GTYPE>(base_u, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    au00,au01,au02,au03, au10,au11,au12,au13);
                __syncthreads();
            }
            #pragma unroll 1
            for (int kbx = 4; kbx < 8; ++kbx) {
                pf_gu_stage_x(x_q8, s_tok, tid, m, kbx, sXq, sXds);
                __syncthreads();
                stile_kbx_mma_2x8_smem<GTYPE>(base_g, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    bg00,bg01,bg02,bg03, bg10,bg11,bg12,bg13);
                stile_kbx_mma_2x8_smem<GTYPE>(base_u, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    bu00,bu01,bu02,bu03, bu10,bu11,bu12,bu13);
                __syncthreads();
            }
        } else {
            #pragma unroll 1
            for (int kbx = 0; kbx < 8; ++kbx) {
                pf_gu_stage_x(x_q8, s_tok, tid, m, kbx, sXq, sXds);
                __syncthreads();
                stile_kbx_mma_2x8_smem<GTYPE>(base_g, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
                stile_kbx_mma_2x8_smem<GTYPE>(base_u, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    au00,au01,au02,au03, au10,au11,au12,au13);
                __syncthreads();
            }
        }

        float* s_rg = reinterpret_cast<float*>(sXq);
        float* s_ru = s_rg + 64 * 32;
        int r0 = rt * 16 + gid, r1 = r0 + 8;
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        // (halves summed with __fadd_rn below, mirroring plain's shared sum)
        if constexpr (SPLIT) {
            if (do0) {
                s_rg[t0 * 32 + r0] = __fadd_rn(ag00, bg00); s_rg[t1 * 32 + r0] = __fadd_rn(ag01, bg01);
                s_rg[t0 * 32 + r1] = __fadd_rn(ag02, bg02); s_rg[t1 * 32 + r1] = __fadd_rn(ag03, bg03);
                s_ru[t0 * 32 + r0] = __fadd_rn(au00, bu00); s_ru[t1 * 32 + r0] = __fadd_rn(au01, bu01);
                s_ru[t0 * 32 + r1] = __fadd_rn(au02, bu02); s_ru[t1 * 32 + r1] = __fadd_rn(au03, bu03);
            }
            if (do1) {
                s_rg[(t0 + 8) * 32 + r0] = __fadd_rn(ag10, bg10); s_rg[(t1 + 8) * 32 + r0] = __fadd_rn(ag11, bg11);
                s_rg[(t0 + 8) * 32 + r1] = __fadd_rn(ag12, bg12); s_rg[(t1 + 8) * 32 + r1] = __fadd_rn(ag13, bg13);
                s_ru[(t0 + 8) * 32 + r0] = __fadd_rn(au10, bu10); s_ru[(t1 + 8) * 32 + r0] = __fadd_rn(au11, bu11);
                s_ru[(t0 + 8) * 32 + r1] = __fadd_rn(au12, bu12); s_ru[(t1 + 8) * 32 + r1] = __fadd_rn(au13, bu13);
            }
            if constexpr (DUMP) {
                // Per-fragment guards: t1 (and the do1 pair) can exceed m-1
                // at tile tails; those rows have no dump slot.
                if (do0 && t0 < m) {
                    d_glo[(start+t0)*512 + blk*32 + r0] = ag00;
                    d_glo[(start+t0)*512 + blk*32 + r1] = ag02;
                    d_ghi[(start+t0)*512 + blk*32 + r0] = bg00;
                    d_ghi[(start+t0)*512 + blk*32 + r1] = bg02;
                    d_ulo[(start+t0)*512 + blk*32 + r0] = au00;
                    d_ulo[(start+t0)*512 + blk*32 + r1] = au02;
                    d_uhi[(start+t0)*512 + blk*32 + r0] = bu00;
                    d_uhi[(start+t0)*512 + blk*32 + r1] = bu02;
                }
                if (do0 && t1 < m) {
                    d_glo[(start+t1)*512 + blk*32 + r0] = ag01;
                    d_glo[(start+t1)*512 + blk*32 + r1] = ag03;
                    d_ghi[(start+t1)*512 + blk*32 + r0] = bg01;
                    d_ghi[(start+t1)*512 + blk*32 + r1] = bg03;
                    d_ulo[(start+t1)*512 + blk*32 + r0] = au01;
                    d_ulo[(start+t1)*512 + blk*32 + r1] = au03;
                    d_uhi[(start+t1)*512 + blk*32 + r0] = bu01;
                    d_uhi[(start+t1)*512 + blk*32 + r1] = bu03;
                }
                if (do1 && t0 + 8 < m) {
                    d_glo[(start+t0+8)*512 + blk*32 + r0] = ag10;
                    d_glo[(start+t0+8)*512 + blk*32 + r1] = ag12;
                    d_ghi[(start+t0+8)*512 + blk*32 + r0] = bg10;
                    d_ghi[(start+t0+8)*512 + blk*32 + r1] = bg12;
                    d_ulo[(start+t0+8)*512 + blk*32 + r0] = au10;
                    d_ulo[(start+t0+8)*512 + blk*32 + r1] = au12;
                    d_uhi[(start+t0+8)*512 + blk*32 + r0] = bu10;
                    d_uhi[(start+t0+8)*512 + blk*32 + r1] = bu12;
                }
                if (do1 && t1 + 8 < m) {
                    d_glo[(start+t1+8)*512 + blk*32 + r0] = ag11;
                    d_glo[(start+t1+8)*512 + blk*32 + r1] = ag13;
                    d_ghi[(start+t1+8)*512 + blk*32 + r0] = bg11;
                    d_ghi[(start+t1+8)*512 + blk*32 + r1] = bg13;
                    d_ulo[(start+t1+8)*512 + blk*32 + r0] = au11;
                    d_ulo[(start+t1+8)*512 + blk*32 + r1] = au13;
                    d_uhi[(start+t1+8)*512 + blk*32 + r0] = bu11;
                    d_uhi[(start+t1+8)*512 + blk*32 + r1] = bu13;
                }
            }
        } else {
            if (do0) {
                s_rg[t0 * 32 + r0] = ag00; s_rg[t1 * 32 + r0] = ag01;
                s_rg[t0 * 32 + r1] = ag02; s_rg[t1 * 32 + r1] = ag03;
                s_ru[t0 * 32 + r0] = au00; s_ru[t1 * 32 + r0] = au01;
                s_ru[t0 * 32 + r1] = au02; s_ru[t1 * 32 + r1] = au03;
            }
            if (do1) {
                s_rg[(t0 + 8) * 32 + r0] = ag10; s_rg[(t1 + 8) * 32 + r0] = ag11;
                s_rg[(t0 + 8) * 32 + r1] = ag12; s_rg[(t1 + 8) * 32 + r1] = ag13;
                s_ru[(t0 + 8) * 32 + r0] = au10; s_ru[(t1 + 8) * 32 + r0] = au11;
                s_ru[(t0 + 8) * 32 + r1] = au12; s_ru[(t1 + 8) * 32 + r1] = au13;
            }
        }
        __syncthreads();

        for (int t = wid; t < m; t += 8) {
            float g = s_rg[t * 32 + lane];
            float u = s_ru[t * 32 + lane];
            block_q8_1* dst = inter_q8 + (size_t)(start + t) * 16 + blk;
            if constexpr (DUMP) {
                float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                size_t dpos = ((size_t)(start + t)) * 512 + blk * 32 + lane;
                d_vbf[dpos] = v;
                d_gsum[dpos] = g; // actual device sums read from shared memory
                d_usum[dpos] = u;
                stile_gu_silu_q8_epilogue_exact(g, u, dst, lane);
            } else if constexpr (EXACT) {
                stile_gu_silu_q8_epilogue_exact(g, u, dst, lane);
            } else {
                float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                float amax = warp_reduce_max(fabsf(v));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
                int sq = q;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
            }
        }
        __syncthreads();
    }
}

// ---- Plain-association oracle (thread-per-output DP4A, IQ4_XS): lo/hi
// halves in the plain kernel's FP32 association, exact epilogue, dumps of
// lo/hi and the BF16 product. Its inter_q8 must match plain GU exactly
// (sanity gate for the oracle itself). ----
__global__ void __launch_bounds__(256) k_gu_oracle_iq4xs(
    const uint8_t* __restrict__ exp_ptr,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off, int total_assign,
    float* __restrict__ d_glo, float* __restrict__ d_ghi,
    float* __restrict__ d_ulo, float* __restrict__ d_uhi,
    float* __restrict__ d_vbf,
    float* __restrict__ d_gsum, float* __restrict__ d_usum
) {
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (gw >= total_assign * 16) return;
    int blk32  = gw & 15;
    int assign = gw >> 4;
    int row = blk32 * 32 + lane;
    int tile_row = row >> 4, row_in = row & 15, hi = row_in >> 3, gid_r = row_in & 7;
    const block_q8_1* xq = x_q8 + (size_t)assign * 64; // sorted_tok[i] = i here
    float acc_g_lo = 0.0f, acc_g_hi = 0.0f, acc_u_lo = 0.0f, acc_u_hi = 0.0f;
    #pragma unroll 1
    for (int kbx = 0; kbx < 8; ++kbx) {
        const s8tc_stile_iq4_xs* stg = reinterpret_cast<const s8tc_stile_iq4_xs*>(exp_ptr) + tile_row * 8 + kbx;
        const s8tc_stile_iq4_xs* stu = reinterpret_cast<const s8tc_stile_iq4_xs*>(exp_ptr + up_off) + tile_row * 8 + kbx;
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
    size_t dpos = (size_t)assign * 512 + row;
    d_glo[dpos] = acc_g_lo; d_ghi[dpos] = acc_g_hi;
    d_ulo[dpos] = acc_u_lo; d_uhi[dpos] = acc_u_hi;
    float g = __fadd_rn(acc_g_lo, acc_g_hi);
    float u = __fadd_rn(acc_u_lo, acc_u_hi);
    float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
    d_vbf[dpos] = v;
    d_gsum[dpos] = g; // oracle FP32 sums (plain association)
    d_usum[dpos] = u;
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

static long long count_byte_mismatch(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b){
    long long n=0; for (size_t i=0;i<a.size();++i) if (a[i]!=b[i]) ++n; return n;
}
static long long count_float_mismatch(const std::vector<float>& a, const std::vector<float>& b){
    long long n=0; for (size_t i=0;i<a.size();++i) if (fbits(a[i])!=fbits(b[i])) ++n; return n;
}

// ---- Unit test: k_moe_merge_split_lists vs CPU reference ----
// Builds per-slice routed lists (uneven counts, nonzero slots, hot
// experts), runs the merge kernel with different GU/DN thresholds, and
// compares every output (win_off/win_tok/win_slot, plain lists, tile
// lists) bit-for-bit against a host reference implementing the same
// stable merge + split semantics.
static uint32_t splitmix32(uint32_t x){
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}
static long long test_merge_split_lists(){
    struct Case { int S; std::vector<int> rows; int thr_gu, thr_dn; uint32_t seed; };
    const Case cases[] = {
        {8, {64, 64, 37, 64, 1, 64, 12, 64}, 16, 8,  101},
        {3, {64, 5, 64},                     32, 16, 202},
        {2, {64, 64},                        0,  64, 303},
        {1, {17},                           16, 16, 404},
    };
    long long total_mism = 0;
    for (auto& cs : cases) {
        int S = cs.S;
        std::vector<int> bases(S, 0);
        for (int s = 1; s < S; ++s) bases[s] = bases[s - 1] + cs.rows[s - 1];
        int W = bases[S - 1] + cs.rows[S - 1];
        // per-slice assignments, grouped by expert (stable in (tok,k) order)
        std::vector<std::vector<int>> slice_off(S), slice_tok(S), slice_slot(S);
        struct Asg { int e, tok, slot; };
        std::vector<std::vector<Asg>> per_slice(S);
        for (int s = 0; s < S; ++s) {
            for (int t = 0; t < cs.rows[s]; ++t) {
                for (int k = 0; k < 8; ++k) {
                    uint32_t h = splitmix32(cs.seed * 1000003u + (uint32_t)s * 10007u + (uint32_t)t * 101u + (uint32_t)k * 7u);
                    int e = (int)(h % 256);
                    if (h % 5 == 0) e = (s * 7 + t) % 4;          // hot experts 0..3
                    if (h % 11 == 0) e = 200 + (t % 3);           // second hotspot
                    int slot = 1 + (int)((k * 5 + s) % 7);       // nonzero slots 1..7
                    per_slice[s].push_back({e, t, slot});
                }
            }
            std::stable_sort(per_slice[s].begin(), per_slice[s].end(),
                             [](const Asg& a, const Asg& b){ return a.e < b.e; });
            slice_off[s].assign(257, 0);
            for (auto& a : per_slice[s]) slice_off[s][a.e + 1]++;
            for (int e = 0; e < 256; ++e) slice_off[s][e + 1] += slice_off[s][e];
            slice_tok[s].assign(512, -1); slice_slot[s].assign(512, -1);
            for (size_t i = 0; i < per_slice[s].size(); ++i) {
                slice_tok[s][i] = per_slice[s][i].tok;
                slice_slot[s][i] = per_slice[s][i].slot;
            }
        }
        // CPU reference
        std::vector<int> ref_cnt(256, 0);
        for (int s = 0; s < S; ++s)
            for (int e = 0; e < 256; ++e) ref_cnt[e] += slice_off[s][e + 1] - slice_off[s][e];
        std::vector<int> ref_off(257, 0);
        for (int e = 0; e < 256; ++e) ref_off[e + 1] = ref_off[e] + ref_cnt[e];
        std::vector<int> ref_tok((size_t)W * 8, -1), ref_slot((size_t)W * 8, -1);
        std::vector<int> ref_pa_gu, ref_pa_dn, ref_te_g, ref_ts_g, ref_tc_g, ref_te_d, ref_ts_d, ref_tc_d;
        for (int e = 0; e < 256; ++e) {
            int cnt = ref_cnt[e];
            if (!cnt) continue;
            int dst = ref_off[e];
            for (int s = 0; s < S; ++s) {
                int src = slice_off[s][e];
                int c = slice_off[s][e + 1] - src;
                for (int i = 0; i < c; ++i) {
                    ref_tok[dst + i] = slice_tok[s][src + i] + bases[s];
                    ref_slot[dst + i] = slice_slot[s][src + i];
                }
                dst += c;
            }
            if (cnt > cs.thr_gu) for (int o = 0; o < cnt; o += 64) { ref_te_g.push_back(e); ref_ts_g.push_back(ref_off[e] + o); ref_tc_g.push_back(std::min(64, cnt - o)); }
            else ref_pa_gu.push_back(e);
            if (cnt > cs.thr_dn) for (int o = 0; o < cnt; o += 64) { ref_te_d.push_back(e); ref_ts_d.push_back(ref_off[e] + o); ref_tc_d.push_back(std::min(64, cnt - o)); }
            else ref_pa_dn.push_back(e);
        }
        // device run
        std::vector<int> flat_off, flat_tok, flat_slot;
        for (int s = 0; s < S; ++s) {
            flat_off.insert(flat_off.end(), slice_off[s].begin(), slice_off[s].end());
            flat_tok.insert(flat_tok.end(), slice_tok[s].begin(), slice_tok[s].end());
            flat_slot.insert(flat_slot.end(), slice_slot[s].begin(), slice_slot[s].end());
        }
        int* d_soff = dev_copy<int>(flat_off);
        int* d_stok = dev_copy<int>(flat_tok);
        int* d_sslot = dev_copy<int>(flat_slot);
        int* d_woff = dev_alloc<int>(257);
        int* d_wtok = dev_alloc<int>((size_t)W * 8);
        int* d_wslot = dev_alloc<int>((size_t)W * 8);
        int* d_pag = dev_alloc<int>(256); int* d_npag = dev_alloc<int>(1);
        int* d_pad = dev_alloc<int>(256); int* d_npad = dev_alloc<int>(1);
        const int TCAP = 4096;
        int* d_teg = dev_alloc<int>(TCAP); int* d_tsg = dev_alloc<int>(TCAP); int* d_tcg = dev_alloc<int>(TCAP); int* d_ntg = dev_alloc<int>(1);
        int* d_ted = dev_alloc<int>(TCAP); int* d_tsd = dev_alloc<int>(TCAP); int* d_tcd = dev_alloc<int>(TCAP); int* d_ntd = dev_alloc<int>(1);
        int b[16] = {0};
        for (int s = 0; s < S; ++s) b[s] = bases[s];
        k_moe_merge_split_lists<<<1, 256>>>(d_soff, d_stok, d_sslot, S,
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
            cs.thr_gu, cs.thr_dn, d_woff, d_wtok, d_wslot,
            d_pag, d_npag, d_teg, d_tsg, d_tcg, d_ntg,
            d_pad, d_npad, d_ted, d_tsd, d_tcd, d_ntd);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> got_off(257), got_tok((size_t)W * 8), got_slot((size_t)W * 8);
        std::vector<int> got_pag(256), got_pad(256), got_teg(TCAP), got_tsg(TCAP), got_tcg(TCAP), got_ted(TCAP), got_tsd(TCAP), got_tcd(TCAP);
        int npag = -1, npad = -1, ntg = -1, ntd = -1;
        CUDA_CHECK(cudaMemcpy(got_off.data(), d_woff, 257 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_wtok, (size_t)W * 8 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_slot.data(), d_wslot, (size_t)W * 8 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_pag.data(), d_pag, 256 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_pad.data(), d_pad, 256 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&npag, d_npag, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&npad, d_npad, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ntg, d_ntg, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ntd, d_ntd, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_teg.data(), d_teg, TCAP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tsg.data(), d_tsg, TCAP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tcg.data(), d_tcg, TCAP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ted.data(), d_ted, TCAP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tsd.data(), d_tsd, TCAP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tcd.data(), d_tcd, TCAP * 4, cudaMemcpyDeviceToHost));
        long long mism = 0;
        auto cmp = [&](const char* name, const std::vector<int>& got, const std::vector<int>& ref, int n){
            long long m = 0;
            for (int i = 0; i < n; ++i) if (got[i] != ref[i]) ++m;
            if (m) printf("  MERGE-TEST %s mismatches=%lld (case S=%d thr_gu=%d thr_dn=%d)\n", name, m, S, cs.thr_gu, cs.thr_dn);
            return m;
        };
        mism += cmp("win_off", got_off, ref_off, 257);
        mism += cmp("win_tok", got_tok, ref_tok, W * 8);
        mism += cmp("win_slot", got_slot, ref_slot, W * 8);
        if (npag != (int)ref_pa_gu.size()) { printf("  MERGE-TEST n_plain_gu got=%d ref=%zu\n", npag, ref_pa_gu.size()); mism += 1; }
        else mism += cmp("plain_act_gu", got_pag, ref_pa_gu, npag);
        if (npad != (int)ref_pa_dn.size()) { printf("  MERGE-TEST n_plain_dn got=%d ref=%zu\n", npad, ref_pa_dn.size()); mism += 1; }
        else mism += cmp("plain_act_dn", got_pad, ref_pa_dn, npad);
        if (ntg != (int)ref_te_g.size()) { printf("  MERGE-TEST n_tiles_g got=%d ref=%zu\n", ntg, ref_te_g.size()); mism += 1; }
        else { mism += cmp("tile_exp_g", got_teg, ref_te_g, ntg); mism += cmp("tile_start_g", got_tsg, ref_ts_g, ntg); mism += cmp("tile_cnt_g", got_tcg, ref_tc_g, ntg); }
        if (ntd != (int)ref_te_d.size()) { printf("  MERGE-TEST n_tiles_d got=%d ref=%zu\n", ntd, ref_te_d.size()); mism += 1; }
        else { mism += cmp("tile_exp_d", got_ted, ref_te_d, ntd); mism += cmp("tile_start_d", got_tsd, ref_ts_d, ntd); mism += cmp("tile_cnt_d", got_tcd, ref_tc_d, ntd); }
        printf("MERGE-TEST S=%d rows=[", S);
        for (int s = 0; s < S; ++s) printf("%s%d", s ? "," : "", cs.rows[s]);
        printf("] thr_gu=%d thr_dn=%d mismatches=%lld (W=%d assigns=%d)\n", cs.thr_gu, cs.thr_dn, mism, W, W * 8);
        total_mism += mism;
        CUDA_CHECK(cudaFree(d_soff)); CUDA_CHECK(cudaFree(d_stok)); CUDA_CHECK(cudaFree(d_sslot));
        CUDA_CHECK(cudaFree(d_woff)); CUDA_CHECK(cudaFree(d_wtok)); CUDA_CHECK(cudaFree(d_wslot));
        CUDA_CHECK(cudaFree(d_pag)); CUDA_CHECK(cudaFree(d_npag)); CUDA_CHECK(cudaFree(d_pad)); CUDA_CHECK(cudaFree(d_npad));
        CUDA_CHECK(cudaFree(d_teg)); CUDA_CHECK(cudaFree(d_tsg)); CUDA_CHECK(cudaFree(d_tcg)); CUDA_CHECK(cudaFree(d_ntg));
        CUDA_CHECK(cudaFree(d_ted)); CUDA_CHECK(cudaFree(d_tsd)); CUDA_CHECK(cudaFree(d_tcd)); CUDA_CHECK(cudaFree(d_ntd));
    }
    return total_mism;
}

int main(){
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    printf("GPU %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    if (prop.major!=7 || prop.minor!=5){ fprintf(stderr,"Expected sm_75\n"); return 1; }

    // Occupancy of the production pf GU (IQ4_XS) at driver-default carveout.
    {
        int occ=0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, (const void*)k_moe_gu_silu_s8tc_pf_stile<GGML_TYPE_IQ4_XS>, 256, 0));
        printf("pf GU IQ4_XS occupancy (default carveout): %d CTA/SM\n", occ);
    }

    constexpr size_t GU_STILE = sizeof(s8tc_stile_iq4_xs);
    constexpr size_t DN_STILE = sizeof(s8tc_stile_q4_K);
    const size_t gu_half_bytes  = (32*8)*GU_STILE;
    const size_t dn_bytes       = (128*2)*DN_STILE;
    std::mt19937 gen(4242);
    std::vector<uint8_t> gu_blob(2*gu_half_bytes);
    for (auto& b: gu_blob) b=(uint8_t)(gen()&0xff);
    fix_gu_scales(gu_blob, GU_STILE, 2*32*8);
    std::vector<uint8_t> dn_blob(dn_bytes);
    for (auto& b: dn_blob) b=(uint8_t)(gen()&0xff);
    fix_dn_scales(dn_blob, DN_STILE, 128*2);
    uint8_t* d_gu = dev_copy<uint8_t>(gu_blob);
    uint8_t* d_dn = dev_copy<uint8_t>(dn_blob);
    std::vector<uint8_t*> gu_ptrs(256, d_gu), dn_ptrs(256, d_dn);
    const uint8_t* const* d_gu_ptrs = (const uint8_t* const*)dev_copy<uint8_t*>(gu_ptrs);
    const uint8_t* const* d_dn_ptrs = (const uint8_t* const*)dev_copy<uint8_t*>(dn_ptrs);
    size_t up_off = gu_half_bytes;

    const int counts[] = {1,2,4,7,8,9,12,16,17,24,32,48,63,64,65,256};
    struct Fill { const char* name; float scale; int seed; };
    const Fill fills[] = {{"normal",1.0f,1},{"tiny",0.02f,2},{"huge",20.0f,3},{"zero",-1.0f,4}};

    int* d_act = dev_alloc<int>(1);
    { int v=0; CUDA_CHECK(cudaMemcpy(d_act,&v,4,cudaMemcpyHostToDevice)); }
    int* d_nact = dev_alloc<int>(1);
    { int v=1; CUDA_CHECK(cudaMemcpy(d_nact,&v,4,cudaMemcpyHostToDevice)); }

    long long gate_fail = 0; // D-stage + production mismatches (must stay 0)

    // Merge/split kernel unit test (multi-slice vs CPU reference).
    gate_fail += test_merge_split_lists();

    for (int c : counts) {
        // routing lists for one expert with c assignments; sorted_tok[i]=i
        std::vector<int> exp_off(257, c), stok(c), sslot(c, 0);
        exp_off[0]=0;
        for (int i=0;i<c;++i) stok[i]=i;
        int* d_off = dev_copy<int>(exp_off);
        int* d_tok = dev_copy<int>(stok);
        int* d_slot = dev_copy<int>(sslot);
        std::vector<int> te, ts, tc;
        for (int o=0;o<c;o+=64){ te.push_back(0); ts.push_back(o); tc.push_back(std::min(64,c-o)); }
        int* d_te = dev_copy<int>(te); int* d_ts = dev_copy<int>(ts); int* d_tc = dev_copy<int>(tc);
        int* d_nt = dev_alloc<int>(1);
        { int v=(int)te.size(); CUDA_CHECK(cudaMemcpy(d_nt,&v,4,cudaMemcpyHostToDevice)); }
        std::vector<float> tw((size_t)c*8, 0.1f);
        float* d_tw = dev_copy<float>(tw);

        size_t inter_bytes = (size_t)c*16*36;
        size_t dump_n = (size_t)c*512;
        block_q8_1* d_x = dev_alloc<block_q8_1>((size_t)c*64);
        block_q8_1* d_inter_ref = dev_alloc<block_q8_1>((size_t)c*16);
        block_q8_1* d_inter_alt = dev_alloc<block_q8_1>((size_t)c*16);
        float* d_part_ref = dev_alloc<float>((size_t)c*8*HIDDEN_SIZE);
        float* d_part_alt = dev_alloc<float>((size_t)c*8*HIDDEN_SIZE);
        float *d_glo=dev_alloc<float>(dump_n), *d_ghi=dev_alloc<float>(dump_n);
        float *d_ulo=dev_alloc<float>(dump_n), *d_uhi=dev_alloc<float>(dump_n);
        float *d_vbf=dev_alloc<float>(dump_n);
        float *d_gsum=dev_alloc<float>(dump_n), *d_usum=dev_alloc<float>(dump_n);

        auto launch_plain_gu = [&](block_q8_1* out){
            k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS><<<288,256>>>(d_gu_ptrs,d_act,d_nact,d_off,d_tok,d_x,out,up_off);
        };
        auto launch_pf_gu = [&](block_q8_1* out){
            k_moe_gu_silu_s8tc_pf_stile<GGML_TYPE_IQ4_XS><<<dim3(384,16),256>>>(d_gu_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_x,out,up_off);
        };
        auto launch_diag = [&](int mode, block_q8_1* out, bool dump){
            dim3 grid(384,16);
            switch(mode){
                case 0: k_pf_gu_diag<GGML_TYPE_IQ4_XS,false,false><<<grid,256>>>(d_gu_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_x,out,up_off); break;
                case 1: k_pf_gu_diag<GGML_TYPE_IQ4_XS,true,false><<<grid,256>>>(d_gu_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_x,out,up_off); break;
                case 2: k_pf_gu_diag<GGML_TYPE_IQ4_XS,false,true><<<grid,256>>>(d_gu_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_x,out,up_off); break;
                case 3:
                    if (dump) k_pf_gu_diag<GGML_TYPE_IQ4_XS,true,true,true><<<grid,256>>>(d_gu_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_x,out,up_off,d_glo,d_ghi,d_ulo,d_uhi,d_vbf,d_gsum,d_usum);
                    else      k_pf_gu_diag<GGML_TYPE_IQ4_XS,true,true><<<grid,256>>>(d_gu_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_x,out,up_off);
                    break;
            }
        };

        for (auto& fl : fills) {
            fill_q8_lane_tagged<<<(c*64+255)/256,256>>>(d_x, c, 64, fl.seed, fl.scale);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint8_t> href(inter_bytes), halt(inter_bytes);
            CUDA_CHECK(cudaMemset(d_inter_ref,0,inter_bytes));
            launch_plain_gu(d_inter_ref); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(href.data(), d_inter_ref, inter_bytes, cudaMemcpyDeviceToHost));

            auto grab_alt = [&](){
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(halt.data(), d_inter_alt, inter_bytes, cudaMemcpyDeviceToHost));
                return count_byte_mismatch(href, halt);
            };

            // sanity: oracle dumps + inter vs plain
            CUDA_CHECK(cudaMemset(d_glo,0,dump_n*4)); CUDA_CHECK(cudaMemset(d_ghi,0,dump_n*4));
            CUDA_CHECK(cudaMemset(d_ulo,0,dump_n*4)); CUDA_CHECK(cudaMemset(d_uhi,0,dump_n*4));
            CUDA_CHECK(cudaMemset(d_vbf,0,dump_n*4));
            CUDA_CHECK(cudaMemset(d_gsum,0,dump_n*4)); CUDA_CHECK(cudaMemset(d_usum,0,dump_n*4));
            float *o_glo=dev_alloc<float>(dump_n), *o_ghi=dev_alloc<float>(dump_n);
            float *o_ulo=dev_alloc<float>(dump_n), *o_uhi=dev_alloc<float>(dump_n);
            float *o_vbf=dev_alloc<float>(dump_n);
            float *o_gsum=dev_alloc<float>(dump_n), *o_usum=dev_alloc<float>(dump_n);
            CUDA_CHECK(cudaMemset(d_inter_alt,0,inter_bytes));
            {
                int blocks=(c*16+7)/8;
                k_gu_oracle_iq4xs<<<blocks,256>>>(d_gu, d_x, d_inter_alt, up_off, c, o_glo,o_ghi,o_ulo,o_uhi,o_vbf,o_gsum,o_usum);
            }
            long long oracle_mism = grab_alt();
            if (oracle_mism) { printf("  ORACLE!=PLAIN c=%d fill=%s bytes=%lld (test setup broken)\n", c, fl.name, oracle_mism); gate_fail += oracle_mism; }

            // D with dumps (stage 1) + A/B/C/D variants (stage 2)
            CUDA_CHECK(cudaMemset(d_inter_alt,0,inter_bytes));
            launch_diag(3, d_inter_alt, true); CUDA_CHECK(cudaDeviceSynchronize());
            long long d_mism = count_byte_mismatch(href, halt); // placeholder, refilled below
            CUDA_CHECK(cudaMemcpy(halt.data(), d_inter_alt, inter_bytes, cudaMemcpyDeviceToHost));
            d_mism = count_byte_mismatch(href, halt);
            std::vector<float> hglo(dump_n), hghi(dump_n), hulo(dump_n), huhi(dump_n), hvbf(dump_n);
            std::vector<float> hgsum(dump_n), husum(dump_n);
            std::vector<float> oglo(dump_n), oghi(dump_n), oulo(dump_n), ouhi(dump_n), ovbf(dump_n);
            std::vector<float> ogsum(dump_n), ousum(dump_n);
            CUDA_CHECK(cudaMemcpy(hglo.data(), d_glo, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hghi.data(), d_ghi, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hulo.data(), d_ulo, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(huhi.data(), d_uhi, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvbf.data(), d_vbf, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oglo.data(), o_glo, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oghi.data(), o_ghi, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oulo.data(), o_ulo, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ouhi.data(), o_uhi, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ovbf.data(), o_vbf, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hgsum.data(), d_gsum, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(husum.data(), d_usum, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ogsum.data(), o_gsum, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ousum.data(), o_usum, dump_n*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(o_glo)); CUDA_CHECK(cudaFree(o_ghi));
            CUDA_CHECK(cudaFree(o_ulo)); CUDA_CHECK(cudaFree(o_uhi)); CUDA_CHECK(cudaFree(o_vbf));
            CUDA_CHECK(cudaFree(o_gsum)); CUDA_CHECK(cudaFree(o_usum));
            long long halves_mism =
                count_float_mismatch(hglo,oglo) + count_float_mismatch(hghi,oghi) +
                count_float_mismatch(hulo,oulo) + count_float_mismatch(huhi,ouhi) +
                count_float_mismatch(hvbf,ovbf);
            // summed gate/up stage: captured device sums (pf values actually
            // read from shared memory) vs oracle FP32 sums, bit-for-bit.
            // Halves and BF16-product checks above stay separate.
            long long sum_mism = count_float_mismatch(hgsum, ogsum) + count_float_mismatch(husum, ousum);

            long long var_mism[4];
            var_mism[3] = d_mism;
            for (int mode=0; mode<3; ++mode){
                CUDA_CHECK(cudaMemset(d_inter_alt,0,inter_bytes));
                launch_diag(mode, d_inter_alt, false);
                var_mism[mode] = grab_alt();
            }
            // production pf GU (stage 2 gate)
            CUDA_CHECK(cudaMemset(d_inter_alt,0,inter_bytes));
            launch_pf_gu(d_inter_alt);
            long long prod_mism = grab_alt();

            // stage 3: part8 end-to-end (plain DN/plain inter vs pf DN/pf inter)
            CUDA_CHECK(cudaMemset(d_part_ref,0,(size_t)c*8*HIDDEN_SIZE*4));
            CUDA_CHECK(cudaMemset(d_part_alt,0,(size_t)c*8*HIDDEN_SIZE*4));
            k_moe_down_s8tc_stile<GGML_TYPE_Q4_K><<<576,128>>>(d_dn_ptrs,d_act,d_nact,d_off,d_tok,d_slot,d_tw,d_inter_ref,d_part_ref,0);
            k_moe_down_s8tc_pf_stile<GGML_TYPE_Q4_K><<<dim3(384,64),256>>>(d_dn_ptrs,d_te,d_ts,d_tc,d_nt,d_tok,d_slot,d_tw,d_inter_alt,d_part_alt,0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint8_t> hp1((size_t)c*8*HIDDEN_SIZE*4), hp2(hp1.size());
            CUDA_CHECK(cudaMemcpy(hp1.data(), d_part_ref, hp1.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hp2.data(), d_part_alt, hp2.size(), cudaMemcpyDeviceToHost));
            long long part_mism = 0;
            for (size_t i=0;i<hp1.size();i+=4) if (memcmp(&hp1[i],&hp2[i],4)!=0) ++part_mism;

            printf("c=%3d fill=%-6s A=%lld B=%lld C=%lld D=%lld prod=%lld halves=%lld sums=%lld part8=%lld (inter bytes=%zu)\n",
                   c, fl.name, var_mism[0], var_mism[1], var_mism[2], var_mism[3], prod_mism,
                   halves_mism, sum_mism, part_mism, inter_bytes);
            gate_fail += var_mism[3] + prod_mism + halves_mism + sum_mism + part_mism;
            if (var_mism[3] || prod_mism || halves_mism || sum_mism || part_mism)
                fprintf(stderr,"GATE FAIL c=%d fill=%s\n", c, fl.name);
        }

        // Informational per-count timing crossover (single expert, c tokens):
        // plain GU (grid 288, as engine) vs production pf GU (grid 384x16,
        // as replay bench). Events around 100 launches/sample, median.
        {
            fill_q8_lane_tagged<<<(c*64+255)/256,256>>>(d_x, c, 64, 1, 1.0f);
            cudaEvent_t e0,e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            auto time_us = [&](auto&& fn)->double{
                fn(); CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> v;
                for (int s=0;s<15;++s){
                    CUDA_CHECK(cudaEventRecord(e0));
                    for (int r=0;r<100;++r) fn();
                    CUDA_CHECK(cudaEventRecord(e1));
                    CUDA_CHECK(cudaStreamSynchronize(0));
                    float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,e0,e1));
                    v.push_back(ms*1000.0f/100.0f);
                }
                std::sort(v.begin(), v.end());
                return v[v.size()/2];
            };
            double t_plain = time_us([&](){ launch_plain_gu(d_inter_ref); });
            double t_pf = time_us([&](){ launch_pf_gu(d_inter_alt); });
            printf("TIMING c=%3d plainGU=%.2fus pfGU=%.2fus plain/pf=%.3f\n", c, t_plain, t_pf, t_pf>0?t_plain/t_pf:0.0);
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        }

        CUDA_CHECK(cudaFree(d_off)); CUDA_CHECK(cudaFree(d_tok)); CUDA_CHECK(cudaFree(d_slot));
        CUDA_CHECK(cudaFree(d_te)); CUDA_CHECK(cudaFree(d_ts)); CUDA_CHECK(cudaFree(d_tc));
        CUDA_CHECK(cudaFree(d_nt)); CUDA_CHECK(cudaFree(d_tw));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_inter_ref)); CUDA_CHECK(cudaFree(d_inter_alt));
        CUDA_CHECK(cudaFree(d_part_ref)); CUDA_CHECK(cudaFree(d_part_alt));
        CUDA_CHECK(cudaFree(d_glo)); CUDA_CHECK(cudaFree(d_ghi));
        CUDA_CHECK(cudaFree(d_ulo)); CUDA_CHECK(cudaFree(d_uhi)); CUDA_CHECK(cudaFree(d_vbf));
        CUDA_CHECK(cudaFree(d_gsum)); CUDA_CHECK(cudaFree(d_usum));
    }

    CUDA_CHECK(cudaFree(d_gu)); CUDA_CHECK(cudaFree(d_dn));
    CUDA_CHECK(cudaFree((void*)d_gu_ptrs)); CUDA_CHECK(cudaFree((void*)d_dn_ptrs));
    CUDA_CHECK(cudaFree(d_act)); CUDA_CHECK(cudaFree(d_nact));

    if (gate_fail){
        fprintf(stderr,"FAIL: %lld gated mismatches (D stages + production pf)\n", gate_fail);
        return 1;
    }
    printf("PASS: production pf GU == plain GU bit-for-bit at all counts/fills/stages\n");
    return 0;
}
