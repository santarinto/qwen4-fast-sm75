#pragma once
// Stage A TP2 (tensor-parallel across two sm_75 GPUs) kernels.
// Included after kernels_iq_sm86.cuh (which includes kernels_iq_w4.cuh), so all
// existing engine math helpers/kernels in namespace q4iq are available here.
// This header only adds addressing/layout adapters and the direct-push
// release/acquire exchange protocol; all arithmetic for GDN/O/MoE/LM reuses the
// real engine kernels where validated by P0-2/P0-3.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda/atomic>

namespace q4iq {

static constexpr int TP2_INBOX_SLOTS = 4;
static constexpr size_t TP2_INBOX_SLOT_BYTES = 524288; // max payload/row 8192 B * Bmax 64
static constexpr int TP2_MEETINGS_PER_FORWARD = 122;
static constexpr uint64_t TP2_EPOCH_STRIDE = 128ULL;
static constexpr uint64_t TP2_WAIT_TIMEOUT_CYCLES = 2000000000ULL; // ~1s at sm75 clock

struct alignas(8) Tp2LmPair {
    float v;
    int id;
};

__global__ void k_tp2_epoch_inc(uint64_t* epoch) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *epoch = *epoch + 1ULL;
    }
}

__device__ __forceinline__ void tp2_sys_release_u64(uint64_t* ptr, uint64_t v) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> r(*ptr);
    r.store(v, cuda::memory_order_release);
}

__device__ __forceinline__ bool tp2_sys_wait_ge_u64(uint64_t* ptr, uint64_t expected,
                                                    uint64_t timeout) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> r(*ptr);
    uint64_t start = clock64();
    while (true) {
        if (r.load(cuda::memory_order_acquire) >= expected) return true;
        if (clock64() - start > timeout) return false;
    }
}

__device__ __forceinline__ bool tp2_sys_wait_eq_u64(uint64_t* ptr, uint64_t expected,
                                                    uint64_t timeout) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> r(*ptr);
    uint64_t start = clock64();
    while (true) {
        if (r.load(cuda::memory_order_acquire) == expected) return true;
        if (clock64() - start > timeout) return false;
    }
}

__device__ __forceinline__ void tp2_copy_bytes_cta(uint8_t* dst, const uint8_t* src,
                                                   size_t nbytes) {
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t n16 = nbytes >> 4;
    uint4* d16 = reinterpret_cast<uint4*>(dst);
    const uint4* s16 = reinterpret_cast<const uint4*>(src);
    for (size_t i = tid; i < n16; i += nt) d16[i] = s16[i];
    size_t tail0 = n16 << 4;
    for (size_t i = tail0 + tid; i < nbytes; i += nt) dst[i] = src[i];
}

// Single-CTA direct-push exchange for one TP2 meeting.  The producer rank pushes
// its local payload into the peer's inbox slot, releases the peer ready flag,
// then waits (acquire) for the peer's ready flag for this generation.  At the
// start of the kernel the previous meeting's consumed flag is released; before
// reusing a slot the producer waits for the peer's consumed flag (double-buffered
// 2 pairs x 2 slots, 64-bit system-scope release/acquire).
__global__ void __launch_bounds__(256) k_tp2_exchange(
    const uint8_t* src,
    int send_rows, int recv_rows, int row_bytes,
    int src_stride, int src_off, int dst_stride, int dst_off,
    uint8_t* dst_local,
    uint8_t* own_inbox, uint8_t* peer_inbox,
    uint64_t* own_ready, uint64_t* peer_ready,
    uint64_t* own_consumed, uint64_t* peer_consumed,
    uint64_t* d_epoch, unsigned long long* d_err,
    int rank, int meeting_c
) {
    int tid = threadIdx.x;
    if (d_err[0] != 0ULL) return;
    uint64_t epoch = *d_epoch;
    const uint64_t token = epoch * TP2_EPOCH_STRIDE + (uint64_t)meeting_c;
    const int slot = meeting_c & (TP2_INBOX_SLOTS - 1);
    __shared__ int s_abort;
    if (tid == 0) {
        s_abort = 0;
        // Previous meeting has been fully consumed on this rank's stream.
        if (meeting_c > 0) {
            uint64_t prev_tok = epoch * TP2_EPOCH_STRIDE + (uint64_t)(meeting_c - 1);
            int prev_slot = (meeting_c - 1) & (TP2_INBOX_SLOTS - 1);
            tp2_sys_release_u64(own_consumed + prev_slot, prev_tok);
        } else if (epoch > 1ULL) {
            uint64_t prev_tok = (epoch - 1ULL) * TP2_EPOCH_STRIDE + 121ULL;
            tp2_sys_release_u64(own_consumed + 1, prev_tok);
        }
        bool need_wait = false;
        uint64_t prev_expect = 0;
        if (meeting_c >= TP2_INBOX_SLOTS) {
            need_wait = true;
            prev_expect = token - (uint64_t)TP2_INBOX_SLOTS;
        } else if (epoch > 1ULL) {
            // Last use of this slot in the previous forward.
            static const int kPrevC[4] = {120, 121, 118, 119};
            need_wait = true;
            prev_expect = (epoch - 1ULL) * TP2_EPOCH_STRIDE + (uint64_t)kPrevC[slot];
        }
        if (need_wait && !tp2_sys_wait_ge_u64(peer_consumed + slot, prev_expect,
                                               TP2_WAIT_TIMEOUT_CYCLES)) {
            atomicAdd(d_err, 1ULL);
            s_abort = 1;
        }
    }
    __syncthreads();
    if (s_abort) return;

    const size_t slot_off = (size_t)slot * TP2_INBOX_SLOT_BYTES;
    uint8_t* peer_slot = peer_inbox + slot_off;
    if (send_rows > 0 && row_bytes > 0) {
        for (int r = 0; r < send_rows; ++r) {
            uint8_t* d = peer_slot + (size_t)r * row_bytes;
            const uint8_t* s = src + (size_t)src_off + (size_t)r * src_stride;
            tp2_copy_bytes_cta(d, s, (size_t)row_bytes);
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        tp2_sys_release_u64(peer_ready + slot, token);
        if (!tp2_sys_wait_eq_u64(own_ready + slot, token, TP2_WAIT_TIMEOUT_CYCLES)) {
            atomicAdd(d_err, 1ULL);
            s_abort = 1;
        }
    }
    __syncthreads();
    if (s_abort) return;
    if (recv_rows > 0 && row_bytes > 0 && dst_local != nullptr) {
        const uint8_t* own_slot = own_inbox + slot_off;
        for (int r = 0; r < recv_rows; ++r) {
            const uint8_t* s = own_slot + (size_t)r * row_bytes;
            uint8_t* d = dst_local + (size_t)dst_off + (size_t)r * dst_stride;
            tp2_copy_bytes_cta(d, s, (size_t)row_bytes);
        }
    }
    __syncthreads();
}

// ---------------- GDN local layout adapters ----------------
// compact [B,8192] (Q,K,Vlocal,Zlocal) -> engine [B,12288] layout
// Q/K/local-V stay at rows 0..6143, local Z moves to rows 8192..10239.
__global__ void __launch_bounds__(256) k_tp2_gdn_qkvz_relayout(
    const __nv_bfloat16* __restrict__ compact,
    __nv_bfloat16* __restrict__ dst,
    int B
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const uint4* sc = reinterpret_cast<const uint4*>(compact + (size_t)b * 8192);
    uint4* ds = reinterpret_cast<uint4*>(dst + (size_t)b * 12288);
    for (int i = tid; i < 768; i += 256) ds[i] = sc[i];          // 6144 bf16 = 768 uint4
    for (int i = tid; i < 256; i += 256) ds[1024 + i] = sc[768 + i]; // 2048 bf16 Z at row 8192
}

// local BA matmul output [B,32] (beta16, alpha16) -> engine layout [B,64]
__global__ void __launch_bounds__(64) k_tp2_gdn_ba_relayout(
    const float* __restrict__ local32,
    float* __restrict__ dst64,
    int B
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (tid < 64) dst64[(size_t)b * 64 + tid] = 0.0f;
    __syncthreads();
    if (tid < 16) {
        dst64[(size_t)b * 64 + tid] = local32[(size_t)b * 32 + tid];
        dst64[(size_t)b * 64 + 32 + tid] = local32[(size_t)b * 32 + 16 + tid];
    }
}

// ---------------- QSA local (8 Q heads, 1 local KV head, stride 1) ----------------
template<int KV_MODE>
__global__ void __launch_bounds__(256) k_tp2_qsa_qkv_rope_store_kv_iq(
    const __nv_bfloat16* __restrict__ q_raw,     // [B, 4096] = 8 local heads * 512
    const __nv_bfloat16* __restrict__ k_raw,     // [B, 256]
    const __nv_bfloat16* __restrict__ v_raw,     // [B, 256]
    const __nv_bfloat16* __restrict__ idx_qk,    // [B, 640] replicated
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ idx_qn_w,
    const float* __restrict__ idx_kn_w,
    const __nv_bfloat16* __restrict__ idx_tail,  // [3,128]
    __nv_bfloat16* __restrict__ q_out,           // [B, 8, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [B, 8, 256]
    int8_t* __restrict__ idx_q_s8_out,           // [B, 4, 128]
    float* __restrict__ idx_q_sc_out,            // [B, 4]
    void* __restrict__ k_cache,                  // local stride 1
    void* __restrict__ v_cache,
    half* __restrict__ k_scales,                 // [max_seq, 8]
    half* __restrict__ v_scales,
    int8_t* __restrict__ idx_k_grp_cache,        // [max_groups, 128] replicated
    float* __restrict__ idx_k_grp_sc_cache,      // [max_groups] replicated
    const int* __restrict__ d_base_pos, int base_pos_imm
) {
    int b = blockIdx.x;
    int y = blockIdx.y; // 0..7 Q local, 8 K local, 9 V local, 10..13 idx_q, 14 idx_k_grp
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int store_pos = base_pos + b;
    int pos = store_pos;

    if (y < 8) {
        const __nv_bfloat16* qp = q_raw + ((size_t)b * 8 + y) * 512;
        float qv = __bfloat162float(qp[d]);
        gate_out[((size_t)b * 8 + y) * 256 + d] = qp[256 + d];

        float sq = warp_reduce_sum(qv * qv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(qv * sm[0] * q_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float sn, cs;
            rope_sincos_f64((double)pos * c_rope_inv_freq_64[pair], sn, cs);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        q_out[((size_t)b * 8 + y) * 256 + d] = __float2bfloat16(x);
    } else if (y == 8) {
        float kv = __bfloat162float(k_raw[(size_t)b * 256 + d]);
        float sq = warp_reduce_sum(kv * kv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(kv * sm[0] * k_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float sn, cs;
            rope_sincos_f64((double)pos * c_rope_inv_freq_64[pair], sn, cs);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        size_t base_k = (size_t)store_pos;
        if constexpr (KV_MODE == 0) {
            reinterpret_cast<__nv_bfloat16*>(k_cache)[base_k * 256 + d] = __float2bfloat16(x);
        } else if constexpr (KV_MODE == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(k_cache)[base_k * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) k_scales[base_k * 8 + (d >> 5)] = __float2half(sc);
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(k_cache)[base_k * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) k_scales[base_k * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y == 9) {
        float x = __bfloat162float(v_raw[(size_t)b * 256 + d]);
        size_t base_v = (size_t)store_pos;
        if constexpr (KV_MODE == 0) {
            reinterpret_cast<__nv_bfloat16*>(v_cache)[base_v * 256 + d] = __float2bfloat16(x);
        } else if constexpr (KV_MODE == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(v_cache)[base_v * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) v_scales[base_v * 8 + (d >> 5)] = __float2half(sc);
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(v_cache)[base_v * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) v_scales[base_v * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 14) {
        int ih = y - 10;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float v = (d < 128) ? __bfloat162float(idx_qk[(size_t)b * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_reduce_sum(v * v);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(v * sm[0] * idx_qn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float sn, cs;
            rope_sincos_f64((double)pos * c_rope_inv_freq_64[pair], sn, cs);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            idx_q_s8_out[((size_t)b * 4 + ih) * 128 + d] = (int8_t)q;
            if (d == 0) idx_q_sc_out[(size_t)b * 4 + ih] = sc;
        }
    } else { // y == 14
        if ((pos & 3) != 3) return;
        int g = pos >> 2;
        int pos0 = g << 2;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float km = 0.0f;
        if (d < 128) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int p = pos0 + j;
                __nv_bfloat16 kv;
                if (p < base_pos) kv = idx_tail[(size_t)j * 128 + d];
                else kv = idx_qk[(size_t)(p - base_pos) * 640 + 512 + d];
                sum += __bfloat162float(kv);
            }
            km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        }
        float sq = warp_reduce_sum(km * km);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(km * sm[0] * idx_kn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float sn, cs;
            rope_sincos_f64((double)pos0 * c_rope_inv_freq_64[pair], sn, cs);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            idx_k_grp_cache[(size_t)g * 128 + d] = (int8_t)q;
            if (d == 0) idx_k_grp_sc_cache[(size_t)g] = sc;
        }
    }
}

// Local 8-Q-head / 1-KV-head attention (same math as k_qsa_gqa8_f16tc_iq, local layout).
template<int KV_MODE>
__global__ void __launch_bounds__(128) k_tp2_qsa_gqa8_f16tc_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B, 8, 256]
    const void* __restrict__ K_cache,          // local stride 1
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,         // [max_seq, 8]
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,
    float* __restrict__ part_O,                // [B, 8, n_splits, 256]
    float* __restrict__ part_m,                // [B, 8, n_splits]
    float* __restrict__ part_l,
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits
) {
    int b  = blockIdx.x;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int gth = lane & 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;

    int valid_len   = base_pos + b + 1;
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;
    const int64_t chunk = ((int64_t)n_items + n_splits - 1) / n_splits;
    const int64_t i0 = (int64_t)sp * chunk;
    const int64_t i1 = (i0 + chunk < (int64_t)n_items) ? (i0 + chunk) : (int64_t)n_items;

    __shared__ half  sQ[8][264];
    __shared__ half  sK[16][264];
    __shared__ half  sV[16][264];
    __shared__ float sS_part[4][16][8];
    __shared__ float sS[16][8];
    __shared__ half  sP[8][24];
    __shared__ float s_alpha[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ int   s_pos[16];

    for (int idx = tid; idx < 8 * 32; idx += 128) {
        int qh_l = idx >> 5, c = (idx & 31) * 8;
        uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)b * 8 + qh_l) * 256 + c);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        half2 h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(q2[j]);
            h[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        *reinterpret_cast<uint4*>(&sQ[qh_l][c]) = *reinterpret_cast<const uint4*>(h);
    }
    if (tid < 8) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    float acc_o[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    int d_base = wid * 64;
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;

    for (int64_t ii = i0; ii < i1; ii += 16) {
        if (tid < 16) {
            const int64_t idx = ii + tid;
            int pos = -1;
            if (idx < i1) {
                if (grp_ptr != nullptr) {
                    if (idx < (int64_t)n_grp_items * 4) { int g = grp_ptr[idx >> 2]; if (g >= 0) pos = (int)(((int64_t)g << 2) + (idx & 3)); }
                    else pos = tail_start + (int)(idx - (int64_t)n_grp_items * 4);
                } else pos = (int)idx;
            }
            if (pos >= 0 && pos < valid_len) s_pos[tid] = pos;
            else s_pos[tid] = -1;
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = s_pos[kt];
            if (pos >= 0) {
                size_t kv_base = (size_t)pos;
                half2 hk[4], hv[4];
                if constexpr (KV_MODE == 0) {
                    uint4 ku = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(K_cache) + kv_base * 256 + c);
                    uint4 vu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(V_cache) + kv_base * 256 + c);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                        hk[j] = __floats2half2_rn(fk.x, fk.y);
                        hv[j] = __floats2half2_rn(fv.x, fv.y);
                    }
                } else if constexpr (KV_MODE == 1) {
                    int blk32 = c >> 5;
                    half2 ksc2 = __half2half2(K_scales[kv_base * 8 + blk32]);
                    half2 vsc2 = __half2half2(V_scales[kv_base * 8 + blk32]);
                    uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(K_cache) + kv_base * 256 + c);
                    uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(V_cache) + kv_base * 256 + c);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __hmul2(__halves2half2(__int2half_rn((int)kp[2*j]), __int2half_rn((int)kp[2*j+1])), ksc2);
                        hv[j] = __hmul2(__halves2half2(__int2half_rn((int)vp[2*j]), __int2half_rn((int)vp[2*j+1])), vsc2);
                    }
                } else {
                    int blk32 = c >> 5;
                    half2 ksc2 = __half2half2(K_scales[kv_base * 8 + blk32]);
                    half2 vsc2 = __half2half2(V_scales[kv_base * 8 + blk32]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_cache) + kv_base * 128 + (c >> 1));
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache) + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                        uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                        hk[j] = __hmul2(__halves2half2(__int2half_rn((int)(kb & 0xF) - 8), __int2half_rn((int)(kb >> 4) - 8)), ksc2);
                        hv[j] = __hmul2(__halves2half2(__int2half_rn((int)(vb & 0xF) - 8), __int2half_rn((int)(vb >> 4) - 8)), vsc2);
                    }
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        float sc[4] = {0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int c0 = d_base + kk + gth * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c1]);
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3], a0, a1, a2, a3, b0, b1);
        }
        sS_part[wid][gid    ][2*gth+0] = sc[0]; sS_part[wid][gid    ][2*gth+1] = sc[1];
        sS_part[wid][gid + 8][2*gth+0] = sc[2]; sS_part[wid][gid + 8][2*gth+1] = sc[3];
        __syncthreads();
        {
            int kv_r = tid >> 3, qh_l = tid & 7;
            float tot = (sS_part[0][kv_r][qh_l] + sS_part[1][kv_r][qh_l]) + (sS_part[2][kv_r][qh_l] + sS_part[3][kv_r][qh_l]);
            sS[kv_r][qh_l] = (s_pos[kv_r] >= 0) ? tot : -1e30f;
        }
        __syncthreads();

        if (tid < 8) {
            int qh_l = tid;
            float m_old = s_m[qh_l], m_new = m_old;
            #pragma unroll
            for (int k = 0; k < 16; ++k) m_new = fmaxf(m_new, sS[k][qh_l]);
            float alpha = (s_l[qh_l] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float p = (s_pos[k] >= 0) ? __expf(sS[k][qh_l] - m_new) : 0.0f;
                sP[qh_l][k] = __float2half(p);
                l_add += p;
            }
            s_alpha[qh_l] = alpha;
            s_m[qh_l] = m_new;
            s_l[qh_l] = fmaf(s_l[qh_l], alpha, l_add);
        }
        __syncthreads();

        float al0 = s_alpha[2*gth + 0], al1 = s_alpha[2*gth + 1];
        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2 + 8]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            acc_o[im][0] *= al0; acc_o[im][1] *= al1;
            acc_o[im][2] *= al0; acc_o[im][3] *= al1;
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int k0 = gth * 2, k1 = k0 + 8;
            half2 hv0 = __halves2half2(sV[k0][d0], sV[k0+1][d0]);
            half2 hv1 = __halves2half2(sV[k0][d1], sV[k0+1][d1]);
            half2 hv2 = __halves2half2(sV[k1][d0], sV[k1+1][d0]);
            half2 hv3 = __halves2half2(sV[k1][d1], sV[k1+1][d1]);
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&hv1);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&hv2);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&hv3);
            mma_m16n8k16_f16(acc_o[im][0], acc_o[im][1], acc_o[im][2], acc_o[im][3], va0, va1, va2, va3, pb0, pb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
        int q0 = 2 * gth + 0, q1 = q0 + 1;
        part_O[(((size_t)b * 8 + q0) * n_splits + sp) * 256 + d0] = acc_o[im][0];
        part_O[(((size_t)b * 8 + q1) * n_splits + sp) * 256 + d0] = acc_o[im][1];
        part_O[(((size_t)b * 8 + q0) * n_splits + sp) * 256 + d1] = acc_o[im][2];
        part_O[(((size_t)b * 8 + q1) * n_splits + sp) * 256 + d1] = acc_o[im][3];
    }
    if (tid < 8) {
        size_t oi = ((size_t)b * 8 + tid) * n_splits + sp;
        part_m[oi] = s_m[tid];
        part_l[oi] = s_l[tid];
    }
}

__global__ void __launch_bounds__(256) k_tp2_qsa_splitkv_stage2_gate_q8(
    const float* __restrict__ part_O,         // [B, 8, n_splits, 256]
    const float* __restrict__ part_m,         // [B, 8, n_splits]
    const float* __restrict__ part_l,
    const __nv_bfloat16* __restrict__ gate,   // [B, 8, 256]
    __nv_bfloat16* __restrict__ out_bf16,     // [B, 2048]
    block_q8_1* __restrict__ out_q8,          // [B, 128] padded; local blocks 0..63
    int n_splits
) {
    int b  = blockIdx.x;
    int qh = blockIdx.y; // 0..7 local heads
    int d  = threadIdx.x;
    size_t base = ((size_t)b * 8 + qh) * n_splits;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) m_max = fmaxf(m_max, part_m[base + sp]);

    float acc = 0.0f, l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float lp = part_l[base + sp];
        if (lp > 0.0f) {
            float w = __expf(part_m[base + sp] - m_max);
            acc   = fmaf(part_O[(base + sp) * 256 + d], w, acc);
            l_tot = fmaf(lp, w, l_tot);
        }
    }
    float gv = sigmoid_f32(__bfloat162float(gate[((size_t)b * 8 + qh) * 256 + d]));
    float val = (l_tot > 0.0f) ? ((acc / l_tot) * gv) : 0.0f;
    __nv_bfloat16 vb = __float2bfloat16(val);
    out_bf16[((size_t)b * 8 + qh) * 256 + d] = vb;

    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + (size_t)b * 128 + qh * 8 + (d >> 5);
        dst->qs[d & 31] = (int8_t)q;
        if ((d & 31) == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}

// ---------------- LM head shard helpers ----------------
template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_lmhead_packed_argmax_range(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    int active_B,
    int n_tiles_range, int base_id
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    constexpr int n_blks = 64;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float bv0[BT], bv1[BT];
    int   bi0[BT], bi1[BT];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        bv0[bt] = bv1[bt] = -1e30f;
        bi0[bt] = bi1[bt] = base_id;
    }

    for (int ltile = gw; ltile < n_tiles_range; ltile += tw) {
        const uint8_t* tp = W_tiles + (size_t)ltile * n_blks * TB;
        float acc[BT][4];
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
        int r0 = base_id + ltile * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (acc[bt][0] > bv0[bt] || (acc[bt][0] == bv0[bt] && r0 < bi0[bt])) { bv0[bt] = acc[bt][0]; bi0[bt] = r0; }
            if (acc[bt][1] > bv1[bt] || (acc[bt][1] == bv1[bt] && r0 < bi1[bt])) { bv1[bt] = acc[bt][1]; bi1[bt] = r0; }
            if (acc[bt][2] > bv0[bt] || (acc[bt][2] == bv0[bt] && r1 < bi0[bt])) { bv0[bt] = acc[bt][2]; bi0[bt] = r1; }
            if (acc[bt][3] > bv1[bt] || (acc[bt][3] == bv1[bt] && r1 < bi1[bt])) { bv1[bt] = acc[bt][3]; bi1[bt] = r1; }
        }
    }

    __shared__ float sv[8][4];
    __shared__ int   si[8][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        float v0 = bv0[bt], v1 = bv1[bt];
        int   i0 = bi0[bt], i1 = bi1[bt];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
            if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
        }
        if (gid == 0) {
            sv[2 * gth + 0][wid] = v0; si[2 * gth + 0][wid] = i0;
            sv[2 * gth + 1][wid] = v1; si[2 * gth + 1][wid] = i1;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            int lt = bt * 8 + threadIdx.x;
            if (lt < loc_B) {
                float bv = sv[threadIdx.x][0]; int bi = si[threadIdx.x][0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (sv[threadIdx.x][w] > bv || (sv[threadIdx.x][w] == bv && si[threadIdx.x][w] < bi)) {
                        bv = sv[threadIdx.x][w]; bi = si[threadIdx.x][w];
                    }
                }
                part_v[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bv;
                part_i[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bi;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_tp2_lm_local_stage2(
    const float* __restrict__ part_v,
    const int* __restrict__ part_i,
    Tp2LmPair* __restrict__ out,
    int n_parts
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < n_parts; i += 256) {
        float v = part_v[(size_t)b * n_parts + i];
        int id = part_i[(size_t)b * n_parts + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { out[b].v = sv[0]; out[b].id = si[0]; }
}

__global__ void __launch_bounds__(32) k_tp2_lm_merge(
    const Tp2LmPair* __restrict__ local,
    const uint8_t* __restrict__ own_inbox,
    int meeting_c,
    int64_t* __restrict__ out_ids,
    int B
) {
    int b = blockIdx.x;
    if (threadIdx.x != 0 || b >= B) return;
    const Tp2LmPair* peer = reinterpret_cast<const Tp2LmPair*>(
        own_inbox + (size_t)(meeting_c & (TP2_INBOX_SLOTS - 1)) * TP2_INBOX_SLOT_BYTES);
    Tp2LmPair a = local[b];
    Tp2LmPair p = peer[b];
    float bv = a.v; int bi = a.id;
    if (p.v > bv || (p.v == bv && p.id < bi)) { bv = p.v; bi = p.id; }
    out_ids[b] = (int64_t)bi;
}

// ---------------- MoE canonical half exchange adapters ----------------
// local raw engine GU output layout [n_pos, 16 block_q8_1] (only first 8 blocks
// valid on each rank) -> canonical local half [B, 8 slots, 8 blocks].
__global__ void __launch_bounds__(64) k_tp2_gu_pack_local(
    const block_q8_1* __restrict__ local_inter,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    block_q8_1* __restrict__ canon_local,
    int B, int t1_mode
) {
    int p = blockIdx.x; // source position index (0..B*8-1)
    int tok, slot;
    if (t1_mode) { tok = 0; slot = p; }
    else { tok = sorted_tok[p]; slot = sorted_slot[p]; }
    const uint8_t* src = reinterpret_cast<const uint8_t*>(local_inter + (size_t)p * 16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(canon_local + ((size_t)tok * 8 + slot) * 8);
    for (int i = threadIdx.x; i < 8 * (int)sizeof(block_q8_1); i += 64) dst[i] = src[i];
}

// Canonical local half + peer inbox half ([B*2304] bytes) -> sorted full 16-block
// layout consumed by real engine DN kernels.  For t1_mode output is [8,16]
// indexed by slot; otherwise [n_pos,16] indexed by sorted position.
__global__ void __launch_bounds__(128) k_tp2_gu_merge_scatter(
    const block_q8_1* __restrict__ canon_local,
    const uint8_t* __restrict__ peer_slot,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    block_q8_1* __restrict__ inter_full,
    int B, int n_pos, int t1_mode, int rank
) {
    int p = blockIdx.x;
    if (p >= n_pos) return;
    int tok, slot;
    if (t1_mode) { tok = 0; slot = p; }
    else { tok = sorted_tok[p]; slot = sorted_slot[p]; }
    const int bs = (int)sizeof(block_q8_1);
    uint8_t* dst = reinterpret_cast<uint8_t*>(inter_full + (size_t)p * 16);
    const uint8_t* local_bytes = reinterpret_cast<const uint8_t*>(canon_local);
    for (int idx = threadIdx.x; idx < 16 * bs; idx += 128) {
        int blk = idx / bs;
        int off = idx % bs;
        int half = blk >> 3;       // 0 = rank0 half, 1 = rank1 half
        int hb = blk & 7;
        const uint8_t* src;
        if (half == rank) {
            src = local_bytes + ((size_t)tok * 8 + slot) * 8 * bs + (size_t)hb * bs + off;
        } else {
            src = peer_slot + (size_t)tok * (8 * 8 * bs) + (size_t)slot * (8 * bs) + (size_t)hb * bs + off;
        }
        dst[idx] = *src;
    }
}


// ---------------- TP2 sharded sm_75 stile MoE kernels (Q4 stile path) ----------------
// Local expert blobs are repacked in-place with the same 16-row stile layout as
// the full engine; the only difference is the work mapping (local 256 GU rows
// -> 8 blocks of 32; local 1024 DN rows -> 16 tiles of 64).
template<int GTYPE, int SSTRIDE = 36>
__global__ void __launch_bounds__(256, 3) k_tp2_moe_gu_silu_s8tc_stile(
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
    int total_work = n_act * 8; // local half: 8 blocks of 32 output channels
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int wid_r  = wid & 1;
    int wid_gu = (wid >> 1) & 1;
    int wid_k  = wid >> 2;

    __shared__ int   s_tok[8];
    __shared__ float s_g[2][8][SSTRIDE];
    __shared__ float s_u[2][8][SSTRIDE];

    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 3;
        int blk     = work & 7;
        int exp_id  = active_exps[act_idx];
        int start   = exp_offsets[exp_id];
        int cnt     = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;

        const uint8_t* base = exp_ptrs[exp_id] + (wid_gu ? up_off : 0);
        int st0 = (blk * 2 + wid_r) * 8;

        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) s_tok[tid] = sorted_tok[start + chunk + tid];
            __syncthreads();

            int tok_g = (gid < m) ? s_tok[gid] : 0;
            int tok_0 = (t0  < m) ? s_tok[t0]  : 0;
            int tok_1 = (t1  < m) ? s_tok[t1]  : 0;
            const block_q8_1* xg = x_q8 + (size_t)tok_g * 64;
            const block_q8_1* x0 = x_q8 + (size_t)tok_0 * 64;
            const block_q8_1* x1 = x_q8 + (size_t)tok_1 * 64;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int kbx0 = wid_k * 4;
            #pragma unroll 1
            for (int ki = 0; ki < 4; ++ki) {
                int kbx = kbx0 + ki;
                stile_kbx_mma_1x8<GTYPE>(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, acc);
            }

            float (*dst_sm)[SSTRIDE] = wid_gu ? s_u[wid_k] : s_g[wid_k];
            int lr0 = wid_r * 16 + gid, lr1 = lr0 + 8;
            if (t0 < m) { dst_sm[t0][lr0] = acc[0]; dst_sm[t0][lr1] = acc[2]; }
            if (t1 < m) { dst_sm[t1][lr0] = acc[1]; dst_sm[t1][lr1] = acc[3]; }
            __syncthreads();

            if (wid < m) {
                float g = s_g[0][wid][lane] + s_g[1][wid][lane];
                float u = s_u[0][wid][lane] + s_u[1][wid][lane];
                block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
                stile_gu_silu_q8_epilogue_exact(g, u, dst, lane);
            }
            __syncthreads();
        }
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(128) k_tp2_moe_down_s8tc_stile(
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
    int total_work = n_act * 16; // local half: 16 tiles of 64 output rows = 1024
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;

    __shared__ int   s_tok[8];
    __shared__ int   s_slot[8];
    __shared__ float s_tw[8];

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 4;
        int tile64  = work & 15;
        int exp_id  = active_exps[act_idx];
        int start   = exp_offsets[exp_id];
        int cnt     = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;

        const uint8_t* base = exp_ptrs[exp_id] + dn_off;
        int r0 = tile64 * 64 + wid * 16 + gid;
        int r1 = r0 + 8;
        int st0 = (tile64 * 4 + wid) * 2;

        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) {
                int pos = start + chunk + tid;
                int tok = sorted_tok[pos], sl = sorted_slot[pos];
                s_tok[tid]  = tok;
                s_slot[tid] = sl;
                s_tw[tid]   = topk_w[(size_t)tok * TOP_K + sl];
            }
            __syncthreads();

            const block_q8_1* xg = inter_q8 + (size_t)(start + chunk + min(gid, m - 1)) * 16;
            const block_q8_1* x0 = inter_q8 + (size_t)(start + chunk + min(t0,  m - 1)) * 16;
            const block_q8_1* x1 = inter_q8 + (size_t)(start + chunk + min(t1,  m - 1)) * 16;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kbx = 0; kbx < 2; ++kbx) {
                stile_kbx_mma_1x8<GTYPE>(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, acc);
            }

            if (t0 < m) {
                size_t out_base = ((size_t)s_tok[t0] * TOP_K + s_slot[t0]) * HIDDEN_SIZE;
                float tw = s_tw[t0];
                moe_part8[out_base + r0] = acc[0] * tw;
                moe_part8[out_base + r1] = acc[2] * tw;
            }
            if (t1 < m) {
                size_t out_base = ((size_t)s_tok[t1] * TOP_K + s_slot[t1]) * HIDDEN_SIZE;
                float tw = s_tw[t1];
                moe_part8[out_base + r0] = acc[1] * tw;
                moe_part8[out_base + r1] = acc[3] * tw;
            }
            __syncthreads();
        }
    }
}

} // namespace q4iq
