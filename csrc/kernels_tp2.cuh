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
#include "sampling.cuh"

namespace q4iq {

static constexpr int TP2_INBOX_SLOTS = 4;
static constexpr size_t TP2_INBOX_SLOT_BYTES = 524288; // ring-slot capacity (GU/LM merges)
static constexpr uint64_t TP2_WAIT_TIMEOUT_CYCLES = 2000000000ULL; // ~1s at sm75 clock
static constexpr int TP2_LM_ROWS = q4_sample::SAMPLE_VOCAB_SIZE / 2; // 124160 exact
static constexpr int TP2_SAMPLE_TOPK_PARTS = 32; // 32 * 3880 = 124160 exact
static_assert(TP2_LM_ROWS == TP2_SAMPLE_TOPK_PARTS * q4_sample::SAMPLE_PART_LEN,
              "TP2 half-vocab must split evenly into SAMPLE_PART_LEN partitions");
static_assert(q4_sample::SAMPLE_TOPK == 64, "TP2 topk64 kernels assume SAMPLE_TOPK == 64");

struct alignas(8) Tp2LmPair {
    float v;
    int id;
};

__host__ __device__ __forceinline__ bool tp2_lm_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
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

__device__ __forceinline__ void tp2_dev_release_u64(uint64_t* ptr, uint64_t v) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> r(*ptr);
    r.store(v, cuda::memory_order_release);
}

__device__ __forceinline__ uint64_t tp2_dev_acquire_u64(const uint64_t* ptr) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> r(*const_cast<uint64_t*>(ptr));
    return r.load(cuda::memory_order_acquire);
}

// EXP-013 review hygiene: d_tp2_err is unsigned long long; read it through
// atomic_ref<unsigned long long, ...> instead of reclaiming it as uint64_t.
__device__ __forceinline__ unsigned long long tp2_dev_acquire_ull(const unsigned long long* ptr) {
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> r(*const_cast<unsigned long long*>(ptr));
    return r.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ unsigned int tp2_dev_load_u32(const unsigned int* ptr) {
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*const_cast<unsigned int*>(ptr));
    return r.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void tp2_copy_payload_global(
    uint8_t* dst_base, int dst_off, int dst_stride,
    const uint8_t* src, int src_off, int src_stride,
    int rows, int row_bytes, size_t g, size_t stride
) {
    const size_t n16 = (size_t)row_bytes >> 4;
    const size_t tail = (size_t)row_bytes & 15ULL;
    if (n16) {
        size_t total = (size_t)rows * n16;
        for (size_t u = g; u < total; u += stride) {
            size_t r = u / n16;
            size_t c = u - r * n16;
            uint4* d = reinterpret_cast<uint4*>(dst_base + (size_t)dst_off + r * (size_t)dst_stride + (c << 4));
            const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)src_off + r * (size_t)src_stride + (c << 4));
            *d = *s;
        }
    }
    if (tail) {
        size_t total = (size_t)rows * tail;
        for (size_t u = g; u < total; u += stride) {
            size_t r = u / tail;
            size_t c = u - r * tail;
            uint8_t* d = dst_base + (size_t)dst_off + r * (size_t)dst_stride + (n16 << 4) + c;
            const uint8_t* s = src + (size_t)src_off + r * (size_t)src_stride + (n16 << 4) + c;
            *d = *s;
        }
    }
}

// Universal monotonic-sequence direct-push exchange for one TP2 meeting.
// seq is incremented exactly once per call on the leader thread; payload is
// pushed either directly into a peer's static target buffer
// (peer_direct_dst != nullptr) or into the peer's ring inbox slot for
// merge-style meetings (GU/LM).
// EXP-013 P1-2: single-CTA only. The previous multi-CTA path used two
// unbounded cross-CTA spin waits (grid barrier + cta_xfer_done) with no
// timeout; a CTA may legitimately never be resident while stream_aux runs
// the shared expert on the same SMs, so grid > 1 could hang. All launches
// now use grid = 1. A safe multi-CTA split (leader seq -> copy grid ->
// leader ready/wait in one stream, one seq per meeting) is deferred until
// long-prefill measurements show it is needed.
__global__ void __launch_bounds__(256) k_tp2_exchange(
    const uint8_t* src,
    int send_rows, int row_bytes,
    int src_stride, int src_off, int dst_stride, int dst_off,
    uint8_t* peer_direct_dst,
    uint8_t* own_inbox, uint8_t* peer_inbox,
    uint64_t* own_ready, uint64_t* peer_ready,
    uint64_t* own_consumed, uint64_t* peer_consumed,
    uint64_t* d_seq, uint64_t* d_cur_seq,
    unsigned long long* d_err
) {
    int tid = threadIdx.x;
    __shared__ uint64_t s_seq;
    if (tid == 0) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> sr(*d_seq);
        uint64_t seq = sr.fetch_add(1ULL, cuda::memory_order_acq_rel) + 1ULL;
        tp2_dev_release_u64(d_cur_seq, seq);
        __threadfence();
        if (tp2_dev_acquire_ull(d_err) == 0ULL) {
            if (seq > 1ULL) {
                tp2_sys_release_u64(own_consumed + ((seq - 1ULL) & (TP2_INBOX_SLOTS - 1)),
                                    seq - 1ULL);
            }
            if (seq > (uint64_t)TP2_INBOX_SLOTS) {
                int slot = (int)(seq & (uint64_t)(TP2_INBOX_SLOTS - 1));
                if (!tp2_sys_wait_ge_u64(peer_consumed + slot,
                                         seq - (uint64_t)TP2_INBOX_SLOTS,
                                         TP2_WAIT_TIMEOUT_CYCLES)) {
                    atomicAdd(d_err, 1ULL);
                }
            }
        }
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) s_seq = tp2_dev_acquire_u64(d_cur_seq);
    __syncthreads();
    if (tp2_dev_acquire_ull(d_err) != 0ULL) return;
    const uint64_t seq = s_seq;
    const int slot = (int)(seq & (uint64_t)(TP2_INBOX_SLOTS - 1));

    if (send_rows > 0 && row_bytes > 0 && src != nullptr) {
        uint8_t* dst_base = (peer_direct_dst != nullptr)
            ? peer_direct_dst
            : (peer_inbox + (size_t)slot * TP2_INBOX_SLOT_BYTES);
        tp2_copy_payload_global(dst_base, dst_off, dst_stride,
                                src, src_off, src_stride,
                                send_rows, row_bytes,
                                (size_t)tid, (size_t)blockDim.x);
    }
    __syncthreads();
    __threadfence_system();

    if (tid == 0) {
        tp2_sys_release_u64(peer_ready + slot, seq);
        if (!tp2_sys_wait_eq_u64(own_ready + slot, seq, TP2_WAIT_TIMEOUT_CYCLES)) {
            atomicAdd(d_err, 1ULL);
        }
    }
    __syncthreads();
}

// ---------------- GDN local compact-layout kernels (no relayout passes) ----------------
// compact layout [B,8192]: Q[0..2047], K[2048..4095], Vlocal[4096..6143],
// Zlocal[6144..8191]; conv state [3,8192] with channels 0..6143 active.
__global__ void __launch_bounds__(64) k_tp2_gdn_conv1d_silu_fast_iq(
    __nv_bfloat16* __restrict__ qkvz,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ preconv_save,
    int B, int commit_n,
    const TreeSpecIQ* __restrict__ tree_spec = nullptr
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 6144) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];
    __shared__ float s_buf[11][64];
    if (tree_spec != nullptr && !tree_spec->is_linear && B <= 8) {
        int tid = threadIdx.x;
        s_buf[0][tid] = h0;
        s_buf[1][tid] = h1;
        s_buf[2][tid] = h2;
        for (int b = 0; b < B; ++b) {
            float x = __bfloat162float(qkvz[(size_t)b * 8192 + c]);
            if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
            s_buf[3 + b][tid] = x;
        }
        __syncthreads();
        for (int b = 0; b < B; ++b) {
            float t3 = s_buf[3 + (int)tree_spec->gdn_anc[b][0]][tid];
            float t2 = s_buf[3 + (int)tree_spec->gdn_anc[b][1]][tid];
            float t1 = s_buf[3 + (int)tree_spec->gdn_anc[b][2]][tid];
            float x  = s_buf[3 + b][tid];
            float y  = fmaf(t3, w0, fmaf(t2, w1, fmaf(t1, w2, x * w3)));
            qkvz[(size_t)b * 8192 + c] = __float2bfloat16(silu_f32(y));
        }
        return;
    }
    float s0 = h0, s1 = h1, s2 = h2;
    for (int b = 0; b < B; ++b) {
        float x = __bfloat162float(qkvz[(size_t)b * 8192 + c]);
        if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[(size_t)b * 8192 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
        if (b + 1 == commit_n) { s0 = h0; s1 = h1; s2 = h2; }
    }
    if (commit_n > 0) {
        conv_state[0 * GDN_QKV_DIM + c] = s0;
        conv_state[1 * GDN_QKV_DIM + c] = s1;
        conv_state[2 * GDN_QKV_DIM + c] = s2;
    }
}

__global__ void __launch_bounds__(128, 4) k_tp2_gdn_recurrence_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 8192] compact
    const float* __restrict__ ba_raw,        // [B, 32] beta[0..15], alpha[16..31]
    const float* __restrict__ ssm_a,         // [16] local
    const float* __restrict__ dt_bias,       // [16] local
    // state_in/state_out intentionally carry no __restrict__: prefill calls
    // this kernel in place (state_out == state_in). The state tile is loaded
    // into registers before the loop and stored back only at the end, so the
    // in-place use is safe (EXP-013 P1-6).
    const float* state_in,      // [16, V=128, K=128]
    float* state_out,
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 4096] local heads in first 2048
    int B
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    __shared__ float s_q[8][128], s_k[8][128], s_v[8][8];
    __shared__ float s_beta[8], s_decay[8];
    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int chunk = min(8, B - b0);
        if (b0 > 0) __syncthreads();
        for (int bi = wid; bi < chunk; bi += 4) {
            const int b = b0 + bi;
            const __nv_bfloat16* row = qkvz + (size_t)b * 8192;
            uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float q_inv = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(s_q[bi])[lane] = make_float4(qf0.x * q_inv, qf0.y * q_inv, qf1.x * q_inv, qf1.y * q_inv);
            reinterpret_cast<float4*>(s_k[bi])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) {
                s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            }
            if (lane == 0) {
                s_beta[bi]  = sigmoid_f32(ba_raw[(size_t)b * 32 + vh]);
                float a_in  = ba_raw[(size_t)b * 32 + 16 + vh] + dtb;
                float sp    = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_decay[bi] = __expf(nA * sp);
            }
        }
        __syncthreads();
        for (int bi = 0; bi < chunk; ++bi) {
            const int b = b0 + bi;
            float4 kf0 = reinterpret_cast<const float4*>(s_k[bi] + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k[bi] + k0)[1];
            float4 qf0 = reinterpret_cast<const float4*>(s_q[bi] + k0)[0];
            float4 qf1 = reinterpret_cast<const float4*>(s_q[bi] + k0)[1];
            float kt[8] = {kf0.x, kf0.y, kf0.z, kf0.w, kf1.x, kf1.y, kf1.z, kf1.w};
            float qt[8] = {qf0.x, qf0.y, qf0.z, qf0.w, qf1.x, qf1.y, qf1.z, qf1.w};
            float beta_t = s_beta[bi], decay_t = s_decay[bi];
            float kv_mem = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] *= decay_t;
                kv_mem = fmaf(S[j], kt[j], kv_mem);
            }
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
            float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
            float out_v = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] = fmaf(kt[j], delta_v, S[j]);
                out_v = fmaf(S[j], qt[j], out_v);
            }
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);
            if (k_lane == 0 && out_bf16 != nullptr) {
                out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
            }
        }
    }
    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}


// TP2 verify tree recurrence (compact local 16 V heads / 16 K heads, shared local
// compact layout [B,8192]: Q 0..2047, K 2048..4095, V 4096..6143, Z 6144..8191).
// Same FMA order as k_gdn_recurrence_iq<true>, branch snapshots in shared memory.
__global__ void __launch_bounds__(128, 4) k_tp2_gdn_recurrence_tree_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 8192]
    const float* __restrict__ ba_raw,        // [B, 32] beta[0..15], alpha[16..31]
    const float* __restrict__ ssm_a,         // [16]
    const float* __restrict__ dt_bias,       // [16]
    const float* __restrict__ state_in,      // [16, 128, 128]
    float* __restrict__ state_out,           // optional
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 4096] local heads first 2048
    int B,
    const TreeSpecIQ* __restrict__ tree_spec = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    __shared__ float s_q[8][128], s_k[8][128], s_v[8][8];
    __shared__ float s_beta[8], s_decay[8];
    alignas(16) __shared__ float s_branch_S[3][8][128];
    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int chunk = min(8, B - b0);
        if (b0 > 0) __syncthreads();
        for (int bi = wid; bi < chunk; bi += 4) {
            const int b = b0 + bi;
            const __nv_bfloat16* row = qkvz + (size_t)b * 8192;
            uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float q_inv = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(s_q[bi])[lane] = make_float4(qf0.x * q_inv, qf0.y * q_inv, qf1.x * q_inv, qf1.y * q_inv);
            reinterpret_cast<float4*>(s_k[bi])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) {
                s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            }
            if (lane == 0) {
                s_beta[bi]  = sigmoid_f32(ba_raw[(size_t)b * 32 + vh]);
                float a_in  = ba_raw[(size_t)b * 32 + 16 + vh] + dtb;
                float sp    = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_decay[bi] = __expf(nA * sp);
            }
        }
        __syncthreads();
        const bool do_tree = (b0 == 0 && tree_spec != nullptr && !tree_spec->is_linear);
        for (int bi = 0; bi < chunk; ++bi) {
            const int b = b0 + bi;
            if (do_tree && bi > 0) {
                int par = (int)tree_spec->parent[bi];
                if (par != bi - 1) {
                    int bs = (int)tree_spec->branch_slot[par];
                    float4 r0 = reinterpret_cast<const float4*>(s_branch_S[bs][v_local] + k0)[0];
                    float4 r1 = reinterpret_cast<const float4*>(s_branch_S[bs][v_local] + k0)[1];
                    S[0]=r0.x; S[1]=r0.y; S[2]=r0.z; S[3]=r0.w;
                    S[4]=r1.x; S[5]=r1.y; S[6]=r1.z; S[7]=r1.w;
                }
            }
            float4 kf0 = reinterpret_cast<const float4*>(s_k[bi] + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k[bi] + k0)[1];
            float4 qf0 = reinterpret_cast<const float4*>(s_q[bi] + k0)[0];
            float4 qf1 = reinterpret_cast<const float4*>(s_q[bi] + k0)[1];
            float kt[8] = {kf0.x, kf0.y, kf0.z, kf0.w, kf1.x, kf1.y, kf1.z, kf1.w};
            float qt[8] = {qf0.x, qf0.y, qf0.z, qf0.w, qf1.x, qf1.y, qf1.z, qf1.w};
            float beta_t = s_beta[bi], decay_t = s_decay[bi];
            float kv_mem = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] *= decay_t;
                kv_mem = fmaf(S[j], kt[j], kv_mem);
            }
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
            float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
            float out_v = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] = fmaf(kt[j], delta_v, S[j]);
                out_v = fmaf(S[j], qt[j], out_v);
            }
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);
            if (k_lane == 0 && out_bf16 != nullptr) {
                out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
            }
            if (do_tree) {
                int bs = (int)tree_spec->branch_slot[bi];
                if (bs >= 0) {
                    reinterpret_cast<float4*>(s_branch_S[bs][v_local] + k0)[0] = make_float4(S[0], S[1], S[2], S[3]);
                    reinterpret_cast<float4*>(s_branch_S[bs][v_local] + k0)[1] = make_float4(S[4], S[5], S[6], S[7]);
                }
            }
        }
    }
    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}

// EXP-013 opt: compact leaf-first TP2 tree recurrence (no s_branch_S).
// Adapted from k_gdn_recurrence_iq_leaf (single-GPU sm_75) to the TP2 local
// compact layout ([B,8192] qkvz, [B,32] ba, 16 local V heads). Same FMA order
// as the tree kernel; a side leaf (M7 invariant: immediately before its
// sibling main child, same parent) runs in tmp[8] while persistent S stays at
// the parent state. Smem ~8.5 KiB vs 20.8 KiB for the snapshot tree kernel.
// Producer guarantee: TP2 tree specs come only from leaf_build_tree (or the
// linear warmup spec, where do_leaf_tree is false), so the M7 adjacency the
// side detection relies on always holds for ts != nullptr executions.
__global__ void __launch_bounds__(128, 4) k_tp2_gdn_recurrence_leaf_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 8192]
    const float* __restrict__ ba_raw,        // [B, 32] beta[0..15], alpha[16..31]
    const float* __restrict__ ssm_a,         // [16]
    const float* __restrict__ dt_bias,       // [16]
    const float* __restrict__ state_in,      // [16, 128, 128]
    float* __restrict__ state_out,           // optional (nullptr in TP2 verify)
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 4096] local heads first 2048
    int B,
    const TreeSpecIQ* __restrict__ tree_spec = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    __shared__ float s_q[8][128], s_k[8][128], s_v[8][8];
    __shared__ float s_beta[8], s_decay[8];
    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int chunk = min(8, B - b0);
        if (b0 > 0) __syncthreads();
        for (int bi = wid; bi < chunk; bi += 4) {
            const int b = b0 + bi;
            const __nv_bfloat16* row = qkvz + (size_t)b * 8192;
            uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float q_inv = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(s_q[bi])[lane] = make_float4(qf0.x * q_inv, qf0.y * q_inv, qf1.x * q_inv, qf1.y * q_inv);
            reinterpret_cast<float4*>(s_k[bi])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) {
                s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            }
            if (lane == 0) {
                s_beta[bi]  = sigmoid_f32(ba_raw[(size_t)b * 32 + vh]);
                float a_in  = ba_raw[(size_t)b * 32 + 16 + vh] + dtb;
                float sp    = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_decay[bi] = __expf(nA * sp);
            }
        }
        __syncthreads();
        const bool do_leaf_tree = (b0 == 0 && tree_spec != nullptr && !tree_spec->is_linear);
        for (int bi = 0; bi < chunk; ++bi) {
            const int b = b0 + bi;
            float4 kf0 = reinterpret_cast<const float4*>(s_k[bi] + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k[bi] + k0)[1];
            float4 qf0 = reinterpret_cast<const float4*>(s_q[bi] + k0)[0];
            float4 qf1 = reinterpret_cast<const float4*>(s_q[bi] + k0)[1];
            float kt[8] = {kf0.x, kf0.y, kf0.z, kf0.w, kf1.x, kf1.y, kf1.z, kf1.w};
            float qt[8] = {qf0.x, qf0.y, qf0.z, qf0.w, qf1.x, qf1.y, qf1.z, qf1.w};
            float beta_t = s_beta[bi], decay_t = s_decay[bi];
            bool is_side = false;
            if (do_leaf_tree) {
                // M7: side leaf is the sibling immediately preceding its main
                // child in DFS pre-order (same parent), per leaf_build_tree.
                if (bi + 1 < chunk &&
                    (int)tree_spec->parent[bi + 1] == (int)tree_spec->parent[bi]) {
                    is_side = true;
                }
            }
            if (!is_side) {
                float kv_mem = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    S[j] *= decay_t;
                    kv_mem = fmaf(S[j], kt[j], kv_mem);
                }
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
                float out_v = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    S[j] = fmaf(kt[j], delta_v, S[j]);
                    out_v = fmaf(S[j], qt[j], out_v);
                }
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);
                if (k_lane == 0 && out_bf16 != nullptr) {
                    out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
                }
            } else {
                float tmp[8];
                float kv_mem = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tmp[j] = S[j] * decay_t;
                    kv_mem = fmaf(tmp[j], kt[j], kv_mem);
                }
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
                float out_v = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tmp[j] = fmaf(kt[j], delta_v, tmp[j]);
                    out_v = fmaf(tmp[j], qt[j], out_v);
                }
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
                out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);
                if (k_lane == 0 && out_bf16 != nullptr) {
                    out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
                }
            }
        }
    }
    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}

// TP2 commit: all-30-layer local GDN recurrence along accepted path (compact qkvz/ba saves).
__global__ void __launch_bounds__(128) k_tp2_gdn_recurrence_commit_all30_iq(
    __nv_bfloat16* const* __restrict__ qkvz_ptrs, // [30] -> [max_T, 8192]
    float* const* __restrict__ ba_ptrs,           // [30] -> [max_T, 32]
    const float* const* __restrict__ ssm_a_ptrs,  // [30] -> [16]
    const float* const* __restrict__ dtb_ptrs,    // [30] -> [16]
    float* const* __restrict__ state_ptrs,        // [30] -> [16,128,128]
    int B,
    const int8_t* __restrict__ commit_path = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int gi      = blockIdx.z;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;
    const __nv_bfloat16* qkvz = qkvz_ptrs[gi];
    const float* ba_raw       = ba_ptrs[gi];
    float* state_io           = state_ptrs[gi];
    const float nA    = ssm_a_ptrs[gi][vh];
    const float dtb   = dtb_ptrs[gi][vh];
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* sp = reinterpret_cast<float4*>(state_io + s_off);
    float S[8];
    {
        float4 f0 = sp[0], f1 = sp[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    __shared__ float s_k[8][128], s_v[8][8];
    __shared__ float s_beta[8], s_decay[8];
    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int chunk = min(8, B - b0);
        if (b0 > 0) __syncthreads();
        for (int bi = wid; bi < chunk; bi += 4) {
            const int b = (commit_path != nullptr) ? (int)commit_path[b0 + bi] : (b0 + bi);
            const __nv_bfloat16* row = qkvz + (size_t)b * 8192;
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            ksq = warp_reduce_sum(ksq);
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(s_k[bi])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) {
                s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            }
            if (lane == 0) {
                s_beta[bi]  = sigmoid_f32(ba_raw[(size_t)b * 32 + vh]);
                float a_in  = ba_raw[(size_t)b * 32 + 16 + vh] + dtb;
                float sp_v  = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_decay[bi] = __expf(nA * sp_v);
            }
        }
        __syncthreads();
        for (int bi = 0; bi < chunk; ++bi) {
            float4 kf0 = reinterpret_cast<const float4*>(s_k[bi] + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k[bi] + k0)[1];
            float kt[8] = {kf0.x, kf0.y, kf0.z, kf0.w, kf1.x, kf1.y, kf1.z, kf1.w};
            float beta_t = s_beta[bi], decay_t = s_decay[bi];
            float kv_mem = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] *= decay_t;
                kv_mem = fmaf(S[j], kt[j], kv_mem);
            }
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
            float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
            #pragma unroll
            for (int j = 0; j < 8; ++j) S[j] = fmaf(kt[j], delta_v, S[j]);
        }
    }
    sp[0] = make_float4(S[0], S[1], S[2], S[3]);
    sp[1] = make_float4(S[4], S[5], S[6], S[7]);
}

// TP2 commit: conv history update over active local channels c<6144.
__global__ void __launch_bounds__(256) k_tp2_gdn_conv_commit_all30_iq(
    float* const* __restrict__ conv_states,
    float* const* __restrict__ preconv_saves,
    int acc_len,
    const int8_t* __restrict__ commit_path = nullptr
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= 6144) return;
    float* cs = conv_states[gi];
    const float* ps = preconv_saves[gi];
    float o0 = cs[0 * GDN_QKV_DIM + c];
    float o1 = cs[1 * GDN_QKV_DIM + c];
    float o2 = cs[2 * GDN_QKV_DIM + c];
    auto get_val = [&](int idx) -> float {
        if (idx == 0) return o0;
        if (idx == 1) return o1;
        if (idx == 2) return o2;
        int src = (commit_path != nullptr) ? (int)commit_path[idx - 3] : (idx - 3);
        return ps[(size_t)src * GDN_QKV_DIM + c];
    };
    cs[0 * GDN_QKV_DIM + c] = get_val(acc_len + 0);
    cs[1 * GDN_QKV_DIM + c] = get_val(acc_len + 1);
    cs[2 * GDN_QKV_DIM + c] = get_val(acc_len + 2);
}

__global__ void __launch_bounds__(128) k_tp2_gdn_norm_gate_q8(
    __nv_bfloat16* __restrict__ y_io,          // [B, 4096] local heads in first 2048
    const __nv_bfloat16* __restrict__ qkvz,    // [B, 8192] compact; Z at 6144
    const float* __restrict__ norm_w,
    block_q8_1* __restrict__ out_q8            // [B, 128] blocks; local blocks 0..63
) {
    int b  = blockIdx.x;
    int hv = blockIdx.y;
    int d  = threadIdx.x;
    float yv = __bfloat162float(y_io[(size_t)b * 4096 + hv * 128 + d]);
    float zv = __bfloat162float(qkvz[(size_t)b * 8192 + 6144 + hv * 128 + d]);
    float sq = warp_reduce_sum(yv * yv);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d < 4) {
        float s = sm[d];
        s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
        if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();
    float normed_bf = __bfloat162float(__float2bfloat16(yv * sm[0]));
    float scaled    = __bfloat162float(__float2bfloat16(norm_w[d] * normed_bf));
    __nv_bfloat16 vb = __float2bfloat16(scaled * sigmoid_f32(zv));
    y_io[(size_t)b * 4096 + hv * 128 + d] = vb;
    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + ((size_t)b * 32 + hv) * 4 + (d >> 5);
        dst->qs[d & 31] = (int8_t)q;
        if ((d & 31) == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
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
    __nv_bfloat16* __restrict__ idx_raw_saved,   // [B, 128] nullable
    const int* __restrict__ d_base_pos, int base_pos_imm,
    const TreeSpecIQ* __restrict__ tree_spec = nullptr,
    int8_t* __restrict__ idx_spec_k_s8 = nullptr,
    float* __restrict__ idx_spec_k_sc = nullptr
) {
    int b = blockIdx.x;
    int y = blockIdx.y; // 0..7 Q local, 8 K local, 9 V local, 10..13 idx_q, 14 idx_k_grp
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    const bool do_tree = (tree_spec != nullptr && !tree_spec->is_linear);
    int store_pos = base_pos + b;
    int pos = do_tree ? (base_pos + (int)tree_spec->depth[b]) : store_pos;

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
        if (d < 128 && idx_raw_saved != nullptr) {
            idx_raw_saved[(size_t)b * 128 + d] = idx_qk[(size_t)b * 640 + 512 + d];
        }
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
                if (p < base_pos) {
                    kv = idx_tail[(size_t)j * 128 + d];
                } else {
                    int src_b = do_tree ? (int)tree_spec->anc[b][p - base_pos] : (p - base_pos);
                    kv = idx_qk[(size_t)src_b * 640 + 512 + d];
                }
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
            if (do_tree && idx_spec_k_s8 != nullptr) {
                idx_spec_k_s8[(size_t)b * 128 + d] = (int8_t)q;
                if (d == 0) idx_spec_k_sc[b] = sc;
            } else {
                idx_k_grp_cache[(size_t)g * 128 + d] = (int8_t)q;
                if (d == 0) idx_k_grp_sc_cache[(size_t)g] = sc;
            }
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
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits,
    const TreeSpecIQ* __restrict__ tree_spec = nullptr
) {
    int b  = blockIdx.x;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int gth = lane & 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    const bool do_tree = (tree_spec != nullptr && !tree_spec->is_linear);

    int valid_len   = do_tree ? (base_pos + (int)tree_spec->depth[b] + 1) : (base_pos + b + 1);
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;
    const int64_t chunk = ((int64_t)n_items + n_splits - 1) / n_splits;
    const int64_t i0 = (int64_t)sp * chunk;
    const int64_t i1 = (i0 + chunk < (int64_t)n_items) ? (i0 + chunk) : (int64_t)n_items;

    __shared__ alignas(16) half  sQ[8][264];
    __shared__ alignas(16) half  sK[16][264];
    __shared__ alignas(16) half  sV[16][264];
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
        alignas(16) half2 h[4];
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
            if (pos >= 0 && pos < valid_len) {
                if (do_tree && pos >= base_pos) pos = base_pos + (int)tree_spec->anc[b][pos - base_pos];
                s_pos[tid] = pos;
            } else {
                s_pos[tid] = -1;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = s_pos[kt];
            if (pos >= 0) {
                size_t kv_base = (size_t)pos;
                alignas(16) half2 hk[4], hv[4];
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


// TP2 commit: compact local stride-1 KV rows and scales along DFS commit_path.
template<int KV_MODE>
__global__ void __launch_bounds__(256) k_tp2_qsa_kv_compact_commit_iq(
    void* const* __restrict__ k_caches,
    void* const* __restrict__ v_caches,
    half* const* __restrict__ k_scales,
    half* const* __restrict__ v_scales,
    const int* __restrict__ d_base_pos, int base_pos_imm,
    const int8_t* __restrict__ commit_path, int commit_n
) {
    if (commit_path == nullptr || commit_n <= 1) return;
    int qi = blockIdx.x;
    int d  = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    void* kc = k_caches[qi];
    void* vc = v_caches[qi];
    half* ks = (KV_MODE != 0) ? k_scales[qi] : nullptr;
    half* vs = (KV_MODE != 0) ? v_scales[qi] : nullptr;
    for (int m = 1; m < commit_n; ++m) {
        int src_b = (int)commit_path[m];
        if (src_b == m) continue;
        size_t s_row = (size_t)(base_pos + src_b);
        size_t d_row = (size_t)(base_pos + m);
        if constexpr (KV_MODE == 0) {
            reinterpret_cast<__nv_bfloat16*>(kc)[d_row * 256 + d] = reinterpret_cast<const __nv_bfloat16*>(kc)[s_row * 256 + d];
            reinterpret_cast<__nv_bfloat16*>(vc)[d_row * 256 + d] = reinterpret_cast<const __nv_bfloat16*>(vc)[s_row * 256 + d];
        } else if constexpr (KV_MODE == 1) {
            reinterpret_cast<int8_t*>(kc)[d_row * 256 + d] = reinterpret_cast<const int8_t*>(kc)[s_row * 256 + d];
            reinterpret_cast<int8_t*>(vc)[d_row * 256 + d] = reinterpret_cast<const int8_t*>(vc)[s_row * 256 + d];
            if (d < 8) {
                ks[d_row * 8 + d] = ks[s_row * 8 + d];
                vs[d_row * 8 + d] = vs[s_row * 8 + d];
            }
        } else {
            if (d < 128) {
                reinterpret_cast<uint8_t*>(kc)[d_row * 128 + d] = reinterpret_cast<const uint8_t*>(kc)[s_row * 128 + d];
                reinterpret_cast<uint8_t*>(vc)[d_row * 128 + d] = reinterpret_cast<const uint8_t*>(vc)[s_row * 128 + d];
            }
            if (d < 8) {
                ks[d_row * 8 + d] = ks[s_row * 8 + d];
                vs[d_row * 8 + d] = vs[s_row * 8 + d];
            }
        }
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
template<int GTYPE, int BT, bool LM_PF = true>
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
        // EXP-013 opt: sm_75 Q6_K 2-block raw-tile prefetch, verbatim from
        // k_lmhead_packed_argmax (kernels_iq_w4.cuh). Same arithmetic order
        // (bit-exact), two weight-tile loads in flight per warp.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
        if constexpr (LM_PF && GTYPE == GGML_TYPE_Q6_K) {
            for (int blk0 = 0; blk0 < n_blks; blk0 += 2) {
                uint2 ql[2];
                uint32_t qh[2];
                half2 sc0[2], sc1[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int blk = blk0 + j;
                    const s8tc_tile_q6_K* t = reinterpret_cast<const s8tc_tile_q6_K*>(tp) + blk;
                    ql[j] = t->ql[lane];
                    qh[j] = t->qh[lane];
                    sc0[j] = t->sc[gid];
                    sc1[j] = t->sc[gid + 8];
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int blk = blk0 + j;
                    uint2 q = ql[j];
                    uint32_t qh_ = qh[j];
                    uint32_t a0 = (uint32_t)__vsub4((int)(((q.x >> 0) & 0x0F0F0F0Fu) | ((qh_ << 4) & 0x30303030u)), 0x20202020);
                    uint32_t a2 = (uint32_t)__vsub4((int)(((q.x >> 4) & 0x0F0F0F0Fu) | ((qh_ << 2) & 0x30303030u)), 0x20202020);
                    uint32_t a1 = (uint32_t)__vsub4((int)(((q.y >> 0) & 0x0F0F0F0Fu) | ((qh_ >> 0) & 0x30303030u)), 0x20202020);
                    uint32_t a3 = (uint32_t)__vsub4((int)(((q.y >> 4) & 0x0F0F0F0Fu) | ((qh_ >> 2) & 0x30303030u)), 0x20202020);
                    float2 f0 = __half22float2(sc0[j]), f1 = __half22float2(sc1[j]);
                    float dw0 = f0.x, dm0 = f0.y, dw1 = f1.x, dm1 = f1.y;
                    #pragma unroll
                    for (int bt = 0; bt < BT; ++bt) {
                        int b_base = bt * 8, tb_g = b_base + gid;
                        uint32_t b0 = 0u, b1 = 0u;
                        if (tb_g < loc_B) {
                            const block_q8_1* bx = X_sub + (size_t)tb_g * n_blks + blk;
                            b0 = (uint32_t)get_int_b4(bx->qs, gth);
                            b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
                        }
                        int t0 = b_base + 2 * gth, t1 = t0 + 1;
                        float2 ds0 = (t0 < loc_B) ? __half22float2(X_sub[(size_t)t0 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
                        float2 ds1 = (t1 < loc_B) ? __half22float2(X_sub[(size_t)t1 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
                        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
                        int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                        mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
                        acc[bt][0] += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
                        acc[bt][1] += ds1.x * (dw0 * (float)s1 + dm0 * (float)h1);
                        acc[bt][2] += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
                        acc[bt][3] += ds1.x * (dw1 * (float)s3 + dm1 * (float)h3);
                    }
                }
            }
        } else
#endif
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
    const uint64_t* __restrict__ d_cur_seq,
    int64_t* __restrict__ out_ids,
    int B
) {
    int b = blockIdx.x;
    if (threadIdx.x != 0 || b >= B) return;
    int slot = (int)((*d_cur_seq) & (uint64_t)(TP2_INBOX_SLOTS - 1));
    const Tp2LmPair* peer = reinterpret_cast<const Tp2LmPair*>(
        own_inbox + (size_t)slot * TP2_INBOX_SLOT_BYTES);
    Tp2LmPair a = local[b];
    Tp2LmPair p = peer[b];
    float bv = a.v; int bi = a.id;
    if (p.v > bv || (p.v == bv && p.id < bi)) { bv = p.v; bi = p.id; }
    out_ids[b] = (int64_t)bi;
}

// ---------------- TP2 exact global Top-64 sampling helpers ----------------
// Each rank owns half the vocabulary ([0, 124160) on rank0, [124160, 248320)
// on rank1). Stage 1 and Stage 2 match q4_sample::k_logits_topk64_stage{1,2}
// with exact 32x3880 half-vocab partitioning and normalized +0.0f so the
// radix-order key and IEEE tie-break agree everywhere.
// Grid: dim3(TP2_SAMPLE_TOPK_PARTS, B), Block: 256, Shared: ~16.6 KB
__global__ void __launch_bounds__(256) k_tp2_logits_topk64_stage1(
    const float* __restrict__ logits, // [B, TP2_LM_ROWS]
    float* __restrict__ part_v,       // [B, TP2_SAMPLE_TOPK_PARTS, 64]
    int* __restrict__ part_i,         // [B, TP2_SAMPLE_TOPK_PARTS, 64]
    int base_id
) {
    using namespace q4_sample;
    const int p    = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int base = p * SAMPLE_PART_LEN;

    __shared__ uint32_t sk[SAMPLE_PART_LEN];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wtot[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ int      s_cnt;

    const float* row = logits + (size_t)b * TP2_LM_ROWS + base;
    for (int i = tid; i < SAMPLE_PART_LEN; i += 256) {
        float v = row[i];
        if (!(v > -1e37f)) v = -1e37f;
        if (v == 0.0f) v = 0.0f;
        sk[i] = f32_to_sortable_u32(v);
    }
    if (tid == 0) { s_prefix = 0u; s_rem = SAMPLE_TOPK; s_cnt = 0; }
    __syncthreads();

    const uint32_t T64 = block_radix_select_kth_desc(sk, SAMPLE_PART_LEN, SAMPLE_TOPK, s_hist, s_wtot, s_prefix, s_rem);

    float* out_v = part_v + ((size_t)b * TP2_SAMPLE_TOPK_PARTS + p) * SAMPLE_TOPK;
    int*   out_i = part_i + ((size_t)b * TP2_SAMPLE_TOPK_PARTS + p) * SAMPLE_TOPK;

    for (int i = tid; i < SAMPLE_PART_LEN; i += 256) {
        if (sk[i] > T64) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < SAMPLE_TOPK) {
                float v = row[i];
                if (!(v > -1e37f)) v = -1e37f;
                if (v == 0.0f) v = 0.0f;
                out_v[pos] = v;
                out_i[pos] = base_id + base + i;
            }
        }
    }
    __syncthreads();

    for (int base_i = 0; base_i < SAMPLE_PART_LEN && s_cnt < SAMPLE_TOPK; base_i += 256) {
        int i = base_i + tid;
        bool eq = (i < SAMPLE_PART_LEN) && (sk[i] == T64);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, eq);
        int wcnt = __popc(m);
        if (lane == 0) s_wtot[wid] = (uint32_t)wcnt;
        __syncthreads();
        int cur_base = s_cnt;
        int woff = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) woff += (int)s_wtot[w];
        }
        int tot_add = woff + wcnt;
        __syncthreads();
        if (wid == 7 && lane == 0) s_cnt = min(SAMPLE_TOPK, cur_base + tot_add);
        if (eq) {
            int rank_in_warp = __popc(m & ((1u << lane) - 1u));
            int dst = cur_base + woff + rank_in_warp;
            if (dst < SAMPLE_TOPK) {
                float v = row[i];
                if (!(v > -1e37f)) v = -1e37f;
                if (v == 0.0f) v = 0.0f;
                out_v[dst] = v;
                out_i[dst] = base_id + base + i;
            }
        }
        __syncthreads();
    }
}

// Stage 2: Exact rank-local sorted top-64 across 32 * 64 = 2048 winners.
// Grid: dim3(B), Block: 256, Shared: ~18 KB
__global__ void __launch_bounds__(256) k_tp2_logits_topk64_stage2(
    const float* __restrict__ part_v, // [B, 2048]
    const int* __restrict__ part_i,   // [B, 2048]
    Tp2LmPair* __restrict__ out       // [B, 64]
) {
    using namespace q4_sample;
    constexpr int M = TP2_SAMPLE_TOPK_PARTS * SAMPLE_TOPK; // 2048
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;

    __shared__ uint32_t sk[M];
    __shared__ int      si[M];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wtot[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ int      s_cnt;
    __shared__ int      s_eq_cnt;
    __shared__ float    s_wv[SAMPLE_TOPK];
    __shared__ int      s_wi[SAMPLE_TOPK];

    const float* pv = part_v + (size_t)b * M;
    const int*   pi = part_i + (size_t)b * M;
    for (int i = tid; i < M; i += 256) {
        float v = pv[i];
        if (!(v > -1e37f)) v = -1e37f;
        if (v == 0.0f) v = 0.0f;
        sk[i] = f32_to_sortable_u32(v);
        si[i] = pi[i];
    }
    if (tid == 0) { s_prefix = 0u; s_rem = SAMPLE_TOPK; s_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    const uint32_t T64 = block_radix_select_kth_desc(sk, M, SAMPLE_TOPK, s_hist, s_wtot, s_prefix, s_rem);

    for (int i = tid; i < M; i += 256) {
        uint32_t k = sk[i];
        if (k > T64) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < SAMPLE_TOPK) {
                float v = pv[i];
                if (!(v > -1e37f)) v = -1e37f;
                if (v == 0.0f) v = 0.0f;
                s_wv[pos] = v;
                s_wi[pos] = si[i];
            }
        } else if (k == T64) {
            atomicAdd(&s_eq_cnt, 1);
        }
    }
    __syncthreads();

    const int count = s_cnt;
    __syncthreads();
    if (count < SAMPLE_TOPK) {
        if (count + s_eq_cnt <= SAMPLE_TOPK) {
            for (int i = tid; i < M; i += 256) {
                if (sk[i] == T64) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < SAMPLE_TOPK) {
                        float v = pv[i];
                        if (!(v > -1e37f)) v = -1e37f;
                        if (v == 0.0f) v = 0.0f;
                        s_wv[pos] = v;
                        s_wi[pos] = si[i];
                    }
                }
            }
            __syncthreads();
        } else {
            __shared__ int sw_id[8];
            __shared__ int sw_pos[8];
            const int wid = tid >> 5, lane = tid & 31;
            int need = SAMPLE_TOPK - count;
            for (int r = 0; r < need; ++r) {
                int bid = SAMPLE_VOCAB_SIZE + 1, bpos = M;
                for (int i = tid; i < M; i += 256) {
                    if (sk[i] == T64 && si[i] < bid) { bid = si[i]; bpos = i; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    int oi = __shfl_down_sync(0xFFFFFFFFu, bid, off);
                    int op = __shfl_down_sync(0xFFFFFFFFu, bpos, off);
                    if (oi < bid) { bid = oi; bpos = op; }
                }
                if (lane == 0) { sw_id[wid] = bid; sw_pos[wid] = bpos; }
                __syncthreads();
                if (tid == 0) {
                    int wid0 = sw_id[0], wpos = sw_pos[0];
                    for (int w = 1; w < 8; ++w) if (sw_id[w] < wid0) { wid0 = sw_id[w]; wpos = sw_pos[w]; }
                    int dst = s_cnt++;
                    float v = (wpos < M) ? pv[wpos] : -1e37f;
                    if (!(v > -1e37f)) v = -1e37f;
                    if (v == 0.0f) v = 0.0f;
                    s_wv[dst] = v;
                    s_wi[dst] = (wpos < M) ? wid0 : SAMPLE_VOCAB_SIZE;
                    if (wpos < M) sk[wpos] = T64 ^ 1u;
                }
                __syncthreads();
            }
        }
    }

    for (int k = 2; k <= SAMPLE_TOPK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < SAMPLE_TOPK) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool asc = ((tid & k) != 0);
                    float va = s_wv[tid], vb = s_wv[ixj];
                    int   ia = s_wi[tid], ib = s_wi[ixj];
                    bool a_better = tp2_lm_better(va, ia, vb, ib);
                    bool do_swap  = asc ? a_better : (!a_better);
                    if (do_swap) {
                        s_wv[tid] = vb; s_wi[tid] = ib;
                        s_wv[ixj] = va; s_wi[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < SAMPLE_TOPK) {
        out[(size_t)b * SAMPLE_TOPK + tid].v  = s_wv[tid];
        out[(size_t)b * SAMPLE_TOPK + tid].id = s_wi[tid];
    }
}

// Merge two strictly disjoint, descending-sorted top-64 lists (local rank half
// and peer rank half from ring inbox) into the exact global sorted top-64.
// Grid: dim3(B), Block: 128, Shared: ~1 KB
__global__ void __launch_bounds__(128) k_tp2_lm_topk64_merge(
    const Tp2LmPair* __restrict__ local,
    const uint8_t* __restrict__ own_inbox,
    const uint64_t* __restrict__ d_cur_seq,
    float* __restrict__ out_v,
    int* __restrict__ out_i,
    int64_t* __restrict__ out_argmax,
    int B
) {
    using namespace q4_sample;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;

    __shared__ int s_slot;
    __shared__ Tp2LmPair s_a[SAMPLE_TOPK];
    __shared__ Tp2LmPair s_b[SAMPLE_TOPK];

    if (tid == 0) s_slot = (int)((*d_cur_seq) & (uint64_t)(TP2_INBOX_SLOTS - 1));
    __syncthreads();

    const Tp2LmPair* peer = reinterpret_cast<const Tp2LmPair*>(
        own_inbox + (size_t)s_slot * TP2_INBOX_SLOT_BYTES) + (size_t)b * SAMPLE_TOPK;
    if (tid < SAMPLE_TOPK) {
        s_a[tid] = local[(size_t)b * SAMPLE_TOPK + tid];
    } else {
        s_b[tid - SAMPLE_TOPK] = peer[tid - SAMPLE_TOPK];
    }
    __syncthreads();

    const int is_b = tid >> 6;
    const int idx  = tid & (SAMPLE_TOPK - 1);
    const Tp2LmPair me = is_b ? s_b[idx] : s_a[idx];
    const Tp2LmPair* other = is_b ? s_a : s_b;

    int lo = 0, hi = SAMPLE_TOPK;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tp2_lm_better(other[mid].v, other[mid].id, me.v, me.id)) lo = mid + 1;
        else hi = mid;
    }
    const int rank = idx + lo;
    if (rank < SAMPLE_TOPK) {
        out_v[(size_t)b * SAMPLE_TOPK + rank] = me.v;
        out_i[(size_t)b * SAMPLE_TOPK + rank] = me.id;
        if (rank == 0 && out_argmax != nullptr) out_argmax[b] = (int64_t)me.id;
    }
}

// ---------------- MoE canonical half exchange adapters ----------------
// Canonical local half + peer ring-inbox half ([B*2304] bytes) -> sorted full
// 16-block layout consumed by real engine DN kernels.  For t1_mode output is
// [8,16] indexed by slot; otherwise [n_pos,16] indexed by sorted position.
__global__ void __launch_bounds__(128) k_tp2_gu_merge_scatter(
    const block_q8_1* __restrict__ canon_local,
    const uint8_t* __restrict__ own_inbox,
    const uint64_t* __restrict__ d_cur_seq,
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
    int seq_slot = (int)((*d_cur_seq) & (uint64_t)(TP2_INBOX_SLOTS - 1));
    const uint8_t* peer_slot = own_inbox + (size_t)seq_slot * TP2_INBOX_SLOT_BYTES;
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
// ptxas needs different live-range placement at the same 80-register cap:
// sm_80+ spills expert metadata in the compact form (CUDA 12.8 sm_80 and
// CUDA 13.0 sm_86+), while sm_75 spills the outer induction variable when all
// metadata is shared. Keep the three-CTA launch bound on every target and share
// metadata only where the target needs it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define Q4TP2_GU_SHARED_EXPERT_METADATA 1
#define Q4TP2_GU_START s_start
#define Q4TP2_GU_CNT s_cnt
#else
#define Q4TP2_GU_SHARED_EXPERT_METADATA 0
#define Q4TP2_GU_START start
#define Q4TP2_GU_CNT cnt
#endif
// Q6_K needs two extra K=16 MMA accumulator quads, four FP32 row scales and
// the 6-bit unpack per raw-order step; at the 80-register (3 CTA) cap ptxas
// spills, so Q6_K uses a 2-CTA bound (16 warps/SM, still 2x the 8 warps/SM of
// the raw q8_pf consumer it replaces, which is register-limited to one CTA:
// 181 registers with CUDA 13.5, 192 with CUDA 12.8).
template<int GTYPE>
struct tp2_gu_stile_min_ctas { static constexpr int value = (GTYPE == GGML_TYPE_Q6_K) ? 2 : 3; };

template<int GTYPE, int SSTRIDE = 36, bool DEBUG = false>
__global__ void __launch_bounds__(256, tp2_gu_stile_min_ctas<GTYPE>::value) k_tp2_moe_gu_silu_s8tc_stile(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ canon_out,
    size_t up_off,
    int raw_t1_epilogue,
    float* __restrict__ dbg_g,
    float* __restrict__ dbg_u,
    float* __restrict__ dbg_v
) {
    // Q8_0 and Q6_K use the raw-association MMA order (0-diff vs the raw
    // TP2 q8_pf/t1 consumers); the remaining types keep the sequential path.
    if constexpr (GTYPE == GGML_TYPE_Q8_0 || GTYPE == GGML_TYPE_Q6_K) {
        int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
        int gid = lane >> 2, gth = lane & 3;
        int wid_r  = wid & 1;
        int wid_gu = (wid >> 1) & 1;
        int wid_k  = wid >> 2; // selects one of two adjacent output blocks

        __shared__ int   s_tok[8];
        __shared__ int   s_total_work;
#if Q4TP2_GU_SHARED_EXPERT_METADATA
        __shared__ int   s_exp_id, s_start, s_cnt;
#endif
        __shared__ float s_g[2][8][SSTRIDE];
        __shared__ float s_u[2][8][SSTRIDE];

        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        // Publish the CTA-uniform trip count once.  Keeping it live in a
        // register across the raw-order MMA loop makes sm_80 ptxas spill loop
        // metadata; this read-only copy preserves the 80-register launch bound.
        if (tid == 0) s_total_work = n_active_ptr[0] * 8;
        __syncthreads();
        for (int work0 = blockIdx.x * 2; work0 < s_total_work; work0 += gridDim.x * 2) {
            int act_idx = work0 >> 3;
            int blk0 = work0 & 7; // even; work0+1 is in the same expert
#if Q4TP2_GU_SHARED_EXPERT_METADATA
            if (tid == 0) {
                int exp_id = active_exps[act_idx];
                s_exp_id = exp_id;
                s_start = exp_offsets[exp_id];
                s_cnt = exp_offsets[exp_id + 1] - s_start;
            }
            __syncthreads();
            if (s_cnt <= 0) {
                // Match the metadata barrier even when no chunk barrier runs.
                __syncthreads();
                continue;
            }
#else
            int exp_id = active_exps[act_idx];
            int start = exp_offsets[exp_id];
            int cnt = exp_offsets[exp_id + 1] - start;
            if (cnt <= 0) continue;
#endif

            int blk = blk0 + wid_k;
#if !Q4TP2_GU_SHARED_EXPERT_METADATA
            const uint8_t* base = exp_ptrs[exp_id] + (wid_gu ? up_off : 0);
#endif
            int st0 = (blk * 2 + wid_r) * 8;
            for (int chunk = 0; chunk < Q4TP2_GU_CNT; chunk += 8) {
                int m = min(8, Q4TP2_GU_CNT - chunk);
                if (tid < m) s_tok[tid] = sorted_tok[Q4TP2_GU_START + chunk + tid];
                __syncthreads();
#if Q4TP2_GU_SHARED_EXPERT_METADATA
                // End the base-pointer live range before the MMA barrier.
                const uint8_t* base = exp_ptrs[s_exp_id] + (wid_gu ? up_off : 0);
#endif

                int tok_g = (gid < m) ? s_tok[gid] : 0;
                int tok_0 = (t0 < m) ? s_tok[t0] : 0;
                int tok_1 = (t1 < m) ? s_tok[t1] : 0;
                const block_q8_1* xg = x_q8 + (size_t)tok_g * 64;
                const block_q8_1* x0 = x_q8 + (size_t)tok_0 * 64;
                const block_q8_1* x1 = x_q8 + (size_t)tok_1 * 64;

                float acc[4] = {};
                stile_gu_raw_order<GTYPE>(base, st0, m, lane, gid, gth, t0, t1,
                                          xg, x0, x1, acc);
                float (*dst_sm)[SSTRIDE] = wid_gu ? s_u[wid_k] : s_g[wid_k];
                int lr0 = wid_r * 16 + gid, lr1 = lr0 + 8;
                if (t0 < m) { dst_sm[t0][lr0] = acc[0]; dst_sm[t0][lr1] = acc[2]; }
                if (t1 < m) { dst_sm[t1][lr0] = acc[1]; dst_sm[t1][lr1] = acc[3]; }
                __syncthreads();

                #pragma unroll
                for (int rep = 0; rep < 2; ++rep) {
                    int ep = wid + rep * 8;
                    int sblk = ep & 1;
                    int t = ep >> 1;
                    if (t < m) {
                        float g = s_g[sblk][t][lane];
                        float u = s_u[sblk][t][lane];
                        int pos = Q4TP2_GU_START + chunk + t;
                        int tok = sorted_tok[pos];
                        int slot = sorted_slot[pos];
                        int out_blk = blk0 + sblk;
                        block_q8_1* dst = canon_out + ((size_t)tok * 8 + slot) * 8 + out_blk;
                        if constexpr (DEBUG) {
                            if (dbg_g != nullptr && dbg_u != nullptr && dbg_v != nullptr) {
                                size_t di = ((size_t)tok * 8 + slot) * 256 +
                                            (size_t)out_blk * 32 + lane;
                                dbg_g[di] = g;
                                dbg_u[di] = u;
                                float sg = raw_t1_epilogue ? silu_f32(g) : silu_bitexact_f32(g);
                                dbg_v[di] = __bfloat162float(__float2bfloat16(sg * u));
                            }
                        }
                        if (raw_t1_epilogue) stile_gu_silu_q8_epilogue_raw_t1(g, u, dst, lane);
                        else                 stile_gu_silu_q8_epilogue_exact(g, u, dst, lane);
                    }
                }
                __syncthreads();
            }
#if Q4TP2_GU_SHARED_EXPERT_METADATA
            // The chunk-loop condition reads s_cnt after the final chunk
            // barrier. Do not let thread 0 replace metadata for the next work
            // item until every warp has finished that read. The zero-count
            // path above executes the same extra barrier before continuing.
            __syncthreads();
#endif
        }
    } else {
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
                int pos = start + chunk + wid;
                int tok = sorted_tok[pos];
                int slot = sorted_slot[pos];
                block_q8_1* dst = canon_out + ((size_t)tok * 8 + slot) * 8 + blk;
                stile_gu_silu_q8_epilogue_exact(g, u, dst, lane);
            }
            __syncthreads();
        }
    }
    }
}

#undef Q4TP2_GU_CNT
#undef Q4TP2_GU_START
#undef Q4TP2_GU_SHARED_EXPERT_METADATA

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
            if constexpr (GTYPE == GGML_TYPE_Q8_0 || GTYPE == GGML_TYPE_Q6_K) {
                stile_dn_raw_order<GTYPE>(base, st0, m, lane, gid, gth, t0, t1,
                                          xg, x0, x1, acc);
            } else {
                #pragma unroll
                for (int kbx = 0; kbx < 2; ++kbx) {
                    stile_kbx_mma_1x8<GTYPE>(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, acc);
                }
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


// ---------------- TP2 raw MoE GU kernels writing canonical (tok,slot) directly ----------------
// Test-only instrumentation is compiled out unless DEBUG is explicitly true.
__device__ __forceinline__ void tp2_gu_debug_dump(
    float g, float u, size_t assign, int row, bool raw_t1,
    float* __restrict__ dbg_g, float* __restrict__ dbg_u, float* __restrict__ dbg_v
) {
    if (dbg_g == nullptr || dbg_u == nullptr || dbg_v == nullptr) return;
    const size_t di = assign * 256 + (size_t)row;
    dbg_g[di] = g;
    dbg_u[di] = u;
    const float sg = raw_t1 ? silu_f32(g) : silu_bitexact_f32(g);
    dbg_v[di] = __bfloat162float(__float2bfloat16(sg * u));
}

template<int GU_TYPE, bool DEBUG = false>
__global__ void __launch_bounds__(256) k_tp2_moe_gu_silu_q8_t1(
    const uint8_t* const* __restrict__ exp_ptrs, // [256] device/UVA pointers!
    const int* __restrict__ topk_ids,            // [8]
    const block_q8_1* __restrict__ x_q8,         // [64] (2048/32)
    block_q8_1* __restrict__ canon_out,          // canonical [B,8 slots,8 blocks]
    size_t gu_row_bytes, size_t up_off,
    float* __restrict__ dbg_g = nullptr,
    float* __restrict__ dbg_u = nullptr,
    float* __restrict__ dbg_v = nullptr
) {
    int k   = blockIdx.x;       // 0..7
    int blk = blockIdx.y;       // 0..15 (each blk = 32 output rows = 1 block_q8_1!)
    int wid = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int exp_id = topk_ids[k];
    const uint8_t* base = exp_ptrs[exp_id];

    int sub8 = lane & 7;
    int sb0  = lane >> 3;       // 0..3

    __shared__ block_q8_1 s_x[64];
    __shared__ float s_act[32];
    if (threadIdx.x < 64) s_x[threadIdx.x] = x_q8[threadIdx.x];
    __syncthreads();

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        int row = blk * 32 + r;
        const uint8_t* gp = base + (size_t)row * gu_row_bytes;
        const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, s_x, 64, ag);
            dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, s_x, 64, au);
        }
        float g = warp_reduce_sum(ag[0]);
        float u = warp_reduce_sum(au[0]);
        if (lane == 0) {
            s_act[r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            if constexpr (DEBUG) {
                // This kernel is B=1-only: canonical (tok=0, slot=k), so the
                // canonical assignment index is exactly k (not sorted position).
                tp2_gu_debug_dump(g, u, (size_t)k, blk * 32 + r, true,
                                  dbg_g, dbg_u, dbg_v);
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_act[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = canon_out + (size_t)k * 8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}


template<int GU_TYPE, bool DEBUG = false>
__global__ void __launch_bounds__(256) k_tp2_moe_gu_silu_q8_pf(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ canon_out,
    size_t gu_row_bytes, size_t up_off,
    float* __restrict__ dbg_g = nullptr,
    float* __restrict__ dbg_u = nullptr,
    float* __restrict__ dbg_v = nullptr
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    __shared__ block_q8_1 s_x[8][64]; // 18.4 KB
    __shared__ float s_act[8][32];    //  1.0 KB

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        for (int idx = threadIdx.x; idx < m * 64; idx += 256) {
            int t = idx >> 6;
            int b = idx & 63;
            int tok = sorted_tok[start + chunk + t];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) {
                    s_act[0][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                    if constexpr (DEBUG) {
                        int pos = start + chunk;
                        size_t assign = (size_t)sorted_tok[pos] * 8 + sorted_slot[pos];
                        tp2_gu_debug_dump(g, u, assign, blk * 32 + r, false,
                                          dbg_g, dbg_u, dbg_v);
                    }
                }
            } else if (m == 2) {
                float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) {
                        s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                        if constexpr (DEBUG) {
                            int pos = start + chunk + t;
                            size_t assign = (size_t)sorted_tok[pos] * 8 + sorted_slot[pos];
                            tp2_gu_debug_dump(g, u, assign, blk * 32 + r, false,
                                              dbg_g, dbg_u, dbg_v);
                        }
                    }
                }
            } else if (m <= 4) {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) {
                        s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                        if constexpr (DEBUG) {
                            int pos = start + chunk + t;
                            size_t assign = (size_t)sorted_tok[pos] * 8 + sorted_slot[pos];
                            tp2_gu_debug_dump(g, u, assign, blk * 32 + r, false,
                                              dbg_g, dbg_u, dbg_v);
                        }
                    }
                }
            } else if constexpr (GU_TYPE == GGML_TYPE_IQ3_S || GU_TYPE == GGML_TYPE_IQ2_XS) {
                // Keep only four gate/up accumulator pairs live during weight unpack.
                // Retain the eight-token shared tile and the K order for each token.
                #pragma unroll 1
                for (int first = 0; first < 8; first += 4) {
                    float ag[4] = {}, au[4] = {};
                    #pragma unroll
                    for (int kbx = sb0; kbx < 8; kbx += 4) {
                        dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, &s_x[first][0], 64, ag);
                        dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, &s_x[first][0], 64, au);
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                        if (lane == 0 && first + t < m) {
                            s_act[first + t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                            if constexpr (DEBUG) {
                                int pos = start + chunk + first + t;
                                size_t assign = (size_t)sorted_tok[pos] * 8 + sorted_slot[pos];
                                tp2_gu_debug_dump(g, u, assign, blk * 32 + r, false,
                                                  dbg_g, dbg_u, dbg_v);
                            }
                        }
                    }
                }
            } else if constexpr (GU_TYPE == GGML_TYPE_Q4_K) {
                // Two passes keep only eight accumulators live at a time (zero
                // spills on CUDA 13.5 sm_86/sm_89); weight loads are unchanged.
                float ag[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4)
                    dot256_sub8_typed<GU_TYPE, 8>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float g = warp_reduce_sum(ag[t]);
                    if (lane == 0 && t < m) s_act[t][r] = g;
                }
                float au[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4)
                    dot256_sub8_typed<GU_TYPE, 8>(up, kbx, sub8, &s_x[0][0], 64, au);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) {
                        float g = s_act[t][r];
                        s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                        if constexpr (DEBUG) {
                            int pos = start + chunk + t;
                            size_t assign = (size_t)sorted_tok[pos] * 8 + sorted_slot[pos];
                            tp2_gu_debug_dump(g, u, assign, blk * 32 + r, false,
                                              dbg_g, dbg_u, dbg_v);
                        }
                    }
                }
            } else {
                float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 8>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 8>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) {
                        s_act[t][r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                        if constexpr (DEBUG) {
                            int pos = start + chunk + t;
                            size_t assign = (size_t)sorted_tok[pos] * 8 + sorted_slot[pos];
                            tp2_gu_debug_dump(g, u, assign, blk * 32 + r, false,
                                              dbg_g, dbg_u, dbg_v);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            float v = s_act[wid][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            int pos = start + chunk + wid;
            int tok = sorted_tok[pos];
            int slot = sorted_slot[pos];
            block_q8_1* dst = canon_out + ((size_t)tok * 8 + slot) * 8 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
}


} // namespace q4iq
