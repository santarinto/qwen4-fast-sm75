// Turing sm_75 microbenchmark for the qwen4-fast-sm75 2-GPU study (TASK-002).
//
// Independent CUDA + inline PTX source, one warp per block for latency and
// per-warp issue measurements.  No production headers are included.  This file
// is for review only at TASK-002: do not build, run or commit it yet.
//
// Reference material consulted (refs/):
//   * refs/gpu-arch-microbenchmark/memory/memory_latency.cu and README.md
//     (clock/global/shared latency methodology and Turing reference ranges);
//   * code/csrc/kernels_iq_sm75.cuh and kernels_iq_w4.cuh for sm_75 inline
//     PTX operand forms of mma.sync and ldmatrix on this toolkit;
//   * refs/CuAssembler for later SASS inspection/alteration.
//
// Measurements and explicit units:
//   * cycles: per-warp cycles from inline PTX `mov.u64 %0, %%clock64`, taken
//     around one timed chain per kernel launch.  Outer loop is clock read ->
//     chain -> dependent checksum/consumer + branch-trap check -> __syncwarp
//     -> second clock read.  The trap check consumes the result before the
//     end clock; SASS must still be inspected (commands below) to confirm
//     CS2R SR_CLOCKLO positions and that the target op is not folded away.
//   * mma: `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (FP16 inputs,
//     FP32 accumulator) and `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`
//     (S8 inputs, S32 accumulator).  One PTX mma instruction per warp computes
//     M*N*K = 16*8*8 = 1024 or 8*8*16 = 1024 scalar MACs respectively.
//     Inputs are nonzero (FP16 half 1.0; S8 int8 1), accumulator values stay
//     exact/small, final values are read, warp-reduced and checked against the
//     expected sum = 1024 * ptx_ops_per_warp.  `dep1` is one dependent
//     accumulator tuple (serial chain); `indep8` is 8 independent accumulator
//     chains.  Throughput rows are per-warp on one SM; do NOT extrapolate a
//     single warp's issue rate to the whole GPU.
//   * ldmatrix: `ldmatrix.sync.aligned.m8n8.x4.shared.b16` with every one of
//     the 32 lanes supplying a valid 16-byte-aligned shared address.  Shared
//     rows are filled with 0x3C003C00 (all half 1.0), so every destination
//     register must read 0x3C003C00.  `dep` forms the next address from the
//     previous r0 via two dependent integer instructions (`and.b32` + `add.u32`,
//     reported in extra_dep_instructions=2) plus loop control; its chain time
//     is therefore NOT pure single-instruction latency.  `indep8` issues 8
//     independent ldmatrix instructions per loop iteration to fixed addresses.
//   * pointer chase: random single-cycle permutation seeded with fixed
//     kPermSeed, no pointer arithmetic inside the chase loop (each load returns
//     the next address directly).  shared uses 32-bit shared addresses and
//     4-byte elements; global uses 64-bit device pointers and 8-byte elements.
//     Levels: shared; L1-candidate `.ca` small buffers; L2-candidate `.cg`
//     within queried L2; DRAM-candidate `.cg` at 4x and 8x queried L2.
//     Warmup launches prime caches/TLB; timed chain reads distinct permutation
//     nodes, final index is checked in-kernel and on host.  Footprints in raw
//     rows are exact distinct nodes / 32-byte sectors / 128-byte lines touched
//     by the timed chain, computed on host from the same permutation.
//   * control: dependent `add.u32` chain with the same loop/clock structure
//     and chain lengths; baseline for loop/clock overhead (not an empty loop).
//   * raw: raw_*.tsv files, flushed after every cell; summary.tsv contains
//     p50/p95 (nearest-rank, 30 repeats by default) and OLS slope cycles/op
//     over chain lengths (intercept cycles).  Defaults: repeats=30, warmup=2.
//     In summary.tsv `warmup` is warmup launches for mma/ldmatrix/control and
//     warmup steps for pointer_chase (raw_pointer_chase.tsv names it
//     warmup_steps); `control_p50_cycles` matches chain_iters loop iterations
//     of control_iadd (for indep8 it is not 8x PTX ops).
//
// Future build with CUDA 12.8 (PREFLIGHT; do not run in TASK-002):
//   mkdir -p ~/exp/q4sm/2gpu-research/code/build-turing
//   ~/work/q4sm/q4sm-32/nvcc-wrap.sh -O3 -std=c++17 -arch=sm_75 \
//     ~/exp/q4sm/2gpu-research/code/tools/turing_sm75_microbench.cu \
//     -o ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench
// Optional CUDA 12.8 cubin for SASS/CuAssembler:
//   ~/work/q4sm/q4sm-32/nvcc-wrap.sh -O3 -std=c++17 -arch=sm_75 -cubin \
//     ~/exp/q4sm/2gpu-research/code/tools/turing_sm75_microbench.cu \
//     -o ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench.sm75.cubin
// Future run through gpu_run.sh (not now), one GPU:
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
//   ~/work/q4sm/gpu_run.sh start <run_id> \
//   numactl --cpunodebind=0 --preferred=0 \
//   ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench \
//   --out-dir /home/santarinto/exp/q4sm/2gpu-research/logs/exp-002
// SASS analysis commands (CUDA 12.8 tools):
//   ~/work/q4sm/toolchain12.8/cuda/bin/cuobjdump --dump-sass \
//     ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench > /tmp/sm75.sass
//   ~/work/q4sm/toolchain12.8/cuda/bin/cuobjdump --dump-ptx \
//     ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench > /tmp/sm75.ptx
//   ~/work/q4sm/toolchain12.8/cuda/bin/nvdisasm -c \
//     ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench.sm75.cubin > /tmp/sm75.nvdisasm
//   grep -nE 'HMMA|IMMA|LDSM|CS2R|SR_CLOCK|LDG|LDS|BRA|TRAP' /tmp/sm75.sass
// Check: loop bodies retain HMMA/IMMA/LDSM/LDG/LDS, clock CS2R reads sit before
// and after each chain, and dependent consumer/trap check precedes end clock.
// Optional CuAssembler disassembly (new persistent venv, CUDA 12.8 cubin only):
//   PATH=~/work/q4sm/toolchain12.8/cuda/bin:$PATH \
//   PYTHONPATH=~/exp/q4sm/2gpu-research/refs/CuAssembler \
//   ~/exp/q4sm/2gpu-research/tools/cuasm-venv/bin/python \
//   ~/exp/q4sm/2gpu-research/refs/CuAssembler/bin/cuasm.py \
//   ~/exp/q4sm/2gpu-research/code/build-turing/turing_sm75_microbench.sm75.cubin \
//   -o /tmp/sm75.cuasm

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kPermSeed = 0x75C0FFEEu;
constexpr int kDefaultRepeats = 30;
constexpr int kDefaultWarmup = 2;
constexpr int kChainsIndependent = 8;
constexpr uint32_t kLdConst = 0x3C003C00u;  // two FP16 1.0 values

inline void check_cuda(cudaError_t result, const char* what) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(result));
}
#define CUDA_CHECK(call) check_cuda((call), #call)

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    void* alloc(size_t n) {
        if (ptr != nullptr) throw std::runtime_error("DevBuf already allocated");
        bytes = n;
        CUDA_CHECK(cudaMalloc(&ptr, n));
        return ptr;
    }
};

__device__ __forceinline__ uint64_t read_clock64() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) :: "memory");
    return value;
}

__device__ __forceinline__ float warp_sum_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

__device__ __forceinline__ void trap_if(bool condition) {
    if (condition) asm volatile("trap;");
}

// ---------------------------------------------------------------------------
// Control loop: dependent IADD chain with the same loop/clock structure.
// ---------------------------------------------------------------------------
__global__ void control_iadd_kernel(uint32_t iters, uint64_t* out_cycles, uint64_t* out_result) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t x = lane;
    __syncwarp();
    const uint64_t t0 = read_clock64();
#pragma unroll 16
    for (uint32_t i = 0; i < iters; ++i) {
        asm volatile("add.u32 %0, %0, 1;" : "+r"(x));
    }
    // Materialize: warp sum depends on every lane's chain result.
    const uint32_t sum = warp_sum_u32(x);
    const uint32_t expected = 32u * iters + 496u;  // sum(lane 0..31)=496
    if (lane == 0) trap_if(sum != expected);
    if (lane == 0) out_result[0] = sum;
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

// ---------------------------------------------------------------------------
// MMA: m16n8k8 FP16->FP32 and m8n8k16 S8->S32.
// ---------------------------------------------------------------------------
template <int CHAINS>
__global__ void mma_f16_kernel(int iters, uint64_t* out_cycles, uint64_t* out_result) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t a0 = 0x3C003C00u;  // FP16 1.0 pairs
    const uint32_t a1 = 0x3C003C00u;
    const uint32_t b0 = 0x3C003C00u;
    float d[CHAINS][4];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
        d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.0f;
    __syncwarp();
    const uint64_t t0 = read_clock64();
    if constexpr (CHAINS == 1) {
#pragma unroll 16
        for (int i = 0; i < iters; ++i) {
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
                : "r"(a0), "r"(a1), "r"(b0));
        }
    } else {
#pragma unroll 1
        for (int i = 0; i < iters; ++i) {
#pragma unroll
            for (int c = 0; c < CHAINS; ++c) {
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                    : "+f"(d[c][0]), "+f"(d[c][1]), "+f"(d[c][2]), "+f"(d[c][3])
                    : "r"(a0), "r"(a1), "r"(b0));
            }
        }
    }
    float lane_sum = 0.0f;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
        lane_sum += (d[c][0] + d[c][1]) + (d[c][2] + d[c][3]);
    const float total = warp_sum_f32(lane_sum);
    const uint64_t expected = 1024ull * static_cast<uint64_t>(CHAINS) * static_cast<uint64_t>(iters);
    if (lane == 0) trap_if(total != static_cast<float>(expected));
    if (lane == 0) out_result[0] = static_cast<uint64_t>(total);
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

template <int CHAINS>
__global__ void mma_s8_kernel(int iters, uint64_t* out_cycles, uint64_t* out_result) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t a = 0x01010101u;  // four int8 1 values
    const uint32_t b = 0x01010101u;
    int32_t d[CHAINS][2];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) d[c][0] = d[c][1] = 0;
    __syncwarp();
    const uint64_t t0 = read_clock64();
    if constexpr (CHAINS == 1) {
#pragma unroll 16
        for (int i = 0; i < iters; ++i) {
            asm volatile(
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0, %1}, {%2}, {%3}, {%0, %1};"
                : "+r"(d[0][0]), "+r"(d[0][1])
                : "r"(a), "r"(b));
        }
    } else {
#pragma unroll 1
        for (int i = 0; i < iters; ++i) {
#pragma unroll
            for (int c = 0; c < CHAINS; ++c) {
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0, %1}, {%2}, {%3}, {%0, %1};"
                    : "+r"(d[c][0]), "+r"(d[c][1])
                    : "r"(a), "r"(b));
            }
        }
    }
    int32_t lane_sum = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) lane_sum += d[c][0] + d[c][1];
    const int32_t total = warp_sum_i32(lane_sum);
    const uint64_t expected = 1024ull * static_cast<uint64_t>(CHAINS) * static_cast<uint64_t>(iters);
    if (lane == 0) trap_if(total != static_cast<int32_t>(expected));
    if (lane == 0) out_result[0] = static_cast<uint64_t>(total);
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

// ---------------------------------------------------------------------------
// ldmatrix.sync.aligned.m8n8.x4.shared.b16: dependent vs independent loads.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                            uint32_t& r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__global__ void ldmatrix_dep_kernel(uint32_t iters, uint64_t* out_cycles,
                                    uint64_t* out_result) {
    __shared__ __align__(16) uint32_t smem[1024];
    const uint32_t lane = threadIdx.x & 31u;
    for (int i = lane; i < 1024; i += 32) smem[i] = kLdConst;
    __syncthreads();
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t base_lane = base + lane * 16u;  // 16-B aligned, all 32 lanes valid
    uint32_t addr = base_lane;
    uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    __syncwarp();
    const uint64_t t0 = read_clock64();
#pragma unroll 16
    for (uint32_t i = 0; i < iters; ++i) {
        ldmatrix_x4(r0, r1, r2, r3, addr);
        uint32_t mask;
        // Two extra dependent instructions per dependent ldmatrix step.
        asm volatile("and.b32 %0, %1, 16;" : "=r"(mask) : "r"(r0));
        asm volatile("add.u32 %0, %1, %2;" : "=r"(addr) : "r"(base_lane), "r"(mask));
    }
    const bool ok = (r0 == kLdConst) && (r1 == kLdConst) && (r2 == kLdConst) &&
                    (r3 == kLdConst) && (addr == base_lane);
    trap_if(__any_sync(0xffffffffu, !ok));
    if (lane == 0) out_result[0] = r0;
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

template <int LOADS>
__global__ void ldmatrix_indep_kernel(uint32_t iters, uint64_t* out_cycles,
                                      uint64_t* out_result) {
    __shared__ __align__(16) uint32_t smem[1024];
    const uint32_t lane = threadIdx.x & 31u;
    for (int i = lane; i < 1024; i += 32) smem[i] = kLdConst;
    __syncthreads();
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    uint32_t addr[LOADS];
    uint32_t r[LOADS][4];
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        addr[k] = base + (k * 32u + lane) * 16u;  // 8*512 B = 4 KiB, all 16-B aligned
        r[k][0] = r[k][1] = r[k][2] = r[k][3] = 0;
    }
    __syncwarp();
    const uint64_t t0 = read_clock64();
#pragma unroll 1
    for (uint32_t i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < LOADS; ++k)
            ldmatrix_x4(r[k][0], r[k][1], r[k][2], r[k][3], addr[k]);
    }
    bool ok = true;
#pragma unroll
    for (int k = 0; k < LOADS; ++k)
        ok = ok && (r[k][0] == kLdConst) && (r[k][1] == kLdConst) &&
             (r[k][2] == kLdConst) && (r[k][3] == kLdConst);
    trap_if(__any_sync(0xffffffffu, !ok));
    if (lane == 0) out_result[0] = r[0][0];
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

// ---------------------------------------------------------------------------
// Pointer chase: random cyclic permutation, fixed seed; no pointer arithmetic
// in the dependent loop (each loaded word is the next address).
// ---------------------------------------------------------------------------
template <bool USE_CA>
__global__ void chase_global_kernel(uint64_t base_addr, uint32_t steps,
                                    uint64_t expected_addr,
                                    uint64_t* out_cycles, uint64_t* out_result) {
    const uint32_t lane = threadIdx.x & 31u;
    uint64_t addr = base_addr;
    __syncwarp();
    const uint64_t t0 = read_clock64();
#pragma unroll 16
    for (uint32_t i = 0; i < steps; ++i) {
        uint64_t next;
        if (USE_CA)
            asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(next) : "l"(addr));
        else
            asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(next) : "l"(addr));
        addr = next;
    }
    // Consumer and control dependency on the last loaded address before clock read.
    trap_if(addr != expected_addr);
    const uint64_t observed = (addr - base_addr) >> 3;
    if (lane == 0) out_result[0] = observed;
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

__global__ void chase_shared_kernel(const uint32_t* next_idx, uint32_t elements,
                                    uint32_t steps, uint32_t expected_index,
                                    uint64_t* out_cycles, uint64_t* out_result) {
    extern __shared__ __align__(16) uint32_t smem[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    for (uint32_t i = lane; i < elements; i += 32u) {
        const uint32_t nxt = next_idx[i];
        smem[i] = base + nxt * 4u;  // next shared-space address
    }
    __syncthreads();
    uint32_t addr = base;  // node perm[0] = 0
    __syncwarp();
    const uint64_t t0 = read_clock64();
#pragma unroll 16
    for (uint32_t i = 0; i < steps; ++i) {
        uint32_t next;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(next) : "r"(addr));
        addr = next;
    }
    const uint32_t expected_addr = base + expected_index * 4u;
    trap_if(addr != expected_addr);
    if (lane == 0) out_result[0] = (addr - base) >> 2;
    __syncwarp();
    const uint64_t t1 = read_clock64();
    if (lane == 0) out_cycles[0] = t1 - t0;
}

// ---------------------------------------------------------------------------
// Host helpers: permutation, footprint, stats, output files.
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

std::vector<uint32_t> make_permutation(size_t n, uint32_t seed) {
    if (n < 2 || n > 0xFFFFFFFFull) throw std::runtime_error("unsupported permutation size");
    std::vector<uint32_t> perm(n);
    for (size_t i = 0; i < n; ++i) perm[i] = static_cast<uint32_t>(i);
    Rng rng(seed);
    // Shuffle indices [1, n-1], keeping perm[0] = 0 as the chain start.
    for (size_t i = n - 1; i > 1; --i) {
        const size_t j = 1 + static_cast<size_t>(rng.next() % i);
        std::swap(perm[i], perm[j]);
    }
    return perm;
}

struct Footprint {
    uint64_t nodes = 0;
    uint64_t sectors_32b = 0;
    uint64_t lines_128b = 0;
};

Footprint compute_footprint(const std::vector<uint32_t>& perm, size_t stride_bytes,
                            size_t buffer_bytes, size_t steps) {
    const size_t visited = std::min(steps, perm.size());
    const size_t sector_count = (buffer_bytes + 31u) / 32u;
    const size_t line_count = (buffer_bytes + 127u) / 128u;
    std::vector<uint8_t> sectors(sector_count, 0), lines(line_count, 0);
    for (size_t t = 0; t < visited; ++t) {
        const uint64_t offset = static_cast<uint64_t>(perm[t]) * stride_bytes;
        sectors[static_cast<size_t>(offset >> 5)] = 1;
        lines[static_cast<size_t>(offset >> 7)] = 1;
    }
    Footprint fp;
    fp.nodes = visited;
    for (uint8_t v : sectors) fp.sectors_32b += v != 0;
    for (uint8_t v : lines) fp.lines_128b += v != 0;
    return fp;
}

double percentile(std::vector<uint64_t> values, double p) {
    if (values.empty()) throw std::runtime_error("percentile on empty set");
    std::sort(values.begin(), values.end());
    const size_t idx =
        static_cast<size_t>(std::max(1.0, std::ceil(values.size() * p / 100.0)) - 1.0);
    return static_cast<double>(values[std::min(idx, values.size() - 1)]);
}

struct Slope {
    double cycles_per_op = 0.0;
    double intercept = 0.0;
};

Slope ols_slope(const std::vector<std::pair<double, double>>& xy) {
    if (xy.size() < 2) return {};
    const double n = static_cast<double>(xy.size());
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const auto& p : xy) {
        sx += p.first; sy += p.second; sxx += p.first * p.first; sxy += p.first * p.second;
    }
    const double denom = n * sxx - sx * sx;
    if (std::abs(denom) < 1e-18) return {};
    Slope s;
    s.cycles_per_op = (n * sxy - sx * sy) / denom;
    s.intercept = (sy - s.cycles_per_op * sx) / n;
    return s;
}

struct Outputs {
    std::ofstream raw_mma, raw_ld, raw_chase, raw_ctrl, summary;
    explicit Outputs(const std::string& dir) {
        std::filesystem::create_directories(dir);
        auto open = [&](const char* name, std::ofstream& f) {
            f.open(std::filesystem::path(dir) / name);
            if (!f) throw std::runtime_error(std::string("cannot open output ") + name);
        };
        open("raw_mma.tsv", raw_mma);
        open("raw_ldmatrix.tsv", raw_ld);
        open("raw_pointer_chase.tsv", raw_chase);
        open("raw_control.tsv", raw_ctrl);
        open("summary.tsv", summary);
        raw_mma << "op\tvariant\tchain_iters\tptx_ops_per_warp\tscalar_macs_per_warp\trepeat\tcycles\tresult_sum\texpected_sum\tverify_ok\n";
        raw_ld << "variant\tchain_iters\tptx_ops_per_iter\tptx_ops_per_warp\textra_dep_instructions\trepeat\tcycles\tresult_value\texpected_value\tverify_ok\n";
        raw_chase << "level\tcache_op\tvolume_name\tbuffer_bytes\tstride_bytes\telements\tseed\twarmup_steps\tchain_steps\trepeat\tcycles\tfootprint_nodes\tfootprint_sectors_32b\tfootprint_lines_128b\texpected_final_index\tobserved_final_index\tverify_ok\n";
        raw_ctrl << "chain_iters\trepeat\tcycles\tchecksum\texpected_checksum\tverify_ok\n";
        summary << "category\tseries\tvariant\tvolume_name\tvolume_bytes\tcache_op\tstride_bytes\telements\tchain_length\tops_per_iter\tops_total_warp\tscalar_macs_total\textra_inst_per_step\twarmup\tseed\trepeats\tp50_cycles\tp95_cycles\tseries_slope_cycles_per_op\tseries_intercept_cycles\tcontrol_p50_cycles\tfootprint_nodes\tfootprint_sectors_32b\tfootprint_lines_128b\texpected_result\tobserved_result\tverify_ok\tnotes\n";
        raw_mma.flush(); raw_ld.flush(); raw_chase.flush(); raw_ctrl.flush(); summary.flush();
    }
    void flush_all() {
        raw_mma.flush(); raw_ld.flush(); raw_chase.flush(); raw_ctrl.flush(); summary.flush();
    }
};

struct SummaryRow {
    std::string category, series, variant, volume_name, cache_op, notes;
    size_t volume_bytes = 0, stride_bytes = 0, elements = 0;
    uint32_t chain_length = 0, ops_per_iter = 0, ops_total_warp = 0;
    uint64_t scalar_macs_total = 0;
    uint32_t extra_inst_per_step = 0, warmup = 0, seed = 0, repeats = 0;
    double p50 = 0.0, p95 = 0.0, slope = 0.0, intercept = 0.0, control_p50 = 0.0;
    uint64_t footprint_nodes = 0, footprint_sectors = 0, footprint_lines = 0;
    uint64_t expected_result = 0, observed_result = 0;
    int verify_ok = 1;
};

void write_summary_row(std::ofstream& out, const SummaryRow& r) {
    out << r.category << '\t' << r.series << '\t' << r.variant << '\t' << r.volume_name << '\t'
        << r.volume_bytes << '\t' << r.cache_op << '\t' << r.stride_bytes << '\t' << r.elements
        << '\t' << r.chain_length << '\t' << r.ops_per_iter << '\t' << r.ops_total_warp << '\t'
        << r.scalar_macs_total << '\t' << r.extra_inst_per_step << '\t' << r.warmup << '\t'
        << r.seed << '\t' << r.repeats << '\t' << std::fixed << std::setprecision(3) << r.p50
        << '\t' << r.p95 << '\t' << r.slope << '\t' << r.intercept << '\t' << r.control_p50
        << '\t' << r.footprint_nodes << '\t' << r.footprint_sectors << '\t'
        << r.footprint_lines << '\t' << r.expected_result << '\t' << r.observed_result << '\t'
        << r.verify_ok << '\t' << r.notes << '\n';
}

double control_lookup(const std::map<uint32_t, double>& map, uint32_t chain) {
    const auto it = map.find(chain);
    return it == map.end() ? 0.0 : it->second;
}

struct Options {
    std::string out_dir;
    int repeats = kDefaultRepeats;
    int warmup = kDefaultWarmup;
};

void usage(FILE* f) {
    std::fprintf(f,
        "usage: turing_sm75_microbench --out-dir DIR [--repeats 30] [--warmup 2]\n"
        "runs control, mma (f16 f32 / s8 s32 dep+indep8), ldmatrix (dep+indep8),\n"
        "and pointer chase (shared/l1_ca/l2_cg/dram_cg, two volumes each).\n");
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { usage(stdout); std::exit(0); }
        else if (arg == "--out-dir") opt.out_dir = need("--out-dir");
        else if (arg == "--repeats") opt.repeats = std::stoi(need("--repeats"));
        else if (arg == "--warmup") opt.warmup = std::stoi(need("--warmup"));
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (opt.out_dir.empty()) throw std::runtime_error("--out-dir is required");
    if (opt.repeats < 30) throw std::runtime_error("--repeats must be >= 30");
    if (opt.warmup < 1) throw std::runtime_error("--warmup must be >= 1");
    return opt;
}

struct ChaseConfig {
    std::string level, cache_op, volume_name;
    size_t buffer_bytes = 0, stride_bytes = 0, warmup_steps = 0;
    uint32_t elements = 0;
    std::vector<uint32_t> steps;
    bool is_shared = false;
};

std::vector<ChaseConfig> make_chase_configs(size_t l2_bytes) {
    if (l2_bytes == 0) throw std::runtime_error("invalid l2CacheSize");
    std::vector<ChaseConfig> cfgs;
    auto add = [&](const std::string& level, const std::string& cache_op,
                   const std::string& name, size_t bytes, size_t stride,
                   std::vector<uint32_t> steps, size_t warmup_steps, bool shared) {
        ChaseConfig c;
        c.level = level; c.cache_op = cache_op; c.volume_name = name;
        c.buffer_bytes = bytes; c.stride_bytes = stride;
        c.elements = static_cast<uint32_t>(bytes / stride);
        c.steps = std::move(steps); c.warmup_steps = warmup_steps;
        c.is_shared = shared;
        if (c.elements < 2 || c.buffer_bytes != static_cast<size_t>(c.elements) * stride)
            throw std::runtime_error("bad chase volume: " + name);
        cfgs.push_back(std::move(c));
    };
    // shared: 4-byte shared-space addresses; 8 KiB and 32 KiB fit 48 KiB default dynamic limit.
    add("shared", "shared", "shared_8KiB", 8192, 4, {4096, 16384}, 2048, true);
    add("shared", "shared", "shared_32KiB", 32768, 4, {4096, 16384}, 8192, true);
    // L1-candidate .ca: small buffers well inside the SM L1 data cache.
    add("l1_ca", "ca", "l1_16KiB", 16384, 8, {16384, 65536}, 2048, false);
    add("l1_ca", "ca", "l1_32KiB", 32768, 8, {16384, 65536}, 4096, false);
    // L2-candidate .cg: two volumes within queried L2.
    for (int part : {4, 2}) {
        size_t bytes = (l2_bytes / part) & ~size_t(7);
        if (bytes < 8192) bytes = 8192;
        const std::string name = std::string("l2_") + (part == 4 ? "quarter_" : "half_") +
                                 std::to_string(bytes);
        add("l2_cg", "cg", name, bytes, 8, {65536, 262144},
            static_cast<size_t>(bytes / 8), false);
    }
    // DRAM-candidate .cg: 4x and 8x queried L2; chain footprints exceed L2
    // (reported exactly in raw_pointer_chase.tsv / summary.tsv).
    {
        const size_t bytes4 = (4 * l2_bytes) & ~size_t(7);
        const size_t elems4 = bytes4 / 8;
        add("dram_cg", "cg", "dram_4xL2_" + std::to_string(bytes4), bytes4, 8,
            {static_cast<uint32_t>(std::max<size_t>(4096, elems4 / 8)),
             static_cast<uint32_t>(std::max<size_t>(8192, elems4 / 4))},
            std::min<size_t>(elems4, 4096), false);
        const size_t bytes8 = (8 * l2_bytes) & ~size_t(7);
        const size_t elems8 = bytes8 / 8;
        add("dram_cg", "cg", "dram_8xL2_" + std::to_string(bytes8), bytes8, 8,
            {static_cast<uint32_t>(std::max<size_t>(4096, elems8 / 16)),
             static_cast<uint32_t>(std::max<size_t>(8192, elems8 / 8))},
            std::min<size_t>(elems8, 4096), false);
    }
    return cfgs;
}

std::map<uint32_t, double> run_control(Outputs& out, int repeats, int warmup,
                                       const std::vector<uint32_t>& lengths) {
    std::map<uint32_t, double> control_p50;
    DevBuf cycles_dev, result_dev;
    cycles_dev.alloc(sizeof(uint64_t) * static_cast<size_t>(warmup + repeats));
    result_dev.alloc(sizeof(uint64_t));
    std::vector<SummaryRow> rows;
    for (uint32_t iters : lengths) {
        uint64_t* cycles = static_cast<uint64_t*>(cycles_dev.ptr);
        uint64_t* result = static_cast<uint64_t*>(result_dev.ptr);
        for (int w = 0; w < warmup; ++w)
            control_iadd_kernel<<<1, 32>>>(iters, cycles + w, result);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int r = 0; r < repeats; ++r)
            control_iadd_kernel<<<1, 32>>>(iters, cycles + warmup + r, result);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint64_t> host_cycles(static_cast<size_t>(repeats));
        uint64_t host_result = 0;
        CUDA_CHECK(cudaMemcpy(host_cycles.data(), cycles + warmup,
                              sizeof(uint64_t) * host_cycles.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&host_result, result, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        const uint64_t expected = 32ull * iters + 496ull;
        if (host_result != expected) throw std::runtime_error("control checksum mismatch");
        for (int r = 0; r < repeats; ++r)
            out.raw_ctrl << iters << '\t' << r << '\t' << host_cycles[r] << '\t'
                          << host_result << '\t' << expected << "\t1\n";
        out.raw_ctrl.flush();
        const double p50 = percentile(host_cycles, 50.0);
        const double p95 = percentile(host_cycles, 95.0);
        control_p50[iters] = p50;
        SummaryRow row;
        row.category = "control"; row.series = "control_iadd"; row.variant = "dep";
        row.cache_op = "reg"; row.chain_length = iters; row.ops_per_iter = 1;
        row.ops_total_warp = iters; row.scalar_macs_total = 0;
        row.warmup = static_cast<uint32_t>(warmup); row.repeats = static_cast<uint32_t>(repeats);
        row.p50 = p50; row.p95 = p95; row.expected_result = expected;
        row.observed_result = host_result; row.verify_ok = 1;
        row.notes = "dependent IADD chain + loop/clock control; not empty loop";
        rows.push_back(row);
    }
    std::vector<std::pair<double, double>> xy;
    for (auto& r : rows) xy.push_back({static_cast<double>(r.chain_length), r.p50});
    const Slope slope = ols_slope(xy);
    for (auto& r : rows) {
        r.slope = slope.cycles_per_op; r.intercept = slope.intercept;
        r.control_p50 = r.p50;
        write_summary_row(out.summary, r);
    }
    out.summary.flush();
    return control_p50;
}

void run_mma(Outputs& out, int repeats, int warmup,
             const std::map<uint32_t, double>& control_p50) {
    const std::vector<int> chain_iters{64, 256, 1024};
    DevBuf cycles_dev, result_dev;
    cycles_dev.alloc(sizeof(uint64_t) * static_cast<size_t>(warmup + repeats));
    result_dev.alloc(sizeof(uint64_t));
    uint64_t* cycles = static_cast<uint64_t*>(cycles_dev.ptr);
    uint64_t* result = static_cast<uint64_t*>(result_dev.ptr);

    auto run_one = [&](const std::string& op, const std::string& variant, int chains,
                       int iters) {
        for (int w = 0; w < warmup; ++w) {
            if (op == "m16n8k8_f16_f32") {
                if (chains == 1) mma_f16_kernel<1><<<1, 32>>>(iters, cycles + w, result);
                else mma_f16_kernel<kChainsIndependent><<<1, 32>>>(iters, cycles + w, result);
            } else {
                if (chains == 1) mma_s8_kernel<1><<<1, 32>>>(iters, cycles + w, result);
                else mma_s8_kernel<kChainsIndependent><<<1, 32>>>(iters, cycles + w, result);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int r = 0; r < repeats; ++r) {
            if (op == "m16n8k8_f16_f32") {
                if (chains == 1) mma_f16_kernel<1><<<1, 32>>>(iters, cycles + warmup + r, result);
                else mma_f16_kernel<kChainsIndependent><<<1, 32>>>(iters, cycles + warmup + r, result);
            } else {
                if (chains == 1) mma_s8_kernel<1><<<1, 32>>>(iters, cycles + warmup + r, result);
                else mma_s8_kernel<kChainsIndependent><<<1, 32>>>(iters, cycles + warmup + r, result);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint64_t> host_cycles(static_cast<size_t>(repeats));
        uint64_t host_result = 0;
        CUDA_CHECK(cudaMemcpy(host_cycles.data(), cycles + warmup,
                              sizeof(uint64_t) * host_cycles.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&host_result, result, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        const uint64_t ops_warp = static_cast<uint64_t>(chains) * iters;
        const uint64_t scalar_macs = 1024ull * ops_warp;
        if (host_result != scalar_macs) throw std::runtime_error(op + ": sum mismatch");
        for (int r = 0; r < repeats; ++r) {
            out.raw_mma << op << '\t' << variant << '\t' << iters << '\t' << ops_warp << '\t'
                        << scalar_macs << '\t' << r << '\t' << host_cycles[r] << '\t'
                        << host_result << '\t' << scalar_macs << "\t1\n";
        }
        out.raw_mma.flush();
        return std::make_tuple(percentile(host_cycles, 50.0), percentile(host_cycles, 95.0),
                               host_result, ops_warp, scalar_macs);
    };

    for (const std::string op : {"m16n8k8_f16_f32", "m8n8k16_s8_s32"}) {
        for (const auto& var : std::vector<std::pair<std::string, int>>{{"dep1", 1},
                                                                        {"indep8", kChainsIndependent}}) {
            std::vector<SummaryRow> rows;
            std::vector<std::pair<double, double>> xy;
            for (int iters : chain_iters) {
                double p50, p95;
                uint64_t result_val, ops_warp, scalar_macs;
                std::tie(p50, p95, result_val, ops_warp, scalar_macs) =
                    run_one(op, var.first, var.second, iters);
                SummaryRow row;
                row.category = "mma"; row.series = op; row.variant = var.first;
                row.volume_name = "na"; row.cache_op = "reg";
                row.chain_length = static_cast<uint32_t>(iters);
                row.ops_per_iter = static_cast<uint32_t>(var.second);
                row.ops_total_warp = static_cast<uint32_t>(ops_warp);
                row.scalar_macs_total = scalar_macs;
                row.warmup = static_cast<uint32_t>(warmup);
                row.repeats = static_cast<uint32_t>(repeats);
                row.p50 = p50; row.p95 = p95;
                row.control_p50 = control_lookup(control_p50, static_cast<uint32_t>(iters));
                row.expected_result = scalar_macs; row.observed_result = result_val;
                row.verify_ok = 1;
                row.notes = (std::string("1 warp/1 SM; 1 PTX mma/warp=1024 scalar MACs; ") +
                             (op.find("f16") != std::string::npos
                                  ? "FP16->FP32 acc, expected 8*iters/out; "
                                  : "S8->S32 acc, expected 16*iters/out; ") +
                             (var.first == "dep1"
                                  ? "dependent accumulator chain includes loop branch"
                                  : "8 independent accumulator chains; per-warp issue only"));
                rows.push_back(row);
                xy.push_back({static_cast<double>(ops_warp), p50});
            }
            const Slope slope = ols_slope(xy);
            for (auto& r : rows) {
                r.slope = slope.cycles_per_op; r.intercept = slope.intercept;
                write_summary_row(out.summary, r);
            }
            out.summary.flush();
        }
    }
}

void run_ldmatrix(Outputs& out, int repeats, int warmup,
                  const std::map<uint32_t, double>& control_p50) {
    const std::vector<int> chain_iters{64, 256, 1024};
    DevBuf cycles_dev, result_dev;
    cycles_dev.alloc(sizeof(uint64_t) * static_cast<size_t>(warmup + repeats));
    result_dev.alloc(sizeof(uint64_t));
    uint64_t* cycles = static_cast<uint64_t*>(cycles_dev.ptr);
    uint64_t* result = static_cast<uint64_t*>(result_dev.ptr);

    for (const auto& var : std::vector<std::pair<std::string, int>>{{"dep", 1},
                                                                    {"indep8", kChainsIndependent}}) {
        std::vector<SummaryRow> rows;
        std::vector<std::pair<double, double>> xy;
        for (int iters : chain_iters) {
            for (int w = 0; w < warmup; ++w) {
                if (var.second == 1) ldmatrix_dep_kernel<<<1, 32>>>(iters, cycles + w, result);
                else ldmatrix_indep_kernel<kChainsIndependent><<<1, 32>>>(iters, cycles + w, result);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int r = 0; r < repeats; ++r) {
                if (var.second == 1) ldmatrix_dep_kernel<<<1, 32>>>(iters, cycles + warmup + r, result);
                else ldmatrix_indep_kernel<kChainsIndependent><<<1, 32>>>(iters, cycles + warmup + r, result);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint64_t> host_cycles(static_cast<size_t>(repeats));
            uint64_t host_result = 0;
            CUDA_CHECK(cudaMemcpy(host_cycles.data(), cycles + warmup,
                                  sizeof(uint64_t) * host_cycles.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&host_result, result, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (host_result != kLdConst) throw std::runtime_error("ldmatrix result mismatch");
            const uint32_t ops_iter = static_cast<uint32_t>(var.second);
            const uint32_t ops_warp = ops_iter * static_cast<uint32_t>(iters);
            const uint32_t extra = var.second == 1 ? 2u : 0u;
            for (int r = 0; r < repeats; ++r) {
                out.raw_ld << var.first << '\t' << iters << '\t' << ops_iter << '\t'
                           << ops_warp << '\t' << extra << '\t' << r << '\t'
                           << host_cycles[r] << '\t' << host_result << '\t' << kLdConst
                           << "\t1\n";
            }
            out.raw_ld.flush();
            const double p50 = percentile(host_cycles, 50.0);
            const double p95 = percentile(host_cycles, 95.0);
            SummaryRow row;
            row.category = "ldmatrix"; row.series = "ldmatrix.m8n8.x4.b16";
            row.variant = var.first; row.volume_name = "shared_4KiB_1024words";
            row.volume_bytes = 4096; row.cache_op = "shared"; row.stride_bytes = 16;
            row.elements = 256; row.chain_length = static_cast<uint32_t>(iters);
            row.ops_per_iter = ops_iter; row.ops_total_warp = ops_warp;
            row.extra_inst_per_step = extra;
            row.warmup = static_cast<uint32_t>(warmup);
            row.repeats = static_cast<uint32_t>(repeats);
            row.p50 = p50; row.p95 = p95;
            row.control_p50 = control_lookup(control_p50, static_cast<uint32_t>(iters));
            row.expected_result = kLdConst; row.observed_result = host_result; row.verify_ok = 1;
            row.notes = (var.second == 1
                             ? "dependent chain: ldmatrix + 2 int addr ops (and/add) + loop; NOT pure single-op latency"
                             : "8 independent fixed-address ldmatrix per iter; all 32 lane addrs 16B-aligned valid");
            rows.push_back(row);
            xy.push_back({static_cast<double>(ops_warp), p50});
        }
        const Slope slope = ols_slope(xy);
        for (auto& r : rows) {
            r.slope = slope.cycles_per_op; r.intercept = slope.intercept;
            write_summary_row(out.summary, r);
        }
        out.summary.flush();
    }
}

void run_pointer_chase(Outputs& out, int repeats, int warmup,
                       const std::map<uint32_t, double>& control_p50,
                       const std::vector<ChaseConfig>& cfgs) {
    DevBuf cycles_dev, result_dev;
    cycles_dev.alloc(sizeof(uint64_t) * static_cast<size_t>(warmup + repeats));
    result_dev.alloc(sizeof(uint64_t));
    uint64_t* cycles = static_cast<uint64_t*>(cycles_dev.ptr);
    uint64_t* result = static_cast<uint64_t*>(result_dev.ptr);

    for (const ChaseConfig& cfg : cfgs) {
        const std::vector<uint32_t> perm = make_permutation(cfg.elements, kPermSeed);
        std::vector<uint32_t> next_idx(cfg.elements);
        for (size_t pos = 0; pos < cfg.elements; ++pos) {
            const uint32_t node = perm[pos];
            const uint32_t nxt = perm[(pos + 1) % cfg.elements];
            next_idx[node] = nxt;
        }
        DevBuf global_ptrs, shared_idx;
        uint64_t global_base = 0;
        if (!cfg.is_shared) {
            global_ptrs.alloc(cfg.buffer_bytes);
            global_base = reinterpret_cast<uint64_t>(global_ptrs.ptr);
            std::vector<uint64_t> host_ptrs(cfg.elements);
            for (size_t pos = 0; pos < cfg.elements; ++pos) {
                const uint32_t node = perm[pos];
                const uint32_t nxt = perm[(pos + 1) % cfg.elements];
                host_ptrs[node] = global_base + static_cast<uint64_t>(nxt) * 8ull;
            }
            CUDA_CHECK(cudaMemcpy(global_ptrs.ptr, host_ptrs.data(), cfg.buffer_bytes,
                                  cudaMemcpyHostToDevice));
        } else {
            shared_idx.alloc(cfg.buffer_bytes);
            CUDA_CHECK(cudaMemcpy(shared_idx.ptr, next_idx.data(), cfg.buffer_bytes,
                                  cudaMemcpyHostToDevice));
        }

        auto launch_one = [&](uint32_t steps, uint64_t* slot) {
            const uint32_t expected_index = perm[steps % cfg.elements];
            if (cfg.is_shared) {
                chase_shared_kernel<<<1, 32, static_cast<unsigned>(cfg.buffer_bytes)>>>(
                    static_cast<const uint32_t*>(shared_idx.ptr), cfg.elements, steps,
                    expected_index, slot, result);
            } else {
                const uint64_t expected_addr =
                    global_base + static_cast<uint64_t>(expected_index) * 8ull;
                if (cfg.cache_op == "ca")
                    chase_global_kernel<true><<<1, 32>>>(global_base, steps, expected_addr,
                                                         slot, result);
                else
                    chase_global_kernel<false><<<1, 32>>>(global_base, steps, expected_addr,
                                                          slot, result);
            }
        };

        std::vector<SummaryRow> rows;
        std::vector<std::pair<double, double>> xy;
        for (uint32_t steps : cfg.steps) {
            for (int w = 0; w < warmup; ++w)
                launch_one(static_cast<uint32_t>(cfg.warmup_steps), cycles + w);
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int r = 0; r < repeats; ++r)
                launch_one(steps, cycles + warmup + r);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint64_t> host_cycles(static_cast<size_t>(repeats));
            uint64_t host_result = 0;
            CUDA_CHECK(cudaMemcpy(host_cycles.data(), cycles + warmup,
                                  sizeof(uint64_t) * host_cycles.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&host_result, result, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            const uint32_t expected_index = perm[steps % cfg.elements];
            if (host_result != expected_index)
                throw std::runtime_error("pointer chase final index mismatch");
            const Footprint fp = compute_footprint(perm, cfg.stride_bytes, cfg.buffer_bytes, steps);
            for (int r = 0; r < repeats; ++r) {
                out.raw_chase << cfg.level << '\t' << cfg.cache_op << '\t' << cfg.volume_name
                              << '\t' << cfg.buffer_bytes << '\t' << cfg.stride_bytes << '\t'
                              << cfg.elements << '\t' << kPermSeed << '\t' << cfg.warmup_steps
                              << '\t' << steps << '\t' << r << '\t' << host_cycles[r] << '\t'
                              << fp.nodes << '\t' << fp.sectors_32b << '\t' << fp.lines_128b
                              << '\t' << expected_index << '\t' << host_result << "\t1\n";
            }
            out.raw_chase.flush();
            const double p50 = percentile(host_cycles, 50.0);
            const double p95 = percentile(host_cycles, 95.0);
            SummaryRow row;
            row.category = "pointer_chase"; row.series = cfg.level; row.variant = cfg.volume_name;
            row.volume_name = cfg.volume_name; row.volume_bytes = cfg.buffer_bytes;
            row.cache_op = cfg.cache_op; row.stride_bytes = cfg.stride_bytes;
            row.elements = cfg.elements; row.chain_length = steps;
            row.ops_per_iter = 1; row.ops_total_warp = steps;
            row.warmup = static_cast<uint32_t>(cfg.warmup_steps); row.seed = kPermSeed;
            row.repeats = static_cast<uint32_t>(repeats);
            row.p50 = p50; row.p95 = p95;
            row.control_p50 = control_lookup(control_p50, steps);
            row.footprint_nodes = fp.nodes;
            row.footprint_sectors = fp.sectors_32b;
            row.footprint_lines = fp.lines_128b;
            row.expected_result = expected_index; row.observed_result = host_result;
            row.verify_ok = 1;
            row.notes = (cfg.is_shared
                             ? std::string("shared pointer chase; 4B elements; dependent ld.shared.u32 chain; includes loop branch")
                             : std::string("global pointer chase; 8B elements; dependent ld.global.") +
                                   cfg.cache_op + ".u64 chain; no address arithmetic in loop; includes loop branch");
            rows.push_back(row);
            xy.push_back({static_cast<double>(steps), p50});
        }
        const Slope slope = ols_slope(xy);
        for (auto& r : rows) {
            r.slope = slope.cycles_per_op; r.intercept = slope.intercept;
            write_summary_row(out.summary, r);
        }
        out.summary.flush();
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        if (count < 1) throw std::runtime_error("no CUDA device visible");
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        if (prop.major != 7 || prop.minor != 5) {
            throw std::runtime_error("expected sm_75 device, got compute capability " +
                                     std::to_string(prop.major) + "." + std::to_string(prop.minor));
        }
        std::printf("device=0 name=%s sm=%d.%d l2_cache_bytes=%d multiprocessors=%d\n",
                    prop.name, prop.major, prop.minor, prop.l2CacheSize, prop.multiProcessorCount);
        const auto chase_cfgs = make_chase_configs(static_cast<size_t>(prop.l2CacheSize));

        // Union of control chain lengths: mma/ldmatrix iters + pointer chase steps.
        std::vector<uint32_t> control_lengths{64, 256, 1024};
        for (const auto& cfg : chase_cfgs)
            for (uint32_t s : cfg.steps) control_lengths.push_back(s);
        std::sort(control_lengths.begin(), control_lengths.end());
        control_lengths.erase(std::unique(control_lengths.begin(), control_lengths.end()),
                              control_lengths.end());

        Outputs out(opt.out_dir);
        const auto control_p50 = run_control(out, opt.repeats, opt.warmup, control_lengths);
        run_mma(out, opt.repeats, opt.warmup, control_p50);
        run_ldmatrix(out, opt.repeats, opt.warmup, control_p50);
        run_pointer_chase(out, opt.repeats, opt.warmup, control_p50, chase_cfgs);
        out.flush_all();
        std::printf("done: out_dir=%s repeats=%d warmup=%d\n",
                    opt.out_dir.c_str(), opt.repeats, opt.warmup);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
