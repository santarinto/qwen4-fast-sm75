// Two-GPU PCIe-host copy microbenchmark for the qwen4-fast-sm75 2-GPU study.
//
// Scope (Phase 0, TASK-001 step 4):
//   * single: H2D and D2H separately on GPU 0 and GPU 1, with pinned host staging
//     on --buffer-node (0 or 1). Run once per buffer node to cover local and remote
//     NUMA staging for both cards.
//   * dual: both GPUs copying simultaneously (H2D or D2H).  --buffer-node 0|1
//     keeps both pinned buffers on one node for comparison; --buffer-node 2 is
//     the local-pair marker (pinned g first-touched on GPU g's actual NUMA node;
//     sentinel 2 is never passed to a kernel/NUMA syscall).  Worker thread g is
//     bound to CPUs of GPU g's NUMA node in both dual variants.  Destinations
//     are poisoned before the timed pass, GPU-distinct source templates are
//     used, and actual results are verified after the joint pass without
//     rewriting them (H2D readback only; D2H reads the written pinned buffer).
//     CPU workers are released together; raw records contain common wall window
//     plus per-GPU timings and actual buffer_node0/buffer_node1.
//   * overlap: per GPU and direction, copy-only, compute-only and copy+compute
//     concurrent on independent nonblocking CUDA streams.  Device work is on
//     disjoint buffers; copy and compute results are verified before rows are
//     emitted.
//
// The program expects exactly two CUDA devices (CUDA_VISIBLE_DEVICES=0,1 and
// CUDA_DEVICE_ORDER=PCI_BUS_ID).  Pinned staging uses a guarded POSIX mmap;
// single/overlap first-touch under the external process NUMA policy; dual
// first-touch uses a temporary MPOL_PREFERRED policy per target node and
// restores the previous policy immediately.  Placement is verified through
// /proc/self/maps + /proc/self/numa_maps (including merged/expanded VMA
// diagnostics), then registered with cudaHostRegister.
// Use for single/overlap:
//   numactl --cpunodebind=N --preferred=N ... --mode ... --buffer-node N
// (not --membind, per the 2-GPU stand rules).  For dual:
//   --buffer-node 0|1 (same node) or 2 (local pair, actual N0,N1 from GPUs).
// If node 1 has no free pages, the authorized clean-cache drop may be needed
// before GPU1 pinned staging.
//
// Units and raw formats (TSV on stdout, one header line, rows flushed after
// each verified cell):
//   * size_bytes: bytes; all *_us columns: wall-clock microseconds measured with
//     std::chrono::steady_clock around launch + stream synchronization;
//   * all *_gbps columns: decimal GB/s, 1 GB/s = 1e9 bytes/s.
//   * single columns:
//     scenario operation gpu size_bytes buffer_node gpu_numa_node local_numa
//     sample wall_us gbps verify_ok
//     gbps = size_bytes / (wall_us * 1000)  [one transfer per sample].
//   * dual columns:
//     scenario operation size_bytes buffer_node0 buffer_node1 gpu0_numa_node
//     gpu1_numa_node local0 local1 sample wall_us gpu0_us gpu1_us gpu0_gbps
//     gpu1_gbps wall_gbps verify_ok
//     buffer_node{0,1} = actual NUMA nodes of pinned0/pinned1 (for --buffer-node
//     2 they are the GPU NUMA nodes, local0=local1=1); wall_us = common window
//     from simultaneous release to slower GPU finish; gpu{0,1}_us = per-card
//     copy time; gpu{0,1}_gbps = size/(time*1000);
//     wall_gbps = (2*size_bytes)/(wall_us*1000) [aggregate both cards].
//   * overlap columns:
//     scenario operation gpu size_bytes buffer_node gpu_numa_node local_numa
//     compute_iters sample copy_only_us compute_only_us concurrent_us copy_gbps
//     concurrent_gbps verify_ok
//     copy_gbps = size/(copy_only_us*1000); concurrent_gbps = size/(concurrent_us*1000).
//     concurrent launches copy on copy_stream and compute on compute_stream
//     (both cudaStreamNonBlocking), then synchronizes both.
//
// Sizes: 2304, 4096, 8192, 16384, 32768, 65536, 262144, 1048576, 16777216 bytes.
// Warmup defaults to 20 iterations; samples default to 300.
//
// Future build (do not build/run in TASK-001; reviewed next):
//   mkdir -p ~/exp/q4sm/2gpu-research/code/build-exp001
//   /opt/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_75 \
//     ~/exp/q4sm/2gpu-research/code/tools/bench_two_gpu_memcpy.cu \
//     -o ~/exp/q4sm/2gpu-research/code/build-exp001/bench_two_gpu_memcpy
// Alternative CUDA 12.8 toolchain wrapper:
//   ~/work/q4sm/q4sm-32/nvcc-wrap.sh -O3 -std=c++17 -arch=sm_75 ... -o ...
// Run through ~/work/q4sm/gpu_run.sh with:
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
//   numactl --cpunodebind=N --preferred=N <binary> ... --buffer-node N

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_runtime.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

__global__ void overlap_compute_kernel(uint32_t* out, const uint32_t* in, int n, int iters,
                                       uint32_t delta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t x = in[idx];
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#if defined(__CUDA_ARCH__)
        asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(delta));
#else
        x += delta;
#endif
    }
    out[idx] = x;
}

namespace {
using Clock = std::chrono::steady_clock;

constexpr std::array<size_t, 9> kSizes{
    2304, 4096, 8192, 16384, 32768, 65536, 262144, 1048576, 16777216};
constexpr size_t kMaxSize = 16777216;
static_assert(kSizes.back() == kMaxSize, "kMaxSize must match the largest requested size");

constexpr int kDefaultWarmup = 20;
constexpr int kDefaultSamples = 300;
constexpr int kDefaultComputeIters = 65536;
constexpr int kComputeBlocks = 128;
constexpr int kComputeThreads = 256;
constexpr int kComputeElements = kComputeBlocks * kComputeThreads;
constexpr uint32_t kComputeDelta = 0x9E3779B9u;

inline void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}
#define CUDA_CHECK(call) check_cuda((call), #call)

inline double elapsed_us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

enum class Direction { H2D, D2H };

const char* dir_name(Direction d) { return d == Direction::H2D ? "h2d" : "d2h"; }

inline uint8_t pattern_byte(size_t i) {
    return static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
}

void fill_pattern(void* ptr, size_t size) {
    auto* p = static_cast<uint8_t*>(ptr);
    for (size_t i = 0; i < size; ++i) p[i] = pattern_byte(i);
}

void verify_pattern(const void* ptr, size_t size, const char* label) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < size; ++i) {
        if (p[i] != pattern_byte(i))
            throw std::runtime_error(std::string(label) + ": pattern mismatch at byte " +
                                     std::to_string(i));
    }
}

constexpr int kDualPoison = 0xC3;

inline uint8_t dual_pattern_byte(size_t i, int gpu) {
    const uint8_t tag = gpu == 0 ? 0x00u : 0x5Au;
    return static_cast<uint8_t>(((i * 131u + 17u) ^ tag) & 0xFFu);
}

void fill_dual_pattern(void* ptr, size_t size, int gpu) {
    auto* p = static_cast<uint8_t*>(ptr);
    for (size_t i = 0; i < size; ++i) p[i] = dual_pattern_byte(i, gpu);
}

void verify_dual_pattern(const void* ptr, size_t size, int gpu, const char* label) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < size; ++i) {
        if (p[i] != dual_pattern_byte(i, gpu)) {
            std::ostringstream msg;
            msg << label << " GPU" << gpu << " mismatch at byte " << i << ": got 0x"
                << std::hex << static_cast<unsigned>(p[i]) << ", expected 0x"
                << static_cast<unsigned>(dual_pattern_byte(i, gpu));
            throw std::runtime_error(msg.str());
        }
    }
}

inline void enqueue_copy(Direction dir, void* dev, void* host, size_t bytes,
                         cudaStream_t stream) {
    if (dir == Direction::H2D)
        CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream));
    else
        CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, stream));
}

inline void copy_and_sync(Direction dir, void* dev, void* host, size_t bytes,
                          cudaStream_t stream) {
    enqueue_copy(dir, dev, host, bytes, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

struct DeviceInfo {
    int index = -1;
    std::string name;
    std::string pci_bus;
    int numa_node = -1;
};

int read_device_numa_node(int gpu) {
    char bus[32] = {};
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), gpu));
    std::string path = std::string("/sys/bus/pci/devices/") + bus + "/numa_node";
    std::ifstream in(path);
    int node = -1;
    if (!(in >> node) || node < 0)
        throw std::runtime_error("cannot read valid NUMA node from " + path);
    return node;
}

std::array<DeviceInfo, 2> probe_devices() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count != 2)
        throw std::runtime_error("exactly two CUDA devices must be visible (got " +
                                 std::to_string(count) + ")");
    std::array<DeviceInfo, 2> infos;
    for (int gpu = 0; gpu < 2; ++gpu) {
        infos[gpu].index = gpu;
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, gpu));
        infos[gpu].name = prop.name;
        char bus[32] = {};
        CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), gpu));
        infos[gpu].pci_bus = bus;
        infos[gpu].numa_node = read_device_numa_node(gpu);
    }
    return infos;
}

constexpr unsigned long kMempolicyBits = sizeof(unsigned long) * 8UL;
constexpr int kMpolPreferred = 1;  // Linux UAPI MPOL_PREFERRED

class ScopedPreferredPolicy {
public:
    explicit ScopedPreferredPolicy(int node) {
        if (node < 0 || static_cast<unsigned long>(node) >= kMempolicyBits)
            throw std::runtime_error("invalid NUMA node for preferred policy: " +
                                     std::to_string(node));
        if (syscall(SYS_get_mempolicy, &old_mode_, &old_mask_, kMempolicyBits, nullptr, 0UL) !=
            0)
            throw std::runtime_error(std::string("get_mempolicy failed: ") +
                                     std::strerror(errno));
        unsigned long mask = 1UL << node;
        if (syscall(SYS_set_mempolicy, kMpolPreferred, &mask, kMempolicyBits) != 0)
            throw std::runtime_error("set_mempolicy(MPOL_PREFERRED, node " +
                                     std::to_string(node) + ") failed: " +
                                     std::strerror(errno));
        active_ = true;
    }

    ScopedPreferredPolicy(const ScopedPreferredPolicy&) = delete;
    ScopedPreferredPolicy& operator=(const ScopedPreferredPolicy&) = delete;

    ~ScopedPreferredPolicy() {
        if (active_ &&
            syscall(SYS_set_mempolicy, old_mode_, &old_mask_, kMempolicyBits) != 0) {
            std::fprintf(stderr, "warning: failed to restore mempolicy in destructor: %s\n",
                         std::strerror(errno));
        }
    }

    void restore() {
        if (!active_) return;
        if (syscall(SYS_set_mempolicy, old_mode_, &old_mask_, kMempolicyBits) != 0) {
            const int err = errno;
            throw std::runtime_error(std::string("failed to restore previous mempolicy: ") +
                                     std::strerror(err));
        }
        active_ = false;
    }

private:
    int old_mode_ = 0;
    unsigned long old_mask_ = 0;
    bool active_ = false;
};

void pin_thread_to_numa_node(int node) {
    if (node < 0)
        throw std::runtime_error("invalid worker CPU NUMA node: " + std::to_string(node));
    const std::string path =
        "/sys/devices/system/node/node" + std::to_string(node) + "/cpulist";
    std::ifstream in(path);
    std::string cpulist;
    if (!(in >> cpulist) || cpulist.empty())
        throw std::runtime_error("cannot read cpulist from " + path);
    cpu_set_t set;
    CPU_ZERO(&set);
    int cpu_count = 0;
    std::stringstream ss(cpulist);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty()) continue;
        const size_t dash = part.find('-');
        int first = -1, last = -1;
        try {
            if (dash == std::string::npos) {
                first = last = std::stoi(part);
            } else {
                first = std::stoi(part.substr(0, dash));
                last = std::stoi(part.substr(dash + 1));
            }
        } catch (const std::exception&) {
            throw std::runtime_error("invalid cpulist component '" + part + "' in " + path);
        }
        if (first < 0 || last < first || last >= CPU_SETSIZE)
            throw std::runtime_error("CPU id out of range in " + path + ": " + part);
        for (int cpu = first; cpu <= last; ++cpu) {
            CPU_SET(cpu, &set);
            ++cpu_count;
        }
    }
    if (cpu_count <= 0) throw std::runtime_error("empty cpulist in " + path);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &set) != 0)
        throw std::runtime_error("sched_setaffinity to NUMA node " + std::to_string(node) +
                                 " (" + path + ") failed: " + std::strerror(errno));
    bool on_node = false;
    int current_cpu = -1;
    for (int attempt = 0; attempt < 100 && !on_node; ++attempt) {
        (void)sched_yield();
        current_cpu = sched_getcpu();
        if (current_cpu >= 0 && current_cpu < CPU_SETSIZE && CPU_ISSET(current_cpu, &set))
            on_node = true;
    }
    if (!on_node)
        throw std::runtime_error("worker CPU " + std::to_string(current_cpu) +
                                 " is not in NUMA node " + std::to_string(node) +
                                 " cpulist " + path);
}

struct VmaRange {
    uintptr_t start = 0;
    uintptr_t end = 0;
};

VmaRange find_vma_range(uintptr_t addr, size_t bytes) {
    std::ifstream maps("/proc/self/maps");
    if (!maps) throw std::runtime_error("cannot open /proc/self/maps: " +
                                        std::string(std::strerror(errno)));
    const uintptr_t end = addr + bytes;
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long start = 0, stop = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &start, &stop) != 2) continue;
        if (static_cast<uintptr_t>(start) <= addr && addr < static_cast<uintptr_t>(stop)) {
            if (end <= static_cast<uintptr_t>(stop))
                return {static_cast<uintptr_t>(start), static_cast<uintptr_t>(stop)};
            std::ostringstream msg;
            msg << "pinned staging range [0x" << std::hex << addr << ", 0x" << end
                << ") crosses VMA boundary [0x" << start << ", 0x" << stop << ")";
            throw std::runtime_error(msg.str());
        }
    }
    std::ostringstream msg;
    msg << "pinned staging range [0x" << std::hex << addr << ", 0x" << end
        << ") not found in /proc/self/maps";
    throw std::runtime_error(msg.str());
}

class PinnedBuffer {
public:
    PinnedBuffer(int node, size_t capacity, bool touch_with_preferred_policy = false)
        : mapping_base_(nullptr),
          mapping_bytes_(0),
          addr_(nullptr),
          capacity_(capacity),
          node_(node),
          registered_(false) {
        if (node < 0)
            throw std::runtime_error("invalid NUMA node for pinned staging: " +
                                     std::to_string(node));
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0 || capacity_ == 0 ||
            capacity_ % static_cast<size_t>(page_size) != 0)
            throw std::runtime_error("invalid pinned staging capacity/page size");
        const size_t guard = static_cast<size_t>(page_size);
        mapping_bytes_ = capacity_ + 2 * guard;
        void* base = mmap(nullptr, mapping_bytes_, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) {
            mapping_bytes_ = 0;
            throw std::runtime_error("mmap for pinned NUMA staging failed: " +
                                     std::string(std::strerror(errno)));
        }
        mapping_base_ = base;
        void* inner = static_cast<char*>(base) + guard;
        if (mprotect(inner, capacity_, PROT_READ | PROT_WRITE) != 0) {
            const int err = errno;
            (void)munmap(mapping_base_, mapping_bytes_);
            mapping_base_ = nullptr;
            mapping_bytes_ = 0;
            throw std::runtime_error("mprotect for pinned staging failed: " +
                                     std::string(std::strerror(err)));
        }
        addr_ = inner;
        try {
            if (madvise(addr_, capacity_, MADV_DONTFORK) != 0)
                throw std::runtime_error("madvise(MADV_DONTFORK) failed: " +
                                         std::string(std::strerror(errno)));
            if (touch_with_preferred_policy) {
                ScopedPreferredPolicy policy(node_);
                std::memset(addr_, 0, capacity_);
                policy.restore();
            } else {
                // First touch under external numactl process policy (single/overlap).
                std::memset(addr_, 0, capacity_);
            }
            verify_numa();
            CUDA_CHECK(cudaHostRegister(addr_, capacity_, cudaHostRegisterPortable));
            registered_ = true;
            verify_numa();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    ~PinnedBuffer() { cleanup(); }

    void* data() const { return addr_; }
    size_t capacity() const { return capacity_; }

private:
    void verify_numa() const {
        const uintptr_t start = reinterpret_cast<uintptr_t>(addr_);
        const uintptr_t end = start + capacity_;
        const VmaRange vma = find_vma_range(start, capacity_);
        std::ifstream map("/proc/self/numa_maps");
        if (!map) throw std::runtime_error("cannot open /proc/self/numa_maps");
        std::string line;
        while (std::getline(map, line)) {
            std::istringstream fields(line);
            uintptr_t address = 0;
            fields >> std::hex >> address;
            if (address != vma.start) continue;
            std::map<int, long> pages_by_node;
            std::string field;
            while (fields >> field) {
                size_t eq = field.find('=');
                if (eq == std::string::npos || eq <= 1 || field[0] != 'N' ||
                    !std::isdigit(static_cast<unsigned char>(field[1])))
                    continue;
                const long pages = std::stol(field.substr(eq + 1));
                if (pages > 0)
                    pages_by_node[std::stoi(field.substr(1, eq - 1))] += pages;
            }
            if (pages_by_node.empty()) {
                std::ostringstream msg;
                msg << "NUMA verification found no N* page counts for staging range [0x"
                    << std::hex << start << ", 0x" << end << "), VMA [0x" << vma.start
                    << ", 0x" << vma.end << "), expected node " << std::dec << node_;
                throw std::runtime_error(msg.str());
            }
            if (pages_by_node.size() == 1 && pages_by_node.begin()->first == node_) return;
            const bool merged = (vma.start != start || vma.end != end);
            std::ostringstream msg;
            msg << "NUMA verification failed for pinned staging range [0x" << std::hex << start
                << ", 0x" << end << ") expected node " << std::dec << node_ << ": ";
            if (merged)
                msg << "VMA merged/expanded to [0x" << std::hex << vma.start << ", 0x"
                    << vma.end << "); ";
            msg << "numa_maps observed pages per node {";
            bool first = true;
            for (const auto& kv : pages_by_node) {
                if (!first) msg << ", ";
                first = false;
                msg << std::dec << kv.first << ":" << kv.second;
            }
            msg << "}";
            if (merged) msg << " (merged VMA cannot attribute per-buffer pages)";
            throw std::runtime_error(msg.str());
        }
        std::ostringstream msg;
        msg << "numa_maps line not found for VMA [0x" << std::hex << vma.start << ", 0x"
            << vma.end << ") containing staging [0x" << start << ", 0x" << end << ")";
        throw std::runtime_error(msg.str());
    }

    void cleanup() noexcept {
        if (registered_ && addr_ != nullptr) {
            (void)cudaHostUnregister(addr_);
            registered_ = false;
        }
        if (mapping_base_ != nullptr) {
            (void)munmap(mapping_base_, mapping_bytes_);
            mapping_base_ = nullptr;
            mapping_bytes_ = 0;
            addr_ = nullptr;
        }
    }

    void* mapping_base_;
    size_t mapping_bytes_;
    void* addr_;
    size_t capacity_;
    int node_;
    bool registered_;
};

struct DeviceAllocation {
    DeviceAllocation() = default;
    DeviceAllocation(int gpu, size_t bytes) { allocate(gpu, bytes); }
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;
    ~DeviceAllocation() { release(); }

    void allocate(int gpu, size_t bytes) {
        release();
        device = gpu;
        CUDA_CHECK(cudaSetDevice(gpu));
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }

    void release() noexcept {
        if (ptr != nullptr) {
            (void)cudaSetDevice(device);
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    int device = -1;
    void* ptr = nullptr;
};

struct StreamHandle {
    StreamHandle() = default;
    StreamHandle(int gpu) { create(gpu); }
    StreamHandle(const StreamHandle&) = delete;
    StreamHandle& operator=(const StreamHandle&) = delete;
    ~StreamHandle() { release(); }

    void create(int gpu) {
        release();
        device = gpu;
        CUDA_CHECK(cudaSetDevice(gpu));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    void release() noexcept {
        if (stream != nullptr) {
            (void)cudaSetDevice(device);
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    int device = -1;
    cudaStream_t stream = nullptr;
};

void print_usage(FILE* out) {
    std::fprintf(out,
        "usage: bench_two_gpu_memcpy --mode probe\n"
        "       bench_two_gpu_memcpy --mode single|overlap --buffer-node N\n"
        "       bench_two_gpu_memcpy --mode dual --buffer-node 0|1|2\n"
        "           [--samples 300] [--warmup 20] [--compute-iters 65536]\n"
        "modes:\n"
        "  probe   print GPU PCI bus, NUMA node and peer capability (TSV)\n"
        "  single  H2D/D2H separately for both GPUs and all sizes, pinned staging on N\n"
        "  dual    simultaneous H2D/D2H on both GPUs; --buffer-node 0|1 = both pinned\n"
        "          buffers on one node for comparison; --buffer-node 2 = local pair\n"
        "          (pinned g on GPU g actual NUMA node, local0=local1=1); worker g\n"
        "          runs on CPUs of GPU g NUMA node in both dual variants\n"
        "  overlap copy-only / compute-only / concurrent on independent nonblocking streams\n"
        "single/overlap: run with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1\n"
        "and numactl --cpunodebind=N --preferred=N --buffer-node N (no --membind).\n"
        "dual uses temporary MPOL_PREFERRED first-touch policies and restores them.\n");
}

void print_single_header() {
    std::printf("scenario\toperation\tgpu\tsize_bytes\tbuffer_node\tgpu_numa_node\tlocal_numa\t"
                "sample\twall_us\tgbps\tverify_ok\n");
}

void print_dual_header() {
    std::printf("scenario\toperation\tsize_bytes\tbuffer_node0\tbuffer_node1\tgpu0_numa_node\t"
                "gpu1_numa_node\tlocal0\tlocal1\tsample\twall_us\tgpu0_us\tgpu1_us\tgpu0_gbps\t"
                "gpu1_gbps\twall_gbps\tverify_ok\n");
}

void print_overlap_header() {
    std::printf("scenario\toperation\tgpu\tsize_bytes\tbuffer_node\tgpu_numa_node\tlocal_numa\t"
                "compute_iters\tsample\tcopy_only_us\tcompute_only_us\tconcurrent_us\t"
                "copy_gbps\tconcurrent_gbps\tverify_ok\n");
}

void run_single(const std::array<DeviceInfo, 2>& infos, int buffer_node, int warmup,
                int samples) {
    CUDA_CHECK(cudaSetDevice(0));
    PinnedBuffer pinned(buffer_node, kMaxSize);
    print_single_header();
    for (int gpu = 0; gpu < 2; ++gpu) {
        CUDA_CHECK(cudaSetDevice(gpu));
        DeviceAllocation dev(gpu, kMaxSize);
        StreamHandle stream(gpu);
        const int local_numa = infos[gpu].numa_node == buffer_node ? 1 : 0;
        for (Direction dir : {Direction::H2D, Direction::D2H}) {
            for (size_t size : kSizes) {
                if (dir == Direction::H2D) {
                    fill_pattern(pinned.data(), size);
                } else {
                    fill_pattern(pinned.data(), size);
                    CUDA_CHECK(cudaMemcpyAsync(dev.ptr, pinned.data(), size,
                                               cudaMemcpyHostToDevice, stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream.stream));
                }
                for (int w = 0; w < warmup; ++w)
                    copy_and_sync(dir, dev.ptr, pinned.data(), size, stream.stream);
                std::vector<double> times;
                times.reserve(samples);
                for (int s = 0; s < samples; ++s) {
                    const auto t0 = Clock::now();
                    copy_and_sync(dir, dev.ptr, pinned.data(), size, stream.stream);
                    const auto t1 = Clock::now();
                    times.push_back(elapsed_us(t0, t1));
                }
                // Untimed verification with a poisoned destination, so a no-op copy cannot pass.
                if (dir == Direction::H2D) {
                    CUDA_CHECK(cudaMemsetAsync(dev.ptr, 0, size, stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream.stream));
                    copy_and_sync(dir, dev.ptr, pinned.data(), size, stream.stream);
                    std::vector<uint8_t> host(size);
                    CUDA_CHECK(cudaMemcpy(host.data(), dev.ptr, size, cudaMemcpyDeviceToHost));
                    verify_pattern(host.data(), size, "single H2D");
                } else {
                    std::memset(pinned.data(), 0, size);
                    copy_and_sync(dir, dev.ptr, pinned.data(), size, stream.stream);
                    verify_pattern(pinned.data(), size, "single D2H");
                }
                for (int s = 0; s < samples; ++s) {
                    const double gbps = static_cast<double>(size) / (times[s] * 1000.0);
                    std::printf("single\t%s\t%d\t%zu\t%d\t%d\t%d\t%d\t%.3f\t%.6f\t1\n",
                                dir_name(dir), gpu, size, buffer_node, infos[gpu].numa_node,
                                local_numa, s, times[s], gbps);
                }
                std::fflush(stdout);
            }
        }
    }
}

struct DualOp {
    int gpu = -1;
    int cpu_node = -1;
    Direction dir = Direction::H2D;
    size_t size = 0;
    void* dev = nullptr;
    void* host = nullptr;
    cudaStream_t stream = nullptr;
};

struct DualSample {
    double wall_us = 0.0;
    double gpu_us[2] = {0.0, 0.0};
};

struct DualShared {
    std::atomic<int> ready[2];
    std::atomic<int> done[2];
    std::atomic<int> go;
    std::atomic<bool> abort;
    std::mutex error_mutex;
    std::string error;
    Clock::time_point start[2];
    Clock::time_point end[2];

    DualShared() : go(0), abort(false) {
        ready[0].store(0);
        ready[1].store(0);
        done[0].store(0);
        done[1].store(0);
    }

    void fail(const std::string& message) {
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (error.empty()) error = message;
        }
        abort.store(true, std::memory_order_release);
    }
};

std::vector<DualSample> measure_dual_cell(const DualOp ops[2], int warmup, int samples) {
    DualShared sh;
    std::thread workers[2];
    for (int g = 0; g < 2; ++g) {
        workers[g] = std::thread([&, g]() {
            try {
                // Both dual variants: worker g runs on CPUs of GPU g's NUMA node.
                pin_thread_to_numa_node(ops[g].cpu_node);
                CUDA_CHECK(cudaSetDevice(ops[g].gpu));
                const int total = warmup + samples;
                for (int s = 1; s <= total; ++s) {
                    sh.ready[g].store(s, std::memory_order_release);
                    while (sh.go.load(std::memory_order_acquire) < s) {
                        if (sh.abort.load(std::memory_order_acquire)) return;
                        cpu_relax();
                    }
                    if (sh.abort.load(std::memory_order_acquire)) return;
                    const auto t0 = Clock::now();
                    enqueue_copy(ops[g].dir, ops[g].dev, ops[g].host, ops[g].size,
                                 ops[g].stream);
                    CUDA_CHECK(cudaStreamSynchronize(ops[g].stream));
                    const auto t1 = Clock::now();
                    sh.start[g] = t0;
                    sh.end[g] = t1;
                    sh.done[g].store(s, std::memory_order_release);
                }
            } catch (const std::exception& e) {
                sh.fail(e.what());
            } catch (...) {
                sh.fail("unknown error in dual worker");
            }
        });
    }

    std::vector<DualSample> result;
    result.reserve(samples);
    bool aborted = false;
    const int total = warmup + samples;
    for (int s = 1; s <= total; ++s) {
        for (int g = 0; g < 2; ++g) {
            while (sh.ready[g].load(std::memory_order_acquire) < s) {
                if (sh.abort.load(std::memory_order_acquire)) { aborted = true; break; }
                cpu_relax();
            }
            if (aborted) break;
        }
        if (aborted) break;
        const auto common_start = Clock::now();
        sh.go.store(s, std::memory_order_release);
        for (int g = 0; g < 2; ++g) {
            while (sh.done[g].load(std::memory_order_acquire) < s) {
                if (sh.abort.load(std::memory_order_acquire)) { aborted = true; break; }
                cpu_relax();
            }
            if (aborted) break;
        }
        if (aborted) break;
        if (s > warmup) {
            const auto common_end = std::max(sh.end[0], sh.end[1]);
            DualSample sample;
            sample.wall_us = elapsed_us(common_start, common_end);
            sample.gpu_us[0] = elapsed_us(sh.start[0], sh.end[0]);
            sample.gpu_us[1] = elapsed_us(sh.start[1], sh.end[1]);
            result.push_back(sample);
        }
    }
    if (aborted) sh.abort.store(true, std::memory_order_release);
    workers[0].join();
    workers[1].join();
    if (aborted || sh.abort.load(std::memory_order_acquire))
        throw std::runtime_error(sh.error.empty() ? "dual worker aborted" : sh.error);
    if (static_cast<int>(result.size()) != samples)
        throw std::runtime_error("dual benchmark produced an incomplete sample set");
    return result;
}

void verify_dual_copy(Direction dir, size_t size,
                      const std::array<DeviceAllocation*, 2>& devs,
                      const std::array<PinnedBuffer*, 2>& pins) {
    // Check the actual joint-pass results without writing them again:
    // H2D = readback only; D2H = read the already written pinned host buffer.
    for (int gpu = 0; gpu < 2; ++gpu) {
        if (dir == Direction::H2D) {
            CUDA_CHECK(cudaSetDevice(gpu));
            std::vector<uint8_t> host(size);
            CUDA_CHECK(cudaMemcpy(host.data(), devs[gpu]->ptr, size, cudaMemcpyDeviceToHost));
            verify_dual_pattern(host.data(), size, gpu, "dual H2D readback");
        } else {
            verify_dual_pattern(pins[gpu]->data(), size, gpu, "dual D2H written host buffer");
        }
    }
}

void run_dual(const std::array<DeviceInfo, 2>& infos, int buffer_node, int warmup,
              int samples) {
    int buffer_node0 = buffer_node;
    int buffer_node1 = buffer_node;
    if (buffer_node == 2) {
        // CLI sentinel 2 denotes the local pair; never used as an actual NUMA id.
        buffer_node0 = infos[0].numa_node;
        buffer_node1 = infos[1].numa_node;
        if (buffer_node0 < 0 || buffer_node1 < 0)
            throw std::runtime_error("invalid GPU NUMA node for dual local pair");
    }
    CUDA_CHECK(cudaSetDevice(0));
    // Dual first-touch uses temporary MPOL_PREFERRED per target node (never
    // MPOL_BIND/--membind) and restores the previous policy in PinnedBuffer.
    PinnedBuffer pinned0(buffer_node0, kMaxSize, true);
    PinnedBuffer pinned1(buffer_node1, kMaxSize, true);
    DeviceAllocation dev0(0, kMaxSize);
    DeviceAllocation dev1(1, kMaxSize);
    StreamHandle stream0(0), stream1(1);
    std::array<DeviceAllocation*, 2> devs{&dev0, &dev1};
    std::array<PinnedBuffer*, 2> pins{&pinned0, &pinned1};
    std::array<StreamHandle*, 2> streams{&stream0, &stream1};
    std::array<void*, 2> host_ptrs{pinned0.data(), pinned1.data()};
    std::array<void*, 2> dev_ptrs{dev0.ptr, dev1.ptr};

    const int local0 = infos[0].numa_node == buffer_node0 ? 1 : 0;
    const int local1 = infos[1].numa_node == buffer_node1 ? 1 : 0;
    print_dual_header();
    for (Direction dir : {Direction::H2D, Direction::D2H}) {
        for (size_t size : kSizes) {
            if (dir == Direction::H2D) {
                // Two distinct per-GPU source templates; poison both destinations.
                fill_dual_pattern(pinned0.data(), size, 0);
                fill_dual_pattern(pinned1.data(), size, 1);
                for (int gpu = 0; gpu < 2; ++gpu) {
                    CUDA_CHECK(cudaSetDevice(gpu));
                    CUDA_CHECK(cudaMemsetAsync(devs[gpu]->ptr, kDualPoison, size,
                                               streams[gpu]->stream));
                    CUDA_CHECK(cudaStreamSynchronize(streams[gpu]->stream));
                }
            } else {
                // Distinct per-GPU source templates in device sources, then poison
                // both pinned destinations before the joint timed pass.
                for (int gpu = 0; gpu < 2; ++gpu) {
                    CUDA_CHECK(cudaSetDevice(gpu));
                    fill_dual_pattern(pins[gpu]->data(), size, gpu);
                    CUDA_CHECK(cudaMemcpyAsync(devs[gpu]->ptr, pins[gpu]->data(), size,
                                               cudaMemcpyHostToDevice, streams[gpu]->stream));
                    CUDA_CHECK(cudaStreamSynchronize(streams[gpu]->stream));
                    std::memset(pins[gpu]->data(), kDualPoison, size);
                }
            }
            DualOp ops[2];
            for (int gpu = 0; gpu < 2; ++gpu) {
                ops[gpu].gpu = gpu;
                ops[gpu].cpu_node = infos[gpu].numa_node;
                ops[gpu].dir = dir;
                ops[gpu].size = size;
                ops[gpu].dev = dev_ptrs[gpu];
                ops[gpu].host = host_ptrs[gpu];
                ops[gpu].stream = streams[gpu]->stream;
            }
            const auto times = measure_dual_cell(ops, warmup, samples);
            verify_dual_copy(dir, size, devs, pins);
            for (int s = 0; s < samples; ++s) {
                const double g0 = static_cast<double>(size) / (times[s].gpu_us[0] * 1000.0);
                const double g1 = static_cast<double>(size) / (times[s].gpu_us[1] * 1000.0);
                const double wall_g =
                    (2.0 * static_cast<double>(size)) / (times[s].wall_us * 1000.0);
                std::printf("dual\t%s\t%zu\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t"
                            "%.6f\t%.6f\t%.6f\t1\n",
                            dir_name(dir), size, buffer_node0, buffer_node1,
                            infos[0].numa_node, infos[1].numa_node, local0, local1, s,
                            times[s].wall_us, times[s].gpu_us[0], times[s].gpu_us[1],
                            g0, g1, wall_g);
            }
            std::fflush(stdout);
        }
    }
}

void launch_overlap_compute(uint32_t* out, const uint32_t* in, int iters,
                            cudaStream_t stream) {
    overlap_compute_kernel<<<kComputeBlocks, kComputeThreads, 0, stream>>>(
        out, in, kComputeElements, iters, kComputeDelta);
    CUDA_CHECK(cudaGetLastError());
}

struct OverlapSample {
    double copy_only_us = 0.0;
    double compute_only_us = 0.0;
    double concurrent_us = 0.0;
};

void run_overlap(const std::array<DeviceInfo, 2>& infos, int buffer_node, int warmup,
                 int samples, int compute_iters) {
    CUDA_CHECK(cudaSetDevice(0));
    PinnedBuffer pinned(buffer_node, kMaxSize);
    const size_t compute_bytes = static_cast<size_t>(kComputeElements) * sizeof(uint32_t);
    std::vector<uint32_t> compute_in_host(kComputeElements);
    for (int i = 0; i < kComputeElements; ++i)
        compute_in_host[i] = 0xA5A50000u ^ (static_cast<uint32_t>(i) * 2654435761u);

    print_overlap_header();
    for (int gpu = 0; gpu < 2; ++gpu) {
        CUDA_CHECK(cudaSetDevice(gpu));
        DeviceAllocation dev_copy(gpu, kMaxSize);
        DeviceAllocation comp_in(gpu, compute_bytes);
        DeviceAllocation comp_out(gpu, compute_bytes);
        StreamHandle copy_stream(gpu), compute_stream(gpu);
        CUDA_CHECK(cudaMemcpyAsync(comp_in.ptr, compute_in_host.data(), compute_bytes,
                                   cudaMemcpyHostToDevice, compute_stream.stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));

        auto launch_compute = [&]() {
            launch_overlap_compute(static_cast<uint32_t*>(comp_out.ptr),
                                   static_cast<const uint32_t*>(comp_in.ptr),
                                   compute_iters, compute_stream.stream);
        };
        auto verify_copy = [&](Direction dir, size_t size) {
            if (dir == Direction::H2D) {
                CUDA_CHECK(cudaMemsetAsync(dev_copy.ptr, 0, size, copy_stream.stream));
                CUDA_CHECK(cudaStreamSynchronize(copy_stream.stream));
                copy_and_sync(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                std::vector<uint8_t> host(size);
                CUDA_CHECK(cudaMemcpy(host.data(), dev_copy.ptr, size, cudaMemcpyDeviceToHost));
                verify_pattern(host.data(), size, "overlap H2D");
            } else {
                std::memset(pinned.data(), 0, size);
                copy_and_sync(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                verify_pattern(pinned.data(), size, "overlap D2H");
            }
        };
        auto verify_compute = [&]() {
            CUDA_CHECK(cudaMemsetAsync(comp_out.ptr, 0, compute_bytes, compute_stream.stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
            launch_compute();
            CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
            std::vector<uint32_t> host(kComputeElements);
            CUDA_CHECK(cudaMemcpy(host.data(), comp_out.ptr, compute_bytes,
                                  cudaMemcpyDeviceToHost));
            const uint32_t expected_add =
                static_cast<uint32_t>(static_cast<uint64_t>(compute_iters) * kComputeDelta);
            for (int i = 0; i < kComputeElements; ++i) {
                const uint32_t expected = compute_in_host[i] + expected_add;
                if (host[i] != expected)
                    throw std::runtime_error("overlap compute verification mismatch at index " +
                                             std::to_string(i));
            }
        };

        const int local_numa = infos[gpu].numa_node == buffer_node ? 1 : 0;
        for (Direction dir : {Direction::H2D, Direction::D2H}) {
            for (size_t size : kSizes) {
                if (dir == Direction::H2D) {
                    fill_pattern(pinned.data(), size);
                } else {
                    fill_pattern(pinned.data(), size);
                    CUDA_CHECK(cudaMemcpyAsync(dev_copy.ptr, pinned.data(), size,
                                               cudaMemcpyHostToDevice, copy_stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(copy_stream.stream));
                }
                // warmup each variant
                for (int w = 0; w < warmup; ++w) {
                    copy_and_sync(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                    launch_compute();
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
                    enqueue_copy(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                    launch_compute();
                    CUDA_CHECK(cudaStreamSynchronize(copy_stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
                }
                std::vector<OverlapSample> times;
                times.reserve(samples);
                for (int s = 0; s < samples; ++s) {
                    OverlapSample sample;
                    auto t0 = Clock::now();
                    copy_and_sync(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                    auto t1 = Clock::now();
                    sample.copy_only_us = elapsed_us(t0, t1);

                    t0 = Clock::now();
                    launch_compute();
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
                    t1 = Clock::now();
                    sample.compute_only_us = elapsed_us(t0, t1);

                    t0 = Clock::now();
                    enqueue_copy(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                    launch_compute();
                    CUDA_CHECK(cudaStreamSynchronize(copy_stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
                    t1 = Clock::now();
                    sample.concurrent_us = elapsed_us(t0, t1);
                    times.push_back(sample);
                }
                // Verify copy-only, compute-only and concurrent results (untimed).
                verify_copy(dir, size);
                verify_compute();
                {
                    if (dir == Direction::H2D) {
                        CUDA_CHECK(cudaMemsetAsync(dev_copy.ptr, 0, size, copy_stream.stream));
                        CUDA_CHECK(cudaStreamSynchronize(copy_stream.stream));
                    } else {
                        std::memset(pinned.data(), 234, size); // non-pattern poison
                    }
                    CUDA_CHECK(cudaMemsetAsync(comp_out.ptr, 0, compute_bytes,
                                               compute_stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
                    enqueue_copy(dir, dev_copy.ptr, pinned.data(), size, copy_stream.stream);
                    launch_compute();
                    CUDA_CHECK(cudaStreamSynchronize(copy_stream.stream));
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream.stream));
                    if (dir == Direction::H2D) {
                        std::vector<uint8_t> host(size);
                        CUDA_CHECK(cudaMemcpy(host.data(), dev_copy.ptr, size,
                                              cudaMemcpyDeviceToHost));
                        verify_pattern(host.data(), size, "overlap concurrent H2D");
                    } else {
                        verify_pattern(pinned.data(), size, "overlap concurrent D2H");
                    }
                    std::vector<uint32_t> host(kComputeElements);
                    CUDA_CHECK(cudaMemcpy(host.data(), comp_out.ptr, compute_bytes,
                                          cudaMemcpyDeviceToHost));
                    const uint32_t expected_add = static_cast<uint32_t>(
                        static_cast<uint64_t>(compute_iters) * kComputeDelta);
                    for (int i = 0; i < kComputeElements; ++i) {
                        const uint32_t expected = compute_in_host[i] + expected_add;
                        if (host[i] != expected)
                            throw std::runtime_error(
                                "overlap concurrent compute verification mismatch at index " +
                                std::to_string(i));
                    }
                }
                for (int s = 0; s < samples; ++s) {
                    const double copy_g =
                        static_cast<double>(size) / (times[s].copy_only_us * 1000.0);
                    const double conc_g =
                        static_cast<double>(size) / (times[s].concurrent_us * 1000.0);
                    std::printf("overlap\t%s\t%d\t%zu\t%d\t%d\t%d\t%d\t%d\t%.3f\t%.3f\t"
                                "%.3f\t%.6f\t%.6f\t1\n",
                                dir_name(dir), gpu, size, buffer_node, infos[gpu].numa_node,
                                local_numa, compute_iters, s, times[s].copy_only_us,
                                times[s].compute_only_us, times[s].concurrent_us, copy_g, conc_g);
                }
                std::fflush(stdout);
            }
        }
    }
}

struct Options {
    std::string mode;
    int samples = kDefaultSamples;
    int warmup = kDefaultWarmup;
    int buffer_node = -1;
    int compute_iters = kDefaultComputeIters;
};

int parse_int(const char* text, const char* name) {
    try {
        size_t used = 0;
        const std::string s(text);
        const int value = std::stoi(s, &used, 10);
        if (used != s.size()) throw std::invalid_argument("trailing");
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("invalid integer for ") + name + ": " + text);
    }
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(stdout);
            std::exit(0);
        } else if (arg == "--mode") {
            opt.mode = need_value("--mode");
        } else if (arg == "--samples") {
            opt.samples = parse_int(need_value("--samples"), "--samples");
        } else if (arg == "--warmup") {
            opt.warmup = parse_int(need_value("--warmup"), "--warmup");
        } else if (arg == "--buffer-node") {
            opt.buffer_node = parse_int(need_value("--buffer-node"), "--buffer-node");
        } else if (arg == "--compute-iters") {
            opt.compute_iters = parse_int(need_value("--compute-iters"), "--compute-iters");
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (opt.mode.empty()) throw std::runtime_error("--mode is required");
    if (opt.samples < 1 || opt.samples > 100000)
        throw std::runtime_error("--samples must be in [1, 100000]");
    if (opt.warmup < 0 || opt.warmup > 100000)
        throw std::runtime_error("--warmup must be in [0, 100000]");
    if (opt.compute_iters < 1 || opt.compute_iters > 10000000)
        throw std::runtime_error("--compute-iters must be in [1, 10000000]");
    if (opt.mode != "probe" && opt.mode != "single" && opt.mode != "dual" &&
        opt.mode != "overlap")
        throw std::runtime_error("--mode must be probe, single, dual or overlap");
    if (opt.mode == "dual") {
        if (opt.buffer_node != 0 && opt.buffer_node != 1 && opt.buffer_node != 2)
            throw std::runtime_error(
                "--buffer-node for dual must be 0, 1, or 2 (2 = local pair marker)");
    } else if (opt.mode != "probe") {
        if (opt.buffer_node != 0 && opt.buffer_node != 1)
            throw std::runtime_error("--buffer-node must be 0 or 1");
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
        const auto infos = probe_devices();
        if (opt.mode == "probe") {
            std::printf("device\tpci_bus\tnuma_node\tpeer_to_other\n");
            for (int gpu = 0; gpu < 2; ++gpu) {
                int accessible = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&accessible, gpu, 1 - gpu));
                std::printf("%d\t%s\t%d\t%d\n", gpu, infos[gpu].pci_bus.c_str(),
                            infos[gpu].numa_node, accessible);
            }
            return 0;
        }
        if (opt.mode == "single")
            run_single(infos, opt.buffer_node, opt.warmup, opt.samples);
        else if (opt.mode == "dual")
            run_dual(infos, opt.buffer_node, opt.warmup, opt.samples);
        else if (opt.mode == "overlap")
            run_overlap(infos, opt.buffer_node, opt.warmup, opt.samples, opt.compute_iters);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
