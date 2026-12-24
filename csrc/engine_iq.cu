// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <cctype>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <array>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <map>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define fseeko _fseeki64
#define ftello _ftelli64
struct WinMmapUVA {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    void*  view  = nullptr;
    size_t map_len = 0;
    size_t view_delta = 0;
    bool   registered = false;

    WinMmapUVA() = default;
    WinMmapUVA(const WinMmapUVA&) = delete;
    WinMmapUVA& operator=(const WinMmapUVA&) = delete;
    ~WinMmapUVA() { close(); }

    const uint8_t* host_ptr() const {
        return view ? (reinterpret_cast<const uint8_t*>(view) + view_delta) : nullptr;
    }

    void close() {
        if (view) {
            if (registered) {
                cudaError_t rc = cudaHostUnregister(view);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) {
                    cudaGetLastError();
                }
                registered = false;
            }
            UnmapViewOfFile(view);
            view = nullptr;
        }
        map_len = 0;
        view_delta = 0;
        if (hMap) {
            CloseHandle(hMap);
            hMap = nullptr;
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    // Map [file_off, file_off + nbytes) read-only and pin for zero-copy GPU UVA access.
    // Avoids consuming ~11.5 GiB of Windows pagefile commit charge under WDDM.
    bool open_and_pin(const std::string& path, uint64_t file_off, uint64_t nbytes, const void** out_dev_ptr) {
        close();
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { close(); return false; }
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        uint64_t gran = (si.dwAllocationGranularity > 0) ? (uint64_t)si.dwAllocationGranularity : 65536ULL;
        uint64_t aligned_off = (file_off / gran) * gran;
        uint64_t delta = file_off - aligned_off;
        map_len = (size_t)(delta + nbytes);
        view_delta = (size_t)delta;
        view = MapViewOfFile(hMap, FILE_MAP_READ, (DWORD)(aligned_off >> 32), (DWORD)(aligned_off & 0xFFFFFFFFULL), map_len);
        if (!view) { close(); return false; }
        cudaError_t rc = cudaHostRegister(view, map_len, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        registered = true;
        void* dev_base = nullptr;
        rc = cudaHostGetDevicePointer(&dev_base, view, 0);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        *out_dev_ptr = reinterpret_cast<const uint8_t*>(dev_base) + delta;
        return true;
    }
};
#elif defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/resource.h>
#include <unistd.h>
#include <linux/mempolicy.h>
#endif

#include "model_format_iq.hpp"
#include "ple_gguf.hpp"
#include "ple_direct_io.hpp"
#include "input_validation.hpp"
#if defined(Q4IQ_S24_PROBES) || defined(Q4IQ_S24_PP2)
#include "glm_s24_input.hpp"
#endif
#include "kernels_iq_sm86.cuh"
#include "kernels_tp2.cuh"
#include "moe_inter_q8_layout.hpp"
static_assert(sizeof(q4iq::block_q8_1) == q4iq_layout::MOE_INTER_Q8_BLOCK_BYTES,
              "moe_inter_q8_layout.hpp block size");
#include "cpu_moe_iq.hpp"
#include "sampling.cuh"

using namespace q4iq;

// ---------------------------------------------------------------------------------------
// Generation cancellation: the Python server sends SIGUSR1 when the HTTP client disappears
// mid-stream, so the decode loop can break at the next step instead of burning the remaining
// max_new tokens while the single engine lock is held (see tools/serve.py request_cancel()).
#if defined(SIGUSR1)
static volatile std::sig_atomic_t g_q4_cancel_req = 0;
static void q4_on_cancel_signal(int) { g_q4_cancel_req = 1; }
static inline bool q4_cancel_pending() {
    if (g_q4_cancel_req == 0) return false;
    g_q4_cancel_req = 0;
    return true;
}
#endif

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

#include "prefix_cache.cuh"

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// PP2 prototype: device NUMA discovery and per-thread init/control binding.
// ============================================================================
#if defined(__linux__)
static inline std::vector<int> pp2_parse_cpulist(const std::string& spec) {
    std::vector<int> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const size_t dash = item.find('-');
        try {
            if (dash == std::string::npos) {
                out.push_back(std::stoi(item));
            } else {
                const int a = std::stoi(item.substr(0, dash));
                const int b = std::stoi(item.substr(dash + 1));
                for (int c = a; c <= b; ++c) out.push_back(c);
            }
        } catch (...) {
        }
    }
    return out;
}
#endif

static inline int gpu_numa_node_for_device(int device) {
#if defined(__linux__)
    char bus[64] = {0};
    if (cudaDeviceGetPCIBusId(bus, (int)sizeof(bus), device) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    auto read_node = [](const std::string& b) -> int {
        std::ifstream in("/sys/bus/pci/devices/" + b + "/numa_node");
        int node = -1;
        if (in >> node) return node;
        return -1;
    };
    std::string b(bus);
    int node = read_node(b);
    if (node < 0) {
        const size_t pos = b.find(':');
        if (pos != std::string::npos && pos > 0) {
            char norm[16];
            std::snprintf(norm, sizeof(norm), "%04x",
                          (unsigned)std::strtoul(b.substr(0, pos).c_str(), nullptr, 16));
            node = read_node(std::string(norm) + b.substr(pos));
        }
    }
    return node;
#else
    (void)device;
    return -1;
#endif
}

static inline int pp2_bind_thread_to_numa_node(int node, const char* who, bool verbose = true) {
#if defined(__linux__)
    if (node < 0 || node > 63) {
        std::fprintf(stderr, "ERROR: [PP2] %s: invalid NUMA node %d\n", who, node);
        return -1;
    }
    std::ifstream in("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string spec;
    if (!(in >> spec)) {
        std::fprintf(stderr, "ERROR: [PP2] %s: cannot read cpus for NUMA node %d\n", who, node);
        return -1;
    }
    const std::vector<int> cpus = pp2_parse_cpulist(spec);
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool has_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    int chosen = -1;
    for (int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE && (!has_allowed || CPU_ISSET(c, &allowed))) {
            chosen = c;
            break;
        }
    }
    if (chosen < 0) {
        std::fprintf(stderr, "ERROR: [PP2] %s: no allowed CPU on NUMA node %d\n", who, node);
        return -1;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(chosen, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        std::fprintf(stderr, "ERROR: [PP2] %s: sched_setaffinity(cpu=%d) failed: %s\n",
                     who, chosen, std::strerror(errno));
        return -1;
    }
#if defined(SYS_set_mempolicy)
    unsigned long nodemask = 1UL << (unsigned)node;
    if (syscall(SYS_set_mempolicy, 1UL /* MPOL_PREFERRED */, &nodemask, 64UL) != 0) {
        std::fprintf(stderr, "ERROR: [PP2] %s: set_mempolicy(MPOL_PREFERRED, %d) failed: %s\n",
                     who, node, std::strerror(errno));
        return -1;
    }
#else
    std::fprintf(stderr, "ERROR: [PP2] %s: set_mempolicy syscall is unavailable on this build\n", who);
    return -1;
#endif
    if (verbose) {
        std::printf("[PP2] %s: NUMA node=%d bound_cpu=%d policy=--cpunodebind=%d --preferred=%d (mempolicy MPOL_PREFERRED)\n",
                    who, node, chosen, node, node);
        std::fflush(stdout);
    }
    return chosen;
#else
    (void)node;
    (void)who;
    return -1;
#endif
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    size_t orig_blob_bytes = 0, orig_up_off = 0, orig_dn_off = 0;
    // Actual TP2 local-blob layouts. These are deliberately independent of
    // gtype_supports_moe_stile, which also drives non-TP2 consumers.
    bool tp2_stile_gu = false, tp2_stile_dn = false;
    const uint8_t** d_exp_ptrs = nullptr; // device array [256] of VRAM/UVA pointers!
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// PLE GGUF parsing/validation lives in ple_gguf.hpp (parse_ple_gguf,
// called at the PLE load below). The old first-tensor-offset helper is
// gone: it assumed IQ4_NL for every file and divided by a possibly-zero
// block size for unknown types.

// Host-RAM headroom for large pinned allocations (Q4SM-41 review): a
// successful anonymous mmap reserves no physical pages, so the touch loop
// below can still OOM-kill the process on a 20-38 GiB table. Compare the
// page-rounded need plus a reserve against min(MemAvailable, cgroup v2
// memory.max remaining) BEFORE any touch/register, and repeat the check
// before the experts allocation (each check sees the previous pin already
// reflected in MemAvailable, so sequential checks compose without double
// counting). Unknown sources count as unbounded (exotic setups are not
// blocked; the CUDA allocation error path remains as backstop).
static inline uint64_t ple_page_round_up(uint64_t x) {
    const uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (x > kMax - 4095ULL) ? kMax : ((x + 4095ULL) & ~4095ULL);
}

static inline uint64_t host_mem_available_bytes() {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                const unsigned long long kb = std::strtoull(line + 13, nullptr, 10);
                std::fclose(f);
                return kb * 1024ULL;
            }
        }
        std::fclose(f);
    }
#endif
    return std::numeric_limits<uint64_t>::max();
}

static inline uint64_t cgroup_mem_remaining_bytes() {
#if defined(__linux__)
    std::string path;
    {
        std::ifstream in("/proc/self/cgroup");
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("0::", 0) == 0) { path = line.substr(3); break; }
        }
    }
    if (path.empty()) return std::numeric_limits<uint64_t>::max();
    const auto read_dec = [](const std::string& p, uint64_t& v, bool& is_max) {
        std::ifstream in(p);
        if (!in) return false;
        std::string s;
        if (!(in >> s)) return false;
        if (s == "max") { is_max = true; return true; }
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) return false;
        v = std::strtoull(s.c_str(), nullptr, 10);
        return true;
    };
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    std::vector<std::string> parts;
    {
        std::stringstream ss(path);
        std::string comp;
        while (std::getline(ss, comp, '/'))
            if (!comp.empty()) parts.push_back(comp);
    }
    std::string cur;
    for (size_t level = 0; level <= parts.size(); ++level) {
        if (level > 0) cur += "/" + parts[level - 1];
        const std::string dir = "/sys/fs/cgroup" + cur;
        uint64_t limit = 0, current = 0;
        bool is_max = false;
        if (!read_dec(dir + "/memory.max", limit, is_max) || is_max) continue;
        bool dummy_max = false;
        if (!read_dec(dir + "/memory.current", current, dummy_max)) {
            // Unknown charge: treat the budget as exhausted (conservative)
            // instead of optimistically assuming current == 0, which
            // would wave through allocations the cgroup cannot satisfy.
            return 0;
        }
        // Reclaimable file cache is charged in current but the kernel drops
        // it under pressure before OOM (the cached component MemAvailable
        // already accounts for). Count only inactive_file as reclaimable --
        // not all file-backed pages -- and keep the caller's reserve.
        uint64_t inactive_file = 0;
        {
            std::ifstream st(dir + "/memory.stat");
            std::string key;
            uint64_t val = 0;
            while (st >> key >> val) {
                if (key == "inactive_file") { inactive_file = val; break; }
            }
        }
        const uint64_t effective = current - std::min(inactive_file, current);
        const uint64_t remaining = (limit > effective) ? (limit - effective) : 0;
        if (remaining < budget) budget = remaining;
    }
    return budget;
#else
    return std::numeric_limits<uint64_t>::max();
#endif
}

static inline void fmt_gib(char* buf, size_t n, uint64_t v) {
    if (v == std::numeric_limits<uint64_t>::max())
        std::snprintf(buf, n, "no-limit");
    else
        std::snprintf(buf, n, "%.3f GiB", v / 1073741824.0);
}

static inline bool pinned_headroom_ok(uint64_t need_bytes, const char* context) {
    constexpr uint64_t kReserveBytes = 4ULL << 30;
    const uint64_t need = ple_page_round_up(need_bytes);
    const uint64_t avail = host_mem_available_bytes();
    const uint64_t cg = cgroup_mem_remaining_bytes();
    const uint64_t budget = std::min(avail, cg);
    const bool ok = need <= budget && (budget - need) >= kReserveBytes;
    char need_s[32], reserve_s[32], budget_s[32], avail_s[32], cg_s[32];
    fmt_gib(need_s, sizeof(need_s), need);
    fmt_gib(reserve_s, sizeof(reserve_s), kReserveBytes);
    fmt_gib(budget_s, sizeof(budget_s), budget);
    fmt_gib(avail_s, sizeof(avail_s), avail);
    fmt_gib(cg_s, sizeof(cg_s), cg);
    std::fprintf(stderr,
        "[memcheck] %s: need=%s (+%s reserve) budget=%s (MemAvailable=%s, cgroup=%s) -> %s\n",
        context, need_s, reserve_s, budget_s, avail_s, cg_s,
        ok ? "ok" : "INSUFFICIENT");
    return ok;
}

static inline bool alloc_numa_interleaved_mapped(uint8_t** out_host, size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
#if defined(SYS_mbind)
        unsigned long nodemask = ~0UL;
        (void)syscall(SYS_mbind, p, bytes, 3 /* MPOL_INTERLEAVE */, &nodemask, 64UL, 0U);
#endif
        // Fault pages in parallel across physical CPUs (interleaves across all NUMA nodes even if seccomp blocks mbind!)
        auto pcpus = discover_physical_cpus();
        int n_touch = std::min(4, std::max(1, (int)pcpus.size()));
        const size_t chunk = (bytes + (size_t)n_touch - 1) / (size_t)n_touch;
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_touch; ++ti) {
            int pin_cpu = pcpus.empty() ? -1 : pcpus[(size_t)ti * pcpus.size() / (size_t)n_touch];
            ths.emplace_back([p, bytes, ti, n_touch, pin_cpu]() {
                if (pin_cpu >= 0) pin_current_thread_cpu(pin_cpu);
                volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(p);
                // Stride by 2 MiB stripes across threads -> 25/25/25/25 NUMA balance!
                const size_t stripe = 2ULL << 20;
                for (size_t base = (size_t)ti * stripe; base < bytes; base += (size_t)n_touch * stripe) {
                    size_t end = std::min(bytes, base + stripe);
                    for (size_t off = base; off < end; off += 4096) vp[off] = 0;
                }
            });
        }
        (void)chunk;
        for (auto& th : ths) th.join();
        const cudaError_t reg_err =
            cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (reg_err == cudaSuccess) {
            *out_host = reinterpret_cast<uint8_t*>(p);
            return true;
        }
        std::fprintf(stderr, "cudaHostRegister(%zu bytes) failed: %s\n",
                     bytes, cudaGetErrorString(reg_err));
        (void)cudaGetLastError();
        munmap(p, bytes);
        if (reg_err == cudaErrorMemoryAllocation) {
            // Do not retry the same size through cudaHostAlloc: it would be
            // handed the same overcommit and fail the same way.
            return false;
        }
    }
#endif
    return cudaHostAlloc(out_host, bytes, cudaHostAllocMapped) == cudaSuccess;
}


// ============================================================================
// TP2 Stage A PLE NUMA0 first-touch + single cudaHostRegister allocator/logging
// ============================================================================
struct Tp2PleVmaInfo {
    uintptr_t start = 0, end = 0;
    bool found = false;
    long long n0_pages = 0, n1_pages = 0;
    long long anon_huge_kb = 0, rss_kb = 0, size_kb = 0, locked_kb = 0;
    std::string numa_line;
};

static bool tp2_read_vma_info(void* ptr, Tp2PleVmaInfo& info) {
#if defined(__linux__)
    info = Tp2PleVmaInfo{};
    uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            std::istringstream iss(line);
            std::string range;
            if (!(iss >> range)) continue;
            size_t dash = range.find('-');
            if (dash == std::string::npos) continue;
            uintptr_t s = 0, e = 0;
            try {
                s = std::stoull(range.substr(0, dash), nullptr, 16);
                e = std::stoull(range.substr(dash + 1), nullptr, 16);
            } catch (...) { continue; }
            if (s <= a && a < e) { info.start = s; info.end = e; info.found = true; break; }
        }
    }
    if (!info.found) return false;
    {
        std::ifstream f("/proc/self/numa_maps");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream iss(line);
            std::string tok;
            if (!(iss >> tok)) continue;
            uintptr_t s = 0;
            try { s = std::stoull(tok, nullptr, 16); } catch (...) { continue; }
            if (s != info.start) continue;
            info.numa_line = line;
            while (iss >> tok) {
                if (tok.rfind("N0=", 0) == 0) info.n0_pages += std::stoll(tok.substr(3));
                else if (tok.rfind("N1=", 0) == 0) info.n1_pages += std::stoll(tok.substr(3));
            }
            break;
        }
    }
    {
        std::ifstream f("/proc/self/smaps");
        std::string line;
        bool in = false;
        while (std::getline(f, line)) {
            if (line.find('-') != std::string::npos && line.find(' ') != std::string::npos) {
                std::istringstream iss(line);
                std::string range;
                if (iss >> range) {
                    size_t dash = range.find('-');
                    uintptr_t s = 0;
                    bool valid = dash != std::string::npos;
                    if (valid) { try { s = std::stoull(range.substr(0, dash), nullptr, 16); } catch (...) { valid = false; } }
                    if (valid) {
                        if (s == info.start) in = true;
                        else if (in) break;
                    }
                }
            }
            if (!in) continue;
            auto parse_kb = [&](const char* key, long long& dst) {
                if (line.rfind(key, 0) == 0) {
                    std::istringstream iss(line.substr(std::strlen(key)));
                    long long v = 0;
                    if (iss >> v) dst = v;
                }
            };
            parse_kb("Size:", info.size_kb);
            parse_kb("Rss:", info.rss_kb);
            parse_kb("AnonHugePages:", info.anon_huge_kb);
            parse_kb("Locked:", info.locked_kb);
        }
    }
    return true;
#else
    (void)ptr; (void)info; return false;
#endif
}

static bool tp2_set_mempolicy_mode(int mode, unsigned long mask) {
#if defined(__linux__) && defined(SYS_set_mempolicy)
    if (mode == MPOL_DEFAULT) {
        return syscall(SYS_set_mempolicy, MPOL_DEFAULT, nullptr, 0UL) == 0;
    }
    return syscall(SYS_set_mempolicy, mode, &mask, sizeof(mask) * 8) == 0;
#else
    (void)mode; (void)mask; return false;
#endif
}

static void tp2_log_ple_vma(const char* tag, void* ptr, size_t bytes) {
    Tp2PleVmaInfo vi;
    bool ok = tp2_read_vma_info(ptr, vi);
    long long rlim_cur = -1;  // numeric fallback when rlimit is unavailable
    unsigned long long avail_kb = 0, swap_free_kb = 0;
#if defined(__linux__)
    {
        struct rlimit rl{};
        (void)getrlimit(RLIMIT_MEMLOCK, &rl);
        rlim_cur = (long long)rl.rlim_cur;
    }
    avail_kb = host_mem_available_bytes() / 1024ULL;
    {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("SwapFree:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                iss >> swap_free_kb;
            }
        }
    }
#endif
    if (ok) {
        std::printf("[TP2][PLE] %s ptr=%p bytes=%zu N0_pages=%lld N1_pages=%lld "
                    "AnonHugePages_kB=%lld Rss_kB=%lld Size_kB=%lld Locked_kB=%lld "
                    "MemAvailable_kB=%llu SwapFree_kB=%llu RLIMIT_MEMLOCK=%lld\n",
                    tag, ptr, bytes, vi.n0_pages, vi.n1_pages, vi.anon_huge_kb,
                    vi.rss_kb, vi.size_kb, vi.locked_kb, avail_kb, swap_free_kb,
                    rlim_cur);
    } else {
        std::printf("[TP2][PLE] %s ptr=%p bytes=%zu vma_info=MISSING\n", tag, ptr, bytes);
    }
    std::fflush(stdout);
}

static bool alloc_tp2_ple_numa0_mapped(uint8_t** out_host, size_t bytes) {
#if defined(__linux__)
    auto map_touch = [&](bool nohuge) -> void* {
        if (!tp2_set_mempolicy_mode(MPOL_BIND, 1UL)) {
            std::fprintf(stderr, "[TP2][PLE] set_mempolicy(MPOL_BIND,node0) failed: %s\n",
                         std::strerror(errno));
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::fprintf(stderr, "[TP2][PLE] mmap(%zu) failed: %s\n", bytes, std::strerror(errno));
            tp2_set_mempolicy_mode(MPOL_DEFAULT, 0);
            return nullptr;
        }
#if defined(SYS_mbind)
        {
            unsigned long nodemask = 1UL;
            (void)syscall(SYS_mbind, p, bytes, MPOL_BIND, &nodemask, 64UL, 0U);
        }
#endif
        if (nohuge) {
            int mrc = madvise(p, bytes, MADV_NOHUGEPAGE);
            std::printf("[TP2][PLE] fallback madvise(MADV_NOHUGEPAGE) rc=%d\n", mrc);
            std::fflush(stdout);
        }
        volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(p);
        for (size_t off = 0; off < bytes; off += 4096) vp[off] = 0;
        tp2_set_mempolicy_mode(MPOL_DEFAULT, 0);
        return p;
    };
    void* p = map_touch(false);
    if (!p) return false;
    Tp2PleVmaInfo pre;
    tp2_read_vma_info(p, pre);
    tp2_log_ple_vma("first_touch", p, bytes);
    if (pre.n1_pages > 0) {
        std::printf("[TP2][PLE] WARNING THP migration to NUMA1 detected (N1_pages=%lld > 0); "
                    "falling back to MADV_NOHUGEPAGE\n", pre.n1_pages);
        std::fflush(stdout);
        munmap(p, bytes);
        p = map_touch(true);
        if (!p) return false;
        tp2_log_ple_vma("first_touch_nohuge", p, bytes);
    }
    const cudaError_t reg_err =
        cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (reg_err != cudaSuccess) {
        std::fprintf(stderr, "[TP2][PLE] cudaHostRegister(%zu, Portable|Mapped) failed: %s (%d)\n",
                     bytes, cudaGetErrorString(reg_err), (int)reg_err);
        (void)cudaGetLastError();
        munmap(p, bytes);
        return false;
    }
    tp2_log_ple_vma("after_register", p, bytes);
    *out_host = reinterpret_cast<uint8_t*>(p);
    return true;
#else
    (void)out_host; (void)bytes; return false;
#endif
}

// ============================================================================
// Experiment 6: sm_75 greedy DFlash2 leaf-first tree runtime helpers
// ============================================================================
// Calibration tables kLeaf{Nm,Hm,Na,Ha}: smoothed per-depth confidence-bin
// hit rates for main and side leaf candidates. Source: calibration panel
// trace collected 2026-12-16 (14 prompts × 127 decode positions = 1778
// positions, 5342 reachable prefix pairs; main hits 3783, side hits 537),
// calibration panel only; validation/blind sets were not used. Bins
// b=min(9,floor(10p)), h=(Hm+30p)/(Nm+30),
// f=min(h,1-h,(Ha+30p_alt)/(Na+30)).
static const int kLeafNm[7][10] = {
    {0, 30, 101, 125, 139, 160, 136, 139, 153, 795},
    {0, 15,  53,  85,  99,  91,  81,  85, 103, 576},
    {0,  3,  34,  40,  57,  62,  58,  66,  73, 415},
    {0,  0,  19,  29,  40,  36,  41,  43,  43, 329},
    {0,  0,   6,  20,  17,  32,  22,  24,  47, 255},
    {0,  1,   3,  10,  14,  21,  19,  15,  29, 207},
    {0,  1,   4,   8,  13,   9,  21,  13,  20, 157},
};
static const int kLeafHm[7][10] = {
    {0,  4, 15, 30, 39, 66, 78, 86, 115, 764},
    {0,  2,  7, 17, 33, 48, 38, 50,  74, 544},
    {0,  0,  6,  6, 22, 32, 30, 42,  52, 394},
    {0,  0,  1,  6, 15, 18, 17, 27,  32, 310},
    {0,  0,  1,  5,  4, 13,  9, 15,  36, 238},
    {0,  0,  0,  1,  6,  7, 14, 10,  16, 194},
    {0,  0,  1,  1,  5,  3, 13,  6,  15, 150},
};
static const int kLeafNa[7][10] = {
    {973, 405, 254, 105, 41, 0, 0, 0, 0, 0},
    {691, 230, 176,  68, 23, 0, 0, 0, 0, 0},
    {485, 163,  99,  47, 14, 0, 0, 0, 0, 0},
    {370,  89,  82,  35,  4, 0, 0, 0, 0, 0},
    {304,  52,  52,  10,  5, 0, 0, 0, 0, 0},
    {227,  44,  32,  13,  3, 0, 0, 0, 0, 0},
    {172,  36,  20,  16,  2, 0, 0, 0, 0, 0},
};
static const int kLeafHa[7][10] = {
    {20, 60, 46, 43, 22, 0, 0, 0, 0, 0},
    {24, 35, 31, 22, 11, 0, 0, 0, 0, 0},
    {12, 25, 21, 18,  6, 0, 0, 0, 0, 0},
    {16, 19, 19, 11,  1, 0, 0, 0, 0, 0},
    {12,  6, 12,  1,  1, 0, 0, 0, 0, 0},
    { 9,  8,  6,  1,  2, 0, 0, 0, 0, 0},
    { 2,  4,  6,  4,  1, 0, 0, 0, 0, 0},
};

struct LeafCand {
    float w;
    int j;
    int side; // 0=main, 1=side
    int64_t tok;
};

static inline float leaf_int_to_float(int u) {
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Builds the selected leaf-first DFS tree. mode 1=B (T from confidence selector),
// mode 2=C (T in {2,4,6,8} maximizing (1+sum top T-1 weights)/cost[T]).
// Contract (M9): on every return tok_out[0..7] and node_is_side[0..7] are
// initialized to 0/false; tok_out is valid only when has_side == true.
// Ordering invariant (M7): a selected side leaf is emitted immediately BEFORE
// its sibling main child (same parent) in DFS pre-order, because
// k_gdn_recurrence_iq_leaf identifies a side node via parent[bi+1]==parent[bi].
// Do not change this emission order without updating that kernel.
static void leaf_build_tree(const int* vi, const int64_t* block8, int mode,
                            int& T_out, TreeSpecIQ& tree, int64_t tok_out[8],
                            bool& has_side, bool node_is_side[8]) {
    float p[7], palt[7], h[7], f[6];
    for (int j = 0; j < 7; ++j) {
        p[j] = leaf_int_to_float(vi[1 + j]);
        palt[j] = leaf_int_to_float(vi[15 + j]);
    }
    for (int j = 0; j < 7; ++j) {
        int bm = std::min(9, std::max(0, (int)(10.0f * p[j])));
        h[j] = (kLeafHm[j][bm] + 30.0f * p[j]) / (float)(kLeafNm[j][bm] + 30);
        if (j < 6) {
            int ba = std::min(9, std::max(0, (int)(10.0f * palt[j])));
            float fa = (kLeafHa[j][ba] + 30.0f * palt[j]) / (float)(kLeafNa[j][ba] + 30);
            f[j] = std::min(h[j], std::min(1.0f - h[j], fa));
        }
    }
    LeafCand cand[13];
    int nc = 0;
    float cum = 1.0f;
    for (int j = 0; j < 7; ++j) {
        cand[nc++] = {cum * h[j], j, 0, block8[1 + j]};
        if (j < 6) {
            int64_t side_tok = (int64_t)vi[8 + j];
            // Overlapping LM-head tiles can yield the main token as the
            // second candidate; do not rank that duplicate side leaf.
            if (side_tok != block8[1 + j]) {
                cand[nc++] = {cum * f[j], j, 1, side_tok};
            }
        }
        cum *= h[j];
    }
    std::stable_sort(cand, cand + nc, [](const LeafCand& a, const LeafCand& b) {
        if (a.w != b.w) return a.w > b.w;
        if (a.j != b.j) return a.j < b.j;
        return a.side < b.side;
    });
    int T = 8;
    if (mode == 1) {
        T = vi[0];
        if (!(T == 2 || T == 4 || T == 6 || T == 8)) T = 8;
    } else {
        static const int Ts[4] = {2, 4, 6, 8};
        float best = -1.0f;
        int bestT = 2;
        for (int k = 0; k < 4; ++k) {
            int t = Ts[k];
            float sw = 0.0f;
            for (int i = 0; i < t - 1; ++i) sw += cand[i].w;
            float rate = (1.0f + sw) / kLeafCostMs(k);
            if (rate > best) { best = rate; bestT = t; }
        }
        T = bestT;
    }
    T_out = T;
    has_side = false;
    bool msel[7] = {false,false,false,false,false,false,false};
    bool ssel[6] = {false,false,false,false,false,false};
    for (int i = 0; i < T - 1; ++i) {
        if (cand[i].side) {
            if (cand[i].j < 6) ssel[cand[i].j] = true;
            has_side = true;
        } else {
            msel[cand[i].j] = true;
        }
    }
    // M9: initialize outputs before any early return; valid iff has_side.
    for (int i = 0; i < 8; ++i) { tok_out[i] = 0; node_is_side[i] = false; }
    if (!has_side) return;

    int m = 0;
    for (int j = 0; j < 7; ++j) if (msel[j]) m = j + 1;
    int par[8], dep[8];
    int64_t tk[8];
    bool sd[8];
    int nn = 0;
    par[0] = -1; dep[0] = 0; tk[0] = block8[0]; sd[0] = false; nn = 1;
    int parent_idx = 0, depth = 0;
    for (int j = 0; j < m; ++j) {
        if (j < 6 && ssel[j]) {
            if (nn >= 8) break;
            int idx = nn++;
            par[idx] = parent_idx; dep[idx] = depth + 1;
            tk[idx] = (int64_t)vi[8 + j]; sd[idx] = true;
            // M7 invariant: the side leaf above is followed immediately by
            // its sibling main child (par[midx] == par[idx] == parent_idx);
            // k_gdn_recurrence_iq_leaf relies on this adjacency.
        }
        if (nn >= 8) break;
        int midx = nn++;
        par[midx] = parent_idx; dep[midx] = depth + 1;
        tk[midx] = block8[1 + j]; sd[midx] = false;
        parent_idx = midx;
        depth++;
    }
    if (nn != T) { has_side = false; T_out = T; return; }

    TreeSpecIQ tr{};
    for (int b = 0; b < 8; ++b) {
        tr.parent[b] = (int8_t)-1;
        tr.depth[b] = 0;
        tr.branch_slot[b] = (int8_t)-1;
        tr.leaf_id[b] = 0;
        tr.node_leaf[b] = (int8_t)-1;
    }
    int ch_cnt[8] = {0,0,0,0,0,0,0,0};
    for (int b = 1; b < nn; ++b) ch_cnt[par[b]]++;
    int next_bslot = 0, is_lin = 1;
    for (int b = 0; b < nn; ++b) {
        tr.parent[b] = (int8_t)par[b];
        tr.depth[b] = (int8_t)dep[b];
        if (b > 0 && par[b] != b - 1) is_lin = 0;
        tr.branch_slot[b] = (ch_cnt[b] >= 2) ? (int8_t)(next_bslot++) : (int8_t)-1;
        if (b == 0) {
            tr.mask[0] = 1u;
            tr.anc[0][0] = 0;
            for (int k = 1; k < 8; ++k) tr.anc[0][k] = 0;
        } else {
            int pb = par[b];
            tr.mask[b] = (uint16_t)(tr.mask[pb] | (1u << b));
            for (int k = 0; k < dep[b]; ++k) tr.anc[b][k] = tr.anc[pb][k];
            tr.anc[b][dep[b]] = (int8_t)b;
            for (int k = dep[b] + 1; k < 8; ++k) tr.anc[b][k] = 0;
        }
        int dd = dep[b];
        tr.ple_prev[b][0] = (dd >= 2) ? tr.anc[b][dd - 2] : (int8_t)(dd - 2);
        tr.ple_prev[b][1] = (dd >= 1) ? tr.anc[b][dd - 1] : (int8_t)(dd - 1);
        tr.gdn_anc[b][0]  = (dd >= 3) ? tr.anc[b][dd - 3] : (int8_t)(dd - 3);
        tr.gdn_anc[b][1]  = (dd >= 2) ? tr.anc[b][dd - 2] : (int8_t)(dd - 2);
        tr.gdn_anc[b][2]  = (dd >= 1) ? tr.anc[b][dd - 1] : (int8_t)(dd - 1);
        tr.ple_anc[b][0]  = (int8_t)(dd - 9);
        tr.ple_anc[b][1]  = (dd >= 6) ? tr.anc[b][dd - 6] : (int8_t)(dd - 6);
        tr.ple_anc[b][2]  = (dd >= 3) ? tr.anc[b][dd - 3] : (int8_t)(dd - 3);
    }
    int nl = 0;
    for (int b = 0; b < nn; ++b) {
        if (ch_cnt[b] == 0) {
            int lid = nl++;
            tr.leaf_id[lid] = (int8_t)b;
            int u = b;
            while (u >= 0 && tr.node_leaf[u] < 0) {
                tr.node_leaf[u] = (int8_t)lid;
                u = (int)tr.parent[u];
            }
        }
    }
    tr.n_leaves = (int8_t)nl;
    tr.is_linear = (int8_t)is_lin;
    tree = tr;
    for (int b = 0; b < nn; ++b) { tok_out[b] = tk[b]; node_is_side[b] = sd[b]; }
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf
);

struct Tp2PleGate {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t ready_seq = 0;
    uint64_t rank1_failed_ack = 0;
    bool failed = false;
    std::string error;
};

struct Qwen4IQEngine {
    cudaStream_t stream      = nullptr;
    cudaStream_t stream_aux  = nullptr;
    cudaStream_t stream_copy = nullptr;
    cudaEvent_t  ev_fork     = nullptr;
    cudaEvent_t  ev_join     = nullptr;
    cudaEvent_t  ev_pf_start = nullptr, ev_pf_stop = nullptr;
    cudaEvent_t  ev_dma[2]{};
    cudaEvent_t  ev_comp[2]{};
    cudaEvent_t  ev_adapt_dma = nullptr;
    cudaEvent_t  ev_stage_fork = nullptr;
    cudaEvent_t  ev_stage_join = nullptr;
    bool         adapt_dma_pending = false;
    bool         debug_log = false;       // Q4SM_DEBUG: verbose diagnostics
    bool         serve_stdin_mode = false; // set by CLI before init() for histogram gating
    bool         reset_sync_all = false;  // Q4SM_RESET_SYNC_ALL: diagnostic stream joins
    bool         pf_event_timing = false; // Q4SM_PF_EVENT: cudaEvent around prefill()
    bool         merged_par_shared_warned = false;
    int          uva_cold_min = 2;
    int          gpu_cold_pct = 75;
    const uint8_t** d_dec_exp_ptrs = nullptr;
    int*         d_gpu_cold_ids    = nullptr;
    struct CapBucket { size_t cap = 0; std::vector<int> slots; };
    std::vector<CapBucket> cap_buckets;
    cublasHandle_t cublas_h  = nullptr;
    void* d_cublas_ws = nullptr;
    int max_seq = 65536;
    int max_groups = 16384;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256;
    int max_verify_T = 8;
    int idx_batch = 64;
    int num_sms = 82;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool force_embed_uva = false;
    bool force_sm75_mmq = false;
    bool is_sm75 = false;
    // Optional opt-in PP2 prototype stage (set before init(); false => unchanged
    // single-card path). Stage 0 owns layers [0,20), PLE and embedding; stage 1
    // owns layers [20,40), input norm, output HC and LM head.
    static constexpr int PP2_SPLIT_LAYER = 20;
    bool pp2_stage_mode = false;
    int  pp2_stage = -1;             // 0 or 1
    int  pp2_layer_begin = 0;
    int  pp2_layer_end = NUM_LAYERS;
    int  cuda_device = 0;            // device on which init() ran
    // TP2 Stage A (per-rank sharded weights, direct-push NVLink protocol)
    bool tp2_mode = false;
    int  tp2_rank = -1;
    bool tp2_q8_gu_requested = false;  // Q4SM_TP2_Q8_STILE=gu|gu+dn
    bool tp2_q8_dn_requested = false;  // Q4SM_TP2_Q8_STILE=gu+dn
    bool tp2_q6_gu_requested = false;  // Q4SM_TP2_Q6_STILE=gu|gu+dn (default gu+dn under --tp2)
    bool tp2_q6_dn_requested = false;  // Q4SM_TP2_Q6_STILE=gu+dn (default gu+dn under --tp2)
    bool tp2_q6_stile_explicit = false; // Q4SM_TP2_Q6_STILE was explicitly set
    uint8_t* d_tp2_inbox = nullptr;
    uint64_t* d_tp2_ready = nullptr;
    uint64_t* d_tp2_consumed = nullptr;
    uint64_t* d_tp2_seq = nullptr;
    uint64_t* d_tp2_cur_seq = nullptr;
    unsigned long long* d_tp2_err = nullptr;
    unsigned long long* h_tp2_err_pin = nullptr;
    uint8_t* tp2_peer_inbox = nullptr;
    uint64_t* tp2_peer_ready = nullptr;
    uint64_t* tp2_peer_consumed = nullptr;
    float* tp2_peer_sk2_part = nullptr;
    __nv_bfloat16* tp2_peer_dn_full = nullptr;
    __nv_bfloat16* tp2_peer_ple_emb = nullptr;
    __nv_bfloat16* d_tp2_gdn_qkvz_compact = nullptr;
    float* d_tp2_gdn_ba_local = nullptr;
    __nv_bfloat16* d_tp2_dn_full = nullptr;
    block_q8_1* d_tp2_gu_local_canon = nullptr;
    Tp2LmPair* d_tp2_lm_local = nullptr;
    Tp2LmPair* d_tp2_lm_topk_local = nullptr;
    bool tp2_capture_no_warmup = false;
    bool tp2_verify_only = false;    // TP2 rank0 verify/commit support without drafter weights
    bool tp2_prefill_defer_err = false;  // TP2 CMD_PREFILL: controller collects err/seq itself (EXP-013 P1-5)
    bool tp2_no_leaf_gdn = false;  // Q4SM_TP2_NO_LEAF_GDN=1: force snapshot tree GDN kernel (EXP-013 opt fallback)
    bool tp2_no_lm_prefetch = false;  // Q4SM_TP2_NO_LM_PREFETCH=1: disable sm75 Q6_K LM prefetch (EXP-013 opt A/B)
    bool tp2_no_fuse_draft = false;  // Q4SM_TP2_NO_FUSE_DRAFT=1: separate COMMIT/DRAFT phases (EXP-013 opt A/B)
    bool graph_df_draft_leaf_ok = false;
    bool pp2_verify_only = false;    // stage0 verify graph/commit support without drafter weights
    bool sm75_eager_verify = false;
    int  sm75_verify_T = 0; // 0 = adaptive linear verify width on sm_75
    // Defaults reproduce the op8 benchmark configuration (GU D, CONF_T=1,
    // leaf C, merged MoE 16 slices). Legacy GU, confidence, leaf-first,
    // merged-window and fixed-width verification settings can be selected
    // via Q4SM_SM75_GU_MODE=A, Q4SM_SM75_CONF_T=0, Q4SM_SM75_LEAF_MODE=A,
    // Q4SM_MOE_MERGE=8, Q4SM_SM75_VERIFY_T=8; those overrides are not a
    // full rollback of the other changes in this release.
    bool sm75_conf_T_mode = true;    // confidence-based verify T (Q4SM_SM75_CONF_T)
    bool sm75_no_extra_mode = false; // suppress add_df_extra (Q4SM_SM75_NO_EXTRA)
    uint64_t sm75_conf_T_counts[9]{}; // selected T frequency (2,4,6,8)
    int sm75_gu_mode = 3;  // GU geometry A=0/B=1/C=2/D=3 (Q4SM_SM75_GU_MODE)
    bool sm75_teach_mode = false; // TEACH non-speed trace mode (Q4SM_SM75_TEACH)
    bool sm75_debug_extra = false; // Q4SM_SM75_DEBUG_EXTRA diagnostic print
    int sm75_leaf_mode = 2; // leaf-first tree: 0=A/off, 1=B, 2=C
    bool sm75_leaf_sel_now = false;
    uint64_t sm75_leaf_steps = 0, sm75_leaf_tree_steps = 0;
    uint64_t sm75_leaf_side_selected = 0, sm75_leaf_side_accepted_steps = 0;
    uint64_t sm75_leaf_side_accepted_nodes = 0;
    bool router_hist_enabled = false; // optional verify router n_active histogram
    std::string router_hist_out_path;
    unsigned int* d_router_hist = nullptr;
    std::vector<unsigned int> h_router_hist;
    std::vector<uint64_t> router_hist_total;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    float df_conf_thresh = 0.0f;

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4/8: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (compact ~108 MiB @ 98K vocab!)
    bool     df_lm_q4_compact = false;
    size_t   df_lm_q4_bytes   = 0;
    // sm_75 dynamic high-ID shortlist: extra 16-row LM-head tiles containing
    // prompt/history tokens >= df_vocab_limit (full Q4 LM tiles are resident).
    int* d_df_extra_tiles = nullptr;
    int* d_df_num_extra   = nullptr;
    int* h_df_extra_tiles = nullptr;
    int* h_df_num_extra   = nullptr;
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on <=12GB GPUs)
    uint8_t* d_exp_uva_dev  = nullptr;

    // Wave 9: Hybrid CPU+GPU Co-Execution, Dynamic Adaptive VRAM Expert Cache & DMA-Staged Prefill (<=12GB GPUs!)
    static constexpr int PF_STAGE_CAP = 32;
    static constexpr int PF_TILE_CAP  = 2048;
    bool     hybrid_offload = false;
    uint8_t* d_phase_union  = nullptr; // Aliased scratch slab for <=16GB GPUs (saves ~380 MiB at pf_chunk=2048!)
    uint8_t* h_exp_all      = nullptr; // Full host pinned copy of all s8tc_stile experts (0 D2H on eviction!)
    const uint8_t* h_exp_host_ptrs[NUM_LAYERS * NUM_EXPERTS]{};
    const uint8_t* h_ptrs_mirror[NUM_LAYERS][NUM_EXPERTS]{};
    uint8_t  h_exp_in_vram[NUM_LAYERS * NUM_EXPERTS]{};
    uint8_t* d_exp_in_vram  = nullptr; // [40 * 256]
    int32_t* d_step_exp_hits= nullptr; // [40 * 256]
    int32_t  h_step_exp_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int32_t  h_pf_prompt_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int      exp_vram_slot[NUM_LAYERS * NUM_EXPERTS]{};
    float    exp_ema[NUM_LAYERS * NUM_EXPERTS]{};
    size_t   exp_blob_size[NUM_LAYERS * NUM_EXPERTS]{};
    std::vector<int>    slot_owner;
    std::vector<size_t> slot_byte_off;
    std::vector<size_t> slot_cap;
    uint8_t*        d_pf_stage[2]{};
    const uint8_t** d_pf_stage_ptrs[2]{};
    const uint8_t** h_pf_stage_ptrs[2]{};
    int*     d_pf_tile_exp[2]{};
    int*     d_pf_tile_start[2]{};
    int*     d_pf_tile_cnt[2]{};
    int*     d_pf_n_tiles[2]{};
    int*     h_pf_exp_off   = nullptr;
    int*     h_pf_hot_buf   = nullptr; // pinned [3 * 1024 + 1] for HOT work-tiles (disjoint from cold double-buf!)
    int*     h_pf_tile_buf[2]{}; // pinned [3 * 1024 + 1] per cold staging buffer
    HybridMoEDoorbell* h_doorbell = nullptr;
    HybridMoEDoorbell* d_doorbell = nullptr;
    uint32_t* d_doorbell_seq     = nullptr;
    uint32_t* d_doorbell_exp_seq = nullptr;
    HybridCpuMoEPool cpu_pool;
    int adapt_step_ctr = 0;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE table (IQ4_NL/Q8_0/BF16/F16 in pinned host RAM;
    // size and element type come from the validated GGUF at load time)
    uint8_t* h_ple_uva      = nullptr;
    const uint8_t* d_ple_base = nullptr;      // device base for every type
    PleDesc ple_desc{};                       // validated before the allocation
    bool ple_direct_mode = false;
    size_t ple_cache_mb = 256;
    unsigned ple_prefetch_threads = 4;
    PleDirectReader ple_direct_reader;
    int64_t* d_ple_rows = nullptr;
    int64_t* h_ple_rows = nullptr;
    size_t ple_rows_capacity = 0;
    uint8_t* h_ple_stage = nullptr;
    const uint8_t* d_ple_stage = nullptr;
    size_t ple_stage_capacity = 0;
    Tp2PleGate* tp2_ple_gate = nullptr;
    uint64_t tp2_ple_seq = 0;
    int64_t h_ple_mult[3]{};
    int64_t h_ple_offs[PLE_NUM_HEADS]{};
    int64_t h_ple_vsz[PLE_NUM_HEADS]{};
    // Dictionaries captured from the .q4iq H2D staging buffer (one flag each).
    bool has_ple_mult = false, has_ple_offs = false, has_ple_vsz = false;
#ifdef _WIN32
    WinMmapUVA win_ple_mmap;
    WinMmapUVA win_embed_mmap;
    WinMmapUVA win_df_pred_mmap;
    WinMmapUVA win_df_succ_mmap;
#endif

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Prefix checkpoints are rank-local: TP2 ranks independently snapshot their
    // 16-head GDN state, then the pair controller only restores a position cached
    // on both ranks. The QSA KV arrays themselves remain resident in-place.
    int prefix_cache_slots = 0;
    int forced_prefix_pos = -1;
    uint64_t prefix_cache_reused = 0, prefix_cache_prefilled = 0;
    HybridPrefixCache<8192, HC_DIM, NUM_QSA_LAYERS, DF_SLIDING_WIN, DF_NUM_LAYERS> prefix_cache;
    // The QSA KV tensors are not duplicated into each checkpoint. Track the
    // exact prompt currently resident in those tensors and only reuse a saved
    // recurrent checkpoint when its KV prefix is still resident verbatim.
    std::vector<int64_t> prefix_cache_resident_ids;

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    float* d_gdn_preconv[30]{};           // [8, 8192]
    float** d_gdn_conv_ptrs = nullptr;
    float** d_gdn_preconv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_qkvz_save_ptrs = nullptr;
    float** d_gdn_ba_save_ptrs = nullptr;
    const float** d_gdn_neg_A_ptrs = nullptr;
    const float** d_gdn_dt_bias_ptrs = nullptr;
    float** d_gdn_state_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [8, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]
    // Wave 24D: All-10-layer QSA pointer arrays + speculative tree indexer buffer (<2 KB VRAM!)
    void** d_k_cache_ptrs = nullptr;
    void** d_v_cache_ptrs = nullptr;
    half** d_k_scales_ptrs = nullptr;
    half** d_v_scales_ptrs = nullptr;
    __nv_bfloat16** d_idx_tail_ptrs = nullptr;
    __nv_bfloat16** d_idx_raw_save_ptrs = nullptr;
    int8_t** d_idx_k_grp_ptrs = nullptr;
    float**  d_idx_k_sc_ptrs = nullptr;
    const float** d_idx_kn_ptrs = nullptr;
    int8_t* d_idx_spec_k_s8 = nullptr; // [8, 128]
    float*  d_idx_spec_k_sc = nullptr; // [8]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [max_verify_T]
    // Exact Qwen4 top-k / top-p / temp sampling buffers (allocated only when enable_sampling==true)
    bool     enable_sampling = false;
    q4_sample::SampleConfig sample_cfg;
    float*   d_sample_logits = nullptr; // [max_verify_T, VOCAB_SIZE]
    float*   d_topk_part_v   = nullptr; // [max_verify_T, 64 * 64]
    int*     d_topk_part_i   = nullptr; // [max_verify_T, 64 * 64]
    float*   d_topk_v        = nullptr; // [max_verify_T, 64]
    int*     d_topk_i        = nullptr; // [max_verify_T, 64]
    float*   h_topk_v_pin    = nullptr; // [max_verify_T, 64]
    int*     h_topk_i_pin    = nullptr; // [max_verify_T, 64]
    int*     d_pos        = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;
    // Q4SM-44: lossless Q8_1 panel scratch for the packed SK4 full-tile
    // specialization, one slot per stream (0 = stream, 1 = stream_aux) so
    // concurrent main/aux matmuls never share a panel. Capacity covers
    // K <= 8192 (256 blocks) x B <= 64 (8 token groups of 8).
    static constexpr int SK4_PANEL_WORDS_CAP = 256 * 8 * 64;
    static constexpr int SK4_PANEL_DS_CAP = 256 * 8 * 8;
    uint32_t* d_sk4_panel_words = nullptr;
    half2* d_sk4_panel_ds = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr, *d_ple_gvn_pf = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    // Q4SM-43/45 merged-slice MoE arena: window of merge_slices x <=64-row
    // slices processed pre-MoE slice-by-slice, then one merged GU/DN over
    // the concatenated lists, split plain (count <= thresh) / pf (>) per
    // projection. All buffers sized for W = merge_slices * 64 rows.
    int merge_slices = 16; // Q4SM_MOE_MERGE slices per window (0/4/8/16; default 16 on sm_75, VRAM fallback 16->8->4->off)
    int merge_slices_requested = 16, merged_arena_slices_actual = 0;
    size_t merged_arena_bytes_actual = 0;
    int merged_windows_run = 0, merged_slices_run = 0; // per-prefill() proof the merged path ran (S3 gate)
    int pf_gu_thresh = 16, pf_dn_thresh = 16;
    bool merged_stile_ok = false;
    int64_t* d_mg_tok_ids = nullptr;
    __nv_bfloat16 *d_mg_hyper = nullptr, *d_mg_normed = nullptr, *d_mg_sh_out = nullptr, *d_mg_taps = nullptr;
    __nv_bfloat16* d_mg_mixed = nullptr;
    block_q8_1 *d_mg_q8 = nullptr, *d_mg_q8_8192 = nullptr, *d_mg_inter = nullptr;
    // B1: per-slice shared-expert scratch in the merged arena (disjoint from
    // phase-union attention/MoE buffers so stream_aux slices cannot race the
    // next slice on stream). Sized W = merge_slices * 64 rows.
    __nv_bfloat16 *d_mg_sh_g = nullptr, *d_mg_sh_u = nullptr, *d_mg_sh_act = nullptr;
    block_q8_1* d_mg_q8_512 = nullptr;
    float *d_mg_part8 = nullptr, *d_mg_topkw = nullptr, *d_mg_sh_gate = nullptr, *d_mg_inj_w = nullptr;
    int *d_mg_slice_off = nullptr, *d_mg_slice_tok = nullptr, *d_mg_slice_slot = nullptr;
    int *d_mg_win_off = nullptr, *d_mg_win_tok = nullptr, *d_mg_win_slot = nullptr;
    int *d_mg_plain_act_gu = nullptr, *d_mg_n_plain_gu = nullptr, *d_mg_plain_act_dn = nullptr, *d_mg_n_plain_dn = nullptr;
    int *d_mg_tile_exp_g = nullptr, *d_mg_tile_start_g = nullptr, *d_mg_tile_cnt_g = nullptr, *d_mg_n_tiles_g = nullptr;
    int *d_mg_tile_exp_d = nullptr, *d_mg_tile_start_d = nullptr, *d_mg_tile_cnt_d = nullptr, *d_mg_n_tiles_d = nullptr;
    float *d_hc_part4 = nullptr;
    float *d_sk2_part = nullptr; // Wave 8: [2, max_verify_T, 2048] Split-K=2 FP32 partials for gdn_out + attn_o
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    half  *d_df_q_rot = nullptr, *d_df_k_draft = nullptr;
    float *d_df_part_m = nullptr, *d_df_part_l = nullptr;
    int   *d_df_verify_len = nullptr, *h_df_verify_len_pin = nullptr;
    // Wave 24D: Lattice-DDTree + Suffix-Grafting buffers & config (<1 KB VRAM!)
    bool  use_tree         = true;
    float tree_temp        = 1.25f;
    float tree_temp_sample = 1.60f;
    float tree_decay       = 0.95f;
    int   tree_max_width   = 4;
    int   suffix_ngram     = 12;
    float tree_stop_p      = -1.0f; // <0 = auto (0.0 on full VRAM; 0.22 adaptive T in {4,6,8} on 8-12GB hybrid_offload!)
    TreeSpecIQ*   d_tree_spec    = nullptr;
    TreeSpecIQ*   h_tree_pin     = nullptr;
    int64_t*      h_df_block_pin = nullptr;
    float*        d_tree_temp    = nullptr;
    SuffixHintIQ* d_suf_hint     = nullptr;
    int8_t*       d_commit_path  = nullptr;

    // CUDA Graphs (0 CPU launch overhead for T=1/2/3/4/5/6/8/16/32/64/128, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t1_dense_s       = nullptr; // TP2 sampling LM-head graphs
    cudaGraphExec_t graph_t1_sparse_s      = nullptr;
    cudaGraphExec_t graph_t1v_dense        = nullptr; // T=1 verify (no state commit)
    cudaGraphExec_t graph_t1v_sparse       = nullptr;
    cudaGraphExec_t graph_t1v_dense_s      = nullptr;
    cudaGraphExec_t graph_t1v_sparse_s     = nullptr;
    cudaGraphExec_t graph_t2_dense         = nullptr;
    cudaGraphExec_t graph_t2_sparse        = nullptr;
    cudaGraphExec_t graph_t2_dense_s       = nullptr;
    cudaGraphExec_t graph_t2_sparse_s      = nullptr;
    cudaGraphExec_t graph_t3_dense         = nullptr;
    cudaGraphExec_t graph_t3_sparse        = nullptr;
    cudaGraphExec_t graph_t4_dense         = nullptr;
    cudaGraphExec_t graph_t4_sparse        = nullptr;
    cudaGraphExec_t graph_t4_dense_s       = nullptr;
    cudaGraphExec_t graph_t4_sparse_s      = nullptr;
    cudaGraphExec_t graph_t5_dense         = nullptr;
    cudaGraphExec_t graph_t5_sparse        = nullptr;
    cudaGraphExec_t graph_t6_dense         = nullptr;
    cudaGraphExec_t graph_t6_sparse        = nullptr;
    cudaGraphExec_t graph_t6_dense_s       = nullptr;
    cudaGraphExec_t graph_t6_sparse_s      = nullptr;
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t8_dense_s       = nullptr;
    cudaGraphExec_t graph_t8_sparse_s      = nullptr;
    cudaGraphExec_t graph_t4_tree_dense    = nullptr;
    cudaGraphExec_t graph_t4_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t6_tree_dense    = nullptr;
    cudaGraphExec_t graph_t6_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t8_tree_dense    = nullptr;
    cudaGraphExec_t graph_t8_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    cudaGraphExec_t graph_commit_tree[8]{};
    bool graphs_captured = false;

    int cur_pos = 0;
    int df_ctx_len = 0;
    // Actual contiguous absolute positions committed into the DFlash2 draft-KV
    // ring. Empty/unproven coverage has df_valid_lo > df_valid_hi.
    int df_valid_lo = 0;
    int df_valid_hi = -1;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // ========================================================================
    static void launch_raw_iq(const GMat& W, const block_q8_1* X_q8, void* Y, int B,
                              bool out_f32, bool allow_s8tc_drafter, cudaStream_t st) {
        if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
            int g = (W.N + 15) / 16;
            if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
            else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
            return;
        }
        if (B >= 2 && W.K == 2048 && W.N >= 512) {
            #define CALL_MMVQ_SX(GT) do { \
                int g = (W.N + 15) / 16; \
                if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
            } while (0)
            DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
            #undef CALL_MMVQ_SX
            return;
        }
        auto launch_mmvq = [&](auto b_tag) {
            constexpr int BT = decltype(b_tag)::value;
            #define CALL_MMVQ(GT) do { \
                if (W.K == 256) { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } else if (W.K == 512) { \
                    int g = (W.N + 7) / 8; \
                    if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } else if (W.N <= 512 && W.K >= 4096) { \
                    if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } else { \
                    int g = (W.N + 3) / 4; \
                    if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                } \
            } while (0)
            DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
            #undef CALL_MMVQ
        };
        if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
        else        launch_mmvq(std::integral_constant<int, 8>{});
    }

    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false,
        cudaStream_t st_override = nullptr
    ) {
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        bool use_exact = exact_verify || (B <= 64);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if ((W.N <= 128 || is_sm75) && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if (!is_sm75 && (W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (W.N >= 128 && (W.K & 3) == 0) {
                // Wave 7: High-occupancy 256-block 1-row/block F32 MMV (0.855 ms -> ~0.16 ms, 100% 0-diff B=1..128!)
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_128_exact<true> <<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_128_exact<false><<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        }

        // PLE projections and output HC may supply only BF16 activations.
        // Their main-stream calls precede the next write of normalized HC Q8.
        if (is_sm75 && X_q8 == nullptr) {
            if (!X_bf16 || W.K > HC_DIM || W.K % 32 || st != stream || B > std::max(pf_chunk, max_verify_T)) {
                fprintf(stderr, "Unsupported sm_75 activation shape or stream.\n");
                std::exit(1);
            }
            k_quantize_bf16_to_q8_1<<<dim3(B, (W.K + 127) / 128), 128, 0, st>>>(
                X_bf16, d_q8_8192, W.K);
            X_q8 = d_q8_8192;
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            // Q4SM-44: full-tile BT4 panel specialization (sm_75 only). The
            // lossless Q8_1 panel (separate transform, input retained for
            // other consumers such as gdn_ba) replaces the masked SK4
            // kernel only for exact multiples of 32 tokens with enough
            // weight tiles to amortize the transform; irregular shapes,
            // BT1/2 and verify (B <= 16 here) keep the masked path below.
            // Adjacent tile pairs are enabled at B=64 with >= 512 tiles,
            // where weight-panel L2 reuse was measured. Bit-exact vs the
            // masked kernel by construction (same streams, MMA, affine
            // correction and reduction tree; see tests/sm75_packed_sk4_bench.cu).
            if (is_sm75 && d_sk4_panel_words != nullptr && d_sk4_panel_ds != nullptr &&
                B >= 32 && B <= 64 && (B % 32) == 0 &&
                W.K >= 512 && W.K <= 8192 && (W.K % 32) == 0 && n_tiles >= 128 &&
                (st == stream || st == stream_aux)) {
                int slot = (st == stream_aux) ? 1 : 0;
                uint32_t* pw = d_sk4_panel_words + (size_t)slot * SK4_PANEL_WORDS_CAP;
                half2* pd = d_sk4_panel_ds + (size_t)slot * SK4_PANEL_DS_CAP;
                int warps = (W.K >> 5) * (B >> 3);
                k_s8tc_q8_panel<<<(warps + 3) / 4, 128, 0, st>>>(X_q8, pw, pd, W.K >> 5, B);
                int gy = B >> 5;
                if (B == 64 && n_tiles >= 512) {
                    #define CALL_S8PANEL_PAIR(GT) do { \
                        if (out_f32) k_s8tc_packed_16r_sk4_full<GT, 4, true, 3>  <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, nullptr, pw, pd, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4_full<GT, 4, false, 3> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, nullptr, pw, pd, Y, W.N, W.K, B); \
                    } while (0)
                    DISPATCH_S8TC_TYPE(W.gtype, CALL_S8PANEL_PAIR);
                    #undef CALL_S8PANEL_PAIR
                } else {
                    #define CALL_S8PANEL(GT) do { \
                        if (out_f32) k_s8tc_packed_16r_sk4_full<GT, 4, true, 1>  <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, nullptr, pw, pd, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4_full<GT, 4, false, 1> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, nullptr, pw, pd, Y, W.N, W.K, B); \
                    } while (0)
                    DISPATCH_S8TC_TYPE(W.gtype, CALL_S8PANEL);
                    #undef CALL_S8PANEL
                }
                return;
            }
            auto launch_packed = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r<GT, BT, true>     <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_64r<GT, BT, false>    <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4<GT, BT, false><<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
            else              launch_packed(std::integral_constant<int, 4>{});
            return;
        }

        if (!W.is_s8tc && X_q8 != nullptr && (B <= 8 || (is_sm75 && B <= 64)) &&
            W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            // Raw MMVQ kernels accept at most eight contiguous Q8_1 rows.
            for (int b = 0; b < B;) {
                int rows = std::min(8, B - b);
                auto* dst = static_cast<uint8_t*>(Y) + (size_t)b * W.N *
                            (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16));
                const auto* x = X_q8 + (size_t)b * (W.K / 32);
                if (force_sm75_mmq && (W.gtype == GGML_TYPE_IQ3_S || W.gtype == GGML_TYPE_IQ2_XS)) {
                    auto mmq = [&](auto tag) {
                        constexpr int GT = decltype(tag)::value;
                        int g = (W.N + 15) / 16;
                        if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GT, true><<<g, 128, 0, st>>>(W.ptr, x, dst, W.N, W.K, W.row_bytes, rows);
                        else k_ggml_mmq_s8tc_b8_16r_sk4<GT, false><<<g, 128, 0, st>>>(W.ptr, x, dst, W.N, W.K, W.row_bytes, rows);
                    };
                    if (W.gtype == GGML_TYPE_IQ3_S) mmq(std::integral_constant<int, GGML_TYPE_IQ3_S>{});
                    else mmq(std::integral_constant<int, GGML_TYPE_IQ2_XS>{});
                } else {
                    // The BT=8 DP4A templates may read all eight input rows.
                    if (is_sm75 && rows < 8) rows = 1;
                    launch_raw_iq(W, x, dst, rows, out_f32, allow_s8tc_drafter, st);
                }
                b += rows;
            }
            return;
        }

        if (is_sm75) {
            fprintf(stderr, "Unsupported sm_75 matmul outside exact dispatch.\n");
            std::exit(1);
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
        if (!out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
            size_t n_a = (size_t)B * W.K;
            k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, B, W.K,
                &al16,
                W_h,        CUDA_R_16F, W.K,
                d_pf_A_f16, CUDA_R_16F, W.K,
                &be16,
                Y,          CUDA_R_16F, W.N,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
            size_t n_y = (size_t)B * W.N;
            k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
            return;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
            if (W.N == 260 && out_f32) N_eff = 264;
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = d_pf_W_bf16;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_eff, B, W.K,
            &alpha,
            W_bf,   CUDA_R_16BF, W.K,
            X_bf16, CUDA_R_16BF, W.K,
            &beta,
            Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void ensure_ple_direct_capacity(size_t rows_needed, cudaStream_t stream) {
        const bool grow_rows = rows_needed > ple_rows_capacity;
        const bool grow_stage = rows_needed * ple_desc.row_bytes > ple_stage_capacity;
        if ((grow_rows && (d_ple_rows || h_ple_rows)) ||
            (grow_stage && h_ple_stage))
            CUDA_CHECK(cudaStreamSynchronize(stream));
        if (grow_rows) {
            if (d_ple_rows) CUDA_CHECK(cudaFree(d_ple_rows));
            if (h_ple_rows) CUDA_CHECK(cudaFreeHost(h_ple_rows));
            CUDA_CHECK(cudaMalloc(&d_ple_rows, rows_needed * sizeof(int64_t)));
            CUDA_CHECK(cudaHostAlloc(&h_ple_rows, rows_needed * sizeof(int64_t), cudaHostAllocDefault));
            ple_rows_capacity = rows_needed;
        }
        const size_t needed = rows_needed * ple_desc.row_bytes;
        if (grow_stage) {
            if (h_ple_stage) CUDA_CHECK(cudaFreeHost(h_ple_stage));
            h_ple_stage = nullptr;
            d_ple_stage = nullptr;
            CUDA_CHECK(cudaHostAlloc(&h_ple_stage, needed, cudaHostAllocMapped));
            void* mapped = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped, h_ple_stage, 0));
            d_ple_stage = reinterpret_cast<const uint8_t*>(mapped);
            ple_stage_capacity = needed;
        }
    }

    void tp2_ple_gate_publish_ready(uint64_t seq) {
        if (!tp2_ple_gate) return;
        {
            std::lock_guard<std::mutex> lock(tp2_ple_gate->mu);
            if (seq > tp2_ple_gate->ready_seq) tp2_ple_gate->ready_seq = seq;
        }
        tp2_ple_gate->cv.notify_all();
    }

    void tp2_ple_gate_fail(const std::string& message) {
        if (!tp2_ple_gate) {
            std::fprintf(stderr, "ERROR: direct PLE row fetch failed: %s\n", message.c_str());
            std::fflush(stderr);
            std::exit(1);
        }
        std::fprintf(stderr, "ERROR: [TP2] rank%d direct PLE row fetch failed: %s\n",
                     tp2_rank, message.c_str());
        std::fflush(stderr);
        std::unique_lock<std::mutex> lock(tp2_ple_gate->mu);
        if (!tp2_ple_gate->failed) {
            tp2_ple_gate->failed = true;
            tp2_ple_gate->error = message;
        }
        tp2_ple_gate->cv.notify_all();
        if (tp2_rank == 0) {
            const uint64_t wait_seq = tp2_ple_seq;
            tp2_ple_gate->cv.wait_for(lock, std::chrono::seconds(5), [&]() {
                return tp2_ple_gate->rank1_failed_ack >= wait_seq;
            });
        } else {
            tp2_ple_gate->rank1_failed_ack = std::max(tp2_ple_gate->rank1_failed_ack, tp2_ple_seq);
            tp2_ple_gate->cv.notify_all();
        }
        std::exit(1);
    }

    void tp2_ple_gate_wait_ready(uint64_t seq) {
        if (!tp2_ple_gate) return;
        std::unique_lock<std::mutex> lock(tp2_ple_gate->mu);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(15);
        while (tp2_ple_gate->ready_seq < seq && !tp2_ple_gate->failed) {
            if (std::chrono::steady_clock::now() >= deadline) {
                tp2_ple_gate->failed = true;
                tp2_ple_gate->error = "timed out waiting for rank0 direct PLE fetch";
                break;
            }
            if (g_q4_cancel_req) {
                tp2_ple_gate->failed = true;
                tp2_ple_gate->error = "cancelled while waiting for rank0 direct PLE fetch";
                break;
            }
            tp2_ple_gate->cv.wait_for(lock, std::chrono::milliseconds(100));
        }
        if (tp2_ple_gate->failed) {
            const std::string err = tp2_ple_gate->error;
            tp2_ple_gate->rank1_failed_ack = std::max(tp2_ple_gate->rank1_failed_ack, seq);
            lock.unlock();
            tp2_ple_gate->cv.notify_all();
            tp2_ple_gate_fail(err);
        }
    }

    void lookup_ple_direct(int B, const int64_t* token_ids, const int64_t* prev_toks,
                           const TreeSpecIQ* tree_spec, __nv_bfloat16* output,
                           cudaStream_t stream) {
        const size_t nrows = size_t(B) * PLE_NUM_HEADS;
        ensure_ple_direct_capacity(nrows, stream);
        k_ple_hash_rows<<<dim3(B, PLE_NUM_HEADS), 1, 0, stream>>>(
            B, token_ids, prev_toks, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_rows, tree_spec);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_ple_rows, d_ple_rows, nrows * sizeof(int64_t),
                                   cudaMemcpyDeviceToHost, stream));
        // The host needs the selected indices before issuing reads. This single
        // synchronization is required for fully general tree speculation; the
        // data rows themselves are prefetched concurrently in the bounded cache.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::string error;
        if (!ple_direct_reader.read_rows(h_ple_rows, nrows, h_ple_stage, error)) {
            if (tp2_mode && tp2_ple_gate) {
                tp2_ple_gate_fail("direct PLE row fetch failed: " + error);
            }
            std::fprintf(stderr, "ERROR: direct PLE row fetch failed: %s\n", error.c_str());
            std::exit(1);
        }
        if (tp2_mode && tp2_ple_gate) tp2_ple_gate_publish_ready(tp2_ple_seq);
        k_ple_compact_lookup<<<(size_t(B) * PLE_IN_DIM + 255) / 256, 256, 0, stream>>>(
            static_cast<uint32_t>(ple_desc.type), ple_desc.row_bytes, d_ple_stage,
            output, size_t(B) * PLE_IN_DIM);
    }

    void lookup_ple(int B, const int64_t* token_ids, const int64_t* prev_toks,
                    const TreeSpecIQ* tree_spec, __nv_bfloat16* output, cudaStream_t stream) {
        if (ple_direct_mode) {
            lookup_ple_direct(B, token_ids, prev_toks, tree_spec, output, stream);
        } else {
            launch_ple_lookup(B, token_ids, prev_toks, d_ple_mult, d_ple_offs, d_ple_vsz,
                              ple_desc.type, d_ple_base, output, tree_spec, stream);
        }
    }

    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale
    ) {
        cudaDeviceProp init_prop{};
        int init_device = 0;
        CUDA_CHECK(cudaGetDevice(&init_device));
        CUDA_CHECK(cudaGetDeviceProperties(&init_prop, init_device));
        is_sm75 = (init_prop.major == 7 && init_prop.minor == 5);
        cuda_device = init_device;
        int exp_l_begin = 0, exp_l_end = NUM_LAYERS;
        if (tp2_mode) {
            if (!is_sm75) {
                std::fprintf(stderr, "ERROR: --tp2 requires sm_75 (device sm_%d%d)\n",
                             init_prop.major, init_prop.minor);
                std::exit(1);
            }
            if (tp2_rank < 0 || tp2_rank > 1) {
                std::fprintf(stderr, "ERROR: --tp2 invalid rank %d\n", tp2_rank);
                std::exit(1);
            }
            if (pp2_stage_mode) {
                std::fprintf(stderr, "ERROR: --tp2 and --pp2 are mutually exclusive\n");
                std::exit(1);
            }
            // Stage B: DFlash2 is allowed on --tp2; rank0 skips drafter weights
            // (tp2_verify_only) and rank1 owns the drafter/selector/DF LM.
            if (!cvec_path.empty()) {
                std::fprintf(stderr, "ERROR: --tp2 Stage A does not support --cvec\n");
                std::exit(1);
            }
            if (req_kv_mode != 1) {
                std::fprintf(stderr, "ERROR: --tp2 Stage A requires --kv int8\n");
                std::exit(1);
            }
            if (req_max_seq != 65536) {
                std::fprintf(stderr, "ERROR: --tp2 Stage A requires --max-seq 65536\n");
                std::exit(1);
            }
        }
        if (pp2_stage_mode) {
            if (!is_sm75) {
                std::fprintf(stderr, "ERROR: --pp2 currently supports sm_75 only (device sm_%d%d)\n",
                             init_prop.major, init_prop.minor);
                std::exit(1);
            }
            if (pp2_stage == 0) {
                pp2_layer_begin = 0;
                pp2_layer_end = PP2_SPLIT_LAYER;
            } else if (pp2_stage == 1) {
                pp2_layer_begin = PP2_SPLIT_LAYER;
                pp2_layer_end = NUM_LAYERS;
            } else {
                std::fprintf(stderr, "ERROR: invalid PP2 stage %d (expected 0 or 1)\n", pp2_stage);
                std::exit(1);
            }
            if (pp2_layer_begin < 0 || pp2_layer_end > NUM_LAYERS || pp2_layer_begin >= pp2_layer_end) {
                std::fprintf(stderr, "ERROR: invalid PP2 layer range [%d,%d)\n",
                             pp2_layer_begin, pp2_layer_end);
                std::exit(1);
            }
            exp_l_begin = pp2_layer_begin;
            exp_l_end = pp2_layer_end;
            total_experts = (exp_l_end - exp_l_begin) * NUM_EXPERTS;
        }
        auto parse_flag_env = [](const char* name) -> int {
            const char* v = std::getenv(name);
            if (!v) return -1;
            std::string s(v);
            for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
            if (s == "0" || s == "false" || s == "no" || s == "off") return 0;
            if (s == "1" || s == "true" || s == "yes" || s == "on") return 1;
            fprintf(stderr,
                    "ERROR: %s must be a boolean: 0/1, true/false, yes/no, or on/off (got '%s').\n",
                    name, v);
            std::exit(1);
        };
        auto parse_int_env = [](const char* name, long lo, long hi) -> int {
            const char* v = std::getenv(name);
            if (!v) return -1;
            char* end = nullptr;
            long n = std::strtol(v, &end, 10);
            if (end == v || *end || n < lo || n > hi) {
                fprintf(stderr, "ERROR: %s must be an integer from %ld through %ld (got '%s').\n",
                        name, lo, hi, v);
                std::exit(1);
            }
            return (int)n;
        };
        if (const char* v = std::getenv("Q4SM_TP2_Q8_STILE")) {
            if (!std::strcmp(v, "0")) {
                tp2_q8_gu_requested = false;
                tp2_q8_dn_requested = false;
            } else if (!std::strcmp(v, "gu")) {
                tp2_q8_gu_requested = true;
                tp2_q8_dn_requested = false;
            } else if (!std::strcmp(v, "gu+dn")) {
                tp2_q8_gu_requested = true;
                tp2_q8_dn_requested = true;
            } else {
                std::fprintf(stderr,
                    "ERROR: Q4SM_TP2_Q8_STILE must be exactly 0, gu, or gu+dn (got '%s').\n", v);
                std::exit(1);
            }
            if (!tp2_mode && (tp2_q8_gu_requested || tp2_q8_dn_requested)) {
                std::fprintf(stderr, "ERROR: Q4SM_TP2_Q8_STILE requires --tp2.\n");
                std::exit(1);
            }
        }
        if (const char* v = std::getenv("Q4SM_TP2_Q6_STILE")) {
            tp2_q6_stile_explicit = true;
            if (!std::strcmp(v, "0")) {
                tp2_q6_gu_requested = false;
                tp2_q6_dn_requested = false;
            } else if (!std::strcmp(v, "gu")) {
                tp2_q6_gu_requested = true;
                tp2_q6_dn_requested = false;
            } else if (!std::strcmp(v, "gu+dn")) {
                tp2_q6_gu_requested = true;
                tp2_q6_dn_requested = true;
            } else {
                std::fprintf(stderr,
                    "ERROR: Q4SM_TP2_Q6_STILE must be exactly 0, gu, or gu+dn (got '%s').\n", v);
                std::exit(1);
            }
            if (!tp2_mode && (tp2_q6_gu_requested || tp2_q6_dn_requested)) {
                std::fprintf(stderr, "ERROR: Q4SM_TP2_Q6_STILE requires --tp2.\n");
                std::exit(1);
            }
        } else if (tp2_mode) {
            // Q6_K stile gu+dn is the default TP2 path. Explicit
            // Q4SM_TP2_Q6_STILE=0|gu|gu+dn overrides it.
            tp2_q6_gu_requested = true;
            tp2_q6_dn_requested = true;
        }
        {
            int dbg = parse_flag_env("Q4SM_DEBUG");
            if (dbg >= 0) debug_log = (dbg != 0);
            int v = parse_flag_env("Q4SM_RESET_SYNC_ALL");
            if (v >= 0) reset_sync_all = (v != 0);
            v = parse_flag_env("Q4SM_PF_EVENT");
            if (v >= 0) pf_event_timing = (v != 0);
        }
        if (is_sm75) {
            int f = parse_flag_env("Q4SM_SM75_EAGER_VERIFY");
            if (f >= 0) sm75_eager_verify = (f != 0);
            f = parse_flag_env("Q4SM_TP2_NO_LEAF_GDN");
            if (f >= 0) tp2_no_leaf_gdn = (f != 0);
            f = parse_flag_env("Q4SM_TP2_NO_LM_PREFETCH");
            if (f >= 0) tp2_no_lm_prefetch = (f != 0);
            f = parse_flag_env("Q4SM_TP2_NO_FUSE_DRAFT");
            if (f >= 0) tp2_no_fuse_draft = (f != 0);
            int v = parse_int_env("Q4SM_SM75_VERIFY_T", 0, 8);
            if (v >= 0) sm75_verify_T = v;
            f = parse_flag_env("Q4SM_SM75_CONF_T");
            if (f >= 0) sm75_conf_T_mode = (f != 0);
            f = parse_flag_env("Q4SM_SM75_NO_EXTRA");
            if (f >= 0) sm75_no_extra_mode = (f != 0);
            {
                const char* gm = std::getenv("Q4SM_SM75_GU_MODE");
                if (!gm) gm = std::getenv("Q4SM_GU_MODE");
                if (gm) {
                    if      (!std::strcmp(gm, "A") || !std::strcmp(gm, "0")) sm75_gu_mode = 0;
                    else if (!std::strcmp(gm, "B") || !std::strcmp(gm, "1")) sm75_gu_mode = 1;
                    else if (!std::strcmp(gm, "C") || !std::strcmp(gm, "2")) sm75_gu_mode = 2;
                    else if (!std::strcmp(gm, "D") || !std::strcmp(gm, "3")) sm75_gu_mode = 3;
                    else { fprintf(stderr, "ERROR: Q4SM_SM75_GU_MODE must be A/B/C/D or 0..3.\n"); std::exit(1); }
                }
            }
            f = parse_flag_env("Q4SM_SM75_TEACH");
            if (f >= 0) sm75_teach_mode = (f != 0);
            f = parse_flag_env("Q4SM_SM75_DEBUG_EXTRA");
            if (f >= 0) sm75_debug_extra = (f != 0);
            if (const char* v = std::getenv("Q4SM_SM75_LEAF_MODE")) {
                if      (!std::strcmp(v, "A") || !std::strcmp(v, "0")) sm75_leaf_mode = 0;
                else if (!std::strcmp(v, "B") || !std::strcmp(v, "1")) sm75_leaf_mode = 1;
                else if (!std::strcmp(v, "C") || !std::strcmp(v, "2")) sm75_leaf_mode = 2;
                else { fprintf(stderr, "ERROR: Q4SM_SM75_LEAF_MODE must be A/B/C or 0..2.\n"); std::exit(1); }
            }
            f = parse_flag_env("Q4SM_ROUTER_HIST");
            if (f >= 0) router_hist_enabled = (f != 0);
            if (const char* p = std::getenv("Q4SM_HIST_OUT")) router_hist_out_path = p;
            disable_wy = true;
            if (debug_log) {
                printf("sm75 debug: gu_mode=%d conf_T=%d leaf_mode=%c gqa_ls=1\n",
                       sm75_gu_mode, (int)sm75_conf_T_mode,
                       sm75_leaf_mode == 0 ? 'A' : (sm75_leaf_mode == 1 ? 'B' : 'C'));
            }
            if (tp2_mode && (router_hist_enabled || !router_hist_out_path.empty())) {
                fprintf(stderr, "ERROR: --tp2 does not support Q4SM_ROUTER_HIST or Q4SM_HIST_OUT.\n");
                std::exit(1);
            }
            if ((router_hist_enabled || !router_hist_out_path.empty()) && !serve_stdin_mode) {
                fprintf(stderr, "ERROR: Q4SM_ROUTER_HIST and Q4SM_HIST_OUT require --serve-stdin.\n");
                std::exit(1);
            }
        }
        // I8: dynamic high-ID shortlist indexes LM-head tiles as tok>>4; the
        // sm_75 DFlash2 extra-tile shortlist requires the base boundary to be
        // a tile multiple, otherwise the boundary tile can be evaluated twice
        // (duplicate top-16 candidates). Other architectures and nospec-only
        // runs keep the base tile rounding behavior.
        if (df_vocab_limit <= 0 || df_vocab_limit > VOCAB_SIZE) {
            fprintf(stderr, "ERROR: df_vocab_limit (%d) must be in [1,%d].\n",
                    df_vocab_limit, VOCAB_SIZE);
            std::exit(1);
        }
        if (is_sm75 && !dflash_path.empty() && df_vocab_limit < VOCAB_SIZE &&
            (df_vocab_limit % 16) != 0) {
            fprintf(stderr,
                    "ERROR: df_vocab_limit (%d) must be divisible by 16 on the sm_75 DFlash2 shortlist path.\n",
                    df_vocab_limit);
            std::exit(1);
        }
        assert(df_vocab_limit > 0 && df_vocab_limit <= VOCAB_SIZE);
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreate(&ev_pf_start));
        CUDA_CHECK(cudaEventCreate(&ev_pf_stop));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[i],  cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_adapt_dma, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_join, cudaEventDisableTiming));
        if (const char* ev = std::getenv("QWEN4_GPU_UVA_MIN")) uva_cold_min = std::atoi(ev);
        if (const char* ev = std::getenv("QWEN4_GPU_COLD_PCT")) gpu_cold_pct = std::atoi(ev);
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUDA_CHECK(cudaMalloc(&d_cublas_ws, 4ULL << 20));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, init_device));
        num_sms = std::max(1, prop.multiProcessorCount);
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        Q4IQFile mf;
        mf.open(model_path);

        // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
        // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
        size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
        size_t mf_total_bytes = 0;
        for (const auto& kv : mf.map) mf_total_bytes += kv.second.nbytes;
        const auto& emb_ent = mf.entry("embed_tokens");
        if (emb_ent.ggml_type != GGML_TYPE_BF16) {
            fprintf(stderr, "ERROR: embed_tokens must be BF16 (got ggml_type=%u). Re-pack with latest tools/pack_gguf_iq.py.\n",
                    emb_ent.ggml_type);
            std::exit(1);
        }
        // PLE hash dictionaries (.q4iq): I64 vectors of 3/16/16 entries,
        // checked from the header here; the values are captured from the
        // H2D staging buffer below and bounds-checked against the PLE
        // table row count before the pinned allocation.
        const struct { const char* name; size_t nbytes; } ple_dict_entries[] = {
            {"ple.multipliers", 3 * sizeof(int64_t)},
            {"ple.offsets", 16 * sizeof(int64_t)},
            {"ple.vocab_sizes", 16 * sizeof(int64_t)},
        };
        for (const auto& de : ple_dict_entries) {
            const auto& e = mf.entry(de.name);
            if (e.ggml_type != GGML_TYPE_I64 || e.nbytes != de.nbytes || e.ndim != 1) {
                fprintf(stderr, "ERROR: %s must be 1-D I64 with %zu bytes (got type=%u, %llu bytes, ndim=%u)\n",
                        de.name, de.nbytes, e.ggml_type,
                        static_cast<unsigned long long>(e.nbytes), e.ndim);
                std::exit(1);
            }
        }
        bool embed_in_uva = force_embed_uva
                         || (eff_total_b < (20ULL << 30))
                         || (mf_total_bytes + (5120ULL << 20) > eff_total_b);
        use_s8tc_packed   = (eff_total_b >= (7ULL << 30));
        if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
        else if (eff_total_b >= (14ULL << 30)) max_verify_T = 16;
        else                                   max_verify_T = 8;
        // Wave 6/8/9: Chunked d_sample_logits (max 16 tokens = 15.9 MiB) + compact DF2-Q4 LM (~108 MiB @ 98K vocab)!
        // Wave 9D: Phase-aliased scratch lets 8 GB & 12 GB GPUs run pf_chunk = 4096 (2x fewer PCIe DMA prefill passes!)
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (15ULL << 30)) pf_chunk = 2048;
        else if (eff_total_b >= (10ULL << 30)) pf_chunk = 4096;
        else                                   pf_chunk = 2048; // 8 GB GPU tier: frees ~294 MiB for +250 more hot experts!
        if (is_sm75) {
            max_verify_T = 8;
            pf_chunk = 64;
            if (const char* value = std::getenv("Q4SM_PF_CHUNK")) {
                char* end = nullptr;
                long n = std::strtol(value, &end, 10);
                if (*end || n < 1 || n > 64) {
                    fprintf(stderr, "Q4SM_PF_CHUNK must be an integer from 1 through 64.\n");
                    std::exit(1);
                }
                pf_chunk = (int)n;
            }
            auto env_int = [](const char* name, long lo, long hi, const char* what) -> int {
                const char* value = std::getenv(name);
                if (!value) return -1;
                char* end = nullptr;
                long n = std::strtol(value, &end, 10);
                if (end == value || *end || n < lo || n > hi) {
                    fprintf(stderr, "%s must be an integer from %ld through %ld.\n", what, lo, hi);
                    std::exit(1);
                }
                return (int)n;
            };
            {
                int v = env_int("Q4SM_MOE_MERGE", 0, 16, "Q4SM_MOE_MERGE (slices per merged MoE window: 0, 4, 8 or 16)");
                if (v >= 0) {
                    if (v != 0 && v != 4 && v != 8 && v != 16) {
                        fprintf(stderr, "Q4SM_MOE_MERGE must be 0, 4, 8 or 16.\n");
                        std::exit(1);
                    }
                    merge_slices = v;
                }
                v = env_int("Q4SM_PF_GU_THRESH", 0, 1024, "Q4SM_PF_GU_THRESH (pf GU iff expert count > value)");
                if (v >= 0) pf_gu_thresh = v;
                v = env_int("Q4SM_PF_DN_THRESH", 0, 1024, "Q4SM_PF_DN_THRESH (pf DN iff expert count > value)");
                if (v >= 0) pf_dn_thresh = v;
                merge_slices_requested = merge_slices;
            }
            if (pp2_stage_mode) {
                const char* merge_env = std::getenv("Q4SM_MOE_MERGE");
                if (merge_env != nullptr && merge_slices != 0) {
                    std::fprintf(stderr,
                                 "ERROR: --pp2 prototype does not support merged-slice MoE; "
                                 "set Q4SM_MOE_MERGE=0 (got %d).\n", merge_slices);
                    std::exit(1);
                }
                merge_slices = 0;
                merge_slices_requested = 0;
                std::printf("[PP2] stage%d: merged MoE disabled (Q4SM_MOE_MERGE=0)\n", pp2_stage);
            }
            if (tp2_mode) {
                merge_slices = 0;
                merge_slices_requested = 0;
            }
            const char* mode = std::getenv("Q4SM_IQ_MATMUL_MODE");
            if (!mode) mode = "auto";
            if (!strcmp(mode, "dp4a")) use_s8tc_packed = false;
            else if (!strcmp(mode, "s8tc")) force_sm75_mmq = use_s8tc_packed = true;
            else if (strcmp(mode, "auto")) {
                fprintf(stderr, "Q4SM_IQ_MATMUL_MODE must be auto, dp4a or s8tc.\n");
                std::exit(1);
            }
            if (!dflash_path.empty()) printf("sm_75 S4: pf_chunk=%d mode=%s, linear DFlash2, no WY.\n", pf_chunk, mode);
            else printf("sm_75 S3: pf_chunk=%d mode=%s, nospec, no WY/drafter.\n", pf_chunk, mode);
        }
        bool make_df_lm_q4 = (!dflash_path.empty() && !(pp2_stage_mode && pp2_stage == 0) &&
                               !(tp2_mode && tp2_rank == 0) && eff_total_b >= (7ULL << 30));
        auto tp2_ends = [](const std::string& s, const char* suf) -> bool {
            size_t n = std::strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };

        // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
        size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
        std::vector<std::string> dense_names, pack_names;
        for (const auto& kv : mf.map) {
            const std::string& name = kv.first;
            if (name.find(".moe.blobs") != std::string::npos) continue;
            if (name.find(".moe.meta")  != std::string::npos) continue;
            if (embed_in_uva && name == "embed_tokens") continue;
            const auto& e = kv.second;
            size_t rb_full = e.shape[0] > 0 ? (e.nbytes / (size_t)e.shape[0]) : 0;
            if (tp2_mode) {
                bool tpack = false;
                int Nl = (int)e.shape[0], Kl = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                size_t raw_need = e.nbytes;
                if (name == "lm_head") {
                    Nl = VOCAB_SIZE / 2; Kl = 2048; tpack = true;
                    raw_need = (size_t)Nl * rb_full;
                } else if (tp2_ends(name, ".gdn.qkvz")) {
                    Nl = 8192; tpack = true; raw_need = (size_t)8192 * rb_full;
                } else if (tp2_ends(name, ".gdn.ba") && gtype_supports_s8tc(e.ggml_type)) {
                    Nl = 32; tpack = true; raw_need = (size_t)32 * rb_full;
                } else if (tp2_ends(name, ".gdn.out")) {
                    Nl = 2048; Kl = 4096; tpack = true; raw_need = (size_t)2048 * rb_full;
                } else if (tp2_ends(name, ".attn.q")) {
                    Nl = 4096; tpack = true; raw_need = (size_t)4096 * rb_full;
                } else if (tp2_ends(name, ".attn.k") || tp2_ends(name, ".attn.v")) {
                    Nl = 256; tpack = true; raw_need = (size_t)256 * rb_full;
                } else if (tp2_ends(name, ".attn.o")) {
                    Nl = 2048; Kl = 4096; tpack = true; raw_need = (size_t)2048 * rb_full;
                }
                if (tpack) {
                    if (!gtype_supports_s8tc(e.ggml_type)) {
                        std::fprintf(stderr, "ERROR: [TP2] unsupported quant type %u for sharded tensor %s\n",
                                     e.ggml_type, name.c_str());
                        std::exit(1);
                    }
                    pack_names.push_back(name);
                    size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
                    size_t pb = (size_t)((Nl + 15) >> 4) * (size_t)(Kl >> 5) * tb;
                    s8tc_slab_bytes += align256(pb);
                    if (raw_need > max_pack_raw) max_pack_raw = raw_need;
                    continue;
                }
                if (tp2_ends(name, ".gdn.conv")) {
                    dense_names.push_back(name);
                    dense_slab_bytes += align256((size_t)6144 * 4 * sizeof(float));
                    continue;
                }
                if (tp2_ends(name, ".gdn.neg_A") || tp2_ends(name, ".gdn.dt_bias")) {
                    dense_names.push_back(name);
                    dense_slab_bytes += align256(16 * sizeof(float));
                    continue;
                }
                if (tp2_ends(name, ".gdn.ba")) {
                    // Non-s8tc (e.g. BF16/F16) beta/alpha [64, 2048] = 32 beta
                    // rows + 32 alpha rows: rank-local dense slice of its
                    // 16 beta + 16 alpha rows, exact matmul path.
                    if (e.ndim < 2 || e.shape[0] != 64 || e.shape[1] != 2048) {
                        std::fprintf(stderr, "ERROR: [TP2] unsupported gdn.ba shape for tensor %s\n",
                                     name.c_str());
                        std::exit(1);
                    }
                    dense_names.push_back(name);
                    dense_slab_bytes += align256((size_t)32 * rb_full);
                    continue;
                }
            }
            bool can_pack = use_s8tc_packed && (name != "embed_tokens") && gtype_supports_s8tc(e.ggml_type)
                         && e.ndim == 2 && (e.shape[1] % 32 == 0) && (e.shape[0] >= 16 || force_sm75_mmq);
            if (can_pack) {
                pack_names.push_back(name);
                size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
                s8tc_slab_bytes += align256(pb);
                if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
            } else {
                dense_names.push_back(name);
                dense_slab_bytes += align256(e.nbytes);
            }
        }
        std::sort(dense_names.begin(), dense_names.end());
        std::sort(pack_names.begin(), pack_names.end());

        double t0 = now_sec();
        CUDA_CHECK(cudaMalloc(&d_dense_slab, dense_slab_bytes));
        if (s8tc_slab_bytes > 0) CUDA_CHECK(cudaMalloc(&d_dense_s8tc, s8tc_slab_bytes));
        std::unordered_map<std::string, uint8_t*> dev_ptrs;
        std::unordered_map<std::string, bool> is_packed;
        {
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : dense_names) {
                const auto& e = mf.entry(name);
                size_t out_bytes = e.nbytes;
                if (tp2_mode && tp2_ends(name, ".gdn.conv")) out_bytes = (size_t)6144 * 4 * sizeof(float);
                else if (tp2_mode && (tp2_ends(name, ".gdn.neg_A") || tp2_ends(name, ".gdn.dt_bias"))) out_bytes = 16 * sizeof(float);
                else if (tp2_mode && tp2_ends(name, ".gdn.ba") && !gtype_supports_s8tc(e.ggml_type))
                    out_bytes = (size_t)32 * (e.shape[0] > 0 ? (e.nbytes / (size_t)e.shape[0]) : 0);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                mf.read_tensor_host(name, hbuf.data());
                if (tp2_mode && tp2_ends(name, ".gdn.conv")) {
                    std::vector<uint8_t> lbuf(out_bytes);
                    const size_t row = 4 * sizeof(float);
                    std::memcpy(lbuf.data(), hbuf.data(), (size_t)4096 * row);
                    std::memcpy(lbuf.data() + (size_t)4096 * row,
                                hbuf.data() + (size_t)(4096 + 2048 * tp2_rank) * row, (size_t)2048 * row);
                    CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, lbuf.data(), out_bytes, cudaMemcpyHostToDevice));
                } else if (tp2_mode && (tp2_ends(name, ".gdn.neg_A") || tp2_ends(name, ".gdn.dt_bias"))) {
                    float tmp[16];
                    std::memcpy(tmp, hbuf.data() + (size_t)tp2_rank * 16 * sizeof(float), 16 * sizeof(float));
                    CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, tmp, out_bytes, cudaMemcpyHostToDevice));
                } else if (tp2_mode && tp2_ends(name, ".gdn.ba") && !gtype_supports_s8tc(e.ggml_type)) {
                    // Full tensor is [32 beta rows; 32 alpha rows]; each rank
                    // needs its 16 beta + 16 alpha rows (same layout the
                    // packed s8tc path builds below), not a contiguous slice.
                    const size_t rb = e.shape[0] > 0 ? (e.nbytes / (size_t)e.shape[0]) : 0;
                    if (rb == 0 || e.nbytes != (size_t)64 * rb || out_bytes != (size_t)32 * rb) {
                        std::fprintf(stderr, "ERROR: [TP2] invalid gdn.ba dense slice size for %s\n",
                                     name.c_str());
                        std::exit(1);
                    }
                    std::vector<uint8_t> lbuf(out_bytes);
                    std::memcpy(lbuf.data(), hbuf.data() + (size_t)(16 * tp2_rank) * rb,
                                (size_t)16 * rb);
                    std::memcpy(lbuf.data() + (size_t)16 * rb,
                                hbuf.data() + (size_t)(32 + 16 * tp2_rank) * rb, (size_t)16 * rb);
                    CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, lbuf.data(), out_bytes, cudaMemcpyHostToDevice));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                }
                if (name == "ple.multipliers" || name == "ple.offsets" ||
                    name == "ple.vocab_sizes") {
                    // Validate the same staging bytes that were just H2D'd.
                    if (name == "ple.multipliers") {
                        std::memcpy(h_ple_mult, hbuf.data(), 3 * sizeof(int64_t));
                        has_ple_mult = true;
                    } else if (name == "ple.offsets") {
                        std::memcpy(h_ple_offs, hbuf.data(), 16 * sizeof(int64_t));
                        has_ple_offs = true;
                    } else {
                        std::memcpy(h_ple_vsz, hbuf.data(), 16 * sizeof(int64_t));
                        has_ple_vsz = true;
                    }
                }
                dev_ptrs[name] = d_dense_slab + cur;
                is_packed[name] = false;
                cur += align256(out_bytes);
            }
            if (!pack_names.empty()) {
                uint8_t* d_tmp = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tmp, max_pack_raw));
                size_t pcur = 0;
                for (const auto& name : pack_names) {
                    const auto& e = mf.entry(name);
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    if (tp2_mode) {
                        int Nl = N, Kl = K;
                        bool sharded = false;
                        uint8_t* df_lm_raw_full = nullptr;
                        if (name == "lm_head") {
                            Nl = VOCAB_SIZE / 2; Kl = 2048; sharded = true;
                            if (make_df_lm_q4) {
                                // Rank1 owns the drafter; build the full-vocab DF Q4
                                // LM head from the complete original lm_head rows.
                                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                                mf.read_tensor_host(name, hbuf.data());
                                CUDA_CHECK(cudaMalloc(&df_lm_raw_full, e.nbytes));
                                CUDA_CHECK(cudaMemcpy(df_lm_raw_full, hbuf.data(), e.nbytes,
                                                      cudaMemcpyHostToDevice));
                            }
                            size_t raw_sz = (size_t)Nl * rb;
                            if (hbuf.size() < raw_sz) hbuf.resize(raw_sz);
                            mf.read_slice(e.offset + (size_t)tp2_rank * raw_sz, hbuf.data(), raw_sz);
                            CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), raw_sz, cudaMemcpyHostToDevice));
                        } else if (tp2_ends(name, ".gdn.qkvz")) {
                            Nl = 8192; Kl = 2048; sharded = true;
                            size_t raw_sz = (size_t)8192 * rb;
                            if (hbuf.size() < raw_sz) hbuf.resize(raw_sz);
                            mf.read_slice(e.offset, hbuf.data(), (size_t)4096 * rb);
                            mf.read_slice(e.offset + (size_t)(4096 + 2048 * tp2_rank) * rb,
                                          hbuf.data() + (size_t)4096 * rb, (size_t)2048 * rb);
                            mf.read_slice(e.offset + (size_t)(8192 + 2048 * tp2_rank) * rb,
                                          hbuf.data() + (size_t)6144 * rb, (size_t)2048 * rb);
                            CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), raw_sz, cudaMemcpyHostToDevice));
                        } else if (tp2_ends(name, ".gdn.ba")) {
                            Nl = 32; Kl = 2048; sharded = true;
                            size_t raw_sz = (size_t)32 * rb;
                            if (hbuf.size() < raw_sz) hbuf.resize(raw_sz);
                            mf.read_slice(e.offset + (size_t)(16 * tp2_rank) * rb, hbuf.data(), (size_t)16 * rb);
                            mf.read_slice(e.offset + (size_t)(32 + 16 * tp2_rank) * rb,
                                          hbuf.data() + (size_t)16 * rb, (size_t)16 * rb);
                            CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), raw_sz, cudaMemcpyHostToDevice));
                        } else if (tp2_ends(name, ".gdn.out") || tp2_ends(name, ".attn.o")) {
                            Nl = 2048; Kl = 4096; sharded = true;
                            size_t raw_sz = (size_t)2048 * rb;
                            if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                            mf.read_tensor_host(name, hbuf.data());
                            std::vector<uint8_t> lbuf(raw_sz, 0);
                            size_t half_rb = rb / 2;
                            for (int row = 0; row < 2048; ++row) {
                                std::memcpy(lbuf.data() + (size_t)row * rb,
                                            hbuf.data() + (size_t)row * rb + (size_t)tp2_rank * half_rb, half_rb);
                            }
                            CUDA_CHECK(cudaMemcpy(d_tmp, lbuf.data(), raw_sz, cudaMemcpyHostToDevice));
                        } else if (tp2_ends(name, ".attn.q")) {
                            Nl = 4096; Kl = 2048; sharded = true;
                            size_t raw_sz = (size_t)4096 * rb;
                            if (hbuf.size() < raw_sz) hbuf.resize(raw_sz);
                            mf.read_slice(e.offset + (size_t)tp2_rank * raw_sz, hbuf.data(), raw_sz);
                            CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), raw_sz, cudaMemcpyHostToDevice));
                        } else if (tp2_ends(name, ".attn.k") || tp2_ends(name, ".attn.v")) {
                            Nl = 256; Kl = 2048; sharded = true;
                            size_t raw_sz = (size_t)256 * rb;
                            if (hbuf.size() < raw_sz) hbuf.resize(raw_sz);
                            mf.read_slice(e.offset + (size_t)tp2_rank * raw_sz, hbuf.data(), raw_sz);
                            CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), raw_sz, cudaMemcpyHostToDevice));
                        }
                        if (sharded) {
                            int total_w = ((Nl + 15) >> 4) * (Kl >> 5);
                            #define CALL_RP_T(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, Nl, Kl, rb)
                            DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP_T);
                            #undef CALL_RP_T
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            if (df_lm_raw_full != nullptr) {
                                df_lm_q4_compact = (!is_sm75 && df_vocab_limit > 0 && df_vocab_limit < 248032);
                                int q4_tiles = df_lm_q4_compact ? (((df_vocab_limit + 15) >> 4) + 4)
                                                                : ((VOCAB_SIZE + 15) >> 4);
                                int q4_total_w = q4_tiles * (Kl >> 5);
                                df_lm_q4_bytes = (size_t)q4_total_w * sizeof(s8tc_tile_q4_0);
                                CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                                #define CALL_Q4LM_SH(GT) k_repack_lmhead_to_df_q4_0<GT><<<(q4_total_w + 3) / 4, 128, 0, stream>>>(df_lm_raw_full, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), VOCAB_SIZE, Kl, rb, df_lm_q4_compact ? df_vocab_limit : 0)
                                DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM_SH);
                                #undef CALL_Q4LM_SH
                                CUDA_CHECK(cudaStreamSynchronize(stream));
                                CUDA_CHECK(cudaFree(df_lm_raw_full));
                                df_lm_raw_full = nullptr;
                            }
                            dev_ptrs[name] = d_dense_s8tc + pcur;
                            is_packed[name] = true;
                            size_t pb = (size_t)((Nl + 15) >> 4) * (size_t)(Kl >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                            pcur += align256(pb);
                            continue;
                        }
                        if (df_lm_raw_full != nullptr) { CUDA_CHECK(cudaFree(df_lm_raw_full)); df_lm_raw_full = nullptr; }
                    }
                    if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                    mf.read_tensor_host(name, hbuf.data());
                    CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int total_w = ((N + 15) >> 4) * (K >> 5);
                    #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, N, K, rb)
                    DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                    #undef CALL_RP
                    if (make_df_lm_q4 && name == "lm_head") {
                        // sm_75 keeps all LM tiles resident so the selector can
                        // evaluate dynamic prompt/history high-ID tiles in
                        // addition to the 98K shortlist; other arches stay
                        // compact (their own extra shortlist path differs).
                        df_lm_q4_compact = (!is_sm75 && df_vocab_limit > 0 && df_vocab_limit < 248032);
                        int q4_tiles = df_lm_q4_compact ? (((df_vocab_limit + 15) >> 4) + 4) : ((N + 15) >> 4);
                        int q4_total_w = q4_tiles * (K >> 5);
                        df_lm_q4_bytes = (size_t)q4_total_w * sizeof(s8tc_tile_q4_0);
                        CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                        #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(q4_total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb, df_lm_q4_compact ? df_vocab_limit : 0)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                        #undef CALL_Q4LM
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    dev_ptrs[name] = d_dense_s8tc + pcur;
                    is_packed[name] = true;
                    size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                    pcur += align256(pb);
                }
                CUDA_CHECK(cudaFree(d_tmp));
            }
        }
        if (pp2_stage_mode && pp2_stage == 1 && dflash_path.empty()) {
            h_embed_uva = nullptr;
            d_embed = nullptr;
            printf("[PP2] stage1: embed_tokens load skipped (owned by stage0)\n");
        } else if (embed_in_uva) {
            const auto& e = mf.entry("embed_tokens");
#ifdef _WIN32
            const void* dev_mapped = nullptr;
            if (win_embed_mmap.open_and_pin(model_path, e.offset, e.nbytes, &dev_mapped)) {
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_mapped);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA mmap pinned RAM (0 commit, saves VRAM!)\n", e.nbytes / 1073741824.0);
            } else
#endif
            {
                CUDA_CHECK(cudaHostAlloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped));
                mf.read_tensor_host("embed_tokens", h_embed_uva);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
            }
        } else {
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
        }

        auto is_supported_quant_dispatch = [](uint32_t t) -> bool {
            switch (t) {
                case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ1_M: return true;
                default: return false;
            }
        };
        auto get_mat = [&](const std::string& name) -> GMat {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_BF16 && e.ggml_type != GGML_TYPE_F32 && !is_supported_quant_dispatch(e.ggml_type)) {
                fprintf(stderr, "ERROR: unsupported dense tensor '%s' ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            GMat m;
            m.ptr = dev_ptrs.at(name);
            m.gtype = e.ggml_type;
            m.N = (int)e.shape[0];
            m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = e.nbytes;
            m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
            m.is_s8tc = is_packed[name];
            return m;
        };
        auto get_f32 = [&](const std::string& name) -> const float* {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_F32) {
                fprintf(stderr, "ERROR: tensor '%s' must be GGML_TYPE_F32 (0), got ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            return reinterpret_cast<const float*>(dev_ptrs.at(name));
        };

        w_lm_head     = get_mat("lm_head");
        if (tp2_mode) {
            w_lm_head.N = VOCAB_SIZE / 2;
            w_lm_head.K = 2048;
            size_t tb = s8tc_tile_bytes_rt(w_lm_head.gtype);
            w_lm_head.nbytes = (size_t)((w_lm_head.N + 15) >> 4) * (size_t)(w_lm_head.K >> 5) * tb;
            w_lm_head.row_bytes = 0;
        }
        w_out_hc_norm = get_f32("output_hc.norm");
        w_out_hc_down = get_mat("output_hc.down");
        w_out_hc_up   = get_mat("output_hc.up");
        d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
        d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
        d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
        w_ple_key     = get_mat("ple.key_proj");
        w_ple_val     = get_mat("ple.value_proj");
        w_ple_nk      = get_f32("ple.norm_key");
        w_ple_nq      = get_f32("ple.norm_query");
        w_ple_nc      = get_f32("ple.norm_conv");
        w_ple_conv    = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d"));

        size_t total_exp_bytes = 0;
        int tp2_q6_gu_layers = 0, tp2_q6_dn_layers = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.ahc_norm     = get_f32(lp + "ahc.norm");
            lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
            lw.ahc_up       = get_mat(lp + "ahc.up");
            lw.mhc_norm     = get_f32(lp + "mhc.norm");
            lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
            lw.mhc_up       = get_mat(lp + "mhc.up");
            if (l % 4 != 3) {
                lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
                lw.gdn_ba      = get_mat(lp + "gdn.ba");
                lw.gdn_conv    = get_f32(lp + "gdn.conv");
                lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
                lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
                lw.gdn_norm    = get_f32(lp + "gdn.norm");
                lw.gdn_out     = get_mat(lp + "gdn.out");
                if (tp2_mode) {
                    lw.gdn_qkvz.N = 8192; lw.gdn_qkvz.K = 2048;
                    lw.gdn_qkvz.nbytes = (size_t)((8192 + 15) >> 4) * (2048 >> 5) * s8tc_tile_bytes_rt(lw.gdn_qkvz.gtype);
                    lw.gdn_ba.N = 32; lw.gdn_ba.K = 2048;
                    if (lw.gdn_ba.is_s8tc) {
                        lw.gdn_ba.nbytes = (size_t)((32 + 15) >> 4) * (2048 >> 5) * s8tc_tile_bytes_rt(lw.gdn_ba.gtype);
                    } else {
                        // Dense (BF16/F16) rank-local 32-row slice of the 64-row tensor.
                        lw.gdn_ba.nbytes = mf.entry(lp + "gdn.ba").nbytes / 2;
                    }
                }
            } else {
                lw.attn_q      = get_mat(lp + "attn.q");
                lw.attn_k      = get_mat(lp + "attn.k");
                lw.attn_v      = get_mat(lp + "attn.v");
                lw.attn_q_norm = get_f32(lp + "attn.q_norm");
                lw.attn_k_norm = get_f32(lp + "attn.k_norm");
                lw.attn_o      = get_mat(lp + "attn.o");
                lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
                lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
                lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
                if (tp2_mode) {
                    lw.attn_q.N = 4096; lw.attn_q.K = 2048;
                    lw.attn_q.nbytes = (size_t)((4096 + 15) >> 4) * (2048 >> 5) * s8tc_tile_bytes_rt(lw.attn_q.gtype);
                    lw.attn_k.N = 256; lw.attn_k.K = 2048;
                    lw.attn_k.nbytes = (size_t)((256 + 15) >> 4) * (2048 >> 5) * s8tc_tile_bytes_rt(lw.attn_k.gtype);
                    lw.attn_v.N = 256; lw.attn_v.K = 2048;
                    lw.attn_v.nbytes = (size_t)((256 + 15) >> 4) * (2048 >> 5) * s8tc_tile_bytes_rt(lw.attn_v.gtype);
                }
            }
            lw.moe_router  = get_mat(lp + "moe.router");
            lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
            lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
            lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
            lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            lw.orig_blob_bytes = lw.blob_bytes;
            lw.orig_up_off = lw.up_off;
            lw.orig_dn_off = lw.dn_off;
            lw.tp2_stile_gu = tp2_mode && gtype_supports_moe_stile(lw.gu_type);
            lw.tp2_stile_dn = tp2_mode && gtype_supports_moe_stile(lw.dn_type);
            if (tp2_mode) {
                size_t up_o = lw.orig_up_off;
                size_t dn_o = lw.orig_dn_off;
                size_t blob_o = lw.orig_blob_bytes;
                if (dn_o < up_o || blob_o <= dn_o || (up_o & 1) || ((blob_o - dn_o) & 1)) {
                    std::fprintf(stderr, "ERROR: [TP2] invalid MoE blob layout at layer %d\n", l);
                    std::exit(1);
                }
                size_t gu_half = up_o / 2;
                size_t dn_half = (blob_o - dn_o) / 2;
                lw.up_off = gu_half;
                lw.dn_off = up_o;
                lw.blob_bytes = 2 * gu_half + dn_half;

                const bool want_q8_gu = tp2_q8_gu_requested && lw.gu_type == GGML_TYPE_Q8_0;
                const bool want_q8_dn = tp2_q8_dn_requested && lw.dn_type == GGML_TYPE_Q8_0;
                auto q8_layout_error = [&](const char* reason) {
                    std::fprintf(stderr, "ERROR: [TP2] invalid Q8_0 stile layout at layer %d: %s\n", l, reason);
                    std::exit(1);
                };
                if (want_q8_gu || want_q8_dn) {
                    if (((lw.up_off | lw.dn_off | lw.blob_bytes |
                          lw.orig_up_off | lw.orig_dn_off | lw.orig_blob_bytes) & 15u) != 0)
                        q8_layout_error("blob offsets and sizes must be 16-byte aligned");
                }
                if (want_q8_gu) {
                    const size_t expected_rb = q8_0_stile_row_bytes(HIDDEN_SIZE);
                    if (lw.gu_row_bytes != expected_rb) q8_layout_error("unexpected GU row bytes");
                    const size_t gu_full = (size_t)MOE_INTER * lw.gu_row_bytes;
                    const size_t gu_half_expected = gu_full / 2;
                    if (lw.orig_up_off != gu_full || lw.orig_dn_off < 2 * gu_full)
                        q8_layout_error("original G/U offsets do not match MOE_INTER rows");
                    if (lw.up_off != gu_half_expected || lw.dn_off != gu_full)
                        q8_layout_error("local G/U offsets do not match 256 rows");
                    lw.tp2_stile_gu = true;
                }
                if (want_q8_dn) {
                    const size_t expected_rb = q8_0_stile_row_bytes(MOE_INTER);
                    if (lw.dn_row_bytes != expected_rb) q8_layout_error("unexpected DN row bytes");
                    const size_t dn_full = (size_t)HIDDEN_SIZE * lw.dn_row_bytes;
                    const size_t dn_half_expected = dn_full / 2;
                    if (lw.orig_blob_bytes - lw.orig_dn_off != dn_full)
                        q8_layout_error("original D size does not match 2048 rows");
                    if (lw.blob_bytes < lw.dn_off || lw.blob_bytes - lw.dn_off != dn_half_expected)
                        q8_layout_error("local D size does not match 1024 rows");
                    lw.tp2_stile_dn = true;
                }

                // Q6_K stile (moe_q6k_stile.hpp): size-preserving 3360 B per
                // 16x256 unit, so every local offset stays unchanged.
                const bool want_q6_gu = tp2_q6_gu_requested && lw.gu_type == GGML_TYPE_Q6_K;
                const bool want_q6_dn = tp2_q6_dn_requested && lw.dn_type == GGML_TYPE_Q6_K;
                auto q6_layout_error = [&](const char* reason) {
                    std::fprintf(stderr, "ERROR: [TP2] invalid Q6_K stile layout at layer %d: %s\n", l, reason);
                    std::exit(1);
                };
                if (want_q6_gu || want_q6_dn) {
                    if (((lw.up_off | lw.dn_off | lw.blob_bytes |
                          lw.orig_up_off | lw.orig_dn_off | lw.orig_blob_bytes) & 15u) != 0)
                        q6_layout_error("blob offsets and sizes must be 16-byte aligned");
                }
                if (want_q6_gu) {
                    const size_t expected_rb = q6_K_stile_row_bytes(HIDDEN_SIZE);
                    if (lw.gu_row_bytes != expected_rb) q6_layout_error("unexpected GU row bytes");
                    const size_t gu_full = (size_t)MOE_INTER * lw.gu_row_bytes;
                    const size_t gu_half_expected = gu_full / 2;
                    if (lw.orig_up_off != gu_full || lw.orig_dn_off < 2 * gu_full)
                        q6_layout_error("original G/U offsets do not match MOE_INTER rows");
                    if (lw.up_off != gu_half_expected || lw.dn_off != gu_full)
                        q6_layout_error("local G/U offsets do not match 256 rows");
                    lw.tp2_stile_gu = true;
                    ++tp2_q6_gu_layers;
                }
                if (want_q6_dn) {
                    const size_t expected_rb = q6_K_stile_row_bytes(MOE_INTER);
                    if (lw.dn_row_bytes != expected_rb) q6_layout_error("unexpected DN row bytes");
                    const size_t dn_full = (size_t)HIDDEN_SIZE * lw.dn_row_bytes;
                    const size_t dn_half_expected = dn_full / 2;
                    if (lw.orig_blob_bytes - lw.orig_dn_off != dn_full)
                        q6_layout_error("original D size does not match 2048 rows");
                    if (lw.blob_bytes < lw.dn_off || lw.blob_bytes - lw.dn_off != dn_half_expected)
                        q6_layout_error("local D size does not match 1024 rows");
                    lw.tp2_stile_dn = true;
                    ++tp2_q6_dn_layers;
                }
            }
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        if (tp2_q6_gu_requested || tp2_q6_dn_requested) {
            // Mixed-format layers keep their existing paths; report what was
            // actually enabled so an explicit A/B cannot silently be a no-op.
            // The default on packs without Q6_K layers stays quiet; a WARNING
            // is emitted only when the caller explicitly requested Q6_K stile.
            const bool any_q6_enabled = tp2_q6_gu_layers > 0 || tp2_q6_dn_layers > 0;
            if (tp2_q6_stile_explicit || any_q6_enabled) {
                printf("[TP2] Q4SM_TP2_Q6_STILE=%s: Q6_K stile enabled on %d/%d GU and %d/%d DN layers\n",
                       tp2_q6_dn_requested ? "gu+dn" : "gu",
                       tp2_q6_gu_layers, NUM_LAYERS, tp2_q6_dn_layers, NUM_LAYERS);
                if (tp2_q6_stile_explicit &&
                    ((tp2_q6_gu_requested && tp2_q6_gu_layers == 0) ||
                     (tp2_q6_dn_requested && tp2_q6_dn_layers == 0))) {
                    std::fprintf(stderr,
                        "WARNING: [TP2] Q4SM_TP2_Q6_STILE=%s requested, but no %s%s%s layer has Q6_K "
                        "weights; that part of the opt-in has no effect.\n",
                        tp2_q6_dn_requested ? "gu+dn" : "gu",
                        (tp2_q6_gu_requested && tp2_q6_gu_layers == 0) ? "GU" : "",
                        ((tp2_q6_gu_requested && tp2_q6_gu_layers == 0) &&
                         (tp2_q6_dn_requested && tp2_q6_dn_layers == 0)) ? "/" : "",
                        (tp2_q6_dn_requested && tp2_q6_dn_layers == 0) ? "DN" : "");
                }
            }
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? (df_lm_q4_compact ? " + compact DF2-Q4 LM" : " + 0.27 GiB DF2-Q4 LM") : "", now_sec() - t0);

        // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
        // PP2 stage0 never loads drafter weights: it only runs verify graphs and commit kernels
        // (pp2_verify_only). Stage1 owns the drafter, selector, LM head and context.
        size_t df_gpu_bytes_report = 0;
        if (pp2_stage_mode && pp2_stage == 0 && !dflash_path.empty()) {
            printf("[PP2] stage0: DFlash2 drafter weights skipped (verify-only; drafter owned by stage1)\n");
        }
        if (tp2_mode && tp2_rank == 0 && !dflash_path.empty()) {
            printf("[TP2] rank0: DFlash2 drafter weights skipped (verify-only; drafter owned by rank1)\n");
        }
        if (!dflash_path.empty() && !(pp2_stage_mode && pp2_stage == 0) &&
            !(tp2_mode && tp2_rank == 0)) {
            Q4IQFile df;
            df.open(dflash_path);
            size_t df_gpu_bytes = 0, df_max_raw = 0;
            std::vector<std::string> df_gpu_names;
            for (const auto& kv : df.map) {
                if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                df_gpu_names.push_back(kv.first);
                const auto& e = kv.second;
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type)) : e.nbytes;
                df_gpu_bytes += align256(bsz);
                if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
            }
            std::sort(df_gpu_names.begin(), df_gpu_names.end());
            CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
            uint8_t* d_df_tmp = nullptr;
            if (df_max_raw > 0) CUDA_CHECK(cudaMalloc(&d_df_tmp, df_max_raw));
            std::unordered_map<std::string, uint8_t*> df_ptrs;
            std::unordered_map<std::string, bool> df_packed;
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : df_gpu_names) {
                const auto& e = df.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                df.read_tensor_host(name, hbuf.data());
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                if (can_p) {
                    CUDA_CHECK(cudaMemcpy(d_df_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = (N >> 4) * (K >> 5);
                    if (e.ggml_type == GGML_TYPE_Q4_0) k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    else                               k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = true;
                    cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_df_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = false;
                    cur += align256(e.nbytes);
                }
            }
            if (d_df_tmp) CUDA_CHECK(cudaFree(d_df_tmp));
            // pred_cb + succ_cb in zero-copy UVA pinned RAM (0 MiB VRAM!)
            const auto& ep = df.entry("sel.pred_cb");
            const auto& es = df.entry("sel.succ_cb");
#ifdef _WIN32
            const void *dev_p_cb = nullptr, *dev_s_cb = nullptr;
            if (win_df_pred_mmap.open_and_pin(dflash_path, ep.offset, ep.nbytes, &dev_p_cb) &&
                win_df_succ_mmap.open_and_pin(dflash_path, es.offset, es.nbytes, &dev_s_cb)) {
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_p_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(dev_s_cb);
            } else {
                win_df_pred_mmap.close();
                win_df_succ_mmap.close();
#else
            {
#endif
                size_t cb_tot = align256(ep.nbytes) + align256(es.nbytes);
                CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, cb_tot, cudaHostAllocMapped));
                df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
                df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
                void* dev_cb = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));
            }

            auto df_mat = [&](const std::string& name) -> GMat {
                const auto& e = df.entry(name);
                GMat m; m.ptr = df_ptrs.at(name); m.gtype = e.ggml_type;
                m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes; m.row_bytes = e.nbytes / (size_t)m.N;
                m.is_s8tc = df_packed[name];
                return m;
            };
            df_fc        = df_mat("fc");
            df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
            df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
            df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                std::string dp = "D" + std::to_string(l) + ".";
                auto& dl = df_layers[l];
                dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
                dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
                dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
                dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
                dl.qkv        = df_mat(dp + "qkv");
                dl.o          = df_mat(dp + "o");
                dl.gu         = df_mat(dp + "gu");
                dl.dn         = df_mat(dp + "dn");
                dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
                dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
                dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
                dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
            }
            df.close();
            has_dflash = true;
            printf("Loaded DFlash2 drafter (%.1f MiB VRAM + 0-VRAM UVA codebooks)\n", df_gpu_bytes / 1048576.0);
            df_gpu_bytes_report = df_gpu_bytes;
        }
        if (debug_log) {
            printf("INIT_BYTES dense_slab_bytes=%zu s8tc_slab_bytes=%zu df_gpu_bytes=%zu\n",
                   dense_slab_bytes, s8tc_slab_bytes, df_gpu_bytes_report);
            printf("INIT_DFLM lm_q4_bytes=%zu compact=%d\n", df_lm_q4_bytes, (int)df_lm_q4_compact);
        }

        // 3. Load optional Control Vector (--cvec)
        if (!cvec_path.empty()) {
            Q4IQFile cf;
            cf.open(cvec_path);
            std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
            cf.read_tensor_host("cvec.dirs", dirs.data());
            cf.read_tensor_host("cvec.scales", h_cvec_scales);
            CUDA_CHECK(cudaMalloc(&d_cvec_dirs, dirs.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
            cf.close();
            has_cvec = true;
            printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
        }

        // 4. Load PLE table into zero-copy UVA pinned host RAM. The GGUF is
        //    fully validated (type/dims/interval, ple_gguf.hpp) and the
        //    .q4iq dictionaries are bounds-checked against its row count
        //    BEFORE the multi-GiB pinned allocation; the device pointer is
        //    only ever cast according to the validated type. Allocation
        //    and stream policy are unchanged (anonymous mapped + register,
        //    main stream); only the element type dispatch is new.
        if ((pp2_stage_mode && pp2_stage == 1) || (tp2_mode && tp2_rank == 1)) {
            std::printf("%s rank1: PLE table load skipped (owned by rank0)\n",
                        tp2_mode ? "[TP2][PLE]" : "[PP2] stage1:");
        } else {
            double tp = now_sec();
            FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
            if (!pf) { fprintf(stderr, "Cannot open PLE GGUF %s\n", ple_gguf_path.c_str()); std::exit(1); }
            uint64_t pf_size = 0;
            std::string ple_err;
            PleDesc desc{};
            if (!ple_file_size(pf, pf_size, ple_err) ||
                !parse_ple_gguf(pf, pf_size, desc, ple_err)) {
                fprintf(stderr, "ERROR: Invalid PLE GGUF %s: %s\n",
                        ple_gguf_path.c_str(), ple_err.c_str());
                fclose(pf);
                std::exit(1);
            }
            if (!has_ple_mult || !has_ple_offs || !has_ple_vsz) {
                fprintf(stderr, "ERROR: PLE dictionaries were not captured from .q4iq\n");
                fclose(pf);
                std::exit(1);
            }
            if (!validate_ple_hash_arrays(h_ple_mult, h_ple_offs, h_ple_vsz,
                                          static_cast<int64_t>(desc.rows), ple_err)) {
                fprintf(stderr, "ERROR: PLE dictionaries do not fit the table in %s: %s\n",
                        ple_gguf_path.c_str(), ple_err.c_str());
                fclose(pf);
                std::exit(1);
            }
            ple_desc = desc;
            const size_t ple_bytes = static_cast<size_t>(desc.bytes);
            const char* ple_tname = "IQ4_NL";
            switch (desc.type) {
                case GGML_TYPE_Q8_0: ple_tname = "Q8_0"; break;
                case GGML_TYPE_BF16: ple_tname = "BF16"; break;
                case GGML_TYPE_F16: ple_tname = "F16"; break;
                default: break;
            }
            if (ple_direct_mode) {
                PleDirectReader::FileIdentity ple_file_identity{};
                const PleDirectReader::FileIdentity* ple_identity = nullptr;
#if defined(__linux__)
                if (!PleDirectReader::file_identity(pf, ple_file_identity)) {
                    std::fprintf(stderr, "ERROR: cannot stat validated PLE GGUF handle\n");
                    std::fclose(pf);
                    std::exit(1);
                }
                ple_identity = &ple_file_identity;
#endif
                if (!ple_direct_reader.open(ple_gguf_path, desc, ple_cache_mb,
                                            ple_prefetch_threads, ple_err, 0, ple_identity)) {
                    std::fprintf(stderr, "ERROR: cannot enable direct PLE I/O: %s\n", ple_err.c_str());
                    std::fclose(pf);
                    std::exit(1);
                }
                std::fclose(pf);
                std::printf("PLE %s direct-I/O enabled (%.2f GiB table, cache_budget=%zu MiB/data=%zu MiB, %u prefetch workers%s)\n",
                            ple_tname, ple_bytes / 1073741824.0, ple_cache_mb,
                            ple_direct_reader.cache_bytes() / (1024 * 1024), ple_prefetch_threads,
                            ple_direct_reader.is_direct() ? ", O_DIRECT" : ", buffered fallback");
            } else {
#ifdef _WIN32
            const void* dev_mapped = nullptr;
            if (win_ple_mmap.open_and_pin(ple_gguf_path, desc.data_off, ple_bytes, &dev_mapped) &&
                (reinterpret_cast<uintptr_t>(dev_mapped) & 15u) == 0) {
                fclose(pf);
                d_ple_base = reinterpret_cast<const uint8_t*>(dev_mapped);
                printf("Loaded PLE %s table (%.2f GiB, %llu rows) via zero-copy UVA mmap in %.2fs\n",
                       ple_tname, ple_bytes / 1073741824.0,
                       static_cast<unsigned long long>(desc.rows), now_sec() - tp);
            } else {
                win_ple_mmap.close();
#endif
                if (!pinned_headroom_ok(desc.bytes, "PLE table")) {
                    fprintf(stderr, "ERROR: Insufficient host RAM headroom for pinned PLE table (see [memcheck] above; refusing to touch %zu bytes)\n",
                            ple_bytes);
                    fclose(pf);
                    std::exit(1);
                }
                bool ple_alloc_ok = tp2_mode
                    ? alloc_tp2_ple_numa0_mapped(&h_ple_uva, ple_bytes)
                    : alloc_numa_interleaved_mapped(&h_ple_uva, ple_bytes);
                if (!ple_alloc_ok) {
                    fprintf(stderr, "ERROR: Failed to allocate pinned PLE buffer (%.2f GiB)\n", ple_bytes / 1073741824.0);
                    fclose(pf);
                    std::exit(1);
                }
                // BF16/F16 kernels issue 128-bit loads: the pinned base must be
                // 16 B-aligned (mmap/cudaHostAllocMapped both guarantee far more).
                if ((reinterpret_cast<uintptr_t>(h_ple_uva) & 15u) != 0) {
                    fprintf(stderr, "ERROR: PLE pinned base is not 16B-aligned\n");
                    fclose(pf);
                    std::exit(1);
                }
                if (fseeko(pf, static_cast<int64_t>(desc.data_off), SEEK_SET) != 0) {
                    fprintf(stderr, "ERROR: Cannot seek to PLE data in %s\n", ple_gguf_path.c_str());
                    fclose(pf);
                    std::exit(1);
                }
                size_t done = 0;
                while (done < ple_bytes) {
                    size_t chunk = std::min<size_t>(ple_bytes - done, 256ULL << 20);
                    size_t got = fread(h_ple_uva + done, 1, chunk, pf);
                    if (got == 0) { fprintf(stderr, "Short PLE read\n"); std::exit(1); }
                    done += got;
                }
                fclose(pf);
                if (tp2_mode) tp2_log_ple_vma("after_load", h_ple_uva, ple_bytes);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
                d_ple_base = reinterpret_cast<const uint8_t*>(dev_p);
                printf("Loaded PLE %s table (%.2f GiB, %llu rows) into zero-copy UVA RAM in %.2fs\n",
                       ple_tname, ple_bytes / 1073741824.0,
                       static_cast<unsigned long long>(desc.rows), now_sec() - tp);
#ifdef _WIN32
            }
#endif
            }
        }

        // 5. Auto-select highest-precision KV mode & allocate states + KV + scratch!
        max_seq = req_max_seq;
        max_groups = (int)(((int64_t)max_seq + 3) / 4);  // overflow-free (max_seq is capped upstream)
        if (req_kv_mode >= 0) {
            kv_mode = req_kv_mode;
        } else {
            // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
            if (eff_total_b >= (20ULL << 30)) {
                if (max_seq <= 65536) kv_mode = 0;
                else if (max_seq <= 524544) kv_mode = 1;
                else kv_mode = 2;
            } else if (eff_total_b >= (10ULL << 30)) {
                kv_mode = (max_seq <= 131072) ? 1 : 2;
            } else {
                kv_mode = (max_seq <= 32768) ? 1 : 2; // 8 GB GPU tier: INT8 up to 32K, INT4 above 32K
            }
        }
        allocate_states_and_scratch(!disable_wy && eff_total_b >= (7ULL << 30), !tp2_mode && eff_total_b < (20ULL << 30));
        if (prefix_cache_slots > 0) {
            prefix_cache.init(prefix_cache_slots, tp2_mode ? 16 : 32, has_dflash);
        }

        // 6. Auto-Resident Expert Placement (100% VRAM on >=16GB; Wave 9 Hybrid CPU+GPU + Adaptive Cache + DMA Prefill on <=12GB!)
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        size_t res_b = (size_t)((eff_total_b < (10ULL << 30) && vram_reserve_mb == 384) ? 224 : vram_reserve_mb) << 20;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }

        // Check whether all experts fit in VRAM; if not and all layers support Hybrid CPU+DMA, enable Wave 9 Hybrid Offload!
        auto gtype_supports_hybrid = [](uint32_t gt) -> bool {
            return gtype_supports_moe_stile(gt) || gtype_supports_moe_s8tc(gt);
        };
        size_t all_exp_aligned_bytes = 0, max_bsz_a = 0;
        bool all_hybrid = true;
        for (int l = exp_l_begin; l < exp_l_end; ++l) {
            size_t bsz_a = align256(layers[l].blob_bytes);
            all_exp_aligned_bytes += (size_t)NUM_EXPERTS * bsz_a;
            if (bsz_a > max_bsz_a) max_bsz_a = bsz_a;
            if (!gtype_supports_hybrid(layers[l].gu_type) || !gtype_supports_hybrid(layers[l].dn_type)) {
                all_hybrid = false;
            }
        }
        bool want_hybrid = (all_exp_aligned_bytes > avail_for_exp) && all_hybrid;
        if (pp2_stage_mode) {
            if (all_exp_aligned_bytes > avail_for_exp) {
                std::fprintf(stderr,
                             "ERROR: [PP2] stage%d layers [%d,%d): %d experts need %.2f GiB VRAM, "
                             "only %.2f GiB available after %zu MiB reserve. "
                             "Refusing PP2 start with offload/UVA experts.\n",
                             pp2_stage, exp_l_begin, exp_l_end,
                             (exp_l_end - exp_l_begin) * NUM_EXPERTS,
                             all_exp_aligned_bytes / 1073741824.0,
                             avail_for_exp / 1073741824.0, (size_t)vram_reserve_mb);
                std::exit(1);
            }
            want_hybrid = false;
        }
        if (tp2_mode) {
            if (all_exp_aligned_bytes > avail_for_exp) {
                std::fprintf(stderr,
                             "ERROR: [TP2] rank%d resident local MoE shards need %.2f GiB VRAM, "
                             "only %.2f GiB available after %zu MiB reserve. "
                             "Refusing TP2 start with any expert offload/UVA.\n",
                             tp2_rank, all_exp_aligned_bytes / 1073741824.0,
                             avail_for_exp / 1073741824.0, (size_t)vram_reserve_mb);
                std::exit(1);
            }
            want_hybrid = false;
        }
        // Decide hybrid before subtracting the staging reserve / building
        // the partition: if the host-RAM headroom check disables hybrid,
        // the reserve stays in the placement budget (review: stage_reserve
        // is only needed while hybrid staging is actually planned).
        if (want_hybrid && !pinned_headroom_ok(all_exp_aligned_bytes, "hybrid experts (all)")) {
            fprintf(stderr, "Hybrid experts: insufficient host RAM headroom, falling back to static UVA\n");
            want_hybrid = false;
        }
        size_t stage_reserve = want_hybrid ? (2ULL * PF_STAGE_CAP * max_bsz_a + (4ULL << 20)) : 0ULL;
        bool reserve_subtracted = false;
        if (want_hybrid && avail_for_exp > stage_reserve + (256ULL << 20)) {
            avail_for_exp -= stage_reserve;
            reserve_subtracted = true;
        } else {
            want_hybrid = false;
        }

        // Build priority order of (layer, expert) from Q4EP measured histogram if present!
        std::vector<std::pair<int, int>> order;
        order.reserve((exp_l_end - exp_l_begin) * NUM_EXPERTS);
        std::vector<uint32_t> prof_cnts(NUM_LAYERS * NUM_EXPERTS, 0);
        bool loaded_prof = false;
        if (!exp_prof_path.empty()) {
            FILE* ef = fopen(exp_prof_path.c_str(), "rb");
            if (ef) {
                uint32_t magic = 0;
                if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                    if (fread(prof_cnts.data(), 4, prof_cnts.size(), ef) == prof_cnts.size()) {
                        std::vector<std::pair<uint32_t, int>> ranked;
                        ranked.reserve(prof_cnts.size());
                        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
                            ranked.push_back({prof_cnts[idx], idx});
                        }
                        std::stable_sort(ranked.begin(), ranked.end(),
                            [](const auto& a, const auto& b){ return a.first > b.first; });
                        for (const auto& r : ranked) {
                            const int l = r.second / NUM_EXPERTS;
                            if (l >= exp_l_begin && l < exp_l_end)
                                order.push_back({l, r.second % NUM_EXPERTS});
                        }
                        loaded_prof = true;
                    }
                }
                fclose(ef);
            }
        }
        if (!loaded_prof) {
            order.clear();
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = exp_l_begin; l < exp_l_end; ++l)
                    order.push_back({l, e});
        }

        // Partition experts into VRAM vs Host RAM. Rebuilt if hybrid is
        // abandoned after the staging reserve was subtracted, so the
        // reserve returns to the placement budget in that case.
        std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
        size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
        auto build_partition = [&]() {
            std::fill(in_vram.begin(), in_vram.end(), false);
            vram_exp_bytes = 0;
            uva_exp_bytes = 0;
            vram_experts = 0;
            for (const auto& le : order) {
                size_t bsz = align256(layers[le.first].blob_bytes);
                if (vram_exp_bytes + bsz <= avail_for_exp) {
                    in_vram[le.first * 256 + le.second] = true;
                    vram_exp_bytes += bsz;
                    vram_experts++;
                } else {
                    uva_exp_bytes += bsz;
                }
            }
        };
        build_partition();
        if (pp2_stage_mode && (uva_exp_bytes != 0 || vram_experts != total_experts)) {
            std::fprintf(stderr,
                         "ERROR: [PP2] stage%d internal placement check failed: "
                         "vram_experts=%d total_experts=%d uva_exp_bytes=%zu\n",
                         pp2_stage, vram_experts, total_experts, uva_exp_bytes);
            std::exit(1);
        }
        if (tp2_mode && (uva_exp_bytes != 0 || vram_experts != total_experts || hybrid_offload)) {
            std::fprintf(stderr,
                         "ERROR: [TP2] rank%d internal placement check failed: "
                         "vram_experts=%d total_experts=%d uva_exp_bytes=%zu hybrid=%d\n",
                         tp2_rank, vram_experts, total_experts, uva_exp_bytes, (int)hybrid_offload);
            std::exit(1);
        }

        double te = now_sec();
        // Allocate host-mapped UVA/hybrid expert buffer BEFORE the large VRAM expert slab so
        // Windows WDDM does not starve GART/page-table mappings after VRAM reaches ~98%.
        if (want_hybrid) {
            // NUMA-interleaved pinned host allocation for ALL experts (4x higher RAM BW on multi-NUMA EPYC, 0 D2H on eviction!)
            if (alloc_numa_interleaved_mapped(&h_exp_all, all_exp_aligned_bytes)) {
                hybrid_offload = true;
                void* dp = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_all, 0));
                d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
            } else {
                // Low host RAM fallback -> standard static UVA. Return the
                // staging reserve and rebuild the partition before the
                // d_exp_vram allocation below.
                cudaGetLastError();
                want_hybrid = false;
                if (reserve_subtracted) {
                    avail_for_exp += stage_reserve;
                    reserve_subtracted = false;
                }
                build_partition();
            }
        }
        if (hybrid_offload && (router_hist_enabled || !router_hist_out_path.empty())) {
            fprintf(stderr, "ERROR: Q4SM_ROUTER_HIST and Q4SM_HIST_OUT are not supported with hybrid-offload experts.\n");
            std::exit(1);
        }
        if (!hybrid_offload && uva_exp_bytes > 0) {
            if (!pinned_headroom_ok(uva_exp_bytes, "static UVA experts")) {
                fprintf(stderr, "ERROR: Insufficient host RAM headroom for static UVA experts (see [memcheck] above)\n");
                std::exit(1);
            }
            CUDA_CHECK(cudaHostAlloc(&h_exp_uva, uva_exp_bytes, cudaHostAllocMapped));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
            d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        }
        if (vram_exp_bytes > 0) CUDA_CHECK(cudaMalloc(&d_exp_vram, vram_exp_bytes));

        // Seed initial EMA scores from profile for Adaptive VRAM Expert Cache
        uint32_t max_pc = 1;
        for (auto c : prof_cnts) if (c > max_pc) max_pc = c;
        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
            exp_vram_slot[idx] = -1;
            h_exp_in_vram[idx] = in_vram[idx] ? 1 : 0;
            exp_ema[idx] = loaded_prof ? (0.3f + 2.5f * ((float)prof_cnts[idx] / (float)max_pc)) : 0.5f;
        }
        if (hybrid_offload) {
            slot_owner.assign(vram_experts, -1);
            slot_byte_off.assign(vram_experts, 0);
            slot_cap.assign(vram_experts, 0);
        }

        size_t v_cur = 0, u_cur = 0, all_cur = 0;
        int slot_cur = 0;
        std::vector<uint8_t> layer_buf;
        for (int l = exp_l_begin; l < exp_l_end; ++l) {
            std::string bname = "L" + std::to_string(l) + ".moe.blobs";
            const auto& e_ent = mf.entry(bname);
            size_t bsz = layers[l].blob_bytes;
            size_t bsz_a = align256(bsz);
            uint32_t l_gu_t = layers[l].gu_type;
            uint32_t l_dn_t = layers[l].dn_type;
            bool rp_gu = gtype_supports_moe_stile(l_gu_t);
            bool rp_dn = gtype_supports_moe_stile(l_dn_t);
            if (tp2_mode) {
                rp_gu = layers[l].tp2_stile_gu;
                rp_dn = layers[l].tp2_stile_dn;
                // Load only this rank's row-half of every expert, strictly in VRAM.
                const size_t gu_half = layers[l].up_off;                    // 256 GU rows
                const size_t dn_half = bsz - layers[l].dn_off;              // 1024 DN rows
                const size_t orig_blob = layers[l].orig_blob_bytes;
                const size_t orig_up = layers[l].orig_up_off;
                const size_t orig_dn = layers[l].orig_dn_off;
                if (layer_buf.size() < (size_t)NUM_EXPERTS * bsz) layer_buf.resize((size_t)NUM_EXPERTS * bsz);
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    uint8_t* dst = layer_buf.data() + (size_t)e * bsz;
                    uint64_t base_off = e_ent.offset + (uint64_t)e * (uint64_t)orig_blob;
                    mf.read_slice(base_off + (uint64_t)tp2_rank * gu_half, dst, gu_half);
                    mf.read_slice(base_off + orig_up + (uint64_t)tp2_rank * gu_half,
                                  dst + gu_half, gu_half);
                    mf.read_slice(base_off + orig_dn + (uint64_t)tp2_rank * dn_half,
                                  dst + 2 * gu_half, dn_half);
                }
                if (rp_gu || rp_dn) {
                    // Repack the local half in-place to the same 16-row stile layout
                    // used by the 1-GPU sm_75 stile kernels (row tiles divide 256/1024).
                    const size_t up_off_l = layers[l].up_off;
                    const size_t dn_off_l = layers[l].dn_off;
                    auto worker = [&](int e0, int e1) {
                        for (int e = e0; e < e1; ++e) {
                            uint8_t* ptr = layer_buf.data() + (size_t)e * bsz;
                            if (rp_gu) {
                                if (l_gu_t == GGML_TYPE_Q8_0) {
                                    if (!repack_q8_0_matrix_to_stile_host(ptr, MOE_INTER / 2, HIDDEN_SIZE) ||
                                        !repack_q8_0_matrix_to_stile_host(ptr + up_off_l, MOE_INTER / 2, HIDDEN_SIZE)) {
                                        std::fprintf(stderr, "ERROR: [TP2] Q8_0 GU repack validation failed at layer %d expert %d\n", l, e);
                                        std::exit(1);
                                    }
                                } else if (l_gu_t == GGML_TYPE_Q6_K) {
                                    if (!repack_q6_K_matrix_to_stile_host(ptr, MOE_INTER / 2, HIDDEN_SIZE) ||
                                        !repack_q6_K_matrix_to_stile_host(ptr + up_off_l, MOE_INTER / 2, HIDDEN_SIZE)) {
                                        std::fprintf(stderr, "ERROR: [TP2] Q6_K GU repack validation failed at layer %d expert %d\n", l, e);
                                        std::exit(1);
                                    }
                                } else {
                                    repack_moe_matrix_to_stile_host(l_gu_t, ptr, MOE_INTER / 2, HIDDEN_SIZE);
                                    repack_moe_matrix_to_stile_host(l_gu_t, ptr + up_off_l, MOE_INTER / 2, HIDDEN_SIZE);
                                }
                            }
                            if (rp_dn) {
                                if (l_dn_t == GGML_TYPE_Q8_0) {
                                    if (!repack_q8_0_matrix_to_stile_host(ptr + dn_off_l, HIDDEN_SIZE / 2, MOE_INTER)) {
                                        std::fprintf(stderr, "ERROR: [TP2] Q8_0 DN repack validation failed at layer %d expert %d\n", l, e);
                                        std::exit(1);
                                    }
                                } else if (l_dn_t == GGML_TYPE_Q6_K) {
                                    if (!repack_q6_K_matrix_to_stile_host(ptr + dn_off_l, HIDDEN_SIZE / 2, MOE_INTER)) {
                                        std::fprintf(stderr, "ERROR: [TP2] Q6_K DN repack validation failed at layer %d expert %d\n", l, e);
                                        std::exit(1);
                                    }
                                } else {
                                    repack_moe_matrix_to_stile_host(l_dn_t, ptr + dn_off_l, HIDDEN_SIZE / 2, MOE_INTER);
                                }
                            }
                        }
                    };
                    std::thread t0(worker,   0,  64);
                    std::thread t1(worker,  64, 128);
                    std::thread t2(worker, 128, 192);
                    worker(192, 256);
                    t0.join(); t1.join(); t2.join();
                }
                const uint8_t* h_ptrs[NUM_EXPERTS];
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    const int idx = l * NUM_EXPERTS + e;
                    const uint8_t* src = layer_buf.data() + (size_t)e * bsz;
                    exp_blob_size[idx] = bsz;
                    CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                    h_ptrs[e] = d_exp_vram + v_cur;
                    v_cur += bsz_a;
                }
                CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                continue;
            }
            if (layer_buf.size() < e_ent.nbytes) layer_buf.resize(e_ent.nbytes);
            mf.read_tensor_host(bname, layer_buf.data());
            if (rp_gu || rp_dn) {
                const size_t up_off_l = layers[l].up_off;
                const size_t dn_off_l = layers[l].dn_off;
                auto worker = [&](int e0, int e1) {
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* ptr = layer_buf.data() + (size_t)e * bsz;
                        if (rp_gu) {
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr,            MOE_INTER,   HIDDEN_SIZE);
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr + up_off_l, MOE_INTER,   HIDDEN_SIZE);
                        }
                        if (rp_dn) {
                            repack_moe_matrix_to_stile_host(l_dn_t, ptr + dn_off_l, HIDDEN_SIZE, MOE_INTER);
                        }
                    }
                };
                std::thread t0(worker,   0,  64);
                std::thread t1(worker,  64, 128);
                std::thread t2(worker, 128, 192);
                worker(192, 256);
                t0.join(); t1.join(); t2.join();
            }
            const uint8_t* h_ptrs[NUM_EXPERTS];
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                const int idx = l * NUM_EXPERTS + e;
                const uint8_t* src = layer_buf.data() + (size_t)e * bsz;
                exp_blob_size[idx] = bsz;
                if (hybrid_offload) {
                    memcpy(h_exp_all + all_cur, src, bsz);
                    h_exp_host_ptrs[idx] = h_exp_all + all_cur;
                    if (in_vram[idx]) {
                        CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                        h_ptrs[e] = d_exp_vram + v_cur;
                        exp_vram_slot[idx] = slot_cur;
                        slot_owner[slot_cur] = idx;
                        slot_byte_off[slot_cur] = v_cur;
                        slot_cap[slot_cur] = bsz_a;
                        slot_cur++;
                        v_cur += bsz_a;
                    } else {
                        h_ptrs[e] = d_exp_uva_dev + all_cur;
                    }
                    h_ptrs_mirror[l][e] = h_ptrs[e];
                    all_cur += bsz_a;
                } else if (in_vram[idx]) {
                    CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                    h_ptrs[e] = d_exp_vram + v_cur;
                    v_cur += bsz_a;
                } else {
                    memcpy(h_exp_uva + u_cur, src, bsz);
                    h_ptrs[e] = d_exp_uva_dev + u_cur;
                    u_cur += bsz_a;
                }
            }
            CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        mf.close();

        if (pp2_stage_mode) {
            if (hybrid_offload || vram_experts != total_experts) {
                std::fprintf(stderr,
                             "ERROR: [PP2] stage%d expert placement is not fully VRAM-resident "
                             "(vram_experts=%d total=%d hybrid=%d UVA=%zu bytes)\n",
                             pp2_stage, vram_experts, total_experts, (int)hybrid_offload, uva_exp_bytes);
                std::exit(1);
            }
            std::printf("[PP2] stage%d device=%d layers=[%d,%d): experts=%d/%d VRAM=%.2f GiB "
                        "UVA=0 hybrid_offload=0\n",
                        pp2_stage, cuda_device, exp_l_begin, exp_l_end,
                        vram_experts, total_experts, vram_exp_bytes / 1073741824.0);
        }
        if (tp2_mode) {
            if (hybrid_offload || vram_experts != total_experts || uva_exp_bytes != 0) {
                std::fprintf(stderr,
                             "ERROR: [TP2] rank%d expert placement is not fully VRAM-resident "
                             "(vram_experts=%d total=%d hybrid=%d UVA=%zu bytes)\n",
                             tp2_rank, vram_experts, total_experts, (int)hybrid_offload, uva_exp_bytes);
                std::exit(1);
            }
            std::printf("[TP2] rank%d device=%d local MoE shards: experts=%d/%d VRAM=%.2f GiB "
                        "UVA=0 hybrid_offload=0\n",
                        tp2_rank, cuda_device, vram_experts, total_experts,
                        vram_exp_bytes / 1073741824.0);
        }

        if (hybrid_offload) {
            CUDA_CHECK(cudaMalloc(&d_exp_in_vram,   NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(d_exp_in_vram, h_exp_in_vram, NUM_LAYERS * NUM_EXPERTS, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_step_exp_hits, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_step_exp_hits, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_seq,     sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_exp_seq, 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_seq,     0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_exp_seq, 0, 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_dec_exp_ptrs,     NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMalloc(&d_gpu_cold_ids,     PF_STAGE_CAP * sizeof(int)));
            cap_buckets.clear();
            for (int s = 0; s < vram_experts; ++s) {
                size_t cap = slot_cap[s];
                bool found = false;
                for (auto& b : cap_buckets) {
                    if (b.cap == cap) { b.slots.push_back(s); found = true; break; }
                }
                if (!found) {
                    CapBucket nb; nb.cap = cap; nb.slots.push_back(s);
                    cap_buckets.push_back(std::move(nb));
                }
            }
            CUDA_CHECK(cudaHostAlloc(&h_doorbell, sizeof(HybridMoEDoorbell), cudaHostAllocMapped));
            memset(h_doorbell, 0, sizeof(HybridMoEDoorbell));
            void* dp_db = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp_db, h_doorbell, 0));
            d_doorbell = reinterpret_cast<HybridMoEDoorbell*>(dp_db);

            for (int b = 0; b < 2; ++b) {
                CUDA_CHECK(cudaMalloc(&d_pf_stage[b],      (size_t)PF_STAGE_CAP * max_bsz_a));
                CUDA_CHECK(cudaMalloc(&d_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*), cudaHostAllocDefault));
                memset(h_pf_stage_ptrs[b], 0, NUM_EXPERTS * sizeof(uint8_t*));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_exp[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_start[b], PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_cnt[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_n_tiles[b],    sizeof(int)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_tile_buf[b], (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));
            }
            CUDA_CHECK(cudaHostAlloc(&h_pf_exp_off, 257 * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_pf_hot_buf, (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));

            uint32_t gu_t[NUM_LAYERS], dn_t[NUM_LAYERS];
            size_t gu_rb[NUM_LAYERS], dn_rb[NUM_LAYERS], up_o[NUM_LAYERS], dn_o[NUM_LAYERS];
            for (int l = 0; l < NUM_LAYERS; ++l) {
                gu_t[l]  = layers[l].gu_type;      dn_t[l]  = layers[l].dn_type;
                gu_rb[l] = layers[l].gu_row_bytes; dn_rb[l] = layers[l].dn_row_bytes;
                up_o[l]  = layers[l].up_off;       dn_o[l]  = layers[l].dn_off;
            }
            int req_cpu = 0;
            if (const char* ev = std::getenv("QWEN4_CPU_THREADS")) req_cpu = std::atoi(ev);
            cpu_pool.start(h_doorbell, h_exp_host_ptrs, gu_t, dn_t, gu_rb, dn_rb, up_o, dn_o, req_cpu);
        }

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
        printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, %s RAM = %.2f GiB, profile=%s%s) loaded in %.2fs\n",
               vram_experts, total_experts, 100.0 * vram_experts / total_experts,
               vram_exp_bytes / 1073741824.0,
               hybrid_offload ? "Hybrid-CPU+DMA" : "UVA",
               (hybrid_offload ? all_exp_aligned_bytes : uva_exp_bytes) / 1073741824.0,
               loaded_prof ? "yes" : "round-robin",
               hybrid_offload ? (cpu_pool.use_avx2 ? ", AVX2+AdaptCache" : ", Scalar+AdaptCache") : "",
               now_sec() - te);
        if (hybrid_offload) {
            printf("Wave 9 Hybrid Offload ON: %d CPU threads (%s) + %d-slot Adaptive VRAM Cache + 2x%d DMA Prefill Staging\n",
                   cpu_pool.n_threads, cpu_pool.use_avx2 ? "AVX2+FMA exact-INT8" : "scalar", vram_experts, PF_STAGE_CAP);
        }
        printf("Ready! max_seq=%d (%s KV, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               max_seq, kv_str, (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0);

        // Warm up cuBLAS BF16-TC + FP16-TC kernels during init() so the very first cold prefill pays ZERO JIT overhead!
        if (!is_sm75) {
            float al = 1.0f, be = 0.0f;
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            int wb = pf_chunk;
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 264, wb, 8192, &al,
                d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
                d_hc_down_inj_f32, CUDA_R_32F, 264, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
                d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
                d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (d_pf_A_f16 != nullptr) {
                CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                    d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                    d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        allocate_merged_arena();

        reset_state();
        if (!tp2_mode) capture_graphs();
#ifdef _WIN32
        {
            size_t post_free = 0, post_total = 0;
            if (cudaMemGetInfo(&post_free, &post_total) == cudaSuccess && post_free < (192ULL << 20)) {
                printf("  [WDDM-WARN] Only %.2f GiB VRAM free after graph capture (reserve=%d MiB); Windows WDDM may silently page VRAM!\n"
                       "              Consider increasing --vram-reserve-mb (e.g. %d).\n",
                       post_free / 1073741824.0, vram_reserve_mb, vram_reserve_mb + 256);
            }
        }
#endif
        if (debug_log) {
            size_t free_init = 0, total_init = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_init, &total_init));
            printf("INIT_VRAM free_bytes=%zu free_mib=%.1f total_bytes=%zu total_mib=%.1f\n",
                   free_init, free_init / 1048576.0, total_init, total_init / 1048576.0);
            printf("INIT_ARENA requested_slices=%d actual_slices=%d arena_bytes=%zu arena_mib=%.1f merged_stile_ok=%d\n",
                   merge_slices_requested, merged_arena_slices_actual, merged_arena_bytes_actual,
                   merged_arena_bytes_actual / 1048576.0, (int)merged_stile_ok);
        }
    }

    // Q4SM-43/45 merged-slice arena allocation (see block comment).
    void allocate_merged_arena() {
        // Q4SM-43/45 merged-slice arena (only when armed; window <= 16x64 rows).
        // Called at the end of init(), after expert placement has finalized
        // hybrid_offload and every mandatory buffer is allocated, so the
        // skip check and free-VRAM fallback below are accurate. Skipped
        // entirely when merged-slice cannot run (non-stile routed types
        // or hybrid offload); VRAM fallback then drops 16 -> 8 -> 4 -> off.
        merged_arena_slices_actual = 0;
        merged_arena_bytes_actual = 0;
        if (is_sm75 && !tp2_mode && merge_slices >= 2) {
            merged_stile_ok = true;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (!gtype_supports_moe_stile(layers[l].gu_type) ||
                    !gtype_supports_moe_stile(layers[l].dn_type)) merged_stile_ok = false;
            }
            if (!merged_stile_ok || hybrid_offload) {
                if (debug_log)
                    printf("sm_75 merged-slice arena skipped (stile_ok=%d hybrid_offload=%d)\n",
                           (int)merged_stile_ok, (int)hybrid_offload);
            } else {
            auto mg_arena_bytes = [&](int slices) -> size_t {
                const size_t W = (size_t)slices * 64;
                size_t b = W * sizeof(int64_t)
                    + 2 * W * HC_DIM * sizeof(__nv_bfloat16)
                    + 2 * W * HIDDEN_SIZE * sizeof(__nv_bfloat16)
                    + W * 64 * sizeof(block_q8_1) + W * 256 * sizeof(block_q8_1)
                    + W * 8 * 16 * sizeof(block_q8_1)
                    + W * 8 * HIDDEN_SIZE * sizeof(float)
                    + 3 * W * 512 * sizeof(__nv_bfloat16) + W * 16 * sizeof(block_q8_1)
                    + W * 8 * sizeof(float) + W * sizeof(float) + W * 4 * sizeof(float)
                    + (has_dflash ? W * 10240 * sizeof(__nv_bfloat16) : 0)
                    + (size_t)slices * 257 * sizeof(int) + 2 * (size_t)slices * 512 * sizeof(int)
                    + 257 * sizeof(int) + 2 * W * 8 * sizeof(int)
                    + 2 * 256 * sizeof(int) + 2 * sizeof(int)
                    + 6 * 4096 * sizeof(int) + 2 * sizeof(int);
                return b;
            };
            {
                size_t free_b = 0, total_b = 0;
                CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                const size_t margin = (size_t)256 << 20;
                while (merge_slices > 4 && free_b < mg_arena_bytes(merge_slices) + margin) {
                    int next_slices = (merge_slices > 8) ? 8 : 4;
                    printf("sm_75 merged-slice: free VRAM %zu MiB too tight for %d-slice arena (%zu MiB), falling back to %d slices\n",
                           free_b >> 20, merge_slices, mg_arena_bytes(merge_slices) >> 20, next_slices);
                    merge_slices = next_slices;
                }
                if (merge_slices == 4 && free_b < mg_arena_bytes(4) + margin) {
                    printf("sm_75 merged-slice: free VRAM %zu MiB too tight for 4-slice arena (%zu MiB), disabling merged MoE\n",
                           free_b >> 20, mg_arena_bytes(4) >> 20);
                    merge_slices = 0;
                }
            }
            if (merge_slices >= 2) {
            const size_t W = (size_t)merge_slices * 64;
            CUDA_CHECK(cudaMalloc(&d_mg_tok_ids, W * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_mg_hyper,    W * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_normed,   W * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_sh_out,   W * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_mixed,    W * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_q8,       W * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_mg_q8_8192,  W * 256 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_mg_inter,    W * 8 * 16 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_mg_sh_g,     W * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_sh_u,     W * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_sh_act,   W * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_q8_512,   W * 16  * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_mg_part8,    W * 8 * HIDDEN_SIZE * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mg_topkw,    W * 8 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mg_sh_gate,  W * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mg_inj_w,    W * 4 * sizeof(float)));
            if (has_dflash) CUDA_CHECK(cudaMalloc(&d_mg_taps, W * 10240 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_mg_slice_off,  (size_t)merge_slices * 257 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_slice_tok,  (size_t)merge_slices * 512 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_slice_slot, (size_t)merge_slices * 512 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_win_off,  257 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_win_tok,  W * 8 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_win_slot, W * 8 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_plain_act_gu, 256 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_n_plain_gu,   sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_plain_act_dn, 256 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_n_plain_dn,   sizeof(int)));
            const size_t TILECAP = 4096;
            CUDA_CHECK(cudaMalloc(&d_mg_tile_exp_g,   TILECAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_tile_start_g, TILECAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_tile_cnt_g,   TILECAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_n_tiles_g,    sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_tile_exp_d,   TILECAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_tile_start_d, TILECAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_tile_cnt_d,   TILECAP * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_mg_n_tiles_d,    sizeof(int)));
            merged_arena_slices_actual = merge_slices;
            merged_arena_bytes_actual = mg_arena_bytes(merge_slices);
            if (debug_log) {
                printf("sm_75 merged-slice MoE: windows of up to %d slices (W=%zu, arena %.1f MiB), pf GU thresh>%d, pf DN thresh>%d, stile_ok=%d\n",
                       merge_slices, W, merged_arena_bytes_actual / 1048576.0,
                       pf_gu_thresh, pf_dn_thresh, (int)merged_stile_ok);
            }
            }
            } // else (merged-slice can run)
        }
        if (is_sm75 && merge_slices_requested >= 16 && merged_arena_slices_actual < 16) {
            fprintf(stderr,
                    "!!! WARNING: sm_75 merged-slice arena degraded: requested=%d actual_slices=%d (arena %.1f MiB, stile_ok=%d hybrid=%d). Prefill merged-MoE speed will be lower.\n",
                    merge_slices_requested, merged_arena_slices_actual,
                    merged_arena_bytes_actual / 1048576.0, (int)merged_stile_ok, (int)hybrid_offload);
            fflush(stderr);
        }
    }

    void allocate_states_and_scratch(bool enable_wy, bool use_phase_alias = false) {
        CUDA_CHECK(cudaMalloc(&d_ple_prev, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        const int gdn_state_vh = tp2_mode ? 16 : 32;
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_state[i],     (size_t)gdn_state_vh * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv[i],    (size_t)max_verify_T * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_save[i],    (size_t)max_verify_T * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save[i],  (size_t)max_verify_T * 12288 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        const float* h_neg_A[30];
        const float* h_dt_bias[30];
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3;
            h_neg_A[gi]   = layers[l].gdn_neg_A;
            h_dt_bias[gi] = layers[l].gdn_dt_bias;
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save_ptrs, 30 * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_ba_save_ptrs,   30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_neg_A_ptrs,     30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_dt_bias_ptrs,   30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_state_ptrs,     30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_qkvz_save_ptrs, d_gdn_qkvz_save, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_ba_save_ptrs,   d_gdn_ba_save,   30 * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_neg_A_ptrs,     h_neg_A,         30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_dt_bias_ptrs,   h_dt_bias,       30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_state_ptrs,     d_gdn_state,     30 * sizeof(float*),         cudaMemcpyHostToDevice));

        // KV Cache (10 QSA layers; TP2 keeps one local KV head per rank with stride 1)
        const size_t kv_heads = tp2_mode ? 1ULL : 2ULL;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * kv_heads * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * kv_heads * 256 * sizeof(int8_t);
                size_t sb = (size_t)max_seq * kv_heads * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            } else {
                size_t kb = (size_t)max_seq * kv_heads * 128 * sizeof(uint8_t);
                size_t sb = (size_t)max_seq * kv_heads * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            }
            CUDA_CHECK(cudaMalloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_k_sc[q],  (size_t)max_groups * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_tail[q],  3 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16)));
        }
        // Wave 24D: All-10-layer QSA pointer arrays + speculative tree indexer buffer (<2 KB VRAM)
        const float* h_idx_kn[NUM_QSA_LAYERS];
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) h_idx_kn[q] = layers[q * 4 + 3].attn_idx_kn;
        CUDA_CHECK(cudaMalloc(&d_k_cache_ptrs,      NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_v_cache_ptrs,      NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_k_scales_ptrs,     NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_v_scales_ptrs,     NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_idx_tail_ptrs,     NUM_QSA_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_idx_raw_save_ptrs, NUM_QSA_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_grp_ptrs,    NUM_QSA_LAYERS * sizeof(int8_t*)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_sc_ptrs,     NUM_QSA_LAYERS * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_idx_kn_ptrs,       NUM_QSA_LAYERS * sizeof(const float*)));
        CUDA_CHECK(cudaMemcpy(d_k_cache_ptrs,      d_k_cache,      NUM_QSA_LAYERS * sizeof(void*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_cache_ptrs,      d_v_cache,      NUM_QSA_LAYERS * sizeof(void*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_scales_ptrs,     d_k_scales,     NUM_QSA_LAYERS * sizeof(half*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_scales_ptrs,     d_v_scales,     NUM_QSA_LAYERS * sizeof(half*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_tail_ptrs,     d_idx_tail,     NUM_QSA_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_raw_save_ptrs, d_idx_raw_save, NUM_QSA_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_k_grp_ptrs,    d_idx_k_grp,    NUM_QSA_LAYERS * sizeof(int8_t*),        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_k_sc_ptrs,     d_idx_k_sc,     NUM_QSA_LAYERS * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_kn_ptrs,       h_idx_kn,       NUM_QSA_LAYERS * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_idx_spec_k_s8, 8 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_idx_spec_k_sc, 8 * sizeof(float)));

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMalloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            }
            if (is_sm75) {
                CUDA_CHECK(cudaMalloc(&d_df_extra_tiles, 512 * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_df_num_extra, sizeof(int)));
                CUDA_CHECK(cudaHostAlloc(&h_df_extra_tiles, 512 * sizeof(int), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&h_df_num_extra, sizeof(int), cudaHostAllocDefault));
                int z = 0;
                CUDA_CHECK(cudaMemcpy(d_df_num_extra, &z, sizeof(int), cudaMemcpyHostToDevice));
            }
        }

        int C = std::max(pf_chunk, max_verify_T);
        CUDA_CHECK(cudaMalloc(&d_tok_ids, C * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_len, sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_hyper,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_normed, (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_inj_f32, (size_t)C * 264 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_down, (size_t)C * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mixed,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_inj_w,   (size_t)C * 4 * sizeof(float)));

        size_t exact_max_B = (size_t)std::max(max_verify_T, 64);
        CUDA_CHECK(cudaMalloc(&d_q8_8192, exact_max_B * 256 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_256,  exact_max_B * 8   * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_2048, (size_t)C * 64  * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_4096, exact_max_B * 128 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_512,  exact_max_B * 16  * sizeof(block_q8_1)));
        if (is_sm75) {
            CUDA_CHECK(cudaMalloc(&d_sk4_panel_words, (size_t)2 * SK4_PANEL_WORDS_CAP * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_sk4_panel_ds, (size_t)2 * SK4_PANEL_DS_CAP * sizeof(half2)));
        }
        CUDA_CHECK(cudaMalloc(&d_block_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        // Verify-only persistent d_ple_gvn (read by commit_verify_state_body after Layer 39); prefill aliases Phase A!
        CUDA_CHECK(cudaMalloc(&d_ple_gvn, (size_t)(use_phase_alias ? max_verify_T : C) * HC_DIM * sizeof(__nv_bfloat16)));

        // Score buffer: idx_batch tokens * max_groups floats (4 MiB at 64K, 16 MiB at 1M!)
        idx_batch = (max_groups <= 32768) ? 64 : 16;
        CUDA_CHECK(cudaMalloc(&d_qsa_scores, (size_t)idx_batch * max_groups * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids,      (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,        (size_t)C * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_cnt,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_off,       257 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act_exp,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_act,         sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok,    (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_slot,   (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_exp,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_start,    PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_cnt,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_tiles,       sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_hc_part4,      (size_t)8 * exact_max_B * 260 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sk2_part,      (size_t)2 * exact_max_B * HIDDEN_SIZE * sizeof(float)));
        if (tp2_mode) {
            CUDA_CHECK(cudaMalloc(&d_tp2_inbox, (size_t)TP2_INBOX_SLOTS * TP2_INBOX_SLOT_BYTES));
            CUDA_CHECK(cudaMalloc(&d_tp2_ready, TP2_INBOX_SLOTS * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_tp2_consumed, TP2_INBOX_SLOTS * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_tp2_seq, sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_tp2_cur_seq, sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_tp2_err, 2 * sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_tp2_ready, 0, TP2_INBOX_SLOTS * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemset(d_tp2_consumed, 0, TP2_INBOX_SLOTS * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemset(d_tp2_seq, 0, sizeof(uint64_t)));
            CUDA_CHECK(cudaMemset(d_tp2_cur_seq, 0, sizeof(uint64_t)));
            CUDA_CHECK(cudaMemset(d_tp2_err, 0, 2 * sizeof(unsigned long long)));
            CUDA_CHECK(cudaHostAlloc(&h_tp2_err_pin, 2 * sizeof(unsigned long long), cudaHostAllocDefault));
            h_tp2_err_pin[0] = 0; h_tp2_err_pin[1] = 0;
            CUDA_CHECK(cudaMalloc(&d_tp2_gdn_qkvz_compact, (size_t)C * 8192 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_tp2_gdn_ba_local, (size_t)C * 32 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_tp2_dn_full, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_tp2_gu_local_canon, (size_t)C * 8 * 8 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_tp2_lm_local, (size_t)max_verify_T * sizeof(Tp2LmPair)));
        }

        size_t max_part_slots = tp2_mode
            ? ((size_t)C * 8 * 16)
            : std::max<size_t>((size_t)max_verify_T * 16 * 16, (size_t)C * 16 * (is_sm75 ? 16 : 1));
        int C_pad = ((C + 63) / 64) * 64;
        int n_ch_max = C_pad / 64;

        if (use_phase_alias) {
            // Wave 9/12.5: Alias 5 strictly disjoint per-phase slabs inside d_phase_union (~480 MiB saved!)
            size_t szA = align256((size_t)C * PLE_IN_DIM * 2) + align256((size_t)C * HC_DIM * 2) * 5
                       + align256((size_t)C * HIDDEN_SIZE * 2);
            size_t szB = align256((size_t)C * 12288 * 2) + align256((size_t)C * 64 * 4) + align256((size_t)C * 4096 * 2);
            if (enable_wy) {
                szB += align256((size_t)32 * C_pad * 128 * 2) * 4
                     + align256((size_t)32 * n_ch_max * 64 * 64 * 2)
                     + align256((size_t)32 * n_ch_max * 4)
                     + align256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * 4);
            }
            size_t szC = align256((size_t)C * 8192 * 2) + align256((size_t)C * 512 * 2) * 2
                       + align256((size_t)C * 640 * 2) + align256((size_t)C * 4096 * 2) * 3
                       + align256((size_t)C * 4 * 128) + align256((size_t)C * 4 * 4)
                       + align256((size_t)C * 512 * 4)
                       + align256(max_part_slots * 256 * 4) + align256(max_part_slots * 4) * 2;
            // d_moe_inter_q8 carries the raw grouped-DN tail pad (see
            // moe_inter_q8_layout.hpp) so its over-read never reaches
            // d_moe_part8, which the same kernel writes.
            size_t szD = align256((size_t)C * 256 * 4) + align256(q4iq_layout::moe_inter_q8_alloc_bytes((size_t)C * 8))
                       + align256((size_t)C * 8 * HIDDEN_SIZE * 4)
                       + align256((size_t)C * 512 * 2) * 3 + align256((size_t)C * HIDDEN_SIZE * 2)
                       + align256((size_t)C * 4);
            size_t szE = align256((size_t)C * HC_DIM * 2);
            size_t union_sz = std::max({szA, szB, szC, szD, szE});
            CUDA_CHECK(cudaMalloc(&d_phase_union, union_sz));

            // Phase A (Layer 1 PLE)
            size_t o = 0;
            d_ple_emb = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * PLE_IN_DIM * 2);
            d_ple_k   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_kn  = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_qn  = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_v      = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            d_ple_gv     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_gvn_pf = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);

            // Phase B (GDN + WY workspace)
            o = 0;
            d_gdn_qkvz   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 12288 * 2);
            d_gdn_ba_f32 = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)C * 64 * 4);
            d_gdn_core   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            if (enable_wy) {
                d_wy_W     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_U     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_Q     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_K     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_Mqk   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * n_ch_max * 64 * 64 * 2);
                d_wy_Glast = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)32 * n_ch_max * 4);
                d_wy_halo  = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * 4);
            }

            // Phase C (QSA Attention + DFlash2 Split-KV part_O)
            o = 0;
            d_q_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 8192 * 2);
            d_k_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_v_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_idx_qk   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 640 * 2);
            d_q_rot    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_q_gate   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_attn_out = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_idx_q_s8 = reinterpret_cast<int8_t*>(d_phase_union + o);        o += align256((size_t)C * 4 * 128);
            d_idx_q_sc = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)C * 4 * 4);
            d_qsa_topk = reinterpret_cast<int*>(d_phase_union + o);           o += align256((size_t)C * 512 * 4);
            d_part_O   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 256 * 4);
            d_part_m   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 4);
            d_part_l   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 4);

            // Phase D (MoE + Shared Expert running in parallel)
            o = 0;
            d_router_logits = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 256 * 4);
            d_moe_inter_q8  = reinterpret_cast<block_q8_1*>(d_phase_union + o); o += align256(q4iq_layout::moe_inter_q8_alloc_bytes((size_t)C * 8));
            d_moe_part8     = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 8 * HIDDEN_SIZE * 4);
            d_sh_g          = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_u          = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_act        = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_out        = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            d_sh_gate_f32   = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 4);

            // Phase E (HC Up prefill scratch)
            d_hc_up = reinterpret_cast<__nv_bfloat16*>(d_phase_union);
        } else {
            CUDA_CHECK(cudaMalloc(&d_hc_up,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_emb, (size_t)C * PLE_IN_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_k,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_kn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_qn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_v,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_gv,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));

            if (!tp2_mode) {
                CUDA_CHECK(cudaMalloc(&d_gdn_qkvz,  (size_t)C * 12288 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_gdn_ba_f32,(size_t)C * 64 * sizeof(float)));
            }
            CUDA_CHECK(cudaMalloc(&d_gdn_core,  (size_t)C * 4096 * sizeof(__nv_bfloat16)));

            CUDA_CHECK(cudaMalloc(&d_q_raw,    (size_t)C * 8192 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_k_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_v_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_qk,   (size_t)C * 640 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_rot,    (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_gate,   (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_s8, (size_t)C * 4 * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_sc, (size_t)C * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_qsa_topk, (size_t)C * 512 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_part_O, max_part_slots * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_m, max_part_slots * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_l, max_part_slots * sizeof(float)));

            CUDA_CHECK(cudaMalloc(&d_router_logits, (size_t)C * 256 * sizeof(float)));
            {
                // Raw k_moe_down_grouped masks only its stores for chunk
                // tails and can read up to 3 positions past the last logical
                // one (pre-existing; e.g. B=C=64, last cnt=5 read 1728 B past
                // an exact allocation). The kernel is unchanged; the buffer
                // reserves 7 zeroed tail positions (+4032 B) instead.
                const size_t moe_inter_bytes = q4iq_layout::moe_inter_q8_alloc_bytes((size_t)C * 8);
                CUDA_CHECK(cudaMalloc(&d_moe_inter_q8, moe_inter_bytes));
                CUDA_CHECK(cudaMemset(d_moe_inter_q8, 0, moe_inter_bytes));
            }
            CUDA_CHECK(cudaMalloc(&d_moe_part8,     (size_t)C * 8 * HIDDEN_SIZE * sizeof(float)));

            CUDA_CHECK(cudaMalloc(&d_sh_g,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_u,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_act,      (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_out,      (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_gate_f32, (size_t)C * sizeof(float)));

            if (enable_wy) {
                CUDA_CHECK(cudaMalloc(&d_wy_W,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_U,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Q,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_K,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Mqk,   (size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Glast, (size_t)32 * n_ch_max * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_wy_halo,  (size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * sizeof(float)));
            }
        }

        CUDA_CHECK(cudaMalloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int)));
        if (enable_sampling) {
            using namespace q4_sample;
            if (tp2_mode) {
                // TP2 shards lm_head by half-vocab (124160 rows/rank) and max_verify_T <= 8 on sm_75:
                // allocate ~3.9 MiB/rank instead of full-vocab [16, 248320].
                CUDA_CHECK(cudaMalloc(&d_sample_logits,     (size_t)max_verify_T * TP2_LM_ROWS * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_topk_part_v,       (size_t)max_verify_T * TP2_SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_topk_part_i,       (size_t)max_verify_T * TP2_SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_topk_v,            (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_topk_i,            (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_tp2_lm_topk_local, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(Tp2LmPair)));
                CUDA_CHECK(cudaHostAlloc(&h_topk_v_pin,     (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&h_topk_i_pin,     (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int),   cudaHostAllocDefault));
            } else {
                int sample_chunk = std::min(max_verify_T, 16); // <= 15.9 MiB even when max_verify_T=128!
                CUDA_CHECK(cudaMalloc(&d_sample_logits, (size_t)sample_chunk * VOCAB_SIZE * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_topk_part_v,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_topk_part_i,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_topk_v,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_topk_i,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int)));
                CUDA_CHECK(cudaHostAlloc(&h_topk_v_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&h_topk_i_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int),   cudaHostAllocDefault));
            }
        }

        // Prefill cuBLAS workspace: W [12288, 2048] = 48 MiB + A_f16 [C, 4096] = 8-16 MiB (for 114-TFLOPS FP16-TC!)
        CUDA_CHECK(cudaMalloc(&d_pf_W_bf16, (size_t)12288 * 2048 * sizeof(__nv_bfloat16)));
        if (enable_wy) CUDA_CHECK(cudaMalloc(&d_pf_A_f16, (size_t)C * 4096 * sizeof(half)));

        if (has_dflash) {
            CUDA_CHECK(cudaMalloc(&d_df_taps,     (size_t)C * 10240 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_h,    (size_t)C * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_kv,   (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_x,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_xn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_c1,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_coeffs,   8 * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_qkv,      8 * 2560 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_attn,     8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_o,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_gu,       8 * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_dn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_hproj,    8 * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_10240, 64 * 320 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_2048,  64 * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_6144,  8 * 192 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_part_v,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_i,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_v,  7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_i,  7 * 16 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_anchor,   sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_block,    8 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_q_rot,    2 * 64 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_k_draft,  8 * 2 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_part_m,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_l,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_verify_len, 22 * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_df_verify_len, 0, 22 * sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_df_verify_len_pin, 22 * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_tree_spec, sizeof(TreeSpecIQ)));
            CUDA_CHECK(cudaHostAlloc(&h_tree_pin, sizeof(TreeSpecIQ), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_df_block_pin, 8 * sizeof(int64_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_tree_temp, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_suf_hint, sizeof(SuffixHintIQ)));
            CUDA_CHECK(cudaMalloc(&d_commit_path, 8 * sizeof(int8_t)));
            k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            float t0_v = use_tree ? tree_temp : 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_temp, &t0_v, sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
            int8_t lin_p[8] = {0,1,2,3,4,5,6,7};
            CUDA_CHECK(cudaMemcpyAsync(d_commit_path, lin_p, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
        }
        if ((pp2_verify_only || tp2_verify_only) && !has_dflash) {
            // Verify-only rank runs verify graphs and commit kernels but owns no drafter weights.
            if (!((pp2_stage_mode && pp2_stage == 0) || (tp2_mode && tp2_rank == 0))) {
                std::fprintf(stderr, "ERROR: verify_only is valid only for PP2 stage0 or TP2 rank0\n");
                std::exit(1);
            }
            CUDA_CHECK(cudaMalloc(&d_tree_spec, sizeof(TreeSpecIQ)));
            CUDA_CHECK(cudaMalloc(&d_commit_path, 8 * sizeof(int8_t)));
            int8_t lin_p[8] = {0,1,2,3,4,5,6,7};
            CUDA_CHECK(cudaMemcpyAsync(d_commit_path, lin_p, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
            k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
        }
        if (router_hist_enabled) {
            const size_t hsz = (size_t)9 * 257;
            CUDA_CHECK(cudaMalloc(&d_router_hist, hsz * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_router_hist, 0, hsz * sizeof(unsigned int)));
            h_router_hist.assign(hsz, 0u);
            router_hist_total.assign(hsz, 0ULL);
        }

    }

    struct PoolGuard {
        HybridCpuMoEPool& pool;
        bool en;
        PoolGuard(HybridCpuMoEPool& p, bool enable) : pool(p), en(enable) {
            if (en) pool.set_active(true);
        }
        ~PoolGuard() {
            if (en) pool.set_active(false);
        }
    };

    // Wave 10.5: Zero-Thrash, Async-Overlapped Adaptive Dynamic VRAM Expert Cache Swapper!
    void maybe_adapt_vram_cache(int max_swaps, float decay, bool from_prefill, bool async_copy = false) {
        if (!hybrid_offload || vram_experts <= 0) return;
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        const int total_e = NUM_LAYERS * NUM_EXPERTS;
        const int32_t* hits = nullptr;
        cudaStream_t cstream = async_copy ? stream_copy : stream;
        if (from_prefill) {
            hits = h_pf_prompt_hits;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_step_exp_hits, d_step_exp_hits, total_e * sizeof(int32_t), cudaMemcpyDeviceToHost, cstream));
            CUDA_CHECK(cudaMemsetAsync(d_step_exp_hits, 0, total_e * sizeof(int32_t), cstream));
            CUDA_CHECK(cudaStreamSynchronize(cstream));
            hits = h_step_exp_hits;
        }

        // Update EMA scores & collect genuinely hot cold-candidates (prevent 1-hit PCIe thrashing!)
        float h_scale = 1.0f;
        int64_t tot_lookups = 0, vram_hits = 0;
        if (from_prefill) {
            int32_t max_h = 1;
            for (int idx = 0; idx < total_e; ++idx) if (hits[idx] > max_h) max_h = hits[idx];
            h_scale = 4.0f / (float)max_h;
        }
        const float min_admit_sc = from_prefill ? 0.50f : 0.0f;
        std::vector<std::pair<float, int>> cold_cands;
        cold_cands.reserve(256);
        for (int idx = 0; idx < total_e; ++idx) {
            int32_t h = hits[idx];
            if (!from_prefill && h > 0) {
                tot_lookups += h;
                if (exp_vram_slot[idx] >= 0) vram_hits += h;
            }
            float sc = exp_ema[idx] * decay + (float)h * h_scale;
            exp_ema[idx] = sc;
            if (exp_vram_slot[idx] < 0 && h > 0 && sc >= min_admit_sc) {
                cold_cands.push_back({sc, idx});
            }
        }
        if (cold_cands.empty()) return;
        int top_c = std::min((int)cold_cands.size(), max_swaps * 2);
        std::partial_sort(cold_cands.begin(), cold_cands.begin() + top_c, cold_cands.end(),
            [](const auto& a, const auto& b){ return a.first > b.first; });

        // Fast O(N) top-K coldest victims per precomputed size bucket (no unordered_map, no full sort!)
        std::vector<std::vector<std::pair<float, int>>> b_victims(cap_buckets.size());
        std::vector<size_t> b_cur(cap_buckets.size(), 0);
        for (size_t bi = 0; bi < cap_buckets.size(); ++bi) {
            const auto& slots = cap_buckets[bi].slots;
            auto& v = b_victims[bi];
            v.reserve(slots.size());
            for (int s : slots) v.push_back({exp_ema[slot_owner[s]], s});
            int k_need = std::min((int)v.size(), max_swaps);
            if (k_need > 0 && k_need < (int)v.size()) {
                std::nth_element(v.begin(), v.begin() + k_need, v.end(),
                    [](const auto& a, const auto& b){ return a.first < b.first; });
                v.resize(k_need);
            }
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        }

        bool layer_dirty[NUM_LAYERS]{};
        int swaps = 0;
        const float min_margin = from_prefill ? 0.25f : 0.45f;
        for (int ci = 0; ci < top_c && swaps < max_swaps; ++ci) {
            int c_idx = cold_cands[ci].second;
            float c_sc = cold_cands[ci].first;
            size_t need_bsz = align256(exp_blob_size[c_idx]);
            size_t bi = 0;
            for (; bi < cap_buckets.size(); ++bi) if (cap_buckets[bi].cap == need_bsz) break;
            if (bi >= cap_buckets.size()) continue;
            size_t& vi = b_cur[bi];
            if (vi >= b_victims[bi].size()) continue;
            int s = b_victims[bi][vi].second;
            int h_idx = slot_owner[s];
            if (c_sc < exp_ema[h_idx] + min_margin) continue;
            vi++;

            size_t bsz = exp_blob_size[c_idx];
            uint8_t* vptr = d_exp_vram + slot_byte_off[s];
            CUDA_CHECK(cudaMemcpyAsync(vptr, h_exp_host_ptrs[c_idx], bsz, cudaMemcpyHostToDevice, cstream));

            int hl = h_idx / NUM_EXPERTS, he = h_idx % NUM_EXPERTS;
            int cl = c_idx / NUM_EXPERTS, ce = c_idx % NUM_EXPERTS;
            exp_vram_slot[h_idx] = -1;
            h_exp_in_vram[h_idx] = 0;
            h_ptrs_mirror[hl][he] = d_exp_uva_dev + (size_t)(h_exp_host_ptrs[h_idx] - h_exp_all);
            layer_dirty[hl] = true;

            exp_vram_slot[c_idx] = s;
            slot_owner[s] = c_idx;
            h_exp_in_vram[c_idx] = 1;
            h_ptrs_mirror[cl][ce] = vptr;
            layer_dirty[cl] = true;
            swaps++;
        }

        if (swaps > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_exp_in_vram, h_exp_in_vram, total_e * sizeof(uint8_t), cudaMemcpyHostToDevice, cstream));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layer_dirty[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs, h_ptrs_mirror[l], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, cstream));
                }
            }
            if (async_copy) {
                CUDA_CHECK(cudaEventRecord(ev_adapt_dma, cstream));
                adapt_dma_pending = true;
            }
        }
        static const bool log_cache = (std::getenv("QWEN4_LOG_CACHE") != nullptr);
        if (log_cache) {
            if (from_prefill) fprintf(stderr, "[AdaptCache prefill] swaps=%d\n", swaps);
            else if (tot_lookups > 0) fprintf(stderr, "[AdaptCache decode] hit=%.1f%% (%lld/%lld) swaps=%d\n",
                100.0 * (double)vram_hits / (double)tot_lookups, (long long)vram_hits, (long long)tot_lookups, swaps);
        }
    }

    void reset_state(bool invalidate_prefix = true) {
        if (invalidate_prefix) prefix_cache.invalidate_all();
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        if (reset_sync_all) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamSynchronize(stream_aux));
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
        }
        cur_pos = 0;
        df_ctx_len = 0;
        df_valid_lo = 0;
        df_valid_hi = -1;
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        const size_t gdn_state_bytes = (tp2_mode ? (size_t)16 : (size_t)32) * 128 * 128 * sizeof(float);
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, gdn_state_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        // EXP-013 P1-5: reset a non-empty tree spec even without a drafter
        // (rank0 verify-only engines also own d_tree_spec).
        if (d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            if (d_suf_hint)  CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
            if (d_df_num_extra != nullptr)
                CUDA_CHECK(cudaMemsetAsync(d_df_num_extra, 0, sizeof(int), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void tp2_check_err_host(const char* where) {
        // EXP-013 P1-5: during TP2 CMD_PREFILL the paired controller (not this
        // worker thread) adjudicates both ranks' statuses before any token is
        // issued, so exiting here would bypass that protocol.
        if (tp2_prefill_defer_err) return;
        if (!tp2_mode || h_tp2_err_pin == nullptr) return;
        if (h_tp2_err_pin[0] != 0 || h_tp2_err_pin[1] != 0) {
            std::fprintf(stderr, "ERROR: [TP2] rank%d exchange failure/timeout "
                                 "(err0=%llu err1=%llu) at %s; refusing tokens\n",
                         tp2_rank, h_tp2_err_pin[0], h_tp2_err_pin[1], where);
            std::fflush(stderr);
            std::exit(1);
        }
    }

    // ========================================================================
    // TP2 Stage A forward (nospec only): replicated HC/norm/router/indexer/shared,
    // sharded GDN/QSA heads, Split-K O partial exchange, canonical GU/DN/MoE
    // exchange, PLE GPU0->GPU1, LM half-vocab maxloc exchange.
    // ========================================================================
    void tp2_forward_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm,
                          bool run_lm_head, bool use_tree_spec = false,
                          bool merged = false, const int* slice_rows_h = nullptr, int n_slices = 0,
                          bool lm_sample = false) {
        if (!tp2_mode) {
            std::fprintf(stderr, "ERROR: tp2_forward_body called without --tp2\n");
            std::exit(1);
        }
        if (merged) {
            std::fprintf(stderr, "ERROR: [TP2] merged-slice forward is not supported\n");
            std::exit(1);
        }
        (void)slice_rows_h; (void)n_slices;
        if (B < 1 || B > pf_chunk || B > 64) {
            std::fprintf(stderr, "ERROR: [TP2] invalid forward B=%d (pf_chunk=%d)\n", B, pf_chunk);
            std::exit(1);
        }
        if (is_verify && B > max_verify_T) {
            std::fprintf(stderr, "ERROR: [TP2] verify B=%d exceeds max_verify_T=%d\n", B, max_verify_T);
            std::exit(1);
        }
        const TreeSpecIQ* ts = (use_tree_spec && is_verify && B <= 8 && d_tree_spec != nullptr)
                             ? d_tree_spec : nullptr;
        int tap_idx = 0;
        auto do_xfer = [&](const void* src, int send_rows, int row_bytes,
                           int src_stride, int src_off, int dst_stride, int dst_off,
                           void* peer_direct_dst) {
            // EXP-013 P1-2: single-CTA exchange everywhere (see k_tp2_exchange).
            // The old multi-CTA launch relied on unbounded cross-CTA spins.
            k_tp2_exchange<<<1, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(src), send_rows, row_bytes,
                src_stride, src_off, dst_stride, dst_off,
                reinterpret_cast<uint8_t*>(peer_direct_dst),
                d_tp2_inbox, tp2_peer_inbox,
                d_tp2_ready, tp2_peer_ready,
                d_tp2_consumed, tp2_peer_consumed,
                d_tp2_seq, d_tp2_cur_seq,
                d_tp2_err);
        };

        // Embed + widen to 4 streams [B, 8192], initial grouped RMSNorm.
        k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
        k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(
            d_hyper, layers[0].ahc_norm, d_normed, d_q8_8192);

        auto run_hc_down_inj = [&](const GMat& W) {
            if (W.is_s8tc && (W.K & 255) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
                #define CALL_HC_SK8_1(GT) k_s8tc_packed_16r_sk8x4_part<GT, 1><<<dim3(n_tiles, 8, (B + 7) / 8),   128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_2(GT) k_s8tc_packed_16r_sk8x4_part<GT, 2><<<dim3(n_tiles, 8, (B + 15) / 16), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_4(GT) k_s8tc_packed_16r_sk8x4_part<GT, 4><<<dim3(n_tiles, 8, (B + 31) / 32), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_2); }
                else              { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_4); }
                #undef CALL_HC_SK8_1
                #undef CALL_HC_SK8_2
                #undef CALL_HC_SK8_4
                k_hc_down_silu_q8_inj_sk8<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else {
                matmul_iq(W, d_normed, d_q8_8192, d_hc_down_inj_f32, B, true, false, true);
                // Exact matmul above writes dense rows with stride W.N (the
                // padded 264 stride exists only on the non-exact s8tc path).
                int in_stride = W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, d_q8_256, d_inj_w, in_stride);
            }
        };
        auto run_hc_up_mix = [&](const GMat& W_up, block_q8_1* q8_out) {
            if (W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK) {
                #define CALL_HC_UM_1(GT) k_hc_up_mix_q8_fused<GT, 1><<<dim3(64, (B + 7) / 8),   256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_2(GT) k_hc_up_mix_q8_fused<GT, 2><<<dim3(64, (B + 15) / 16), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_4(GT) k_hc_up_mix_q8_fused<GT, 4><<<dim3(64, (B + 31) / 32), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_2); }
                else              { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_4); }
                #undef CALL_HC_UM_1
                #undef CALL_HC_UM_2
                #undef CALL_HC_UM_4
            } else {
                matmul_iq(W_up, d_hc_down, d_q8_256, d_hc_up, B, false, false, true);
                if (B <= 32) k_hc_mix_finalize_q8<<<dim3(B, 4), 64, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
                else         k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
            }
        };
        auto launch_tp2_out_partial = [&](const GMat& W_out, float* part_out) {
            #define CALL_OUT_SK2_1(GT) k_s8tc_packed_16r_sk2x4_part<GT, 1><<<dim3((W_out.N + 15) >> 4, 1, (B + 7) / 8),   128, 0, stream>>>(W_out.ptr, d_q8_4096, part_out, W_out.N, 4096, B)
            #define CALL_OUT_SK2_2(GT) k_s8tc_packed_16r_sk2x4_part<GT, 2><<<dim3((W_out.N + 15) >> 4, 1, (B + 15) / 16), 128, 0, stream>>>(W_out.ptr, d_q8_4096, part_out, W_out.N, 4096, B)
            #define CALL_OUT_SK2_4(GT) k_s8tc_packed_16r_sk2x4_part<GT, 4><<<dim3((W_out.N + 15) >> 4, 1, (B + 31) / 32), 128, 0, stream>>>(W_out.ptr, d_q8_4096, part_out, W_out.N, 4096, B)
            if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_1); }
            else if (B <= 16) { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_2); }
            else              { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_4); }
            #undef CALL_OUT_SK2_1
            #undef CALL_OUT_SK2_2
            #undef CALL_OUT_SK2_4
        };

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            // Layer 1 PLE: lookup on rank0 only, then GPU0 -> GPU1 4096*B byte direct push.
            if (l == 1) {
                const bool ple_gate = ple_direct_mode && tp2_ple_gate != nullptr;
                const uint64_t ple_gate_seq = ple_gate ? ++tp2_ple_seq : 0;
                if (tp2_rank == 0) {
                    lookup_ple(B, d_tok_ids, d_ple_prev, ts, d_ple_emb, stream);
                } else if (ple_gate) {
                    tp2_ple_gate_wait_ready(ple_gate_seq);
                }
                do_xfer(d_ple_emb, (tp2_rank == 0) ? B : 0, 4096,
                        4096, 0, 4096, 0, tp2_peer_ple_emb);
                matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, true);
                matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, true);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                __nv_bfloat16* ple_gvn_buf = d_ple_gvn;
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, ple_gvn_buf);
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, ple_gvn_buf, w_ple_conv, d_ple_conv_state,
                    B, is_verify ? 0 : B, ts, nullptr);
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B, nullptr);
                }
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, lw.ahc_norm, d_normed, d_q8_8192);
            }

            // Attention hyper-connection input mix.
            run_hc_down_inj(lw.ahc_down_inj);
            run_hc_up_mix(lw.ahc_up, d_q8_2048);

            // DFlash2 target taps on GPU1 owner only: mixed after attention HC up/mix.
            if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, tap_idx);
                tap_idx++;
            }

            if (l % 4 != 3) {
                int gi = l - l / 4;
                __nv_bfloat16* qkvz_buf = is_verify ? d_gdn_qkvz_save[gi] : d_tp2_gdn_qkvz_compact;
                float*         ba_buf   = is_verify ? d_gdn_ba_save[gi]   : d_tp2_gdn_ba_local;
                bool par_ba = (B <= 16);
                if (par_ba) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, true, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                }
                matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz_buf, B, false, false, true);
                if (par_ba) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                else matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, true);
                k_tp2_gdn_conv1d_silu_fast_iq<<<96, 64, 0, stream>>>(
                    qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                    is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B,
                    (is_verify ? ts : nullptr));
                if (is_verify && ts != nullptr) {
                    // EXP-013 opt: compact leaf kernel (8.5 KiB smem) with the
                    // snapshot tree kernel kept as env-gated fallback
                    // (Q4SM_TP2_NO_LEAF_GDN=1) and for non-leaf configurations.
                    if (!tp2_no_leaf_gdn) {
                        k_tp2_gdn_recurrence_leaf_iq<<<dim3(16, 16), 128, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], nullptr, d_gdn_core, B, ts);
                    } else {
                        k_tp2_gdn_recurrence_tree_iq<<<dim3(16, 16), 128, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], nullptr, d_gdn_core, B, ts);
                    }
                } else {
                    k_tp2_gdn_recurrence_iq<<<dim3(16, 16), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], d_gdn_core, B);
                }
                k_tp2_gdn_norm_gate_q8<<<dim3(B, 16), 128, 0, stream>>>(
                    d_gdn_core, qkvz_buf, lw.gdn_norm, d_q8_4096);
                float* local_part = d_sk2_part + (size_t)tp2_rank * B * HIDDEN_SIZE;
                float* peer_slot = tp2_peer_sk2_part + (size_t)tp2_rank * B * HIDDEN_SIZE;
                launch_tp2_out_partial(lw.gdn_out, local_part);
                do_xfer(local_part, B, 8192, 8192, 0, 8192, 0, peer_slot);
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, nullptr, nullptr, nullptr, nullptr, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm, d_normed, d_q8_8192, d_sk2_part, B);
            } else {
                int qi = l / 4;
                bool par_qsa = (B <= 16);
                if (par_qsa) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, true, stream_aux);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, true, stream_aux);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, true, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, true);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                } else {
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, true);
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, true);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, true);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, true);
                }
                k_tp2_qsa_qkv_rope_store_kv_iq<1><<<dim3(B, 15), 256, 0, stream>>>(
                    d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                    lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                    d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                    d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_idx_k_grp[qi], d_idx_k_sc[qi],
                    is_verify ? d_idx_raw_save[qi] : nullptr,
                    pos_ptr, pos_imm, (is_verify ? ts : nullptr),
                    ts ? d_idx_spec_k_s8 : nullptr, ts ? d_idx_spec_k_sc : nullptr);
                if (!is_verify) {
                    k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                        d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                }

                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, 1, nullptr);
                        k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, nullptr);
                    } else if (B <= 8) {
                        k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, B, ts);
                        if (ts != nullptr) {
                            k_qsa_idx_score_spec_tail_iq<<<dim3(B, 2), 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_idx_spec_k_s8, d_idx_spec_k_sc,
                                d_qsa_scores, pos_ptr, pos_imm, max_groups, ts);
                        }
                        k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, ts);
                    } else {
                        for (int q0 = 0; q0 < B; q0 += idx_batch) {
                            int qb = std::min(idx_batch, B - q0);
                            int n_q8 = (qb + 7) / 8;
                            int n_sp = (n_q8 >= 4) ? 64 : 128;
                            k_qsa_idx_score_s8tc_batched<<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                pos_ptr, pos_imm + q0, max_groups, qb);
                            k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                                d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups, nullptr);
                        }
                    }
                    topk_arg = d_qsa_topk;
                }
                const int n_splits = 16;
                k_tp2_qsa_gqa8_f16tc_iq<1><<<dim3(B, 1, n_splits), 128, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    (is_verify ? ts : nullptr));
                k_tp2_qsa_splitkv_stage2_gate_q8<<<dim3(B, 8), 256, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, d_q8_4096, n_splits);
                float* local_part = d_sk2_part + (size_t)tp2_rank * B * HIDDEN_SIZE;
                float* peer_slot = tp2_peer_sk2_part + (size_t)tp2_rank * B * HIDDEN_SIZE;
                launch_tp2_out_partial(lw.attn_o, local_part);
                do_xfer(local_part, B, 8192, 8192, 0, 8192, 0, peer_slot);
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, nullptr, nullptr, nullptr, nullptr, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm, d_normed, d_q8_8192, d_sk2_part, B);
            }

            // FFN hyper-connection input mix.
            run_hc_down_inj(lw.mhc_down_inj);
            run_hc_up_mix(lw.mhc_up, d_q8_2048);

            // Shared expert on stream_aux (replicated weights and outputs).
            bool par_shared = (B <= 8 || lw.moe_sh_d.is_s8tc);
            cudaStream_t sh_st = par_shared ? stream_aux : stream;
            if (par_shared) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            }
            k_sh_gate_dot_f32<<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
            if (lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc &&
                lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N &&
                lw.moe_sh_g.K == lw.moe_sh_u.K) {
                int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4);
                auto launch_sh_dual = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_SH_DUAL_T(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, sh_st>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                    DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL_T);
                    #undef CALL_SH_DUAL_T
                };
                if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                else              launch_sh_dual(std::integral_constant<int, 4>{});
            } else {
                matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, true, sh_st);
                matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, true, sh_st);
            }
            k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, sh_st>>>(d_sh_g, d_sh_u, d_sh_act, d_q8_512);
            matmul_iq(lw.moe_sh_d, d_sh_act, d_q8_512, d_sh_out, B, false, false, true, sh_st);
            if (par_shared) CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));

            // Router + grouping (replicated). 1bar router is bit-identical to fused group kernel.
            matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, true);
            k_router_topk8_1bar_iq<<<(B + 7) / 8, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w, B);
            k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
                d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                nullptr, nullptr, nullptr, nullptr);

            const bool use_stile_gu = lw.tp2_stile_gu;
            const bool use_stile_dn = lw.tp2_stile_dn;
            // Q4SM_TP2_Q8_STILE / Q4SM_TP2_Q6_STILE only add Q8_0 / Q6_K to the
            // pre-existing TP2 stile set. Q6_K defaults to gu+dn on TP2 (disable
            // with Q4SM_TP2_Q6_STILE=0); these are the choices with the opt-in removed.
            const bool reference_stile_gu = gtype_supports_moe_stile(lw.gu_type);
            const bool reference_stile_dn = gtype_supports_moe_stile(lw.dn_type);
            const tp2_b1_stile_policy b1_policy = make_tp2_b1_stile_policy(
                use_stile_gu, use_stile_dn, reference_stile_gu, reference_stile_dn);
            const bool t1_branch = (B == 1 && b1_policy.t1_exchange);
            const bool raw_gu_t1 = (B == 1 && b1_policy.raw_gu_t1);
            // Select the epilogue of the flag-off reference independently of
            // the actual exchange/DN branch (notably raw GU + new stile DN).
            const int raw_t1_epilogue = (B == 1 && b1_policy.raw_t1_epilogue) ? 1 : 0;
            #define DISPATCH_TP2_MOE_STILE_TYPE(GTYPE_VAR, MACRO_CALL) \
                switch (GTYPE_VAR) { \
                    case GGML_TYPE_Q8_0:    MACRO_CALL(GGML_TYPE_Q8_0);    break; \
                    case GGML_TYPE_Q6_K:    MACRO_CALL(GGML_TYPE_Q6_K);    break; \
                    case GGML_TYPE_IQ4_XS:  MACRO_CALL(GGML_TYPE_IQ4_XS);  break; \
                    case GGML_TYPE_Q4_K:    MACRO_CALL(GGML_TYPE_Q4_K);    break; \
                    case GGML_TYPE_IQ3_XXS: MACRO_CALL(GGML_TYPE_IQ3_XXS); break; \
                    case GGML_TYPE_IQ3_S:   MACRO_CALL(GGML_TYPE_IQ3_S);   break; \
                    case GGML_TYPE_IQ2_S:   MACRO_CALL(GGML_TYPE_IQ2_S);   break; \
                    case GGML_TYPE_IQ2_XS:  MACRO_CALL(GGML_TYPE_IQ2_XS);  break; \
                    case GGML_TYPE_IQ2_XXS: MACRO_CALL(GGML_TYPE_IQ2_XXS); break; \
                    default: \
                        std::fprintf(stderr, "ERROR: [TP2] unsupported stile type %u\n", \
                                     (unsigned)(GTYPE_VAR)); \
                        std::exit(1); \
                }
            // EXP-013 opt: grouped GU/DN index one CTA per active expert and
            // n_act <= 8*B (top-8 per row), so cap the grid at that strict
            // bound for verify sizes (B4: 4096 DN CTAs instead of 8192, B6:
            // 6144, B8 unchanged). Prefill sizes keep the previous grids.
            int me = (B == 1) ? 8 : ((B <= 8) ? std::min(64, 8 * B) : ((B <= 16) ? 128 : 256));
            if (use_stile_gu) {
                int gu_grid = (B == 1) ? std::max(128, num_sms * 2) : (num_sms * 4);
                #define CALL_TP2_GU_ST(GT) k_tp2_moe_gu_silu_s8tc_stile<GT, 36><<<gu_grid, 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_q8_2048, d_tp2_gu_local_canon, lw.up_off, raw_t1_epilogue, nullptr, nullptr, nullptr)
                DISPATCH_TP2_MOE_STILE_TYPE(lw.gu_type, CALL_TP2_GU_ST);
                #undef CALL_TP2_GU_ST
            } else if (raw_gu_t1) {
                #define CALL_TP2_GU_T1(GT) k_tp2_moe_gu_silu_q8_t1<GT><<<dim3(8, 8), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_tp2_gu_local_canon, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_TP2_GU_T1);
                #undef CALL_TP2_GU_T1
            } else {
                #define CALL_TP2_GU_PF(GT) k_tp2_moe_gu_silu_q8_pf<GT><<<dim3(me, 8), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_q8_2048, d_tp2_gu_local_canon, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_TP2_GU_PF);
                #undef CALL_TP2_GU_PF
            }
            const int t1_mode = t1_branch ? 1 : 0;
            const int n_pos = B * 8;
            do_xfer(d_tp2_gu_local_canon, B, 2304, 2304, 0, 2304, 0, nullptr);
            k_tp2_gu_merge_scatter<<<n_pos, 128, 0, stream>>>(
                d_tp2_gu_local_canon, d_tp2_inbox, d_tp2_cur_seq,
                d_sorted_tok, d_sorted_slot, d_moe_inter_q8, B, n_pos, t1_mode, tp2_rank);
            if (use_stile_dn) {
                int dn_grid = (B == 1) ? std::max(256, num_sms * 6) : (num_sms * 8);
                #define CALL_TP2_DN_ST(GT) k_tp2_moe_down_s8tc_stile<GT><<<dn_grid, 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                DISPATCH_TP2_MOE_STILE_TYPE(lw.dn_type, CALL_TP2_DN_ST);
                #undef CALL_TP2_DN_ST
            } else if (t1_branch) {
                #define CALL_TP2_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 128), 128, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_TP2_DN_T1);
                #undef CALL_TP2_DN_T1
            } else {
                #define CALL_TP2_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(me, 128), 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_TP2_DN_GRP);
                #undef CALL_TP2_DN_GRP
            }
            #undef DISPATCH_TP2_MOE_STILE_TYPE
            if (par_shared) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
            k_moe_reduce8_shared_iq<<<dim3(B, 2), 64, 0, stream>>>(
                d_moe_part8, d_sh_out + tp2_rank * 1024, d_sh_gate_f32,
                d_tp2_dn_full + tp2_rank * 1024);
            uint8_t* dn_src = reinterpret_cast<uint8_t*>(d_tp2_dn_full + tp2_rank * 1024);
            do_xfer(dn_src, B, 2048, 4096, 0, 4096, tp2_rank * 2048,
                    reinterpret_cast<uint8_t*>(tp2_peer_dn_full));
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                d_hyper, d_tp2_dn_full, nullptr, nullptr, nullptr, d_inj_w,
                nullptr, 0.0f, next_nw, d_normed, (l + 1 < NUM_LAYERS) ? d_q8_8192 : nullptr);
        }

        if (run_lm_head) {
            const int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            matmul_iq(w_out_hc_down, norm_src, nullptr, d_hc_down_inj_f32, lm_B, true, false, true);
            k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
            matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, lm_B, false, false, true);
            k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);

            if (lm_sample) {
                if (!enable_sampling || !w_lm_head.is_s8tc || lm_B > max_verify_T ||
                    d_sample_logits == nullptr || d_tp2_lm_topk_local == nullptr) {
                    std::fprintf(stderr,
                                 "ERROR: [TP2] invalid sampling LM launch (enabled=%d s8tc=%d lm_B=%d max_verify_T=%d)\n",
                                 (int)enable_sampling, (int)w_lm_head.is_s8tc, lm_B, max_verify_T);
                    std::exit(1);
                }
                using namespace q4_sample;
                const int base_id = tp2_rank * TP2_LM_ROWS;
                matmul_iq(w_lm_head, d_mixed, d_q8_2048, d_sample_logits, lm_B, true, false, true);
                k_tp2_logits_topk64_stage1<<<dim3(TP2_SAMPLE_TOPK_PARTS, lm_B), 256, 0, stream>>>(
                    d_sample_logits, d_topk_part_v, d_topk_part_i, base_id);
                k_tp2_logits_topk64_stage2<<<lm_B, 256, 0, stream>>>(
                    d_topk_part_v, d_topk_part_i, d_tp2_lm_topk_local);
                const int xfer_bytes = lm_B * SAMPLE_TOPK * (int)sizeof(Tp2LmPair);
                do_xfer(d_tp2_lm_topk_local, 1, xfer_bytes, xfer_bytes, 0, xfer_bytes, 0, nullptr);
                k_tp2_lm_topk64_merge<<<lm_B, 128, 0, stream>>>(
                    d_tp2_lm_topk_local, d_tp2_inbox, d_tp2_cur_seq,
                    d_topk_v, d_topk_i, d_out_ids, lm_B);
            } else {
                constexpr int lm_parts = 485;
                const int lm_rows = VOCAB_SIZE / 2;
                const int n_tiles = lm_rows / 16;
                const int base_id = tp2_rank * lm_rows;
                auto launch_lm_range = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    if (tp2_no_lm_prefetch) {
                        #define CALL_TLM_NP(GT) k_lmhead_packed_argmax_range<GT, BT, false><<<dim3(lm_parts, 1), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B, n_tiles, base_id)
                        DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_TLM_NP);
                        #undef CALL_TLM_NP
                    } else {
                        #define CALL_TLM(GT) k_lmhead_packed_argmax_range<GT, BT, true><<<dim3(lm_parts, 1), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B, n_tiles, base_id)
                        DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_TLM);
                        #undef CALL_TLM
                    }
                };
                if      (lm_B <= 8)  launch_lm_range(std::integral_constant<int, 1>{});
                else if (lm_B <= 16) launch_lm_range(std::integral_constant<int, 2>{});
                else if (lm_B <= 32) launch_lm_range(std::integral_constant<int, 4>{});
                else                 launch_lm_range(std::integral_constant<int, 8>{});
                k_tp2_lm_local_stage2<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_tp2_lm_local, lm_parts);
                do_xfer(d_tp2_lm_local, 1, 8 * lm_B, 8 * lm_B, 0, 8 * lm_B, 0, nullptr);
                k_tp2_lm_merge<<<lm_B, 32, 0, stream>>>(
                    d_tp2_lm_local, d_tp2_inbox, d_tp2_cur_seq, d_out_ids, lm_B);
            }
        } else {
            // Keep a matching exchange step on both ranks even when LM is skipped.
            do_xfer(nullptr, 0, 0, 0, 0, 0, 0, nullptr);
        }
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8 verify, or B<=256 prefill!)
    // ========================================================================
    // merged (Q4SM-43/45): B = total window rows, slice_rows_h = per-slice
    // row counts (each <=64, sum == B); token ids are in d_mg_tok_ids and
    // pos_imm is the window base position. Sequential parts run per slice
    // in order; only the routed-MoE GU/DN run once over the merged lists.
    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head, bool use_tree_spec = false,
                             bool merged = false, const int* slice_rows_h = nullptr, int n_slices = 0,
                             bool lm_sample = false) {
        if (tp2_mode) {
            tp2_forward_body(B, is_verify, use_sparse, pos_ptr, pos_imm, run_lm_head,
                             use_tree_spec, merged, slice_rows_h, n_slices, lm_sample);
            return;
        }
        if (is_sm75 && !merged && (B < 1 || B > (is_verify ? 8 : pf_chunk) || B > 64 ||
                                   (use_tree_spec && (!is_verify || B > 8 || sm75_leaf_mode < 1)))) {
            fprintf(stderr, "ERROR: sm_75 supports linear verify up to 8 rows and prefill within the configured chunk.\n");
            std::exit(1);
        }
        if (merged && (!is_sm75 || is_verify || use_tree_spec || B < 1 || B > 1024 || n_slices < 1 || n_slices > 16 || slice_rows_h == nullptr ||
                       !merged_stile_ok || hybrid_offload || d_mg_tok_ids == nullptr || n_slices > merge_slices)) {
            fprintf(stderr, "ERROR: merged-slice forward is sm_75 prefill-only (window <= 1024 rows).\n");
            std::exit(1);
        }
        if (pp2_stage_mode && merged) {
            fprintf(stderr, "ERROR: --pp2 prototype does not support merged-slice forward.\n");
            std::exit(1);
        }
        if (pp2_stage_mode && pp2_stage == 0) run_lm_head = false; // stage0 never owns output HC/LM head
        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        // Merged slices are each <=64 rows on the exact path.
        bool exact_path    = (merged || is_verify || B <= 64);
        bool need_dense_q8 = exact_path;
        const TreeSpecIQ* ts = (use_tree_spec && is_verify && B <= 8) ? d_tree_spec : nullptr;
        const int pos_base = pos_imm;
        int slice_off_h[16] = {0};
        if (merged) {
            // I10: arena row offsets require each slice in [1,64] and sum == B.
            int acc = 0;
            for (int s = 0; s < n_slices; ++s) {
                if (slice_rows_h[s] < 1 || slice_rows_h[s] > 64) {
                    fprintf(stderr, "ERROR: merged slice rows must be within 1..64.\n");
                    std::exit(1);
                }
                slice_off_h[s] = acc;
                acc += slice_rows_h[s];
            }
            if (acc != B) {
                fprintf(stderr, "ERROR: merged slice rows must sum to B.\n");
                std::exit(1);
            }
        }

        // Merged slices run directly on their arena row ranges by
        // temporarily pointing all per-slice tensors (including the MoE
        // router/group/shared outputs) at the slice's arena range. Launches
        // capture pointer arguments by value, so no D2D staging copies are
        // needed and async shared-expert kernels on stream_aux stay valid.
        __nv_bfloat16 *mg_save_hyper = d_hyper, *mg_save_normed = d_normed, *mg_save_mixed = d_mixed;
        __nv_bfloat16 *mg_save_sh_out = d_sh_out;
        __nv_bfloat16 *mg_save_sh_g = d_sh_g, *mg_save_sh_u = d_sh_u, *mg_save_sh_act = d_sh_act;
        block_q8_1 *mg_save_q8_8192 = d_q8_8192, *mg_save_q8_2048 = d_q8_2048, *mg_save_q8_512 = d_q8_512;
        float *mg_save_inj_w = d_inj_w, *mg_save_sh_gate = d_sh_gate_f32, *mg_save_topk_w = d_topk_w;
        int *mg_save_exp_off = d_exp_off, *mg_save_sorted_tok = d_sorted_tok, *mg_save_sorted_slot = d_sorted_slot;
        auto mg_set_slice = [&](int off, int s) {
            if (merged) {
                d_hyper         = d_mg_hyper + (size_t)off * HC_DIM;
                d_normed        = d_mg_normed + (size_t)off * HC_DIM;
                d_mixed         = d_mg_mixed + (size_t)off * HIDDEN_SIZE;
                d_q8_8192       = d_mg_q8_8192 + (size_t)off * 256;
                d_q8_2048       = d_mg_q8 + (size_t)off * 64;
                d_q8_512        = d_mg_q8_512 + (size_t)off * 16;
                d_inj_w         = d_mg_inj_w + (size_t)off * 4;
                d_sh_out        = d_mg_sh_out + (size_t)off * HIDDEN_SIZE;
                d_sh_g          = d_mg_sh_g + (size_t)off * 512;
                d_sh_u          = d_mg_sh_u + (size_t)off * 512;
                d_sh_act        = d_mg_sh_act + (size_t)off * 512;
                d_sh_gate_f32   = d_mg_sh_gate + off;
                d_topk_w        = d_mg_topkw + (size_t)off * TOP_K;
                d_exp_off       = d_mg_slice_off + (size_t)s * 257;
                d_sorted_tok    = d_mg_slice_tok + (size_t)s * 512;
                d_sorted_slot   = d_mg_slice_slot + (size_t)s * 512;
            }
        };
        auto mg_restore = [&]() {
            if (merged) {
                d_hyper = mg_save_hyper; d_normed = mg_save_normed; d_mixed = mg_save_mixed;
                d_sh_out = mg_save_sh_out;
                d_sh_g = mg_save_sh_g; d_sh_u = mg_save_sh_u; d_sh_act = mg_save_sh_act;
                d_q8_8192 = mg_save_q8_8192; d_q8_2048 = mg_save_q8_2048; d_q8_512 = mg_save_q8_512;
                d_inj_w = mg_save_inj_w; d_sh_gate_f32 = mg_save_sh_gate; d_topk_w = mg_save_topk_w;
                d_exp_off = mg_save_exp_off; d_sorted_tok = mg_save_sorted_tok; d_sorted_slot = mg_save_sorted_slot;
            }
        };

        {
            if (!merged) {
                if (pp2_stage_mode && pp2_stage == 1) {
                    // Stage1 receives BF16 d_hyper from stage0; reproduce the
                    // post-combine grouped RMSNorm/Q8_1 locally on GPU1.
                    k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(
                        d_hyper, layers[pp2_layer_begin].ahc_norm, d_normed,
                        need_dense_q8 ? d_q8_8192 : nullptr);
                } else {
                    // 1. Embed + widen to 4 streams [B, 8192]
                    k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
                    // Initial grouped RMSNorm for Layer 0 attn HC
                    k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
                }
            } else {
                // Embed + Layer-0 norm per slice straight into the arena ranges.
                for (int s = 0; s < n_slices; ++s) {
                    int Bs = slice_rows_h[s], off = slice_off_h[s];
                    mg_set_slice(off, s);
                    k_embed_widen_iq<<<dim3(Bs, 8), 256, 0, stream>>>(d_mg_tok_ids + off, d_embed, d_hyper);
                    k_grouped_rmsnorm_2048_iq<<<dim3(Bs, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, d_q8_8192);
                }
                mg_restore();
            }
        }

        int tap_idx = 0; // GDN/QSA layer indices are pure functions of l (below)

        // Wave 7: 8-way multi-block split-K HC down_inj (17*8=136 blocks = 100% SM saturation!)
        auto run_hc_down_inj = [&](const GMat& W) {
            if (exact_path && W.is_s8tc && (W.K & 255) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
                #define CALL_HC_SK8_1(GT) k_s8tc_packed_16r_sk8x4_part<GT, 1><<<dim3(n_tiles, 8, (B + 7) / 8),   128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_2(GT) k_s8tc_packed_16r_sk8x4_part<GT, 2><<<dim3(n_tiles, 8, (B + 15) / 16), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_4(GT) k_s8tc_packed_16r_sk8x4_part<GT, 4><<<dim3(n_tiles, 8, (B + 31) / 32), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_2); }
                else              { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_4); }
                #undef CALL_HC_SK8_1
                #undef CALL_HC_SK8_2
                #undef CALL_HC_SK8_4
                k_hc_down_silu_q8_inj_sk8<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else {
                matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
                int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
            }
        };

        // Wave 7: Fused 80x HC Up + Mix + Q8_1 (eliminates 80 launches + 20 MB/step d_hc_up!)
        auto run_hc_up_mix = [&](const GMat& W_up, block_q8_1* q8_out) {
            if (exact_path && W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK) {
                #define CALL_HC_UM_1(GT) k_hc_up_mix_q8_fused<GT, 1><<<dim3(64, (B + 7) / 8),   256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_2(GT) k_hc_up_mix_q8_fused<GT, 2><<<dim3(64, (B + 15) / 16), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_4(GT) k_hc_up_mix_q8_fused<GT, 4><<<dim3(64, (B + 31) / 32), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_2); }
                else              { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_4); }
                #undef CALL_HC_UM_1
                #undef CALL_HC_UM_2
                #undef CALL_HC_UM_4
            } else {
                matmul_iq(W_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
                if (B <= 32) k_hc_mix_finalize_q8<<<dim3(B, 4), 64, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
                else         k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
            }
        };

        const int l_begin = pp2_stage_mode ? pp2_layer_begin : 0;
        const int l_end   = pp2_stage_mode ? pp2_layer_end : NUM_LAYERS;
        for (int l = l_begin; l < l_end; ++l) {
            const auto& lw = layers[l];

            // Per-slice pre-MoE section (PLE..router/group) and FFN
            // combine section, extracted so the merged-slice path can run
            // pre for every slice, one merged MoE, then post per slice.
            // Non-merged flow is pre -> MoE -> post, unchanged.
            bool use_stile_gu = false, use_stile_dn = false, use_hybrid_dec = false, use_fused_rg = false;
            bool use_hyb_gu = false, use_hyb_dn = false;
            bool l_par_shared = false;
            const int64_t* tok_src = d_tok_ids;
            __nv_bfloat16* tap_dst = d_df_taps;
            float* post_part_ptr = d_moe_part8;
            auto run_pre = [&]() {
            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                lookup_ple(B, tok_src, d_ple_prev, ts, d_ple_emb, stream);
                matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, exact_path);
                matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, exact_path);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                __nv_bfloat16* ple_gvn_buf = (is_verify || d_ple_gvn_pf == nullptr) ? d_ple_gvn : d_ple_gvn_pf;
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, ple_gvn_buf);
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, ple_gvn_buf, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B, ts, nullptr);
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, tok_src, B, nullptr);
                }
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
            }

            // Attention Hyper-Connection Input Mix
            {
                run_hc_down_inj(lw.ahc_down_inj);
                run_hc_up_mix(lw.ahc_up, need_dense_q8 ? d_q8_2048 : nullptr);
            }

            // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}!
            if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, tap_dst, tap_idx);
                tap_idx++;
            }

            // Attention / GDN Sub-Block
            bool used_sk2_out = false;
            auto launch_out_sk2 = [&](const GMat& W_out) -> bool {
                if (exact_path && W_out.is_s8tc && W_out.N == HIDDEN_SIZE && W_out.K == 4096 && d_sk2_part != nullptr) {
                    int n_tiles = (W_out.N + 15) >> 4; // 128 * 2 = 256 blocks = 3.12 waves on 82 SMs!
                    #define CALL_OUT_SK2_1(GT) k_s8tc_packed_16r_sk2x4_part<GT, 1><<<dim3(n_tiles, 2, (B + 7) / 8),   128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_2(GT) k_s8tc_packed_16r_sk2x4_part<GT, 2><<<dim3(n_tiles, 2, (B + 15) / 16), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_4(GT) k_s8tc_packed_16r_sk2x4_part<GT, 4><<<dim3(n_tiles, 2, (B + 31) / 32), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_1); }
                    else if (B <= 16) { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_2); }
                    else              { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_4); }
                    #undef CALL_OUT_SK2_1
                    #undef CALL_OUT_SK2_2
                    #undef CALL_OUT_SK2_4
                    return true;
                }
                return false;
            };
            if (l % 4 != 3) {
                int gi = l - l / 4; // sequential GDN-layer index (run_pre may run per slice)
                // Wave 7/8: Direct save buffer + 2-stream concurrent overlap of gdn_ba on stream_aux!
                __nv_bfloat16* qkvz_buf = is_verify ? d_gdn_qkvz_save[gi] : d_gdn_qkvz;
                float*         ba_buf   = is_verify ? d_gdn_ba_save[gi]   : d_gdn_ba_f32;
                bool par_ba = (exact_path && B <= 16);
                {
                    if (par_ba) {
                        CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                        matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, exact_path, stream_aux);
                        CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                    }
                    matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz_buf, B, false, false, exact_path);
                    if (!par_ba) {
                        matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, exact_path);
                    }
                }
                {
                if (!is_sm75 && !is_verify && B >= 64 && d_wy_W != nullptr) {
                    // Wave 4.5: Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (53ms -> ~15ms!)
                    int n_ch  = (B + 63) / 64;
                    int C_pad = n_ch * 64;
                    k_pf_gdn_conv1d_save_halo_iq<<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                        qkvz_buf, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                    k_pf_gdn_conv1d_silu_par_iq<<<dim3(64, n_ch), 128, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
                } else {
                    k_gdn_conv1d_silu_fast_iq<<<128, 64, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                        is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B, ts);
                    if (par_ba) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                    }
                    // Unified 8-token chunked exact GDN recurrence (TREE_MODE=true for Wave 24D Lattice-DDTree!)
                    if (ts != nullptr) {
                        if (is_sm75 && sm75_leaf_mode >= 1) {
                            k_gdn_recurrence_iq_leaf<<<dim3(32, 16), 128, 0, stream>>>(
                                qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                                d_gdn_state[gi], nullptr, nullptr, d_gdn_core, B, ts);
                        } else {
                            k_gdn_recurrence_iq<true><<<dim3(32, 16), 128, 0, stream>>>(
                                qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                                d_gdn_state[gi], nullptr, nullptr, d_gdn_core, B, ts);
                        }
                    } else {
                        k_gdn_recurrence_iq<false><<<dim3(32, 16), 128, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                            d_gdn_core, B, nullptr);
                    }
                }
                }
                {
                    k_gdn_norm_gate_q8<<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                    used_sk2_out = launch_out_sk2(lw.gdn_out);
                    if (!used_sk2_out) {
                        matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
                    }
                }
            } else {
                int qi = l / 4; // sequential QSA-layer index (run_pre may run per slice)
                bool par_qsa = (exact_path && B <= 16);
                {
                    if (par_qsa) {
                        CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                        matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, exact_path, stream_aux);
                        matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, exact_path, stream_aux);
                        matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path, stream_aux);
                        CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                        matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, exact_path);
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                    } else {
                        matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw, B, false, false, exact_path);
                        matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                        matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                        matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path);
                    }
                }

                {
                k_qsa_qkv_rope_store_kv_iq<<<dim3(B, 25), 256, 0, stream>>>(
                    d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                    lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                    d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                    d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_idx_k_grp[qi], d_idx_k_sc[qi],
                    is_verify ? d_idx_raw_save[qi] : nullptr,
                    pos_ptr, pos_imm, kv_mode, ts,
                    ts ? d_idx_spec_k_s8 : nullptr, ts ? d_idx_spec_k_sc : nullptr);
                if (!is_verify) {
                    k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                        d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                }

                // Native QSA Top-512 Groups Sparse Selection when use_sparse (else exact dense!)
                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, 1, nullptr);
                        k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, nullptr);
                    } else if (B <= 8) {
                        k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, B, ts);
                        if (ts != nullptr) {
                            k_qsa_idx_score_spec_tail_iq<<<dim3(B, 2), 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_idx_spec_k_s8, d_idx_spec_k_sc,
                                d_qsa_scores, pos_ptr, pos_imm, max_groups, ts);
                        }
                        k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, ts);
                    } else {
                        // Wave 4.5: Batched 64-query concurrent QSA indexer (27ms -> ~3ms at B=1024!)
                        for (int q0 = 0; q0 < B; q0 += idx_batch) {
                            int qb = std::min(idx_batch, B - q0);
                            int n_q8 = (qb + 7) / 8;
                            int n_sp = (n_q8 >= 4) ? 64 : 128;
                            k_qsa_idx_score_s8tc_batched<<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                pos_ptr, pos_imm + q0, max_groups, qb);
                            k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                                d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups, nullptr);
                        }
                    }
                    topk_arg = d_qsa_topk;
                }

                // Wave 5/24D: Universal GQA-8 FP16-TC QSA Attention (0-overhead 1-CTA-per-query Tree-QSA!)
                int n_splits = (is_sm75 || is_verify || B == 1) ? 16 : 1;
                if (kv_mode == 0) {
                    k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                } else if (kv_mode == 1) {
                    if (is_sm75 && !is_verify && B >= 32 && ts == nullptr) {
                        k_qsa_gqa8_f16tc_ls_iq<<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                    } else {
                        k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                    }
                } else {
                    k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                }
                k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
                }
                {
                    used_sk2_out = launch_out_sk2(lw.attn_o);
                    if (!used_sk2_out) {
                        matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
                    }
                }
            }

            // Attn HC Combine (fused Split-K=2 sum!) + Next FFN HC Norm + Inline Q8_1
            {
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr,
                    used_sk2_out ? d_sk2_part : nullptr, used_sk2_out ? B : 0);
            }

            // FFN Hyper-Connection Input Mix (always emit d_q8_2048 for MoE_GU!)
            {
                run_hc_down_inj(lw.mhc_down_inj);
                run_hc_up_mix(lw.mhc_up, d_q8_2048);
            }

            // Wave 7: Overlap Shared Expert on stream_aux concurrently behind Router + topk8 + group + MoE!
            bool par_shared = (exact_path && (B <= 8 || lw.moe_sh_d.is_s8tc));
            if (merged && par_shared &&
                (!d_mg_sh_g || !d_mg_sh_u || !d_mg_sh_act || !d_mg_q8_512)) {
                fprintf(stderr,
                        "WARNING: sm_75 merged-slice prefill has par_shared=true but per-slice shared-expert arena scratch is unavailable; serializing shared expert on stream.\n");
                fflush(stderr);
                par_shared = false;
            }
            if (debug_log && merged && par_shared && !merged_par_shared_warned) {
                merged_par_shared_warned = true;
                printf("sm75 debug: merged-slice prefill par_shared=true (B=%d), using per-slice arena scratch\n", B);
                fflush(stdout);
            }
            cudaStream_t sh_st = par_shared ? stream_aux : stream;
            if (par_shared) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            }
            {
                k_sh_gate_dot_f32<<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
                if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
                    && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
                    int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4); // 64 blocks = 78% SM in 1 launch!
                    auto launch_sh_dual = [&](auto bt_tag) {
                        constexpr int BT = decltype(bt_tag)::value;
                        int gy = (B + BT * 8 - 1) / (BT * 8);
                        #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, sh_st>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                        DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                        #undef CALL_SH_DUAL
                    };
                    if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                    else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                    else              launch_sh_dual(std::integral_constant<int, 4>{});
                } else {
                    matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path, sh_st);
                    matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path, sh_st);
                }
                k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, sh_st>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
                matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path, sh_st);
            }
            if (par_shared) {
                CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
            }

            // MoE Router (F32) -> Wave 8/9 Fused Top-8 Softmax + Group Sort (or Hybrid GPU+CPU Doorbell on <=12GB!)
            matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
            use_stile_gu = gtype_supports_moe_stile(lw.gu_type);
            use_stile_dn = gtype_supports_moe_stile(lw.dn_type);
            use_hyb_gu   = use_stile_gu || gtype_supports_moe_s8tc(lw.gu_type);
            use_hyb_dn   = use_stile_dn || gtype_supports_moe_s8tc(lw.dn_type);
            use_hybrid_dec = (hybrid_offload && exact_path && B <= 8 && d_exp_hist == nullptr && use_hyb_gu && use_hyb_dn);
            use_fused_rg   = (exact_path && B <= 8 && d_exp_hist == nullptr && (use_stile_gu || use_stile_dn));
            {
                if (use_hybrid_dec) {
                    size_t bsz_a = align256(lw.blob_bytes);
                    k_router_topk8_group_hybrid_iq<<<1, 256, 0, stream>>>(
                        d_router_logits, B, l, d_exp_in_vram + l * NUM_EXPERTS, d_q8_2048,
                        d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        d_step_exp_hits + l * NUM_EXPERTS, d_doorbell_seq, d_doorbell_exp_seq, d_doorbell,
                        lw.d_exp_ptrs, d_dec_exp_ptrs, d_gpu_cold_ids, d_pf_stage[0], bsz_a, PF_STAGE_CAP, uva_cold_min, gpu_cold_pct);
                    // Wave 12.5: 16 persistent blocks on stream_copy (saturates 25 GB/s PCIe with ZERO SM starvation of HOT MoE!)
                    CUDA_CHECK(cudaEventRecord(ev_stage_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_stage_fork, 0));
                    k_stage_uva_cold_iq<<<16, 256, 0, stream_copy>>>(
                        lw.d_exp_ptrs, d_gpu_cold_ids, d_doorbell_exp_seq, d_pf_stage[0], lw.blob_bytes, bsz_a);
                    CUDA_CHECK(cudaEventRecord(ev_stage_join, stream_copy));
                } else if (use_fused_rg) {
                    unsigned int* rh = (is_verify && router_hist_enabled) ? d_router_hist : nullptr;
                    k_router_topk8_group_b8_iq<<<1, 256, 0, stream>>>(
                        d_router_logits, B, d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot, rh);
                } else {
                    k_router_topk8_1bar_iq<<<(B + 7) / 8, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w, B);
                    if (d_exp_hist != nullptr && !is_verify) {
                        launch_acc_exp_hist(l, B);
                    }
                }
                // Grouping launched here (was at the head of the MoE section);
                // the exact B==1 non-stile T1 branch below never grouped.
                bool t1_branch = (exact_path && B == 1 && !use_stile_gu && !use_stile_dn && !use_hybrid_dec);
                if (!t1_branch && !use_fused_rg && !use_hybrid_dec) {
                    bool use_wl = (!exact_path);
                    k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
                        use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
                }
            }
            l_par_shared = par_shared;
            };
            auto run_post = [&](bool join_shared) {
                if (join_shared) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                }
                // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
                // Wave 5: 1-read MoE[8]+Shared pre-reducer for ALL B (100% bit-identical BF16, eliminates 4x moe_part8 reads!)
                const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
                const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
                float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
                if (B <= 32) k_moe_reduce8_shared_iq<<<dim3(B, 4), 64, 0, stream>>>(post_part_ptr, d_sh_out, d_sh_gate_f32, d_block_out);
                else         k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(post_part_ptr, d_sh_out, d_sh_gate_f32, d_block_out);
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, (l + 1 < NUM_LAYERS && need_dense_q8) ? d_q8_8192 : nullptr);
            };

            if (!merged) {
            run_pre();
            // MoE Routed Experts (Unified Hot-VRAM / Wave 9 Hybrid CPU+DMA!)
            if (exact_path && B == 1 && !use_stile_gu && !use_stile_dn && !use_hybrid_dec) {
                #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
                #undef CALL_MOE_GU_T1
                #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
                #undef CALL_MOE_DN_T1
            } else {
                int max_exp_grid = (B == 1) ? 8 : ((B <= 8) ? 64 : ((B <= 16) ? 128 : 256));
                int gu_grid = (B == 1) ? std::max(128, num_sms * 2) : (num_sms * 4);
                int dn_grid = (B == 1) ? std::max(256, num_sms * 6) : (num_sms * 8);
                const bool sm75_gu_geom = is_sm75 && is_verify && B >= 2 && B <= 8 &&
                    lw.gu_type == GGML_TYPE_IQ4_XS && !hybrid_offload && vram_experts == total_experts;
                if (exact_path) {
                    // 1. Run HOT VRAM experts IMMEDIATELY on `stream` (100% pure HBM, overlapped with cold PCIe staging + CPU!)
                    const uint8_t* const* hot_ptrs = lw.d_exp_ptrs;
                    {
                        if (use_stile_gu) {
                            if (sm75_gu_geom) {
                                // sm75 all-resident IQ4_XS verify B=2..8 GU geometry:
                                // grids scale with physical SM count (num_sms*k), never hardcoded card constants.
                                if (sm75_gu_mode == 0) {
                                    k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS, 32><<<num_sms * 4, 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off);
                                } else {
                                    int gg = (sm75_gu_mode == 1) ? (num_sms * 2) : (sm75_gu_mode == 2) ? (num_sms * 3) : (16 * 8 * B);
                                    k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS, 36><<<gg, 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off);
                                }
                            } else {
                                #define CALL_MOE_GU_ST(GT) k_moe_gu_silu_s8tc_stile<GT><<<gu_grid, 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                                DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_ST);
                                #undef CALL_MOE_GU_ST
                            }
                        } else {
                            #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                            #undef CALL_MOE_GU_PF8
                        }
                    }
                    {
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_ST(GT) k_moe_down_s8tc_stile<GT><<<dn_grid, 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_ST);
                            #undef CALL_MOE_DN_ST
                        } else {
                            #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(max_exp_grid, 256), 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                            #undef CALL_MOE_DN_GRP
                        }
                    }
                    if (use_hybrid_dec) {
                        // 2. Join overlapped PCIe staging on stream_copy -> compute STAGED cold experts from pure HBM!
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_join, 0));
                        const int* d_n_gc = reinterpret_cast<const int*>(d_doorbell_exp_seq + 2);
                        int stg_gu_grid = num_sms * 2;
                        int stg_dn_grid = num_sms * 4;
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_ST2(GT) k_moe_gu_silu_s8tc_stile<GT><<<stg_gu_grid, 256, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_ST2);
                            #undef CALL_MOE_GU_ST2
                        } else {
                            #define CALL_MOE_GU_PF2(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(PF_STAGE_CAP, 16), 256, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF2);
                            #undef CALL_MOE_GU_PF2
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_ST2(GT) k_moe_down_s8tc_stile<GT><<<stg_dn_grid, 128, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_ST2);
                            #undef CALL_MOE_DN_ST2
                        } else {
                            #define CALL_MOE_DN_GRP2(GT) k_moe_down_grouped<GT><<<dim3(PF_STAGE_CAP, 256), 128, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP2);
                            #undef CALL_MOE_DN_GRP2
                        }
                        // 3. Wait for NUMA-interleaved CPU AVX2 cold experts and scatter cold rows into d_moe_part8!
                        k_hybrid_wait_cpu_iq<<<1, 32, 0, stream>>>(d_doorbell, d_doorbell_exp_seq);
                        k_hybrid_scatter_cold_iq<<<64, 256, 0, stream>>>(d_doorbell, d_doorbell_exp_seq, d_moe_part8);
                    }
                } else if (hybrid_offload && use_hyb_gu && use_hyb_dn) {
                    // Wave 9 Prefill (B > 64 on <=12GB GPUs): Overlap HOT-VRAM MoE with Double-Buffered 25 GB/s DMA Staging!
                    CUDA_CHECK(cudaMemcpyAsync(h_pf_exp_off, d_exp_off, 257 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    // Build HOT work-tiles (into dedicated h_pf_hot_buf!) & active COLD expert list
                    int n_hot_tiles = 0;
                    int* hot_exp   = h_pf_hot_buf;
                    int* hot_start = hot_exp + PF_TILE_CAP;
                    int* hot_cnt   = hot_start + PF_TILE_CAP;
                    int cold_list[NUM_EXPERTS];
                    int n_cold_act = 0;
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        int st = h_pf_exp_off[e];
                        int cnt = h_pf_exp_off[e + 1] - st;
                        if (cnt <= 0) continue;
                        h_pf_prompt_hits[l * NUM_EXPERTS + e] += cnt;
                        if (exp_vram_slot[l * NUM_EXPERTS + e] >= 0) {
                            for (int off = 0; off < cnt; off += 64) {
                                hot_exp[n_hot_tiles]   = e;
                                hot_start[n_hot_tiles] = st + off;
                                hot_cnt[n_hot_tiles]   = std::min(64, cnt - off);
                                n_hot_tiles++;
                            }
                        } else {
                            cold_list[n_cold_act++] = e;
                        }
                    }

                    const size_t bsz = lw.blob_bytes;
                    const size_t bsz_a = align256(bsz);
                    auto stage_cold_batch = [&](int b_idx, int c0, int c1) -> int {
                        const int buf = b_idx & 1;
                        if (b_idx >= 2) {
                            // Ensure host staging arrays for `buf` are done transferring and GPU compute is done!
                            CUDA_CHECK(cudaEventSynchronize(ev_dma[buf]));
                            CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_comp[buf], 0));
                        }
                        int n_btiles = 0;
                        int* te = h_pf_tile_buf[buf];
                        int* ts = te + PF_TILE_CAP;
                        int* tc = ts + PF_TILE_CAP;
                        int slot = 0;
                        for (int ci = c0; ci < c1; ) {
                            int e_start = cold_list[ci];
                            int run = 1;
                            while (ci + run < c1 && cold_list[ci + run] == e_start + run) run++;
                            size_t copy_bytes = (size_t)(run - 1) * bsz_a + bsz;
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_pf_stage[buf] + (size_t)slot * bsz_a,
                                h_exp_host_ptrs[l * NUM_EXPERTS + e_start],
                                copy_bytes, cudaMemcpyHostToDevice, stream_copy));
                            for (int r = 0; r < run; ++r) {
                                int e = e_start + r;
                                h_pf_stage_ptrs[buf][e] = d_pf_stage[buf] + (size_t)(slot + r) * bsz_a;
                                int st = h_pf_exp_off[e];
                                int cnt = h_pf_exp_off[e + 1] - st;
                                for (int off = 0; off < cnt; off += 64) {
                                    te[n_btiles] = e;
                                    ts[n_btiles] = st + off;
                                    tc[n_btiles] = std::min(64, cnt - off);
                                    n_btiles++;
                                }
                            }
                            slot += run;
                            ci += run;
                        }
                        te[3 * PF_TILE_CAP] = n_btiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_stage_ptrs[buf], h_pf_stage_ptrs[buf], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_exp[buf],   te, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_start[buf], ts, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_cnt[buf],   tc, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_n_tiles[buf],    &te[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaEventRecord(ev_dma[buf], stream_copy));
                        return n_btiles;
                    };

                    // Queue HOT tile metadata before the large cold H2D: copy-engine work is ordered, so
                    // metadata queued behind a cold batch delays the HOT kernels by the whole batch DMA.
                    // Submitting it first lets HOT compute overlap the cold staging instead.
                    if (n_hot_tiles > 0) {
                        hot_exp[3 * PF_TILE_CAP] = n_hot_tiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_exp,   hot_exp,   n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_start, hot_start, n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_cnt,   hot_cnt,   n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_n_tiles,    &hot_exp[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream));
                    }
                    // 1. Kick off Batch 0 DMA on stream_copy FIRST so it overlaps 100% behind HOT VRAM MoE!
                    int n_batches = (n_cold_act + PF_STAGE_CAP - 1) / PF_STAGE_CAP;
                    int next_ntiles = 0;
                    if (n_batches > 0) {
                        next_ntiles = stage_cold_batch(0, 0, std::min(PF_STAGE_CAP, n_cold_act));
                    }

                    // 2. Upload HOT tiles and launch HOT VRAM MoE on stream (overlapped with Batch 0 DMA!)
                    if (n_hot_tiles > 0) {
                        int hot_grid = std::max(1, n_hot_tiles);
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_HOT(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_HOT);
                            #undef CALL_MOE_GU_HOT
                        } else {
                            #define CALL_MOE_GU_HOTW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_HOTW);
                            #undef CALL_MOE_GU_HOTW
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_HOT(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_HOT);
                            #undef CALL_MOE_DN_HOT
                        } else {
                            #define CALL_MOE_DN_HOTW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_HOTW);
                            #undef CALL_MOE_DN_HOTW
                        }
                    }

                    // 3. Double-buffered async DMA staging for remaining COLD experts!
                    for (int b = 0; b < n_batches; ++b) {
                        const int buf = b & 1;
                        const int cur_ntiles = next_ntiles;
                        // Kick off next batch DMA into the other buffer BEFORE launching compute!
                        if (b + 1 < n_batches) {
                            int c0 = (b + 1) * PF_STAGE_CAP;
                            int c1 = std::min(c0 + PF_STAGE_CAP, n_cold_act);
                            next_ntiles = stage_cold_batch(b + 1, c0, c1);
                        }
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_dma[buf], 0));
                        int cg = std::max(1, cur_ntiles);
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_STG(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_STG);
                            #undef CALL_MOE_GU_STG
                        } else {
                            #define CALL_MOE_GU_STGW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_STGW);
                            #undef CALL_MOE_GU_STGW
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_STG(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_STG);
                            #undef CALL_MOE_DN_STG
                        } else {
                            #define CALL_MOE_DN_STGW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_STGW);
                            #undef CALL_MOE_DN_STGW
                        }
                        CUDA_CHECK(cudaEventRecord(ev_comp[buf], stream));
                    }
                    // Ensure stream_copy is synchronized before next layer touches h_pf_tile_buf[0]
                    if (n_batches > 0) {
                        CUDA_CHECK(cudaStreamSynchronize(stream_copy));
                    }
                } else {
                    // Wave 4.6/6 Prefill (B > 64, 100% VRAM): Coalesced Super-Tile & 64-Token Work-Tile Direct-INT8-TC!
                    // The non-stile kernels handle one tile per block. Each expert can waste 63 rows.
                    constexpr auto max_tiles = [](int rows) { return (rows * TOP_K + 63 * NUM_EXPERTS) / 64; };
                    // 4096 tokens can route 129 rows to 252 experts and 65 rows to the other four.
                    static_assert(max_tiles(4096) >= 252 * 3 + 4 * 2 && max_tiles(8192) <= PF_TILE_CAP);
                    const int wl_grid = max_tiles(B);
                    if (use_stile_gu) {
                        #define CALL_MOE_GU_PFST(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_PFST);
                        #undef CALL_MOE_GU_PFST
                    } else if (gtype_supports_moe_s8tc(lw.gu_type)) {
                        #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                        #undef CALL_MOE_GU_WL
                    } else {
                        #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                        #undef CALL_MOE_GU_PF
                    }
                    if (use_stile_dn) {
                        #define CALL_MOE_DN_PFST(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_PFST);
                        #undef CALL_MOE_DN_PFST
                    } else if (gtype_supports_moe_s8tc(lw.dn_type)) {
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                        #undef CALL_MOE_DN_WL
                    } else {
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                        #undef CALL_MOE_DN_PF
                    }
                }
            }

            run_post(l_par_shared);
            } else {
                // Q4SM-43/45 merged-slice flow for this layer: pre-MoE for
                // every slice in order (sequential GDN/QSA/PLE state),
                // snapshot MoE inputs to the arena, one merged GU/DN over
                // the concatenated lists (plain/pf split per projection by
                // expert count), then per-slice FFN combine.
                for (int s = 0; s < n_slices; ++s) {
                    B = slice_rows_h[s];
                    pos_imm = pos_base + slice_off_h[s];
                    mg_set_slice(slice_off_h[s], s);
                    tok_src = d_mg_tok_ids + slice_off_h[s];
                    tap_dst = (has_dflash && d_mg_taps != nullptr) ? d_mg_taps + (size_t)slice_off_h[s] * 10240 : d_df_taps;
                    tap_idx = 0;
                    for (int t = 0; t < DF_NUM_TAPS && DF_TAP_LAYERS[t] < l; ++t) ++tap_idx;
                    run_pre();
                    mg_restore();
                    // Shared-expert outputs are written directly to this
                    // slice's arena range on stream_aux; no join/copy here.
                }
                {
                    k_moe_merge_split_lists<<<1, 256, 0, stream>>>(
                        d_mg_slice_off, d_mg_slice_tok, d_mg_slice_slot, n_slices,
                        slice_off_h[0], slice_off_h[1], slice_off_h[2], slice_off_h[3],
                        slice_off_h[4], slice_off_h[5], slice_off_h[6], slice_off_h[7],
                        slice_off_h[8], slice_off_h[9], slice_off_h[10], slice_off_h[11],
                        slice_off_h[12], slice_off_h[13], slice_off_h[14], slice_off_h[15],
                        pf_gu_thresh, pf_dn_thresh,
                        d_mg_win_off, d_mg_win_tok, d_mg_win_slot,
                        d_mg_plain_act_gu, d_mg_n_plain_gu,
                        d_mg_tile_exp_g, d_mg_tile_start_g, d_mg_tile_cnt_g, d_mg_n_tiles_g,
                        d_mg_plain_act_dn, d_mg_n_plain_dn,
                        d_mg_tile_exp_d, d_mg_tile_start_d, d_mg_tile_cnt_d, d_mg_n_tiles_d);
                }
                {
                    const int mg_gu_grid = num_sms * 4;
                    const int mg_dn_grid = num_sms * 8;
                    // pf tile count is bounded by 256 experts + assignments/64;
                    // cap the grid there instead of always launching 384 blocks.
                    const int win_rows = slice_off_h[n_slices - 1] + slice_rows_h[n_slices - 1];
                    const int mg_pf_grid = std::min(384, 256 + win_rows * TOP_K / 64);
                    {
                        #define CALL_MG_GU_PLAIN(GT) k_moe_gu_silu_s8tc_stile<GT><<<mg_gu_grid, 256, 0, stream>>>(lw.d_exp_ptrs, d_mg_plain_act_gu, d_mg_n_plain_gu, d_mg_win_off, d_mg_win_tok, d_mg_q8, d_mg_inter, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MG_GU_PLAIN);
                        #undef CALL_MG_GU_PLAIN
                        #define CALL_MG_GU_PF(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(mg_pf_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_mg_tile_exp_g, d_mg_tile_start_g, d_mg_tile_cnt_g, d_mg_n_tiles_g, d_mg_win_tok, d_mg_q8, d_mg_inter, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MG_GU_PF);
                        #undef CALL_MG_GU_PF
                    }
                    {
                        #define CALL_MG_DN_PLAIN(GT) k_moe_down_s8tc_stile<GT><<<mg_dn_grid, 128, 0, stream>>>(lw.d_exp_ptrs, d_mg_plain_act_dn, d_mg_n_plain_dn, d_mg_win_off, d_mg_win_tok, d_mg_win_slot, d_mg_topkw, d_mg_inter, d_mg_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MG_DN_PLAIN);
                        #undef CALL_MG_DN_PLAIN
                        #define CALL_MG_DN_PF(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(mg_pf_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_mg_tile_exp_d, d_mg_tile_start_d, d_mg_tile_cnt_d, d_mg_n_tiles_d, d_mg_win_tok, d_mg_win_slot, d_mg_topkw, d_mg_inter, d_mg_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MG_DN_PF);
                        #undef CALL_MG_DN_PF
                    }
                }
                if (l_par_shared) {
                    // stream_aux executed all slices' shared experts in order;
                    // the last ev_join covers all of them.
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                }
                for (int s = 0; s < n_slices; ++s) {
                    B = slice_rows_h[s];
                    mg_set_slice(slice_off_h[s], s);
                    post_part_ptr = d_mg_part8 + (size_t)slice_off_h[s] * TOP_K * HIDDEN_SIZE;
                    run_post(false); // hyper/normed/q8_8192 updated in place in arena
                    mg_restore();
                }
                B = slice_rows_h[n_slices - 1];
                pos_imm = pos_base;
            }
        }

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head) {
            int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = merged
                ? d_mg_normed + (size_t)(slice_off_h[n_slices - 1] + B - lm_B) * HC_DIM
                : d_normed + (size_t)(B - lm_B) * HC_DIM;
            {
                launch_output_hc_and_lmhead(norm_src, lm_B);
            }
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path);
    void emit_dump_logits(FILE* fout, const __nv_bfloat16* normed_rows, int rows,
                          float* d_f32, __half* d_f16, std::vector<uint16_t>& host, int cap_rows);
    void launch_acc_exp_hist(int layer, int B);
    void router_hist_reset() {
        if (!router_hist_enabled || d_router_hist == nullptr) return;
        const size_t hsz = (size_t)9 * 257;
        CUDA_CHECK(cudaMemsetAsync(d_router_hist, 0, hsz * sizeof(unsigned int), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::fill(router_hist_total.begin(), router_hist_total.end(), 0ULL);
    }
    void router_hist_flush_request() {
        if (!router_hist_enabled || d_router_hist == nullptr) return;
        const size_t hsz = (size_t)9 * 257;
        CUDA_CHECK(cudaMemcpy(h_router_hist.data(), d_router_hist, hsz * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hsz; ++i) router_hist_total[i] += (uint64_t)h_router_hist[i];
        CUDA_CHECK(cudaMemsetAsync(d_router_hist, 0, hsz * sizeof(unsigned int), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    bool router_hist_write() {
        if (!router_hist_enabled) return true;
        uint64_t grand = 0;
        for (uint64_t v : router_hist_total) grand += v;
        printf("HIST_TOTAL sum=%llu\n", (unsigned long long)grand);
        fflush(stdout);
        if (router_hist_out_path.empty()) return true;
        std::string payload;
        payload.reserve(4096);
        payload += "{\n  \"B_count\": 9,\n  \"ta_count\": 257,\n  \"stride\": 257,\n"
                   "  \"widths\": [0,1,2,3,4,5,6,7,8],\n  \"counts\": [\n";
        for (int b = 0; b < 9; ++b) {
            payload += "    [";
            for (int ta = 0; ta < 257; ++ta) {
                if (ta) payload += ',';
                payload += std::to_string(router_hist_total[(size_t)b * 257 + ta]);
            }
            payload += (b == 8) ? "]\n" : "],\n";
        }
        payload += "  ]\n}\n";
        FILE* f = fopen(router_hist_out_path.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "ERROR: cannot open hist out %s\n", router_hist_out_path.c_str());
            return false;
        }
        bool ok = true;
        if (fwrite(payload.data(), 1, payload.size(), f) != payload.size()) {
            fprintf(stderr, "ERROR: failed to write hist out %s\n", router_hist_out_path.c_str());
            ok = false;
        }
        if (fflush(f) != 0) {
            fprintf(stderr, "ERROR: failed to flush hist out %s\n", router_hist_out_path.c_str());
            ok = false;
        }
        if (fclose(f) != 0) {
            fprintf(stderr, "ERROR: failed to close hist out %s\n", router_hist_out_path.c_str());
            ok = false;
        }
        return ok;
    }
    void enable_expert_profiler() {
        // The expert profiler allocates d_exp_hist, which disables the fused
        // router kernel that is the only writer of d_router_hist; verify
        // requests would then silently produce an all-zero histogram.
        if (router_hist_enabled || !router_hist_out_path.empty()) {
            fprintf(stderr, "ERROR: --dump-expert-profile cannot be combined with "
                            "Q4SM_ROUTER_HIST/Q4SM_HIST_OUT (expert profiling disables fused routing).\n");
            std::exit(1);
        }
        if (!d_exp_hist) {
            CUDA_CHECK(cudaMalloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_step_latency() {
        if (ple_direct_mode) {
            printf("  [PROFILE] skipped: PLE direct-I/O uses eager forwards (no CUDA graphs)\n");
            return;
        }
        PoolGuard _pg(cpu_pool, hybrid_offload);
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE] %-22s: %.3f ms\n", name, ms / iters);
        };
        int p0 = 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        bench("T=1 dense (graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 30);
        bench("T=8 verify (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20);
        if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15);
        if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10);
        if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10);
        if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8);
        if (has_dflash) {
            bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
            bench("DF+Verify mega (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 20);
            bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
        }
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    void note_df_committed(int base_pos, int n_tok) {
        if (n_tok <= 0) return;
        const int lo = base_pos;
        const int hi = base_pos + n_tok - 1;
        if (df_valid_lo <= df_valid_hi &&
            lo <= df_valid_hi + 1 && hi >= df_valid_lo - 1) {
            df_valid_lo = std::min(df_valid_lo, lo);
            df_valid_hi = std::max(df_valid_hi, hi);
        } else {
            df_valid_lo = lo;
            df_valid_hi = hi;
        }
        if (df_valid_hi - df_valid_lo + 1 > DF_SLIDING_WIN)
            df_valid_lo = df_valid_hi - DF_SLIDING_WIN + 1;
    }

    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, cudaStream_t st_override = nullptr, int tap_offset = 0,
                            const __nv_bfloat16* taps_base = nullptr) {
        if (!has_dflash || n_tok <= 0) return;
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        const auto* taps = (taps_base != nullptr ? taps_base : d_df_taps) + (size_t)tap_offset * 10240;
        bool need_q8 = (n_tok <= 64);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, st>>>(taps, d_df_q8_10240, 10240);
        matmul_iq(df_fc, taps, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false, false, false, st);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, st>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false, false, false, st);
            k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, st>>>(
                d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
        }
        if (pos_ptr == nullptr) {
            df_ctx_len = base_pos_imm + n_tok;
            note_df_committed(base_pos_imm, n_tok);
        }
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm) {
        {
            k_df_embed_block_iq<<<dim3(8, 8), 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
            k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);
        }

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            {
                GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
                matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);
            }

            {
                matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
                // Wave 5: Shared-KV Batched B=8 x GQA-8 FP16-TC Split-KV DFlash2 Attention (1.74ms -> ~0.10ms at 18K!)
                k_df_attn_qkv_prep_iq<<<dim3(8, 18), 128, 0, stream>>>(
                    d_df_qkv, dl.q_norm, dl.k_norm, d_df_q_rot, d_df_k_draft, ctx_len_ptr, ctx_len_imm);
                k_df_attn_gqa8_b8_f16tc_iq<<<dim3(2, DF_ATTN_SPLITS), 256, 0, stream>>>(
                    d_df_q_rot, d_df_k_draft, d_df_qkv, d_df_k_cache[l], d_df_v_cache[l],
                    d_part_O, d_df_part_m, d_df_part_l, ctx_len_ptr, ctx_len_imm);
                k_df_attn_splitkv_reduce_iq<<<dim3(8, 16), 128, 0, stream>>>(
                    d_part_O, d_df_part_m, d_df_part_l, d_df_attn);
                k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
                matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);
            }

            {
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
                k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);

                GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
                matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
                matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
                k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
                matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
                const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
                k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
            }
        }

        {
            // Wave 4/8: 8-Warp High-Occupancy Coalesced INT8-TC DFlash2 Top-16 LM-Head (~0.16 ms @ 98K vocab!)
            if (d_df_lm_q4 != nullptr) {
                k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 256, 0, stream>>>(
                    d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, df_lm_q4_compact,
                    is_sm75 ? d_df_extra_tiles : nullptr, is_sm75 ? d_df_num_extra : nullptr);
            } else if (w_lm_head.is_s8tc) {
                #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 256, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, false, is_sm75 ? d_df_extra_tiles : nullptr, is_sm75 ? d_df_num_extra : nullptr)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
                #undef CALL_DFLM_P
            } else {
                const int* df_extra_dev = is_sm75 ? d_df_extra_tiles : nullptr;
                const int* df_num_extra_dev = is_sm75 ? d_df_num_extra : nullptr;
                switch (w_lm_head.gtype) {
                    case GGML_TYPE_Q4_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit, df_extra_dev, df_num_extra_dev); break;
                    case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit, df_extra_dev, df_num_extra_dev); break;
                    case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit, df_extra_dev, df_num_extra_dev); break;
                    case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit, df_extra_dev, df_num_extra_dev); break;
                    case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit, df_extra_dev, df_num_extra_dev); break;
                    case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit, df_extra_dev, df_num_extra_dev); break;
                    default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
                }
            }
            k_df_lmhead_topk16_stage2_iq<<<7, 256, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);
        }

        {
            GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
            matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
            if (use_tree && df_conf_thresh <= 0.0f) {
                float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
                k_df_selector_tree_iq<<<1, 512, 0, stream>>>(
                    d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb,
                    d_df_block, d_tree_spec, d_tree_temp, tree_decay, tree_max_width, d_suf_hint,
                    d_df_verify_len, eff_sp);
                if (eff_sp > 0.0f) {
                    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                }
            } else {
                float sel_conf = df_conf_thresh;
                if (is_sm75 && sm75_verify_T <= 0 && (sm75_teach_mode || sm75_leaf_sel_now)) sel_conf = -2.0f;
                else if (is_sm75 && sm75_verify_T <= 0 && sm75_conf_T_mode) sel_conf = -1.0f;
                k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
                    d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block,
                    d_df_verify_len, sel_conf);
                if (d_tree_spec != nullptr) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
                if (df_conf_thresh > 0.0f) {
                    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    void dflash2_mega_verify_body(bool sparse, bool tree_mega) {
        dflash2_draft_body(d_df_ctx_len, 0);
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
        if (tree_mega) {
            // Overlap 256 B D2H (block + TreeSpecIQ) on stream_aux behind Layer 0 verify!
            CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_aux));
            CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream_aux));
        }
        forward_target_body(8, true, sparse, d_pos, 0, true, tree_mega);
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t1_dense_s);       clr(graph_t1_sparse_s);
        clr(graph_t1v_dense);        clr(graph_t1v_sparse);
        clr(graph_t1v_dense_s);      clr(graph_t1v_sparse_s);
        clr(graph_t2_dense);         clr(graph_t2_sparse);
        clr(graph_t2_dense_s);       clr(graph_t2_sparse_s);
        clr(graph_t3_dense);         clr(graph_t3_sparse);
        clr(graph_t4_dense);         clr(graph_t4_sparse);
        clr(graph_t4_dense_s);       clr(graph_t4_sparse_s);
        clr(graph_t5_dense);         clr(graph_t5_sparse);
        clr(graph_t6_dense);         clr(graph_t6_sparse);
        clr(graph_t6_dense_s);       clr(graph_t6_sparse_s);
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t8_dense_s);       clr(graph_t8_sparse_s);
        clr(graph_t4_tree_dense);    clr(graph_t4_tree_sparse);
        clr(graph_t6_tree_dense);    clr(graph_t6_tree_sparse);
        clr(graph_t8_tree_dense);    clr(graph_t8_tree_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_df_draft);
        clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
        for (int i = 0; i < 8; ++i) { clr(graph_commit[i]); clr(graph_commit_tree[i]); }
        graph_df_draft_leaf_ok = false;

        if (ple_direct_mode) {
            // Direct PLE lookup needs a host-visible row-id result and a host
            // read before the compact gather, which CUDA forbids inside graph
            // capture. Every forward caller uses its eager fallback instead.
            graphs_captured = false;
            if (debug_log) printf("PLE direct-I/O: CUDA graphs skipped; using eager forwards\n");
            return;
        }

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        int64_t dummy[128];
        for (int i = 0; i < 128; ++i) dummy[i] = 1;
        if (!tp2_capture_no_warmup) {
            PoolGuard _pg(cpu_pool, hybrid_offload);
            if (pp2_stage_mode && pp2_stage == 1) {
                const size_t hyper_bytes =
                    (size_t)std::max(pf_chunk, max_verify_T) * HC_DIM * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemsetAsync(d_hyper, 0, hyper_bytes, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            forward_target_body(1, false, false, d_pos, 0, true);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            reset_state();
        }

        if (tp2_mode) {
            graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
            graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
            if (enable_sampling) {
                graph_t1_dense_s  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true, false, false, nullptr, 0, true); });
                graph_t1_sparse_s = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true, false, false, nullptr, 0, true); });
            }
            const bool verify_graphs = has_dflash || tp2_verify_only;
            if (verify_graphs && !sm75_eager_verify) {
                graph_t1v_dense  = cap([&]() { forward_target_body(1, true, false, d_pos, 0, true); });
                graph_t1v_sparse = cap([&]() { forward_target_body(1, true, true,  d_pos, 0, true); });
                graph_t2_dense  = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true); });
                graph_t2_sparse = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true); });
                graph_t4_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true); });
                graph_t4_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true); });
                graph_t6_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true); });
                graph_t6_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true); });
                graph_t8_dense  = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true); });
                graph_t8_sparse = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true); });
                if (enable_sampling) {
                    graph_t1v_dense_s  = cap([&]() { forward_target_body(1, true, false, d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t1v_sparse_s = cap([&]() { forward_target_body(1, true, true,  d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t2_dense_s   = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t2_sparse_s  = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t4_dense_s   = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t4_sparse_s  = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t6_dense_s   = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t6_sparse_s  = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t8_dense_s   = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, false, false, nullptr, 0, true); });
                    graph_t8_sparse_s  = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true, false, false, nullptr, 0, true); });
                }
                graph_t4_tree_dense = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true, true); });
                graph_t6_tree_dense = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true, true); });
                graph_t8_tree_dense = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true); });
                for (int n = 1; n <= 8; ++n) {
                    graph_commit[n - 1] = cap([&, n]() { tp2_commit_verify_state_body(n, d_pos, 0, false); });
                    graph_commit_tree[n - 1] = cap([&, n]() { tp2_commit_verify_state_body(n, d_pos, 0, true); });
                }
            }
            if (has_dflash) {
                bool save_leaf = sm75_leaf_sel_now;
                bool cap_leaf = (sm75_verify_T <= 0 && !sm75_teach_mode && sm75_leaf_mode >= 1);
                sm75_leaf_sel_now = cap_leaf;
                graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
                sm75_leaf_sel_now = save_leaf;
                graph_df_draft_leaf_ok = cap_leaf;
                // EXP-013 P2: no TP2 graph_df_verify_* mega graphs. TP2Runner
                // always runs draft and verify as separate paired phases; a
                // draft+verify mega graph captured on rank1 alone could never
                // launch (its exchanges need rank0) and only wasted GPU1 VRAM.
            }
            graphs_captured = true;
            if (debug_log) {
                printf("[TP2] graphs captured: T1 ns dense/sparse%s%s%s\n",
                       enable_sampling ? " (+sampling)" : "",
                       (verify_graphs && !sm75_eager_verify) ? ", T1v/linear2/4/6/8 dense+sparse, tree4/6/8 dense, commit[1..8]"
                       : (verify_graphs ? ", verify/commit eager (no verify graphs)" : ""),
                       has_dflash ? ", draft" : "");
            }
            return;
        }
        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        if (is_sm75) {
            const bool verify_graphs = has_dflash || pp2_verify_only;
            if (verify_graphs && !sm75_eager_verify) {
                graph_t2_dense  = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true); });
                graph_t2_sparse = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true); });
                graph_t4_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true); });
                graph_t4_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true); });
                graph_t6_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true); });
                graph_t6_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true); });
                graph_t8_dense = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true); });
                graph_t8_sparse = cap([&]() { forward_target_body(8, true, true, d_pos, 0, true); });
                if (!pp2_stage_mode) {
                    for (int n = 1; n <= 8; ++n)
                        graph_commit[n - 1] = cap([&]() { commit_verify_state_body(n, d_pos, 0); });
                }
                if (sm75_leaf_mode >= 1) {
                    graph_t4_tree_dense = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true, true); });
                    graph_t6_tree_dense = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true, true); });
                    graph_t8_tree_dense = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true); });
                    if (!pp2_stage_mode) {
                        for (int n = 1; n <= 8; ++n)
                            graph_commit_tree[n - 1] = cap([&, n]() { commit_verify_state_body(n, d_pos, 0, true); });
                    }
                }
            }
            graphs_captured = true;
            if (debug_log) {
                if (verify_graphs) printf("sm_75 linear verify/commit: %s\n", sm75_eager_verify ? "eager" : "graphed");
                if (verify_graphs && sm75_leaf_mode >= 1) printf("sm_75 leaf-first tree graphs: T4/T6/T8 dense + commit_tree[1..8]\n");
            }
            return;
        }
        if (has_dflash && df_conf_thresh > 0.0f) {
            graph_t2_dense  = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true); });
            graph_t2_sparse = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true); });
            graph_t3_dense  = cap([&]() { forward_target_body(3, true, false, d_pos, 0, true); });
            graph_t3_sparse = cap([&]() { forward_target_body(3, true, true,  d_pos, 0, true); });
            graph_t4_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true); });
            graph_t4_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true); });
            graph_t5_dense  = cap([&]() { forward_target_body(5, true, false, d_pos, 0, true); });
            graph_t5_sparse = cap([&]() { forward_target_body(5, true, true,  d_pos, 0, true); });
            graph_t6_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true); });
            graph_t6_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true); });
        }
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
        if (has_dflash) {
            const float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
            const bool tree_mega = (use_tree && df_conf_thresh <= 0.0f && eff_sp <= 0.0f);
            graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
            if (use_tree && df_conf_thresh <= 0.0f && eff_sp > 0.0f) {
                graph_t4_tree_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true, true); });
                graph_t4_tree_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true, true); });
                graph_t6_tree_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true, true); });
                graph_t6_tree_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true, true); });
                graph_t8_tree_dense  = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true); });
                graph_t8_tree_sparse = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true, true); });
            }
            graph_df_verify_dense = cap([&]() { dflash2_mega_verify_body(false, tree_mega); });
            graph_df_verify_sparse = cap([&]() { dflash2_mega_verify_body(true, tree_mega); });
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0, false); });
            if (has_dflash) {
                graph_commit_tree[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0, true); });
            }
        }
        graphs_captured = true;
        if (debug_log) {
            printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d%s)!\n",
                   max_verify_T, pf_chunk, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit,
                   (has_dflash && use_tree && df_conf_thresh <= 0.0f) ? ", Lattice-DDTree ON" : "");
        }
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int prefill_rows(int first, int total, int cap) const {
        // Match serial attention selection at the dense-to-sparse transition.
        int remaining = total - first;
        if (is_sm75 && first < 2051) remaining = std::min(remaining, 2051 - first);
        // Defense in depth (Q4SM-41 P0): never slice past max_seq even if a
        // caller hands an over-long prompt (validated prompts never do).
        remaining = std::min(remaining, std::max(0, max_seq - first));
        // QSA switches to sparse mode at token 2051, not a 64-token boundary.
        // Split the first cache-configured sparse chunk at the next boundary so
        // long-context prompts can still checkpoint throughout the sparse tail.
        // Use the shared CLI policy, not local allocation success: in TP2 one
        // rank may have zero pinned slots while the other has checkpoints, and
        // both must still choose identical fragment sizes.
        if (prefix_cache_slots > 0) {
            const int to_boundary = (64 - (first & 63)) & 63;
            if (to_boundary > 0) remaining = std::min(remaining, to_boundary);
        }
        return std::min(cap, remaining);
    }

    int64_t prefill(const std::vector<int64_t>& ids, std::mt19937_64* rng = nullptr,
                    FILE* dump_fout = nullptr, float* dump_f32 = nullptr, __half* dump_f16 = nullptr,
                    std::vector<uint16_t>* dump_host = nullptr, int dump_cap = 0) {
        prefix_cache_reused = 0;
        prefix_cache_prefilled = 0;
        const int N = (int)ids.size();
        // Logits dumps declare one row per input token; a prefix restore would
        // skip emitting rows for the restored prefix. Always cold-prefill dumps.
        const bool prefix_cache_allowed = (dump_fout == nullptr);
        const size_t resident_prefix_limit = q4iq::exact_prefix_length(ids, prefix_cache_resident_ids);
        int reuse_slot = -1;
        if (!prefix_cache_allowed) {
            reuse_slot = -1;
        } else if (forced_prefix_pos >= 0) {
            if (forced_prefix_pos > 0 && (size_t)forced_prefix_pos <= resident_prefix_limit)
                reuse_slot = prefix_cache.find_slot_at_pos(ids, forced_prefix_pos, N, has_dflash);
        } else {
            reuse_slot = prefix_cache.find_best_slot(ids, resident_prefix_limit, N, has_dflash);
        }
        // Guard before restore: a DFlash2 checkpoint must have actually saved
        // all draft-KV positions that suffix prefill will not overwrite.
        if (reuse_slot >= 0 && has_dflash &&
            !prefix_cache.slot_dflash_covers_restore(reuse_slot, N)) {
            int saved_lo = 0, saved_hi = -1;
            const bool has_saved = prefix_cache.slot_dflash_range(reuse_slot, saved_lo, saved_hi);
            std::fprintf(stderr,
                "PFCACHE_REJECT rank=%d pos=%d prompt_len=%d required_lo=%d saved_df=[%d,%d] has_saved=%d\n",
                tp2_mode ? tp2_rank : -1, prefix_cache.slot_position(reuse_slot), N,
                std::max(0, N - DF_SLIDING_WIN),
                saved_lo, saved_hi, (int)has_saved);
            std::fflush(stderr);
            reuse_slot = -1;
        }
        int start_pos = 0;
        if (reuse_slot >= 0) {
            int slot_df_lo = 0, slot_df_hi = -1;
            const bool slot_has_df = prefix_cache.slot_dflash_range(reuse_slot, slot_df_lo, slot_df_hi);
            start_pos = prefix_cache.restore_checkpoint(
                reuse_slot, d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
            if (start_pos <= 0 || (start_pos & 63) != 0 || start_pos >= N) {
                start_pos = 0;
            } else if (has_dflash && slot_has_df) {
                df_valid_lo = slot_df_lo;
                df_valid_hi = slot_df_hi;
            } else {
                df_valid_lo = 0;
                df_valid_hi = -1;
            }
        }
        if (start_pos == 0) {
            prefix_cache.invalidate_all();
            reset_state(false);
        } else {
            prefix_cache.invalidate_after(start_pos);
            prefix_cache_reused = (uint64_t)start_pos;
            cur_pos = start_pos;
            df_ctx_len = start_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        }
        merged_windows_run = 0;
        merged_slices_run = 0;
        if (N <= 0) {
            // No stale d_out_ids read for an empty prompt (prompts are
            // validated upstream; EOS is the documented start fallback).
            if (debug_log)
                std::fprintf(stderr, "[merge] windows=0 slices=0 merge_slices=%d pf_chunk=%d (empty prompt)\n",
                             merge_slices, pf_chunk);
            return PLE_EOS_ID;
        }
        if (hybrid_offload) {
            memset(h_pf_prompt_hits, 0, sizeof(h_pf_prompt_hits));
        }
        int df_win_start = std::max(0, N - DF_SLIDING_WIN);
        // Replay the chunk scheduler without touching GPU state so we only
        // snapshot boundaries that will still fit at the end of this prefill.
        std::vector<int> planned_checkpoints;
        if (prefix_cache.enabled && prefix_cache_allowed) {
            auto note_boundary = [&](int pos) {
                if (pos > start_pos && pos < N && (pos & 63) == 0)
                    planned_checkpoints.push_back(pos);
            };
            for (int p = start_pos, B; p < N; p += B) {
                B = prefill_rows(p, N, pf_chunk);
                if (B <= 0) break;
                if (is_sm75 && merge_slices >= 2 && merged_stile_ok && !hybrid_offload && d_mg_tok_ids != nullptr) {
                    int ns = 0, tmp = p;
                    while (ns < merge_slices && tmp < N) {
                        int r = prefill_rows(tmp, N, pf_chunk);
                        if (r <= 0) break;
                        ++ns;
                        tmp += r;
                        if (r < pf_chunk || tmp == 2051) break;
                    }
                    if (ns >= 2) {
                        note_boundary(tmp);
                        B = tmp - p;
                        continue;
                    }
                }
                note_boundary(p + B);
            }
            planned_checkpoints = q4iq::select_tail_prefix_checkpoints(
                planned_checkpoints, (size_t)prefix_cache.allocated_slots);
        }
        size_t planned_checkpoint_idx = 0;
        auto save_prefix_checkpoint = [&](int pos) {
            if (planned_checkpoint_idx >= planned_checkpoints.size() ||
                planned_checkpoints[planned_checkpoint_idx] != pos) return;
            ++planned_checkpoint_idx;
            prefix_cache.save_checkpoint(pos, ids.data(), d_gdn_state, d_gdn_conv_state,
                d_ple_conv_state, d_ple_prev, d_idx_tail,
                has_dflash ? d_df_k_cache : nullptr, has_dflash ? d_df_v_cache : nullptr,
                has_dflash, df_valid_lo, df_valid_hi, stream);
            prefix_cache_prefilled = (uint64_t)pos;
        };
        for (int p = start_pos, B; p < N; p += B) {
            B = prefill_rows(p, N, pf_chunk);
            if (B <= 0) {
                std::fprintf(stderr, "ERROR: prefill_rows returned %d at p=%d (N=%d max_seq=%d)\n",
                             B, p, N, max_seq);
                std::exit(1);
            }
            PoolGuard _pg_tail(cpu_pool, hybrid_offload && B <= 8);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            // Q4SM-43/45: group up to merge_slices consecutive pf_chunk
            // slices (never crossing the 2051 dense/sparse boundary, which
            // prefill_rows already caps) into one merged-MoE window.
            if (is_sm75 && merge_slices >= 2 && merged_stile_ok && !hybrid_offload && d_mg_tok_ids != nullptr) {
                int rows_h[16]; int ns = 0; int tmp = p;
                while (ns < merge_slices && tmp < N) {
                    int r = prefill_rows(tmp, N, pf_chunk);
                    if (r <= 0) break;
                    rows_h[ns++] = r;
                    tmp += r;
                    if (r < pf_chunk || tmp == 2051) break;
                }
                if (ns >= 2) {
                    int W = tmp - p;
                    bool win_last = (tmp == N);
                    bool win_sparse = (p + rows_h[0] > 2051);
                    merged_windows_run++;
                    merged_slices_run += ns;
                    CUDA_CHECK(cudaMemcpyAsync(d_mg_tok_ids, ids.data() + p, W * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                    forward_target_body(W, false, win_sparse, nullptr, p, win_last, false, true, rows_h, ns);
                    if (dump_fout) {
                        int soff = 0;
                        for (int s = 0; s < ns; ++s) {
                            emit_dump_logits(dump_fout, d_mg_normed + (size_t)soff * HC_DIM, rows_h[s],
                                             dump_f32, dump_f16, *dump_host, dump_cap);
                            soff += rows_h[s];
                        }
                    }
                    if (has_dflash && d_mg_taps != nullptr) {
                        int off = 0;
                        for (int s = 0; s < ns; ++s) {
                            int s_start = p + off;
                            if (s_start + rows_h[s] > df_win_start) {
                                int skip = std::max(0, df_win_start - s_start);
                                dflash2_commit_ctx(rows_h[s] - skip, nullptr, s_start + skip, stream, off + skip, d_mg_taps);
                            }
                            off += rows_h[s];
                        }
                    }
                    cur_pos = tmp;
                    save_prefix_checkpoint(tmp);
                    B = W;
                    continue;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            const bool tp2_lm_sample = is_last && tp2_mode && enable_sampling && sample_cfg.temp > 0.0f;
            forward_target_body(B, false, sparse, nullptr, p, is_last, false, false, nullptr, 0, tp2_lm_sample);
            if (dump_fout) emit_dump_logits(dump_fout, d_normed, B, dump_f32, dump_f16, *dump_host, dump_cap);
            if (hybrid_offload && B <= 8) CUDA_CHECK(cudaStreamSynchronize(stream));
            if (has_dflash && p + B > df_win_start) {
                int skip = std::max(0, df_win_start - p);
                dflash2_commit_ctx(B - skip, nullptr, p + skip, stream, skip);
            }
            cur_pos = p + B;
            save_prefix_checkpoint(cur_pos);
        }
        int64_t next_tok = 0;
        if (enable_sampling && sample_cfg.temp > 0.0f && rng != nullptr) {
            if (tp2_mode) CUDA_CHECK(cudaMemcpyAsync(h_tp2_err_pin, d_tp2_err, 2 * sizeof(unsigned long long),
                                                     cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tp2_check_err_host("prefill");
            next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), *rng);
        } else {
            if (tp2_mode) CUDA_CHECK(cudaMemcpyAsync(h_tp2_err_pin, d_tp2_err, 2 * sizeof(unsigned long long),
                                                     cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tp2_check_err_host("prefill");
        }
        if (hybrid_offload && N >= 128) {
            // Promote this prompt's hottest cold experts into VRAM BEFORE Token 1 decode!
            maybe_adapt_vram_cache(192, 0.60f, true, false);
        }
        if (debug_log)
            std::fprintf(stderr, "[merge] windows=%d slices=%d merge_slices=%d pf_chunk=%d\n",
                         merged_windows_run, merged_slices_run, merge_slices, pf_chunk);
        prefix_cache_resident_ids = ids;
        if (prefix_cache.enabled)
            std::fprintf(stderr, "PFCACHE rank=%d reused=%llu prefill=%d checkpoint=%llu slots=%d\n",
                         tp2_mode ? tp2_rank : -1,
                         (unsigned long long)prefix_cache_reused,
                         N - (int)prefix_cache_reused,
                         (unsigned long long)prefix_cache_prefilled, prefix_cache.allocated_slots);
        return next_tok;
    }

    void prefill_event_mark() {
        if (pf_event_timing) CUDA_CHECK(cudaEventRecord(ev_pf_start, stream));
    }
    void prefill_event_report(size_t n_tokens, double host_sec) {
        if (!pf_event_timing) return;
        CUDA_CHECK(cudaEventRecord(ev_pf_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_pf_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_pf_start, ev_pf_stop));
        fprintf(stderr, "PFEVENT tokens=%zu event_ms=%.3f host_ms=%.3f\n",
                n_tokens, (double)ms, host_sec * 1000.0);
        fflush(stderr);
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        pf_sec = 0.0;
        dec_sec = 1e-9;
        // max_new < 1 emits nothing (prompts validated upstream; defense here).
        if (max_new < 1 || prompt_ids.empty()) return {};
        prefill_event_mark();
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids, &rng);
        pf_sec = now_sec() - t0;
        prefill_event_report(prompt_ids.size(), pf_sec);

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        PoolGuard _pg(cpu_pool, hybrid_offload);
        int ns_steps = 0;
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
#if defined(SIGUSR1)
            if (!tp2_mode && q4_cancel_pending()) break;  // client disconnected mid-stream: free the GPU now
#endif
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            const bool sparse_step = (cur_pos + 1 > 2051);
            const bool sample_t1 = tp2_mode && use_sampling;
            cudaGraphExec_t g = sample_t1
                ? (sparse_step ? graph_t1_sparse_s : graph_t1_dense_s)
                : (sparse_step ? graph_t1_sparse : graph_t1_dense);
            if (ple_direct_mode || g == nullptr)
                forward_target_body(1, false, sparse_step, d_pos, 0, true, false, false, nullptr, 0, sample_t1);
            else
                CUDA_CHECK(cudaGraphLaunch(g, stream));
            if (use_sampling) {
                if (tp2_mode) CUDA_CHECK(cudaMemcpyAsync(h_tp2_err_pin, d_tp2_err, 2 * sizeof(unsigned long long),
                                                         cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tp2_check_err_host("decode");
                tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg), rng);
            } else {
                if (tp2_mode) CUDA_CHECK(cudaMemcpyAsync(h_tp2_err_pin, d_tp2_err, 2 * sizeof(unsigned long long),
                                                         cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tp2_check_err_host("decode");
            }
            ns_steps++;
            if (hybrid_offload && (ns_steps % 8 == 0)) {
                maybe_adapt_vram_cache(48, 0.92f, false, false);
            }
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit exactly n_acc (1..128) verified tokens (linear OR Wave 24D DFS tree commit_path!)
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, bool tree_commit = false) {
        const int8_t* cpath = (tree_commit && d_commit_path != nullptr) ? d_commit_path : nullptr;
        // Wave 7/24D: Overlap in-place tap gather + dflash2_commit_ctx on stream_aux behind all-30-layer GDN commit!
        bool par_df = (has_dflash && n_acc <= 64 && (n_acc <= 8 || df_fc.is_s8tc));
        if (par_df) {
            CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream_aux>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream_aux);
            CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
        }
        // Wave 5/12.5/24D: Fused all-30-layer exact 8-token chunked GDN commit (linear or DFS commit_path!)
        k_gdn_recurrence_commit_all30_iq<<<dim3(32, 16, 30), 128, 0, stream>>>(
            d_gdn_qkvz_save_ptrs, d_gdn_ba_save_ptrs, d_gdn_neg_A_ptrs, d_gdn_dt_bias_ptrs,
            d_gdn_state_ptrs, n_acc, cpath);
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, 30), 256, 0, stream>>>(d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc, cpath);
        k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc, nullptr, cpath);
        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc, cpath);
        if (cpath != nullptr && n_acc > 1) {
            if (kv_mode == 0) {
                k_qsa_kv_compact_commit_iq<0><<<dim3(NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs, pos_ptr, base_pos_imm, cpath, n_acc);
            } else if (kv_mode == 1) {
                k_qsa_kv_compact_commit_iq<1><<<dim3(NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs, pos_ptr, base_pos_imm, cpath, n_acc);
            } else {
                k_qsa_kv_compact_commit_iq<2><<<dim3(NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs, pos_ptr, base_pos_imm, cpath, n_acc);
            }
        }
        // Single all-10-layer launch for QSA Group-4 commit (on tree) + tail commit!
        k_qsa_idx_commit_tree_iq<<<NUM_QSA_LAYERS, 128, 0, stream>>>(
            d_idx_tail_ptrs, d_idx_raw_save_ptrs, d_idx_k_grp_ptrs, d_idx_k_sc_ptrs, d_idx_kn_ptrs,
            pos_ptr, base_pos_imm, n_acc, cpath);
        if (par_df) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        } else if (has_dflash) {
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm);
        }
    }

    // TP2 commit: local sharded GDN/QSA/PLE states, local stride-1 KV/scales,
    // local indexer tails/groups, and (rank1 owner only) tap gather + DFlash2
    // context commit exactly once per verify window. No inter-rank exchange.
    void tp2_commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, bool tree_commit = false) {
        if (!tp2_mode) {
            std::fprintf(stderr, "ERROR: tp2_commit_verify_state_body called without --tp2\n");
            std::exit(1);
        }
        if (n_acc < 1 || n_acc > max_verify_T) {
            std::fprintf(stderr, "ERROR: [TP2] invalid commit n_acc=%d (max_verify_T=%d)\n", n_acc, max_verify_T);
            std::exit(1);
        }
        const int8_t* cpath = (tree_commit && d_commit_path != nullptr) ? d_commit_path : nullptr;
        bool par_df = (has_dflash && n_acc <= 64 && (n_acc <= 8 || df_fc.is_s8tc));
        if (par_df) {
            CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream_aux>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream_aux);
            CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
        }
        k_tp2_gdn_recurrence_commit_all30_iq<<<dim3(16, 16, 30), 128, 0, stream>>>(
            d_gdn_qkvz_save_ptrs, d_gdn_ba_save_ptrs, d_gdn_neg_A_ptrs, d_gdn_dt_bias_ptrs,
            d_gdn_state_ptrs, n_acc, cpath);
        k_tp2_gdn_conv_commit_all30_iq<<<dim3(24, 30), 256, 0, stream>>>(
            d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc, cpath);
        k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
            nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc, nullptr, cpath);
        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc, cpath);
        if (cpath != nullptr && n_acc > 1) {
            if (kv_mode == 0) {
                k_tp2_qsa_kv_compact_commit_iq<0><<<NUM_QSA_LAYERS, 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs,
                    pos_ptr, base_pos_imm, cpath, n_acc);
            } else if (kv_mode == 1) {
                k_tp2_qsa_kv_compact_commit_iq<1><<<NUM_QSA_LAYERS, 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs,
                    pos_ptr, base_pos_imm, cpath, n_acc);
            } else {
                k_tp2_qsa_kv_compact_commit_iq<2><<<NUM_QSA_LAYERS, 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs,
                    pos_ptr, base_pos_imm, cpath, n_acc);
            }
        }
        k_qsa_idx_commit_tree_iq<<<NUM_QSA_LAYERS, 128, 0, stream>>>(
            d_idx_tail_ptrs, d_idx_raw_save_ptrs, d_idx_k_grp_ptrs, d_idx_k_sc_ptrs, d_idx_kn_ptrs,
            pos_ptr, base_pos_imm, n_acc, cpath);
        if (par_df) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        } else if (has_dflash) {
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream);
        }
    }

    // PP2 split commit: layers [0,20) live on GPU0, [20,40) on GPU1.
    // PLE previous/conv and QSA/GDN commit ranges are restricted to owner
    // rank; taps gather + DFlash2 context commit run only on GPU1.
    void commit_verify_stage_pp2(int n_acc, const int* pos_ptr, int base_pos_imm, bool tree_commit) {
        if (!pp2_stage_mode) {
            std::fprintf(stderr, "ERROR: commit_verify_stage_pp2 requires --pp2\n");
            std::exit(1);
        }
        const int8_t* cpath = (tree_commit && d_commit_path != nullptr) ? d_commit_path : nullptr;
        const int gdn_beg = (pp2_stage == 0) ? 0 : 15;
        const int qsa_beg = (pp2_stage == 0) ? 0 : 5;
        const int gdn_cnt = 15;
        const int qsa_cnt = 5;
        if (pp2_stage == 0) {
            k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state,
                n_acc, n_acc, nullptr, cpath);
            k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc, cpath);
        }
        k_gdn_recurrence_commit_all30_iq<<<dim3(32, 16, gdn_cnt), 128, 0, stream>>>(
            d_gdn_qkvz_save_ptrs + gdn_beg, d_gdn_ba_save_ptrs + gdn_beg,
            d_gdn_neg_A_ptrs + gdn_beg, d_gdn_dt_bias_ptrs + gdn_beg,
            d_gdn_state_ptrs + gdn_beg, n_acc, cpath);
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, gdn_cnt), 256, 0, stream>>>(
            d_gdn_conv_ptrs + gdn_beg, d_gdn_preconv_ptrs + gdn_beg, n_acc, cpath);
        if (cpath != nullptr && n_acc > 1) {
            if (kv_mode == 0) {
                k_qsa_kv_compact_commit_iq<0><<<dim3(qsa_cnt, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs + qsa_beg, d_v_cache_ptrs + qsa_beg,
                    d_k_scales_ptrs + qsa_beg, d_v_scales_ptrs + qsa_beg,
                    pos_ptr, base_pos_imm, cpath, n_acc);
            } else if (kv_mode == 1) {
                k_qsa_kv_compact_commit_iq<1><<<dim3(qsa_cnt, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs + qsa_beg, d_v_cache_ptrs + qsa_beg,
                    d_k_scales_ptrs + qsa_beg, d_v_scales_ptrs + qsa_beg,
                    pos_ptr, base_pos_imm, cpath, n_acc);
            } else {
                k_qsa_kv_compact_commit_iq<2><<<dim3(qsa_cnt, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs + qsa_beg, d_v_cache_ptrs + qsa_beg,
                    d_k_scales_ptrs + qsa_beg, d_v_scales_ptrs + qsa_beg,
                    pos_ptr, base_pos_imm, cpath, n_acc);
            }
        }
        k_qsa_idx_commit_tree_iq<<<qsa_cnt, 128, 0, stream>>>(
            d_idx_tail_ptrs + qsa_beg, d_idx_raw_save_ptrs + qsa_beg,
            d_idx_k_grp_ptrs + qsa_beg, d_idx_k_sc_ptrs + qsa_beg,
            d_idx_kn_ptrs + qsa_beg, pos_ptr, base_pos_imm, n_acc, cpath);
        if (pp2_stage == 1 && has_dflash) {
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream);
        }
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        pf_sec = 0.0;
        dec_sec = 1e-9;
        avg_accept = 1.0;
        // max_new < 1 emits nothing (prompts validated upstream; defense here).
        if (max_new < 1 || prompt_ids.empty()) return {};
        prefill_event_mark();
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids, &rng);
        pf_sec = now_sec() - t0;
        prefill_event_report(prompt_ids.size(), pf_sec);

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        // sm_75 dynamic high-ID shortlist for the DFlash2 drafter: add the
        // LM-head tile of every prompt/history token >= df_vocab_limit that
        // is not in the 98K shortlist / special tail (lossless draft).
        std::vector<int> df_extra_tiles;
        std::unordered_set<int> df_extra_tile_set;
        bool df_extra_dirty = true; // always publish length (including zero) at request start
        const bool df_extra_on = has_dflash && is_sm75 && df_vocab_limit > 0 &&
            df_vocab_limit < VOCAB_SIZE && d_df_extra_tiles != nullptr && d_df_num_extra != nullptr;
        auto add_df_extra = [&](int64_t tok) {
            if (!df_extra_on || sm75_no_extra_mode) return;
            if (tok < df_vocab_limit || tok >= VOCAB_SIZE) return;
            if (tok >= 248032 && tok < 248096) return;
            int tile = (int)(tok >> 4);
            if (df_extra_tiles.size() < 512 && df_extra_tile_set.insert(tile).second) {
                df_extra_tiles.push_back(tile);
                df_extra_dirty = true;
            }
        };
        auto flush_df_extra = [&]() {
            if (!df_extra_on || !df_extra_dirty) return;
            int n = (int)df_extra_tiles.size();
            if (n > 0) memcpy(h_df_extra_tiles, df_extra_tiles.data(), (size_t)n * sizeof(int));
            *h_df_num_extra = n;
            CUDA_CHECK(cudaMemcpyAsync(d_df_extra_tiles, h_df_extra_tiles, (size_t)n * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_num_extra, h_df_num_extra, sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            df_extra_dirty = false;
        };
        for (int64_t t : prompt_ids) add_df_extra(t);
        add_df_extra(anchor);
        flush_df_extra();
        if (sm75_debug_extra && df_extra_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int dev_n = -1;
            CUDA_CHECK(cudaMemcpy(&dev_n, d_df_num_extra, sizeof(int), cudaMemcpyDeviceToHost));
            fprintf(stderr, "DEBUG_EXTRA n_host=%d n_device=%d extra_on=%d\n",
                    (int)df_extra_tiles.size(), dev_n, (int)df_extra_on);
            fflush(stderr);
        }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
        std::unordered_map<uint64_t, PosRing> ngram4_pos;
        auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
            uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)c * 0x94D049BB133111EBULL;
            h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
            return h;
        };
        auto insert4 = [&](int idx) {
            if (idx < 3) return;
            auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
            ring.p[ring.n & 3] = idx;
            ring.n++;
        };
        if (use_prompt_lookup) {
            for (int i = 3; i < (int)hist.size() - 1; ++i) insert4(i);
        }

        double td0 = now_sec();
        PoolGuard _pg(cpu_pool, hybrid_offload);
        int steps = 0, total_acc = 0;
        int sm75_cur_T = (is_sm75 && sm75_verify_T <= 0) ? 4 : 8;
        double sm75_acc_ema = 0.0;
        int sm75_adapt_steps = 0;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int64_t draft_blk[128], verify_ids[128], emitted[128];
        const bool tree_active = (has_dflash && use_tree && df_conf_thresh <= 0.0f);
        const float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
        const bool tree_adapt = (tree_active && eff_sp > 0.0f);
        const bool leaf_bc = is_sm75 && (sm75_verify_T <= 0) && !sm75_teach_mode &&
                             (sm75_leaf_mode >= 1) && has_dflash &&
                             !use_prompt_lookup && !use_sampling && kv_mode == 1;
        if (tree_active && d_tree_temp != nullptr) {
            float eff_tt = use_sampling ? tree_temp_sample : tree_temp;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_temp, &eff_tt, sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        const char* trace = is_sm75 ? std::getenv("Q4SM_SM75_TRACE_VERIFY") : nullptr;
        const bool trace_verify = trace && !strcmp(trace, "1");
        auto verify_linear_sm75 = [&](int T) {
            // Match the serial attention regime for every row we consume.
            const bool sparse = cur_pos >= 2051;
            T = std::min(T, max_seq - cur_pos - 1);
            cudaGraphExec_t g = nullptr;
            if      (T == 2) g = sparse ? graph_t2_sparse : graph_t2_dense;
            else if (T == 4) g = sparse ? graph_t4_sparse : graph_t4_dense;
            else if (T == 6) g = sparse ? graph_t6_sparse : graph_t6_dense;
            else if (T == 8) g = sparse ? graph_t8_sparse : graph_t8_dense;
            if (sm75_eager_verify || g == nullptr)
                forward_target_body(T, true, sparse, d_pos, 0, true);
            else
                CUDA_CHECK(cudaGraphLaunch(g, stream));
            if (!sparse) T = std::min(T, 2051 - cur_pos);
            return std::min(T, max_new - (int)out.size());
        };

        while ((int)out.size() < max_new && cur_pos + (is_sm75 ? 1 : 8) < max_seq) {
#if defined(SIGUSR1)
            if (q4_cancel_pending()) break;  // client disconnected mid-stream: free the GPU now
#endif
            flush_df_extra();
            int T = 8;
            int teach_chosen_T = 0;
            bool leaf_tree_step = false;
            bool leaf_node_is_side[8] = {false,false,false,false,false,false,false,false};
            int leaf_side_selected_count = 0;
            bool got_lookup = false;
            SuffixHintIQ suf_hint{};
            suf_hint.match_len = 0;
            if (use_prompt_lookup && hist.size() >= 4) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
                if (it4 != ngram4_pos.end()) {
                    const auto& ring = it4->second;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 4) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                if (avail >= 4) {
                    bool do_linear_bypass = !tree_active
                                         || (suffix_ngram >= 4 && best_ctx >= suffix_ngram)
                                         || (pl_win >= 16 && best_ctx >= 6);
                    if (do_linear_bypass) {
                        int rem_new = max_new - (int)out.size();
                        // High-confidence verbatim block match (>=8 consecutive tokens matching source file) -> fast ramp!
                        if (best_ctx >= 8 && avail >= 32) pl_win = std::max(pl_win, std::min(32, max_verify_T));
                        int cap_win = std::min(pl_win, max_verify_T);
                        if      (cap_win >= 128 && avail >= 64 && rem_new >= 64 && cur_pos + 128 < max_seq) T = 128;
                        else if (cap_win >= 64  && avail >= 32 && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                        else if (cap_win >= 32  && avail >= 16 && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                        else if (cap_win >= 16  && avail >= 8  && rem_new >= 8  && cur_pos + 16  < max_seq) T = 16;
                        else T = 8;
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : hist[mpos + avail];
                        }
                        got_lookup = true;
                    } else if (best_ctx >= 6) {
                        // Wave 24D: Graft 6..11-gram suffix match directly into Lattice-DDTree (cures 2K window blindness!)
                        suf_hint.match_len = best_ctx;
                        for (int k = 0; k < 7; ++k) {
                            suf_hint.tok[k] = (k + 1 <= avail) ? hist[mpos + 1 + k] : hist[mpos + avail];
                        }
                    }
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (cur_pos + T > 2051);
            if (got_lookup) {
                if (adapt_dma_pending) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                    adapt_dma_pending = false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                if (is_sm75) {
                    T = verify_linear_sm75(T);
                } else {
                    cudaGraphExec_t g = nullptr;
                    if      (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                    else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                    else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                    else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                    else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                    if (ple_direct_mode || g == nullptr)
                        forward_target_body(T, true, sparse, d_pos, 0, true);
                    else
                        CUDA_CHECK(cudaGraphLaunch(g, stream));
                }
            } else if (has_dflash) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anchor, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
                if (is_sm75) {
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    if (sm75_verify_T > 0) T = sm75_verify_T;
                    else T = sm75_cur_T;
                    sm75_leaf_sel_now = leaf_bc;
                    {
                        dflash2_draft_body(d_df_ctx_len, 0);
                        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                    }
                    sm75_leaf_sel_now = false;
                    if (leaf_bc) {
                        CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, 22 * sizeof(int),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        int Tsel = h_df_verify_len_pin[0];
                        if (!(Tsel == 2 || Tsel == 4 || Tsel == 6 || Tsel == 8)) Tsel = 8;
                        std::memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
                        int chosenT = 8;
                        TreeSpecIQ tree_h{};
                        int64_t tree_tokens[8] = {0,0,0,0,0,0,0,0};
                        bool has_side = false;
                        bool node_is_side[8] = {false,false,false,false,false,false,false,false};
                        leaf_build_tree(h_df_verify_len_pin, h_df_block_pin, sm75_leaf_mode,
                                        chosenT, tree_h, tree_tokens, has_side, node_is_side);
                        bool safe_bounds = (cur_pos + 8 <= 2051) &&
                                           (max_new - (int)out.size() >= 8) &&
                                           (cur_pos + 8 < max_seq);
                        bool can_tree = has_side && (chosenT == 4 || chosenT == 6 || chosenT == 8) && safe_bounds;
                        bool can_linear_chosen = (!has_side) && safe_bounds &&
                                                  (chosenT == 2 || chosenT == 4 || chosenT == 6 || chosenT == 8);
                        int step_T = Tsel;
                        if (can_tree) {
                            T = chosenT;
                            step_T = chosenT;
                            for (int k = 0; k < T; ++k) {
                                draft_blk[k] = tree_tokens[k];
                                leaf_node_is_side[k] = node_is_side[k];
                                if (node_is_side[k]) leaf_side_selected_count++;
                            }
                            std::memcpy(h_tree_pin, &tree_h, sizeof(TreeSpecIQ));
                            CUDA_CHECK(cudaMemcpyAsync(d_tree_spec, h_tree_pin, sizeof(TreeSpecIQ),
                                                       cudaMemcpyHostToDevice, stream));
                            std::memcpy(h_df_block_pin, tree_tokens, (size_t)T * sizeof(int64_t));
                            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_df_block_pin, (size_t)T * sizeof(int64_t),
                                                       cudaMemcpyHostToDevice, stream));
                            cudaGraphExec_t gt = (T == 4) ? graph_t4_tree_dense :
                                                 (T == 6) ? graph_t6_tree_dense : graph_t8_tree_dense;
                            {
                                if (sm75_eager_verify || gt == nullptr)
                                    forward_target_body(T, true, false, d_pos, 0, true, true);
                                else
                                    CUDA_CHECK(cudaGraphLaunch(gt, stream));
                            }
                            leaf_tree_step = true;
                        } else if (can_linear_chosen) {
                            T = chosenT;
                            step_T = chosenT;
                            {
                                T = verify_linear_sm75(T);
                            }
                        } else {
                            T = Tsel;
                            {
                                T = verify_linear_sm75(T);
                            }
                        }
                        sm75_leaf_steps++;
                        sm75_conf_T_counts[step_T]++;
                    } else if (sm75_teach_mode && sm75_verify_T <= 0) {
                        CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, 22 * sizeof(int),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        teach_chosen_T = h_df_verify_len_pin[0];
                        T = 2; // TEACH: force T=2 verify width
                        {
                            T = verify_linear_sm75(T);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        T = 1; // TEACH: cap eligible/commit to one input row
                    } else if (sm75_conf_T_mode && sm75_verify_T <= 0) {
                        CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        int Tsel = h_df_verify_len_pin[0];
                        if (Tsel == 2 || Tsel == 4 || Tsel == 6 || Tsel == 8) {
                            T = Tsel;
                            sm75_conf_T_counts[Tsel]++;
                        }
                        {
                            T = verify_linear_sm75(T);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    } else {
                        {
                            T = verify_linear_sm75(T);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    }
                } else if (df_conf_thresh > 0.0f) {
                    if (ple_direct_mode || graph_df_draft == nullptr)
                        dflash2_draft_body(d_df_ctx_len, 0);
                    else
                        CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gd = nullptr;
                    if      (T == 2) gd = sp_df ? graph_t2_sparse : graph_t2_dense;
                    else if (T == 3) gd = sp_df ? graph_t3_sparse : graph_t3_dense;
                    else if (T == 4) gd = sp_df ? graph_t4_sparse : graph_t4_dense;
                    else if (T == 5) gd = sp_df ? graph_t5_sparse : graph_t5_dense;
                    else if (T == 6) gd = sp_df ? graph_t6_sparse : graph_t6_dense;
                    else           { T = 8; gd = sp_df ? graph_t8_sparse : graph_t8_dense; }
                    if (ple_direct_mode || gd == nullptr)
                        forward_target_body(T, true, sp_df, d_pos, 0, true);
                    else
                        CUDA_CHECK(cudaGraphLaunch(gd, stream));
                } else if (tree_adapt) {
                    if (d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    if (ple_direct_mode || graph_df_draft == nullptr)
                        dflash2_draft_body(d_df_ctx_len, 0);
                    else
                        CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gt = nullptr;
                    if      (T == 4) gt = sp_df ? graph_t4_tree_sparse : graph_t4_tree_dense;
                    else if (T == 6) gt = sp_df ? graph_t6_tree_sparse : graph_t6_tree_dense;
                    else           { T = 8; gt = sp_df ? graph_t8_tree_sparse : graph_t8_tree_dense; }
                    if (ple_direct_mode || gt == nullptr)
                        forward_target_body(T, true, sp_df, d_pos, 0, true, true);
                    else
                        CUDA_CHECK(cudaGraphLaunch(gt, stream));
                } else {
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = 8;
                    if (tree_active && d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    cudaGraphExec_t mega = sparse ? graph_df_verify_sparse : graph_df_verify_dense;
                    if (ple_direct_mode || mega == nullptr)
                        dflash2_mega_verify_body(sparse, tree_active);
                    else
                        CUDA_CHECK(cudaGraphLaunch(mega, stream));
                    if (!tree_active) {
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    }
                }
            } else {
                break;
            }
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (sm75_teach_mode && sm75_verify_T <= 0 && !got_lookup) {
                float pv[7], pav[7];
                for (int s = 0; s < 7; ++s) {
                    unsigned int ub = (unsigned int)h_df_verify_len_pin[1 + s];
                    std::memcpy(&pv[s], &ub, sizeof(float));
                    unsigned int uba = (unsigned int)h_df_verify_len_pin[15 + s];
                    std::memcpy(&pav[s], &uba, sizeof(float));
                }
                printf("TEACH {\"pos\":%d,\"T\":%d,\"draft\":[%lld,%lld,%lld,%lld,%lld,%lld,%lld],\"p\":[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g],\"alt\":[%d,%d,%d,%d,%d,%d,%d],\"palt\":[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]}\n",
                       cur_pos, teach_chosen_T,
                       (long long)draft_blk[1], (long long)draft_blk[2], (long long)draft_blk[3],
                       (long long)draft_blk[4], (long long)draft_blk[5], (long long)draft_blk[6],
                       (long long)draft_blk[7],
                       pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], pv[6],
                       h_df_verify_len_pin[8], h_df_verify_len_pin[9], h_df_verify_len_pin[10],
                       h_df_verify_len_pin[11], h_df_verify_len_pin[12], h_df_verify_len_pin[13],
                       h_df_verify_len_pin[14],
                       pav[0], pav[1], pav[2], pav[3], pav[4], pav[5], pav[6]);
                fflush(stdout);
            }

            if (!got_lookup && tree_active) {
                memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
            }
            const bool is_tree_step = leaf_tree_step || (!got_lookup && tree_active && h_tree_pin->is_linear == 0);
            int8_t h_cpath[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            int n_acc = 0;

            if (is_tree_step) {
                // Exact lossless tree verification (100.000% 0-diff vs nospec for temp=0 AND temp>0 same seed!)
                int cur = 0;
                while (n_acc < T) {
                    h_cpath[n_acc] = (int8_t)cur;
                    int64_t pred = 0;
                    if (use_sampling) {
                        auto dist = q4_sample::build_sample_dist(
                            h_topk_v_pin + cur * q4_sample::SAMPLE_TOPK,
                            h_topk_i_pin + cur * q4_sample::SAMPLE_TOPK,
                            sample_cfg
                        );
                        pred = q4_sample::sample_from_dist(dist, rng);
                    } else {
                        pred = verify_ids[cur];
                    }
                    emitted[n_acc++] = pred;
                    if (is_sm75 && is_stop(pred)) break;
                    int next_c = -1;
                    for (int c = cur + 1; c < T; ++c) {
                        if ((int)h_tree_pin->parent[c] == cur && draft_blk[c] == pred) {
                            next_c = c;
                            break;
                        }
                    }
                    if (next_c < 0) break;
                    cur = next_c;
                }
                if (leaf_tree_step) {
                    sm75_leaf_tree_steps++;
                    sm75_leaf_side_selected += (uint64_t)leaf_side_selected_count;
                    bool side_acc = false;
                    int side_nodes_acc = 0;
                    for (int k = 1; k < n_acc; ++k) {
                        int node = (int)h_cpath[k];
                        if (node >= 0 && node < 8 && leaf_node_is_side[node]) {
                            side_acc = true;
                            side_nodes_acc++;
                        }
                    }
                    if (side_acc) sm75_leaf_side_accepted_steps++;
                    sm75_leaf_side_accepted_nodes += (uint64_t)side_nodes_acc;
                }
            } else {
                // Linear verification (exact 1-RNG-call-per-token sampling for 100.000% 0-diff parity!)
                n_acc = 1;
                if (use_sampling) {
                    for (int k = 0; k < T; ++k) {
                        auto dist = q4_sample::build_sample_dist(
                            h_topk_v_pin + k * q4_sample::SAMPLE_TOPK,
                            h_topk_i_pin + k * q4_sample::SAMPLE_TOPK,
                            sample_cfg
                        );
                        int64_t pred = q4_sample::sample_from_dist(dist, rng);
                        emitted[k] = pred;
                        if (is_sm75 && is_stop(pred)) break;
                        if (k + 1 < T && pred == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                } else {
                    for (int k = 0; k < T; ++k) {
                        emitted[k] = verify_ids[k];
                        if (is_sm75 && is_stop(emitted[k])) break;
                        if (k + 1 < T && verify_ids[k] == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                }
            }
            if (got_lookup) {
                if (n_acc == T)          pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T)  pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 8;
            }
            if (trace_verify) {
                printf("SM75_VERIFY source=%s pos=%d eligible=%d commit=%d stop=%d\n",
                       got_lookup ? "suffix" : "draft", cur_pos, T, n_acc, is_stop(emitted[n_acc - 1]));
            }
            if (is_tree_step) {
                CUDA_CHECK(cudaMemcpyAsync(d_commit_path, h_cpath, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
                if (!sm75_eager_verify && graph_commit_tree[n_acc - 1] != nullptr) {
                    CUDA_CHECK(cudaGraphLaunch(graph_commit_tree[n_acc - 1], stream));
                } else {
                    commit_verify_state_body(n_acc, d_pos, 0, true);
                }
            } else if (n_acc <= 8 && !sm75_eager_verify && graph_commit[n_acc - 1] != nullptr) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else {
                commit_verify_state_body(n_acc, d_pos, 0, is_tree_step);
            }
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            if (is_sm75 && sm75_verify_T <= 0 && !got_lookup && !sm75_conf_T_mode && !leaf_bc) {
                // Adaptive linear verify width {4,6,8}: lower T cuts MoE
                // working-set traffic; full-accept steps widen the window.
                if (n_acc >= sm75_cur_T && sm75_cur_T < 8) {
                    sm75_acc_ema = (sm75_adapt_steps == 0) ? (double)n_acc
                                                          : (0.75 * sm75_acc_ema + 0.25 * n_acc);
                    sm75_cur_T = (sm75_cur_T == 4) ? 6 : 8;
                } else {
                    sm75_acc_ema = (sm75_adapt_steps == 0) ? (double)n_acc
                                                          : (0.75 * sm75_acc_ema + 0.25 * n_acc);
                    if (sm75_cur_T == 8) {
                        if      (sm75_acc_ema < 2.45) sm75_cur_T = 4;
                        else if (sm75_acc_ema < 3.15) sm75_cur_T = 6;
                    } else if (sm75_cur_T == 6) {
                        if      (sm75_acc_ema >= 3.0) sm75_cur_T = 8;
                        else if (sm75_acc_ema < 2.45) sm75_cur_T = 4;
                    } else {
                        if (sm75_acc_ema >= 2.70) sm75_cur_T = 6;
                    }
                }
                sm75_adapt_steps++;
            }
            if (hybrid_offload && ((steps <= 12 && (steps & 1) == 0) || (steps > 12 && (steps % 4 == 0)))) {
                maybe_adapt_vram_cache((steps <= 12) ? 128 : 64, (steps <= 12) ? 0.90f : 0.92f, false, true);
            }

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = emitted[k];
                out.push_back(tok);
                hist.push_back(tok);
                add_df_extra(tok);
                if (use_prompt_lookup && hist.size() >= 5) insert4((int)hist.size() - 2);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
            anchor = emitted[n_acc - 1];
        }
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    matmul_iq(w_out_hc_down, norm_src, nullptr, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);

    if (enable_sampling) {
        using namespace q4_sample;
        for (int b0 = 0; b0 < lm_B; b0 += 16) {
            int cb = std::min(16, lm_B - b0);
            matmul_iq(w_lm_head, d_mixed + (size_t)b0 * HIDDEN_SIZE, d_q8_2048 + (size_t)b0 * 64,
                      d_sample_logits, cb, true, false, true);
            size_t part_off = (size_t)b0 * SAMPLE_TOPK_PARTS * SAMPLE_TOPK;
            k_logits_topk64_stage1<<<dim3(SAMPLE_TOPK_PARTS, cb), 256, 0, stream>>>(
                d_sample_logits, d_topk_part_v + part_off, d_topk_part_i + part_off
            );
        }
        k_logits_topk64_stage2<<<lm_B, 256, 0, stream>>>(
            d_topk_part_v, d_topk_part_i, d_topk_v, d_topk_i, d_out_ids
        );
        return;
    }

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    // I4: VOCAB_SIZE = 248320 = 485 * 4 * 8: 485 blocks × 4 warps × 8 tiles/warp
    // = 15520 tiles = VOCAB_SIZE/16 exactly (no underfilled last wave).
    constexpr int lm_parts = 485;
    if (w_lm_head.is_s8tc) {
        auto launch_lm_p = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            int gy = (lm_B + BT * 8 - 1) / (BT * 8);
            #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
            #undef CALL_LMP
        };
        if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
        else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
        else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
        else                 launch_lm_p(std::integral_constant<int, 8>{});
    } else if (lm_B == 1) {
        if (is_sm75 && w_lm_head.gtype == GGML_TYPE_Q4_0) {
            k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1);
        } else switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        if (is_sm75 && w_lm_head.gtype == GGML_TYPE_Q4_0) {
            k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B);
        } else switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

__global__ void __launch_bounds__(256) k_f32_to_f16_vec_iq(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// Dump one slice's final-normed rows as FP16 logits. Defined here (after
// k_out_hc_silu_256/k_f32_to_f16_vec_iq) because prefill() sits earlier in
// the file; called from prefill() so dumps run through the production
// path including merged windows (rows live in d_mg_normed at slice
// offsets there). Processes at most cap_rows at a time on the shared
// hc/lm_head scratch (sized for pf_chunk rows).
void Qwen4IQEngine::emit_dump_logits(FILE* fout, const __nv_bfloat16* normed_rows, int rows,
                                     float* d_f32, __half* d_f16, std::vector<uint16_t>& host, int cap_rows) {
    if (cap_rows <= 0) cap_rows = rows;
    for (int off = 0; off < rows; off += cap_rows) {
        const int cur = std::min(cap_rows, rows - off);
        const __nv_bfloat16* src = normed_rows + (size_t)off * HC_DIM;
        matmul_iq(w_out_hc_down, src, nullptr, d_hc_down_inj_f32, cur, true, false, true);
        k_out_hc_silu_256<<<cur, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
        matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, cur, false, false, true);
        k_hc_mix_finalize_q8<<<cur, 256, 0, stream>>>(src, d_hc_up, d_mixed, d_q8_2048);
        matmul_iq(w_lm_head, d_mixed, d_q8_2048, d_f32, cur, true, false, true);
        const size_t tot = (size_t)cur * VOCAB_SIZE;
        k_f32_to_f16_vec_iq<<<(tot + 255) / 256, 256, 0, stream>>>(d_f32, d_f16, tot);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), d_f16, tot * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (std::fwrite(host.data(), sizeof(uint16_t), tot, fout) != tot) {
            std::fprintf(stderr, "ERROR: short write to logits dump (%zu values requested)\n", tot);
            std::exit(1);
        }
    }
}

void Qwen4IQEngine::dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path) {
    PoolGuard _pg(cpu_pool, hybrid_offload);
    const int CHUNK = is_sm75 ? pf_chunk : 8;
    uint32_t total_toks = 0;
    for (const auto& pr : prompts) total_toks += (uint32_t)pr.size();
    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "Cannot open %s for writing\n", out_path.c_str()); std::exit(1); }
    uint32_t hdr[4] = {0x474C3451u, total_toks, (uint32_t)VOCAB_SIZE, 16u}; // "Q4LG", N, V, FP16
    if (std::fwrite(hdr, sizeof(uint32_t), 4, fout) != 4) {
        std::fprintf(stderr, "ERROR: short write to logits dump header\n");
        std::exit(1);
    }

    float* d_logits_f32 = nullptr;
    __half* d_logits_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits_f32, (size_t)CHUNK * VOCAB_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)CHUNK * VOCAB_SIZE * sizeof(__half)));
    std::vector<uint16_t> h_f16((size_t)CHUNK * VOCAB_SIZE);

    // Dumps go through the real prefill() path (merged windows included)
    // instead of a private forward loop, so dumped logits always describe
    // the production path (Q4SM-41 F2).
    double t0 = now_sec();
    for (const auto& pr : prompts) {
        prefill(pr, nullptr, fout, d_logits_f32, d_logits_f16, &h_f16, CHUNK);
    }
    if (std::fclose(fout) != 0) {
        std::fprintf(stderr, "ERROR: failed to flush/close logits dump %s\n", out_path.c_str());
        std::exit(1);
    }
    CUDA_CHECK(cudaFree(d_logits_f32));
    CUDA_CHECK(cudaFree(d_logits_f16));
    printf("[KLD] Dumped %u x %d FP16 logits to %s in %.2fs\n", total_toks, VOCAB_SIZE, out_path.c_str(), now_sec() - t0);
    fflush(stdout);
}

// ============================================================================
// PP2 prototype driver: sequential 20+20 schedule over two Qwen4IQEngine ranks.
// Stage0 (GPU0) owns layers [0,20), PLE and embedding and never runs LM head.
// Stage1 (GPU1) owns layers [20,40), repeats input norm, runs output HC/LM head.
// The only inter-stage state is BF16 d_hyper (B*16384 bytes). With direct NVLink
// P2P enabled (Q4SM_PP2_P2P=1 default when cudaDeviceCanAccessPeer and
// cudaDeviceEnablePeerAccess succeed) it is copied with cudaMemcpyPeerAsync on
// the stage1 stream with cross-device events; split DFlash2 verify/commit also
// peer-copy their stage0->stage1 control buffers. Otherwise (Q4SM_PP2_P2P=0 or
// peer access unavailable) it falls back to the host-staging path: D2H stream
// sync into one cudaHostAllocPortable buffer followed by H2D; the H2D event is
// synchronized before the pinned buffer is reused.
// ============================================================================
struct PP2Runner {
    Qwen4IQEngine* stages[2] = {nullptr, nullptr};
    void* h_hyper = nullptr;
    size_t h_hyper_bytes = 0;
    int64_t* h_tokens_pin = nullptr;
    TreeSpecIQ* h_tree_pin = nullptr;
    cudaEvent_t ev_h2d = nullptr;
    bool h2d_pending = false;
    int pf_chunk = 0;
    int transfer_max_rows = 0; // max(pf_chunk, stage max_verify_T): verify transfers may exceed the prefill chunk
    int max_seq = 0;
    bool overlap = false;
    bool dflash_mode = false;
    // Direct NVLink P2P transport (auto fallback to host staging).
    bool p2p_enabled = false;
    cudaEvent_t ev_p2p_src = nullptr; // stage0 source ready (recorded on device 0)
    cudaEvent_t ev_p2p_dst = nullptr; // stage1 destination consumed (recorded on device 1)
    cudaEvent_t ev_ctl_src = nullptr; // stage0 control buffer ready (recorded on device 0)
    uint64_t spec_steps = 0;
    uint64_t spec_acc = 0;
    // EXP-011 diagnostic window timing (OFF by default; env Q4SM_SM75_WINDOW_TIMING=1)
    bool window_timing = false;
    uint64_t wt_req = 0;
    cudaEvent_t wt_ev0a = nullptr, wt_ev0b = nullptr;
    cudaEvent_t wt_ev1a = nullptr, wt_ev1b = nullptr;
    // EXP-009 prefill overlap diagnostic timeline (OFF by default; env Q4SM_PP2_OVERLAP_TRACE=1)
    bool overlap_trace = false;
    static constexpr int OT_CAP = 256;
    std::vector<cudaEvent_t> ot_ev0a, ot_ev0b, ot_ev1a, ot_ev1b;
    struct WtRec {
        uint64_t req = 0, step = 0;
        int pos = 0, T_prop = 0, T_choice = 0, T_exec = 0, T_use = 0, rem_new = 0;
        int tree = 0, stop = 0, clip = 0, n_acc = 0, emitted = 0;
        int cur_pos_after = 0, sparse = 0;
        int64_t draft[8] = {0,0,0,0,0,0,0,0};
        double anchor_t_ms = 0.0, win_ms = 0.0, pre_ms = 0.0, draft_ms = 0.0;
        double prep_ms = 0.0, v0_host_ms = 0.0, wait_h2d_ms = 0.0;
        double v0_d2h_sync_ms = 0.0, h2d_host_ms = 0.0, v1_wait_ms = 0.0;
        double select_ms = 0.0, commit0_host_ms = 0.0, commit1_host_ms = 0.0;
        double c0_to_c1_host_ms = 0.0, commit0_gpu_ms = 0.0, commit1_gpu_ms = 0.0;
    };
    WtRec pending_wt;
    bool pending_wt_valid = false;

    PP2Runner(Qwen4IQEngine* s0, Qwen4IQEngine* s1, bool overlap_ = false, bool dflash_mode_ = false)
        : overlap(overlap_), dflash_mode(dflash_mode_) {
        stages[0] = s0;
        stages[1] = s1;
    }
    ~PP2Runner() {
        if (ev_h2d) {
            if (stages[1]) (void)cudaSetDevice(stages[1]->cuda_device);
            (void)cudaEventDestroy(ev_h2d);
        }
        if (wt_ev0a || wt_ev0b) {
            if (stages[0]) (void)cudaSetDevice(stages[0]->cuda_device);
            if (wt_ev0a) (void)cudaEventDestroy(wt_ev0a);
            if (wt_ev0b) (void)cudaEventDestroy(wt_ev0b);
        }
        if (wt_ev1a || wt_ev1b) {
            if (stages[1]) (void)cudaSetDevice(stages[1]->cuda_device);
            if (wt_ev1a) (void)cudaEventDestroy(wt_ev1a);
            if (wt_ev1b) (void)cudaEventDestroy(wt_ev1b);
        }
        if (!ot_ev0a.empty()) {
            if (stages[0]) (void)cudaSetDevice(stages[0]->cuda_device);
            for (size_t i = 0; i < ot_ev0a.size(); ++i) {
                if (ot_ev0a[i]) (void)cudaEventDestroy(ot_ev0a[i]);
                if (ot_ev0b[i]) (void)cudaEventDestroy(ot_ev0b[i]);
            }
        }
        if (!ot_ev1a.empty()) {
            if (stages[1]) (void)cudaSetDevice(stages[1]->cuda_device);
            for (size_t i = 0; i < ot_ev1a.size(); ++i) {
                if (ot_ev1a[i]) (void)cudaEventDestroy(ot_ev1a[i]);
                if (ot_ev1b[i]) (void)cudaEventDestroy(ot_ev1b[i]);
            }
        }
        if (ev_p2p_src || ev_ctl_src) {
            if (stages[0]) (void)cudaSetDevice(stages[0]->cuda_device);
            if (ev_p2p_src) (void)cudaEventDestroy(ev_p2p_src);
            if (ev_ctl_src) (void)cudaEventDestroy(ev_ctl_src);
        }
        if (ev_p2p_dst) {
            if (stages[1]) (void)cudaSetDevice(stages[1]->cuda_device);
            (void)cudaEventDestroy(ev_p2p_dst);
        }
        if (h_hyper) (void)cudaFreeHost(h_hyper);
        if (h_tokens_pin) (void)cudaFreeHost(h_tokens_pin);
        if (h_tree_pin) (void)cudaFreeHost(h_tree_pin);
    }

    void init() {
        Qwen4IQEngine* s0 = stages[0];
        Qwen4IQEngine* s1 = stages[1];
        if (s0 == nullptr || s1 == nullptr || !s0->pp2_stage_mode || !s1->pp2_stage_mode ||
            s0->pp2_stage != 0 || s1->pp2_stage != 1 ||
            s0->pp2_layer_begin != 0 || s0->pp2_layer_end != Qwen4IQEngine::PP2_SPLIT_LAYER ||
            s1->pp2_layer_begin != Qwen4IQEngine::PP2_SPLIT_LAYER || s1->pp2_layer_end != NUM_LAYERS) {
            std::fprintf(stderr, "ERROR: [PP2] invalid stage engines/ranges\n");
            std::exit(1);
        }
        if (s0->cuda_device != 0 || s1->cuda_device != 1) {
            std::fprintf(stderr, "ERROR: [PP2] expected stage0 on device 0 and stage1 on device 1\n");
            std::exit(1);
        }
        if (s0->max_seq != s1->max_seq || s0->pf_chunk != s1->pf_chunk ||
            s0->kv_mode != 1 || s1->kv_mode != 1 || s0->enable_sampling || s1->enable_sampling ||
            s0->merge_slices != 0 || s1->merge_slices != 0) {
            std::fprintf(stderr, "ERROR: [PP2] mismatched/unsupported stage configuration\n");
            std::exit(1);
        }
        pf_chunk = s0->pf_chunk;
        max_seq = s0->max_seq;
        if (pf_chunk < 1 || pf_chunk > 64 || max_seq != 65536) {
            std::fprintf(stderr, "ERROR: [PP2] expected pf_chunk<=64 and max_seq=65536 (got %d/%d)\n",
                         pf_chunk, max_seq);
            std::exit(1);
        }
        if (s0->ple_direct_mode != s1->ple_direct_mode) {
            std::fprintf(stderr, "ERROR: [PP2] stage0/stage1 PLE direct-I/O mode mismatch\n");
            std::exit(1);
        }
        const bool direct_io = s0->ple_direct_mode;
        if (!direct_io && (!s0->graphs_captured || !s1->graphs_captured ||
            s0->graph_t1_dense == nullptr || s0->graph_t1_sparse == nullptr ||
            s1->graph_t1_dense == nullptr || s1->graph_t1_sparse == nullptr)) {
            std::fprintf(stderr, "ERROR: [PP2] stage T1 dense/sparse graphs are not captured\n");
            std::exit(1);
        }
        if (dflash_mode) {
            if (!s1->has_dflash || !s0->pp2_verify_only || s0->has_dflash || s1->pp2_verify_only) {
                std::fprintf(stderr, "ERROR: [PP2] dflash mode requires drafter on stage1 only "
                                     "and verify-only stage0 (s0.has_df=%d s0.verify=%d s1.has_df=%d s1.verify=%d)\n",
                             (int)s0->has_dflash, (int)s0->pp2_verify_only,
                             (int)s1->has_dflash, (int)s1->pp2_verify_only);
                std::exit(1);
            }
            if (!s0->d_tree_spec || !s0->d_commit_path || !s1->d_tree_spec || !s1->d_commit_path) {
                std::fprintf(stderr, "ERROR: [PP2] dflash mode missing tree/commit buffers\n");
                std::exit(1);
            }
            if (!s0->d_embed || !s1->d_embed) {
                std::fprintf(stderr, "ERROR: [PP2] dflash mode requires local embedding mapping on both stages "
                                     "(s0.embed=%p s1.embed=%p)\n",
                             (const void*)s0->d_embed, (const void*)s1->d_embed);
                std::exit(1);
            }
            if (s1->sm75_teach_mode || s0->sm75_teach_mode) {
                std::fprintf(stderr, "ERROR: [PP2] dflash mode does not support Q4SM_SM75_TEACH\n");
                std::exit(1);
            }
            if (s0->use_tree || s1->use_tree || s0->df_conf_thresh > 0.0f || s1->df_conf_thresh > 0.0f) {
                std::fprintf(stderr, "ERROR: [PP2] dflash mode supports linear/leaf sm75 verify only "
                                     "(use_tree=%d/%d df_conf=%.3f/%.3f)\n",
                             (int)s0->use_tree, (int)s1->use_tree,
                             s0->df_conf_thresh, s1->df_conf_thresh);
                std::exit(1);
            }
            if (s0->sm75_verify_T != s1->sm75_verify_T ||
                s0->sm75_conf_T_mode != s1->sm75_conf_T_mode ||
                s0->sm75_leaf_mode != s1->sm75_leaf_mode ||
                s0->sm75_eager_verify != s1->sm75_eager_verify ||
                s0->sm75_no_extra_mode != s1->sm75_no_extra_mode ||
                s0->df_vocab_limit != s1->df_vocab_limit) {
                std::fprintf(stderr, "ERROR: [PP2] stage0/stage1 verify policy mismatch "
                                     "(T=%d/%d confT=%d/%d leaf=%d/%d eager=%d/%d noextra=%d/%d dfvocab=%d/%d)\n",
                             s0->sm75_verify_T, s1->sm75_verify_T,
                             (int)s0->sm75_conf_T_mode, (int)s1->sm75_conf_T_mode,
                             s0->sm75_leaf_mode, s1->sm75_leaf_mode,
                             (int)s0->sm75_eager_verify, (int)s1->sm75_eager_verify,
                             (int)s0->sm75_no_extra_mode, (int)s1->sm75_no_extra_mode,
                             s0->df_vocab_limit, s1->df_vocab_limit);
                std::exit(1);
            }
            if (!s0->sm75_eager_verify && !direct_io) {
                if (s0->graph_t2_dense == nullptr || s1->graph_t2_dense == nullptr ||
                    s0->graph_t4_dense == nullptr || s1->graph_t4_dense == nullptr ||
                    s0->graph_t6_dense == nullptr || s1->graph_t6_dense == nullptr ||
                    s0->graph_t8_dense == nullptr || s1->graph_t8_dense == nullptr ||
                    s0->graph_t4_sparse == nullptr || s1->graph_t4_sparse == nullptr ||
                    s0->graph_t8_sparse == nullptr || s1->graph_t8_sparse == nullptr) {
                    std::fprintf(stderr, "ERROR: [PP2] dflash mode linear verify graphs are not captured\n");
                    std::exit(1);
                }
                if (s0->sm75_leaf_mode >= 1 &&
                    (s0->graph_t4_tree_dense == nullptr || s1->graph_t4_tree_dense == nullptr ||
                     s0->graph_t6_tree_dense == nullptr || s1->graph_t6_tree_dense == nullptr ||
                     s0->graph_t8_tree_dense == nullptr || s1->graph_t8_tree_dense == nullptr)) {
                    std::fprintf(stderr, "ERROR: [PP2] dflash mode leaf tree verify graphs are not captured\n");
                    std::exit(1);
                }
            }
            std::printf("[PP2] dflash split: stage0 verify_only=1 has_drafter=0 local_embed=1; "
                        "stage1 verify_only=0 has_drafter=1 local_embed=1 df_lm_q4=%d "
                        "verify_T=%d leaf_mode=%d conf_T=%d eager=%d graphs=%d\n",
                        (int)(s1->d_df_lm_q4 != nullptr), s1->sm75_verify_T, s1->sm75_leaf_mode,
                        (int)s1->sm75_conf_T_mode, (int)s1->sm75_eager_verify, (int)!s1->sm75_eager_verify);
        } else if (s0->pp2_verify_only || s1->pp2_verify_only || s0->has_dflash || s1->has_dflash) {
            std::fprintf(stderr, "ERROR: [PP2] inconsistent nospec engines "
                                 "(s0.verify=%d s0.has_df=%d s1.verify=%d s1.has_df=%d)\n",
                         (int)s0->pp2_verify_only, (int)s0->has_dflash,
                         (int)s1->pp2_verify_only, (int)s1->has_dflash);
            std::exit(1);
        }
        transfer_max_rows = std::max(pf_chunk,
            std::max(stages[0]->max_verify_T, stages[1]->max_verify_T));
        h_hyper_bytes = (size_t)transfer_max_rows * HC_DIM * sizeof(__nv_bfloat16); // B x 16384 bytes max
        select_stage(0);
        CUDA_CHECK(cudaHostAlloc(&h_hyper, h_hyper_bytes, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_tokens_pin, 8 * sizeof(int64_t), cudaHostAllocPortable));
        if (dflash_mode)
            CUDA_CHECK(cudaHostAlloc(&h_tree_pin, sizeof(TreeSpecIQ), cudaHostAllocPortable));
        select_stage(1);
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d, cudaEventDisableTiming));
        // Direct NVLink P2P transport: Q4SM_PP2_P2P=1|0 (default 1).
        // If peer access is unavailable or cannot be enabled, automatically
        // fall back to the portable pinned host-staging path.
        bool p2p_req = true;
        if (const char* pv = std::getenv("Q4SM_PP2_P2P")) {
            std::string s(pv);
            for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
            if (s.empty()) p2p_req = true;
            else if (s == "0" || s == "false" || s == "no" || s == "off") p2p_req = false;
            else if (s == "1" || s == "true" || s == "yes" || s == "on") p2p_req = true;
            else {
                std::fprintf(stderr, "ERROR: Q4SM_PP2_P2P must be a boolean: 0/1, "
                                     "true/false, yes/no, or on/off (got '%s').\n", pv);
                std::exit(1);
            }
        }
        int can01 = 0, can10 = 0;
        if (p2p_req) {
            select_stage(0);
            cudaError_t e = cudaDeviceCanAccessPeer(&can01, 0, 1);
            if (e != cudaSuccess) { (void)cudaGetLastError(); can01 = 0; }
            select_stage(1);
            e = cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (e != cudaSuccess) { (void)cudaGetLastError(); can10 = 0; }
        }
        bool p2p_ok = p2p_req && can01 && can10;
        if (p2p_ok) {
            select_stage(0);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e0 = cudaSuccess; }
            select_stage(1);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e1 = cudaSuccess; }
            if (e0 != cudaSuccess || e1 != cudaSuccess) {
                std::printf("[PP2] peer access enable failed (dev0->1: %s; dev1->0: %s); "
                            "falling back to host-staging\n",
                            cudaGetErrorString(e0), cudaGetErrorString(e1));
                if (e0 != cudaSuccess) (void)cudaGetLastError();
                if (e1 != cudaSuccess) (void)cudaGetLastError();
                p2p_ok = false;
            }
        }
        p2p_enabled = p2p_ok;
        if (p2p_enabled) {
            select_stage(0);
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_p2p_src, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_ctl_src, cudaEventDisableTiming));
            select_stage(1);
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_p2p_dst, cudaEventDisableTiming));
            std::printf("[PP2] transport: direct P2P NVLink (cudaMemcpyPeerAsync; "
                        "Q4SM_PP2_P2P=1; can01=%d can10=%d)\n", can01, can10);
        } else {
            const char* why = !p2p_req ? "Q4SM_PP2_P2P=0" : "peer access unavailable";
            std::printf("[PP2] transport: host-staging fallback (%s; can01=%d can10=%d)\n",
                        why, can01, can10);
        }
        const char* wt_env = std::getenv("Q4SM_SM75_WINDOW_TIMING");
        window_timing = wt_env && wt_env[0] && std::strcmp(wt_env, "0") != 0;
        if (window_timing) {
            select_stage(0);
            CUDA_CHECK(cudaEventCreate(&wt_ev0a));
            CUDA_CHECK(cudaEventCreate(&wt_ev0b));
            select_stage(1);
            CUDA_CHECK(cudaEventCreate(&wt_ev1a));
            CUDA_CHECK(cudaEventCreate(&wt_ev1b));
            std::printf("[PP2] window timing ON (diagnostic Q4SM_SM75_WINDOW_TIMING; "
                        "does not alter stream ordering; JSON lines prefixed WT )\n");
        }
        const char* ot_env = std::getenv("Q4SM_PP2_OVERLAP_TRACE");
        overlap_trace = ot_env && ot_env[0] && std::strcmp(ot_env, "0") != 0;
        if (overlap_trace) {
            ot_ev0a.assign(OT_CAP, nullptr); ot_ev0b.assign(OT_CAP, nullptr);
            ot_ev1a.assign(OT_CAP, nullptr); ot_ev1b.assign(OT_CAP, nullptr);
            select_stage(0);
            for (int i = 0; i < OT_CAP; ++i) {
                CUDA_CHECK(cudaEventCreate(&ot_ev0a[i]));
                CUDA_CHECK(cudaEventCreate(&ot_ev0b[i]));
            }
            select_stage(1);
            for (int i = 0; i < OT_CAP; ++i) {
                CUDA_CHECK(cudaEventCreate(&ot_ev1a[i]));
                CUDA_CHECK(cudaEventCreate(&ot_ev1b[i]));
            }
            std::printf("[PP2] overlap trace ON (diagnostic Q4SM_PP2_OVERLAP_TRACE; "
                        "per-device event elapsed + shared CPU monotonic timeline; JSON OT/OS lines)\n");
        }
        std::printf("[PP2] runner ready: portable pinned bridge %zu bytes (B<=%d, 16384 B/row), "
                    "20+20 stages overlap=%d dflash=%d p2p=%d\n",
                    h_hyper_bytes, pf_chunk, (int)overlap, (int)dflash_mode, (int)p2p_enabled);
        std::fflush(stdout);
    }

    void select_stage(int idx) const {
        CUDA_CHECK(cudaSetDevice(stages[idx]->cuda_device));
    }

    void wait_h2d_done() {
        if (!h2d_pending) return;
        select_stage(1);
        CUDA_CHECK(cudaEventSynchronize(ev_h2d));
        h2d_pending = false;
    }

    void reset_both() {
        select_stage(0);
        stages[0]->reset_state();
        select_stage(1);
        stages[1]->reset_state();
    }

    // D2H sync on stage0 stream -> H2D on stage1 stream. The recorded event
    // proves stage1 finished reading the pinned buffer before the next reuse.
    // Optional wt[4]: before wait_h2d, after wait_h2d, after s0 D2H sync,
    // after H2D enqueue (EXP-011 diagnostic only).
    void transfer_hyper(int B, double* wt = nullptr) {
        if (B < 1 || B > transfer_max_rows) {
            std::fprintf(stderr, "ERROR: [PP2] transfer B=%d outside 1..%d\n", B, transfer_max_rows);
            std::exit(1);
        }
        const size_t bytes = (size_t)B * HC_DIM * sizeof(__nv_bfloat16);
        if (bytes > h_hyper_bytes) {
            std::fprintf(stderr, "ERROR: [PP2] transfer bytes=%zu exceeds pinned buffer %zu\n",
                         bytes, h_hyper_bytes);
            std::exit(1);
        }
        const double t0 = wt ? now_sec() : 0.0;
        wait_h2d_done();
        const double t1 = wt ? now_sec() : 0.0;
        if (p2p_enabled) {
            // Direct stage0->stage1 NVLink copy on the stage1 stream. The
            // source event orders the copy after stage0 forward; the
            // destination event makes stage0's next forward wait until the
            // copy has consumed d_hyper (single-buffer ping-pong ordering,
            // preserving one-fragment prefill overlap).
            select_stage(0);
            CUDA_CHECK(cudaEventRecord(ev_p2p_src, stages[0]->stream));
            const double t2 = wt ? now_sec() : 0.0;
            select_stage(1);
            CUDA_CHECK(cudaStreamWaitEvent(stages[1]->stream, ev_p2p_src, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(stages[1]->d_hyper, 1,
                                           stages[0]->d_hyper, 0, bytes,
                                           stages[1]->stream));
            CUDA_CHECK(cudaEventRecord(ev_p2p_dst, stages[1]->stream));
            select_stage(0);
            CUDA_CHECK(cudaStreamWaitEvent(stages[0]->stream, ev_p2p_dst, 0));
            if (wt) {
                wt[0] = t0; wt[1] = t1; wt[2] = t2; wt[3] = now_sec();
            }
            return;
        }
        select_stage(0);
        CUDA_CHECK(cudaMemcpyAsync(h_hyper, stages[0]->d_hyper, bytes,
                                   cudaMemcpyDeviceToHost, stages[0]->stream));
        CUDA_CHECK(cudaStreamSynchronize(stages[0]->stream));
        const double t2 = wt ? now_sec() : 0.0;
        select_stage(1);
        CUDA_CHECK(cudaMemcpyAsync(stages[1]->d_hyper, h_hyper, bytes,
                                   cudaMemcpyHostToDevice, stages[1]->stream));
        CUDA_CHECK(cudaEventRecord(ev_h2d, stages[1]->stream));
        h2d_pending = true;
        if (wt) {
            wt[0] = t0; wt[1] = t1; wt[2] = t2; wt[3] = now_sec();
        }
    }

    int64_t prefill(const std::vector<int64_t>& ids) {
        reset_both();
        const int N = (int)ids.size();
        if (N <= 0) return PLE_EOS_ID;
        Qwen4IQEngine* s0 = stages[0];
        Qwen4IQEngine* s1 = stages[1];
        const int df_win_start = std::max(0, N - DF_SLIDING_WIN);
        const bool ot_on = overlap_trace;
        const char* ot_detail_env = ot_on ? std::getenv("Q4SM_PP2_OVERLAP_TRACE_DETAIL") : nullptr;
        const bool ot_detail = ot_detail_env && ot_detail_env[0] && std::strcmp(ot_detail_env, "0") != 0;
        const double ot_t0 = ot_on ? now_sec() : 0.0;
        std::vector<int> ot_ps, ot_bs;
        std::vector<double> ot_host; // 4 per fragment: s0_launch, transfer_done, s1_launch, s1_enqueued
        int ot_n = 0;
        for (int p = 0, B; p < N; p += B) {
            B = s0->prefill_rows(p, N, pf_chunk);
            if (B <= 0 || B != s1->prefill_rows(p, N, pf_chunk)) {
                std::fprintf(stderr, "ERROR: [PP2] invalid prefill fragment p=%d B=%d N=%d\n", p, B, N);
                std::exit(1);
            }
            const bool is_last = (p + B == N);
            const bool sparse = (p + B > 2051);
            const bool ot_rec = ot_on && ot_n < OT_CAP;
            double ot_h0 = 0.0, ot_h1 = 0.0, ot_h2 = 0.0, ot_h3 = 0.0;
            select_stage(0);
            CUDA_CHECK(cudaMemcpyAsync(s0->d_tok_ids, ids.data() + p,
                                       (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, s0->stream));
            if (ot_rec) {
                CUDA_CHECK(cudaEventRecord(ot_ev0a[ot_n], s0->stream));
                ot_h0 = now_sec();
            }
            s0->forward_target_body(B, false, sparse, nullptr, p, false);
            if (ot_rec) CUDA_CHECK(cudaEventRecord(ot_ev0b[ot_n], s0->stream));
            transfer_hyper(B);
            if (ot_rec) ot_h1 = now_sec();
            select_stage(1);
            if (ot_rec) {
                CUDA_CHECK(cudaEventRecord(ot_ev1a[ot_n], s1->stream));
                ot_h2 = now_sec();
            }
            s1->forward_target_body(B, false, sparse, nullptr, p, is_last);
            if (dflash_mode && s1->has_dflash && p + B > df_win_start) {
                const int skip = std::max(0, df_win_start - p);
                s1->dflash2_commit_ctx(B - skip, nullptr, p + skip, s1->stream, skip);
            }
            if (ot_rec) {
                CUDA_CHECK(cudaEventRecord(ot_ev1b[ot_n], s1->stream));
                ot_h3 = now_sec();
                ot_ps.push_back(p);
                ot_bs.push_back(B);
                ot_host.push_back(ot_h0); ot_host.push_back(ot_h1);
                ot_host.push_back(ot_h2); ot_host.push_back(ot_h3);
                ot_n++;
            }
            if (!overlap) CUDA_CHECK(cudaStreamSynchronize(s1->stream));
        }
        select_stage(1);
        CUDA_CHECK(cudaStreamSynchronize(s1->stream));
        if (overlap) {
            // Join each stage's auxiliary stream on its own device before
            // sampling the final token and returning control to decode.
            select_stage(0);
            CUDA_CHECK(cudaStreamSynchronize(stages[0]->stream));
            CUDA_CHECK(cudaStreamSynchronize(stages[0]->stream_aux));
            select_stage(1);
            CUDA_CHECK(cudaStreamSynchronize(stages[1]->stream_aux));
        }
        select_stage(1);
        int64_t next_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, s1->d_out_ids, sizeof(int64_t),
                                   cudaMemcpyDeviceToHost, s1->stream));
        CUDA_CHECK(cudaStreamSynchronize(s1->stream));
        if (ot_on) {
            const double wall_ms = (now_sec() - ot_t0) * 1000.0;
            std::vector<float> ms0(ot_n, -1.0f), ms1(ot_n, -1.0f);
            select_stage(0);
            for (int i = 0; i < ot_n; ++i) {
                if (cudaEventElapsedTime(&ms0[i], ot_ev0a[i], ot_ev0b[i]) != cudaSuccess) {
                    ms0[i] = -1.0f; (void)cudaGetLastError();
                }
            }
            select_stage(1);
            for (int i = 0; i < ot_n; ++i) {
                if (cudaEventElapsedTime(&ms1[i], ot_ev1a[i], ot_ev1b[i]) != cudaSuccess) {
                    ms1[i] = -1.0f; (void)cudaGetLastError();
                }
            }
            double sum0 = 0.0, sum1 = 0.0;
            for (int i = 0; i < ot_n; ++i) {
                if (ms0[i] > 0.0f) sum0 += ms0[i];
                if (ms1[i] > 0.0f) sum1 += ms1[i];
            }
            if (ot_detail) {
                for (int i = 0; i < ot_n; ++i) {
                    std::printf("OT {\"N\":%d,\"frag\":%d,\"p\":%d,\"B\":%d,"
                                "\"s0_ms\":%.3f,\"s1_ms\":%.3f,"
                                "\"s0_launch_ms\":%.3f,\"transfer_done_ms\":%.3f,"
                                "\"s1_launch_ms\":%.3f,\"s1_enqueued_ms\":%.3f}\n",
                                N, i, ot_ps[i], ot_bs[i], (double)ms0[i], (double)ms1[i],
                                (ot_host[4*i+0] - ot_t0) * 1000.0,
                                (ot_host[4*i+1] - ot_t0) * 1000.0,
                                (ot_host[4*i+2] - ot_t0) * 1000.0,
                                (ot_host[4*i+3] - ot_t0) * 1000.0);
                }
            }
            std::printf("OS {\"N\":%d,\"overlap\":%d,\"fragments\":%d,\"capped\":%d,"
                        "\"wall_ms\":%.3f,\"s0_gpu_ms\":%.3f,\"s1_gpu_ms\":%.3f,"
                        "\"sum_gpu_ms\":%.3f,\"overlap_lb_ms\":%.3f}\n",
                        N, (int)overlap, ot_n, (int)(N > ot_n * pf_chunk ? 1 : 0),
                        wall_ms, sum0, sum1, sum0 + sum1, sum0 + sum1 - wall_ms);
            std::fflush(stdout);
            select_stage(1);
        }
        select_stage(1);
        s0->cur_pos = s1->cur_pos = N;
        if (dflash_mode && s1->has_dflash) s1->df_ctx_len = N;
        return next_tok;
    }

    // Launch one target verify window (T rows, dense/sparse or tree) on both
    // stages: stage0 layers[0,20) receives tokens/pos/tree from host, transfers
    // BF16 d_hyper rows to stage1, stage1 runs layers[20,40)+head and returns
    // verify_ids[T] on GPU1. No cross-device pointers in either graph.
    // Optional wt[8]: t_start, t_g0_launched, transfer times [4] t0,t_wait,
    // t_s0_sync, t_h2d_enqueue, t_g1_launched, t_done.
    void launch_verify(int T, bool sparse, bool use_tree, const int64_t* tokens_host,
                       const TreeSpecIQ* tree_host, int cur_pos, int64_t* verify_ids_out,
                       double* wt = nullptr) {
        if (T < 1 || T > 8) {
            std::fprintf(stderr, "ERROR: [PP2] verify T=%d outside 1..8\n", T);
            std::exit(1);
        }
        Qwen4IQEngine* s0 = stages[0];
        Qwen4IQEngine* s1 = stages[1];
        const double t_start = wt ? now_sec() : 0.0;
        auto pick_graph = [&](Qwen4IQEngine* s) -> cudaGraphExec_t {
            if (s->sm75_eager_verify) return nullptr;
            if (use_tree) {
                if (T == 4) return s->graph_t4_tree_dense;
                if (T == 6) return s->graph_t6_tree_dense;
                if (T == 8) return s->graph_t8_tree_dense;
                return nullptr;
            }
            if (T == 2) return sparse ? s->graph_t2_sparse : s->graph_t2_dense;
            if (T == 4) return sparse ? s->graph_t4_sparse : s->graph_t4_dense;
            if (T == 6) return sparse ? s->graph_t6_sparse : s->graph_t6_dense;
            if (T == 8) return sparse ? s->graph_t8_sparse : s->graph_t8_dense;
            return nullptr;
        };
        select_stage(0);
        CUDA_CHECK(cudaMemcpyAsync(s0->d_pos, &cur_pos, sizeof(int),
                                   cudaMemcpyHostToDevice, s0->stream));
        CUDA_CHECK(cudaMemcpyAsync(s0->d_tok_ids, tokens_host, (size_t)T * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, s0->stream));
        if (use_tree) {
            CUDA_CHECK(cudaMemcpyAsync(s0->d_tree_spec, tree_host, sizeof(TreeSpecIQ),
                                       cudaMemcpyHostToDevice, s0->stream));
        }
        cudaGraphExec_t g0 = pick_graph(s0);
        if (g0 != nullptr) CUDA_CHECK(cudaGraphLaunch(g0, s0->stream));
        else s0->forward_target_body(T, true, sparse, s0->d_pos, 0, false, use_tree);
        const double t_g0 = wt ? now_sec() : 0.0;
        double tt[4] = {0.0, 0.0, 0.0, 0.0};
        transfer_hyper(T, wt ? tt : nullptr);
        select_stage(1);
        if (p2p_enabled) {
            // Split verify: stage0 already received pos/tree from host on its
            // stream before the d_hyper source event; the stage1 stream waited
            // on that event inside transfer_hyper(), so peer-copy the shared
            // control state directly over NVLink instead of duplicating H2D.
            CUDA_CHECK(cudaMemcpyPeerAsync(s1->d_pos, 1, s0->d_pos, 0,
                                           sizeof(int), s1->stream));
            if (use_tree) {
                CUDA_CHECK(cudaMemcpyPeerAsync(s1->d_tree_spec, 1, s0->d_tree_spec, 0,
                                               sizeof(TreeSpecIQ), s1->stream));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(s1->d_pos, &cur_pos, sizeof(int),
                                       cudaMemcpyHostToDevice, s1->stream));
            if (use_tree) {
                CUDA_CHECK(cudaMemcpyAsync(s1->d_tree_spec, tree_host, sizeof(TreeSpecIQ),
                                           cudaMemcpyHostToDevice, s1->stream));
            }
        }
        cudaGraphExec_t g1 = pick_graph(s1);
        if (g1 != nullptr) CUDA_CHECK(cudaGraphLaunch(g1, s1->stream));
        else s1->forward_target_body(T, true, sparse, s1->d_pos, 0, true, use_tree);
        const double t_g1 = wt ? now_sec() : 0.0;
        CUDA_CHECK(cudaMemcpyAsync(verify_ids_out, s1->d_out_ids, (size_t)T * sizeof(int64_t),
                                   cudaMemcpyDeviceToHost, s1->stream));
        CUDA_CHECK(cudaStreamSynchronize(s1->stream));
        if (wt) {
            wt[0] = t_start; wt[1] = t_g0;
            wt[2] = tt[0]; wt[3] = tt[1]; wt[4] = tt[2]; wt[5] = tt[3];
            wt[6] = t_g1; wt[7] = now_sec();
        }
    }

    std::vector<int64_t> generate_spec(const std::vector<int64_t>& prompt_ids, int max_new,
                                       const std::vector<int64_t>& stop_ids, double& pf_sec,
                                       double& dec_sec, double& avg_accept,
                                       bool stream_tokens = false) {
        if (!dflash_mode) {
            std::fprintf(stderr, "ERROR: [PP2] generate_spec requires dflash mode\n");
            std::exit(1);
        }
        pf_sec = 0.0;
        dec_sec = 1e-9;
        avg_accept = 1.0;
        if (max_new < 1 || prompt_ids.empty()) return {};
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids);
        pf_sec = now_sec() - t0;
        Qwen4IQEngine* s0 = stages[0];
        Qwen4IQEngine* s1 = stages[1];
        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) {
            return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
        };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { std::printf("T %lld\n", (long long)anchor); std::fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        std::vector<int> df_extra_tiles;
        std::unordered_set<int> df_extra_tile_set;
        bool df_extra_dirty = true;
        const bool df_extra_on = s1->has_dflash && s1->is_sm75 && s1->df_vocab_limit > 0 &&
            s1->df_vocab_limit < VOCAB_SIZE && s1->d_df_extra_tiles != nullptr &&
            s1->d_df_num_extra != nullptr;
        auto add_df_extra = [&](int64_t tok) {
            if (!df_extra_on || s1->sm75_no_extra_mode) return;
            if (tok < s1->df_vocab_limit || tok >= VOCAB_SIZE) return;
            if (tok >= 248032 && tok < 248096) return;
            int tile = (int)(tok >> 4);
            if (df_extra_tiles.size() < 512 && df_extra_tile_set.insert(tile).second) {
                df_extra_tiles.push_back(tile);
                df_extra_dirty = true;
            }
        };
        auto flush_df_extra = [&]() {
            if (!df_extra_on || !df_extra_dirty) return;
            int n = (int)df_extra_tiles.size();
            if (n > 0) std::memcpy(s1->h_df_extra_tiles, df_extra_tiles.data(), (size_t)n * sizeof(int));
            *s1->h_df_num_extra = n;
            select_stage(1);
            CUDA_CHECK(cudaMemcpyAsync(s1->d_df_extra_tiles, s1->h_df_extra_tiles,
                                       (size_t)n * sizeof(int), cudaMemcpyHostToDevice, s1->stream));
            CUDA_CHECK(cudaMemcpyAsync(s1->d_df_num_extra, s1->h_df_num_extra, sizeof(int),
                                       cudaMemcpyHostToDevice, s1->stream));
            df_extra_dirty = false;
        };
        for (int64_t t : prompt_ids) add_df_extra(t);
        add_df_extra(anchor);
        flush_df_extra();

        double td0 = now_sec();
        int steps = 0, total_acc = 0;
        int sm75_cur_T = (s1->sm75_verify_T <= 0) ? 4 : 8;
        double sm75_acc_ema = 0.0;
        int sm75_adapt_steps = 0;
        int64_t draft_blk[8], verify_ids[8], emitted[8];
        const bool leaf_bc = (s1->sm75_verify_T <= 0) && !s1->sm75_teach_mode &&
                             (s1->sm75_leaf_mode >= 1) && s1->has_dflash && s1->kv_mode == 1;
        const char* trace = std::getenv("Q4SM_SM75_TRACE_VERIFY");
        const bool trace_verify = trace && !strcmp(trace, "1");
        int cur_pos = s0->cur_pos;
        int df_ctx_len = s1->df_ctx_len;

        const bool wt_on = window_timing;
        const uint64_t wt_req_id = wt_on ? wt_req++ : 0;
        double wt_prev_anchor_t = wt_on ? td0 : 0.0;
        int wt_T_req_saved = 0, wt_T_launch = 0, wt_T_consumed = 0, wt_sparse_flag = 0;
        double wt_vt[8] = {0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0};
        auto wt_print_pending = [&]() {
            if (!wt_on || !pending_wt_valid) return;
            float ms0 = -1.0f, ms1 = -1.0f;
            if (wt_ev0a && wt_ev0b) {
                select_stage(0);
                if (cudaEventElapsedTime(&ms0, wt_ev0a, wt_ev0b) != cudaSuccess) {
                    ms0 = -1.0f; (void)cudaGetLastError();
                }
            }
            if (wt_ev1a && wt_ev1b) {
                select_stage(1);
                if (cudaEventElapsedTime(&ms1, wt_ev1a, wt_ev1b) != cudaSuccess) {
                    ms1 = -1.0f; (void)cudaGetLastError();
                }
            }
            WtRec r = pending_wt;
            r.commit0_gpu_ms = (double)ms0;
            r.commit1_gpu_ms = (double)ms1;
            std::printf("WT {\"req\":%llu,\"step\":%llu,\"pos\":%d,\"T_prop\":%d,"
                        "\"T_choice\":%d,\"T_exec\":%d,\"T_use\":%d,\"rem_new\":%d,"
                        "\"sparse\":%d,\"tree\":%d,\"stop\":%d,\"clip\":%d,\"n_acc\":%d,"
                        "\"emitted\":%d,\"cur_pos_after\":%d,\"anchor_t_ms\":%.3f,"
                        "\"win_ms\":%.3f,\"pre_ms\":%.3f,\"draft_ms\":%.3f,\"prep_ms\":%.3f,"
                        "\"v0_host_ms\":%.3f,\"wait_h2d_ms\":%.3f,\"v0_d2h_sync_ms\":%.3f,"
                        "\"h2d_host_ms\":%.3f,\"v1_wait_ms\":%.3f,\"select_ms\":%.3f,"
                        "\"commit0_host_ms\":%.3f,\"commit1_host_ms\":%.3f,"
                        "\"c0_to_c1_host_ms\":%.3f,\"commit0_gpu_ms\":%.3f,"
                        "\"commit1_gpu_ms\":%.3f,"
                        "\"draft\":[%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld],"
                        "\"uniq_exp\":-1}\n",
                        (unsigned long long)r.req, (unsigned long long)r.step, r.pos,
                        r.T_prop, r.T_choice, r.T_exec, r.T_use, r.rem_new, r.sparse,
                        r.tree, r.stop, r.clip, r.n_acc, r.emitted, r.cur_pos_after,
                        r.anchor_t_ms, r.win_ms, r.pre_ms, r.draft_ms, r.prep_ms,
                        r.v0_host_ms, r.wait_h2d_ms, r.v0_d2h_sync_ms, r.h2d_host_ms,
                        r.v1_wait_ms, r.select_ms, r.commit0_host_ms, r.commit1_host_ms,
                        r.c0_to_c1_host_ms, r.commit0_gpu_ms, r.commit1_gpu_ms,
                        (long long)r.draft[0], (long long)r.draft[1], (long long)r.draft[2],
                        (long long)r.draft[3], (long long)r.draft[4], (long long)r.draft[5],
                        (long long)r.draft[6], (long long)r.draft[7]);
            std::fflush(stdout);
            pending_wt_valid = false;
        };

        auto verify_linear_pp2 = [&](int T) -> int {
            wt_T_req_saved = T;
            const bool sparse = (cur_pos >= 2051);
            wt_sparse_flag = sparse ? 1 : 0;
            T = std::min(T, max_seq - cur_pos - 1);
            if (T < 1) { wt_T_launch = 0; wt_T_consumed = 0; return 0; }
            wt_T_launch = T;
            launch_verify(T, sparse, false, h_tokens_pin, nullptr, cur_pos, verify_ids,
                          wt_on ? wt_vt : nullptr);
            if (!sparse) T = std::min(T, 2051 - cur_pos);
            T = std::min(T, max_new - (int)out.size());
            wt_T_consumed = T;
            return T;
        };
        auto verify_tree_pp2 = [&](int T) -> int {
            if (!(T == 4 || T == 6 || T == 8)) {
                std::fprintf(stderr, "ERROR: [PP2] invalid tree verify T=%d\n", T);
                std::exit(1);
            }
            wt_T_req_saved = T;
            wt_T_launch = T;
            wt_T_consumed = T;
            wt_sparse_flag = 0;
            launch_verify(T, false, true, h_tokens_pin, h_tree_pin, cur_pos, verify_ids,
                          wt_on ? wt_vt : nullptr);
            return T;
        };

        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            flush_df_extra();
            const double wt_t_top = wt_on ? now_sec() : 0.0;
            const uint64_t wt_step_id = (uint64_t)steps;
            const int wt_loop_pos = cur_pos;
            const int wt_rem_new = max_new - (int)out.size();
            int T = (s1->sm75_verify_T > 0) ? s1->sm75_verify_T : sm75_cur_T;
            bool leaf_tree_step = false;
            bool leaf_node_is_side[8] = {false,false,false,false,false,false,false,false};
            int leaf_side_selected_count = 0;
            int step_T = T;
            select_stage(1);
            CUDA_CHECK(cudaMemcpyAsync(s1->d_df_anchor, &anchor, sizeof(int64_t),
                                       cudaMemcpyHostToDevice, s1->stream));
            CUDA_CHECK(cudaMemcpyAsync(s1->d_df_ctx_len, &df_ctx_len, sizeof(int),
                                       cudaMemcpyHostToDevice, s1->stream));
            s1->sm75_leaf_sel_now = leaf_bc;
            s1->dflash2_draft_body(s1->d_df_ctx_len, 0);
            s1->sm75_leaf_sel_now = false;
            CUDA_CHECK(cudaMemcpyAsync(h_tokens_pin, s1->d_df_block, 8 * sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, s1->stream));
            CUDA_CHECK(cudaMemcpyAsync(s1->h_df_verify_len_pin, s1->d_df_verify_len,
                                       22 * sizeof(int), cudaMemcpyDeviceToHost, s1->stream));
            CUDA_CHECK(cudaStreamSynchronize(s1->stream));
            const double wt_draft_done = wt_on ? now_sec() : 0.0;
            int64_t host_block[8];
            std::memcpy(host_block, h_tokens_pin, 8 * sizeof(int64_t));
            const int Tsel_raw = s1->h_df_verify_len_pin[0];
            wt_T_req_saved = 0; wt_T_launch = 0; wt_T_consumed = 0; wt_sparse_flag = 0;
            for (int z = 0; z < 8; ++z) wt_vt[z] = 0.0;

            if (leaf_bc) {
                int chosenT = 8;
                TreeSpecIQ tree_h{};
                int64_t tree_tokens[8] = {0,0,0,0,0,0,0,0};
                bool has_side = false;
                bool node_is_side[8] = {false,false,false,false,false,false,false,false};
                leaf_build_tree(s1->h_df_verify_len_pin, host_block, s1->sm75_leaf_mode,
                                chosenT, tree_h, tree_tokens, has_side, node_is_side);
                bool safe_bounds = (cur_pos + 8 <= 2051) &&
                                   (max_new - (int)out.size() >= 8) &&
                                   (cur_pos + 8 < max_seq);
                bool can_tree = has_side && (chosenT == 4 || chosenT == 6 || chosenT == 8) && safe_bounds;
                bool can_linear_chosen = (!has_side) && safe_bounds &&
                                          (chosenT == 2 || chosenT == 4 || chosenT == 6 || chosenT == 8);
                int Tsel = Tsel_raw;
                if (!(Tsel == 2 || Tsel == 4 || Tsel == 6 || Tsel == 8)) Tsel = 8;
                std::memcpy(draft_blk, host_block, 8 * sizeof(int64_t));
                step_T = Tsel;
                if (can_tree) {
                    T = chosenT;
                    step_T = chosenT;
                    for (int k = 0; k < T; ++k) {
                        draft_blk[k] = tree_tokens[k];
                        leaf_node_is_side[k] = node_is_side[k];
                        if (node_is_side[k]) leaf_side_selected_count++;
                    }
                    std::memcpy(h_tree_pin, &tree_h, sizeof(TreeSpecIQ));
                    std::memcpy(h_tokens_pin, tree_tokens, (size_t)T * sizeof(int64_t));
                    verify_tree_pp2(T);
                    leaf_tree_step = true;
                } else if (can_linear_chosen) {
                    T = chosenT;
                    step_T = chosenT;
                    T = verify_linear_pp2(T);
                } else {
                    T = Tsel;
                    T = verify_linear_pp2(T);
                }
                s1->sm75_leaf_steps++;
                s1->sm75_conf_T_counts[step_T]++;
            } else if (s1->sm75_conf_T_mode && s1->sm75_verify_T <= 0) {
                if (Tsel_raw == 2 || Tsel_raw == 4 || Tsel_raw == 6 || Tsel_raw == 8) {
                    T = Tsel_raw;
                    s1->sm75_conf_T_counts[Tsel_raw]++;
                }
                T = verify_linear_pp2(T);
                std::memcpy(draft_blk, host_block, 8 * sizeof(int64_t));
            } else {
                T = (s1->sm75_verify_T > 0) ? s1->sm75_verify_T : sm75_cur_T;
                T = verify_linear_pp2(T);
                std::memcpy(draft_blk, host_block, 8 * sizeof(int64_t));
            }
            if (wt_on && pending_wt_valid) wt_print_pending();

            const bool is_tree_step = leaf_tree_step;
            int8_t h_cpath[8] = {0,1,2,3,4,5,6,7};
            int n_acc = 0;
            if (is_tree_step) {
                int cur = 0;
                while (n_acc < T) {
                    h_cpath[n_acc] = (int8_t)cur;
                    int64_t pred = verify_ids[cur];
                    emitted[n_acc++] = pred;
                    if (is_stop(pred)) break;
                    int next_c = -1;
                    for (int c = cur + 1; c < T; ++c) {
                        if ((int)h_tree_pin->parent[c] == cur && draft_blk[c] == pred) {
                            next_c = c;
                            break;
                        }
                    }
                    if (next_c < 0) break;
                    cur = next_c;
                }
                if (leaf_tree_step) {
                    s1->sm75_leaf_tree_steps++;
                    s1->sm75_leaf_side_selected += (uint64_t)leaf_side_selected_count;
                    bool side_acc = false;
                    int side_nodes_acc = 0;
                    for (int k = 1; k < n_acc; ++k) {
                        int node = (int)h_cpath[k];
                        if (node >= 0 && node < 8 && leaf_node_is_side[node]) {
                            side_acc = true;
                            side_nodes_acc++;
                        }
                    }
                    if (side_acc) s1->sm75_leaf_side_accepted_steps++;
                    s1->sm75_leaf_side_accepted_nodes += (uint64_t)side_nodes_acc;
                }
            } else {
                n_acc = 1;
                for (int k = 0; k < T; ++k) {
                    emitted[k] = verify_ids[k];
                    if (is_stop(emitted[k])) break;
                    if (k + 1 < T && verify_ids[k] == draft_blk[k + 1]) n_acc++;
                    else break;
                }
            }
            if (trace_verify) {
                std::printf("SM75_VERIFY source=draft pos=%d eligible=%d commit=%d stop=%d\n",
                            cur_pos, T, n_acc, is_stop(emitted[n_acc - 1]));
            }
            const double wt_this_anchor = wt_on ? now_sec() : 0.0;
            double wt_win_ms = 0.0, wt_pre_ms = 0.0, wt_anchor_ms = 0.0;
            if (wt_on) {
                wt_win_ms = (wt_this_anchor - wt_prev_anchor_t) * 1000.0;
                wt_pre_ms = (wt_t_top - wt_prev_anchor_t) * 1000.0;
                wt_anchor_ms = (wt_this_anchor - td0) * 1000.0;
                wt_prev_anchor_t = wt_this_anchor;
            }
            double wt_c0_t0 = 0.0, wt_c0_t1 = 0.0, wt_c1_t0 = 0.0, wt_c1_t1 = 0.0;
            select_stage(0);
            if (is_tree_step) {
                CUDA_CHECK(cudaMemcpyAsync(s0->d_commit_path, h_cpath, 8 * sizeof(int8_t),
                                           cudaMemcpyHostToDevice, s0->stream));
                if (p2p_enabled)
                    CUDA_CHECK(cudaEventRecord(ev_ctl_src, s0->stream));
            }
            if (wt_on) CUDA_CHECK(cudaEventRecord(wt_ev0a, s0->stream));
            wt_c0_t0 = wt_on ? now_sec() : 0.0;
            s0->commit_verify_stage_pp2(n_acc, s0->d_pos, 0, is_tree_step);
            wt_c0_t1 = wt_on ? now_sec() : 0.0;
            if (wt_on) CUDA_CHECK(cudaEventRecord(wt_ev0b, s0->stream));
            select_stage(1);
            if (is_tree_step) {
                if (p2p_enabled) {
                    // Split commit: stage1 commit_path arrives from stage0 over
                    // NVLink right after the host H2D completes, overlapping
                    // the stage0 commit kernels.
                    CUDA_CHECK(cudaStreamWaitEvent(s1->stream, ev_ctl_src, 0));
                    CUDA_CHECK(cudaMemcpyPeerAsync(s1->d_commit_path, 1, s0->d_commit_path, 0,
                                                   8 * sizeof(int8_t), s1->stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(s1->d_commit_path, h_cpath, 8 * sizeof(int8_t),
                                               cudaMemcpyHostToDevice, s1->stream));
                }
            }
            if (wt_on) CUDA_CHECK(cudaEventRecord(wt_ev1a, s1->stream));
            wt_c1_t0 = wt_on ? now_sec() : 0.0;
            s1->commit_verify_stage_pp2(n_acc, s1->d_pos, 0, is_tree_step);
            wt_c1_t1 = wt_on ? now_sec() : 0.0;
            if (wt_on) CUDA_CHECK(cudaEventRecord(wt_ev1b, s1->stream));
            cur_pos += n_acc;
            s0->cur_pos = s1->cur_pos = cur_pos;
            if (s1->has_dflash) s1->df_ctx_len = cur_pos;
            df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            spec_steps++;
            spec_acc += (uint64_t)n_acc;
            if (s1->sm75_verify_T <= 0 && !s1->sm75_conf_T_mode && !leaf_bc) {
                if (n_acc >= sm75_cur_T && sm75_cur_T < 8) {
                    sm75_acc_ema = (sm75_adapt_steps == 0) ? (double)n_acc
                                                          : (0.75 * sm75_acc_ema + 0.25 * n_acc);
                    sm75_cur_T = (sm75_cur_T == 4) ? 6 : 8;
                } else {
                    sm75_acc_ema = (sm75_adapt_steps == 0) ? (double)n_acc
                                                          : (0.75 * sm75_acc_ema + 0.25 * n_acc);
                    if (sm75_cur_T == 8) {
                        if      (sm75_acc_ema < 2.45) sm75_cur_T = 4;
                        else if (sm75_acc_ema < 3.15) sm75_cur_T = 6;
                    } else if (sm75_cur_T == 6) {
                        if      (sm75_acc_ema >= 3.0) sm75_cur_T = 8;
                        else if (sm75_acc_ema < 2.45) sm75_cur_T = 4;
                    } else {
                        if (sm75_acc_ema >= 2.70) sm75_cur_T = 6;
                    }
                }
                sm75_adapt_steps++;
            }
            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = emitted[k];
                out.push_back(tok);
                hist.push_back(tok);
                add_df_extra(tok);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                std::printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    std::printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                std::printf("\n");
                std::fflush(stdout);
            }
            if (wt_on) {
                WtRec rec;
                rec.req = wt_req_id;
                rec.step = wt_step_id;
                rec.pos = wt_loop_pos;
                rec.T_prop = Tsel_raw;
                rec.T_choice = wt_T_req_saved;
                rec.T_exec = wt_T_launch;
                rec.T_use = wt_T_consumed;
                rec.rem_new = wt_rem_new;
                rec.sparse = wt_sparse_flag;
                rec.tree = is_tree_step ? 1 : 0;
                rec.stop = stopped ? 1 : 0;
                rec.clip = (wt_T_consumed < wt_T_launch || wt_T_consumed < wt_T_req_saved) ? 1 : 0;
                rec.n_acc = n_acc;
                rec.emitted = (int)(out.size() - prev_sz);
                rec.cur_pos_after = cur_pos;
                for (int k = 0; k < 8; ++k) rec.draft[k] = draft_blk[k];
                rec.anchor_t_ms = wt_anchor_ms;
                rec.win_ms = wt_win_ms;
                rec.pre_ms = wt_pre_ms;
                rec.draft_ms = (wt_draft_done - wt_t_top) * 1000.0;
                rec.prep_ms = (wt_vt[0] - wt_draft_done) * 1000.0;
                rec.v0_host_ms = (wt_vt[1] - wt_vt[0]) * 1000.0;
                rec.wait_h2d_ms = (wt_vt[3] - wt_vt[2]) * 1000.0;
                rec.v0_d2h_sync_ms = (wt_vt[4] - wt_vt[3]) * 1000.0;
                rec.h2d_host_ms = (wt_vt[5] - wt_vt[4]) * 1000.0;
                rec.v1_wait_ms = (wt_vt[7] - wt_vt[6]) * 1000.0;
                rec.select_ms = (wt_this_anchor - wt_vt[7]) * 1000.0;
                rec.commit0_host_ms = (wt_c0_t1 - wt_c0_t0) * 1000.0;
                rec.commit1_host_ms = (wt_c1_t1 - wt_c1_t0) * 1000.0;
                rec.c0_to_c1_host_ms = (wt_c1_t0 - wt_c0_t0) * 1000.0;
                pending_wt = rec;
                pending_wt_valid = true;
            }
            if (stopped) break;
            anchor = emitted[n_acc - 1];
        }
        select_stage(1);
        CUDA_CHECK(cudaStreamSynchronize(s1->stream));
        select_stage(0);
        CUDA_CHECK(cudaStreamSynchronize(s0->stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        if (wt_on) wt_print_pending();
        return out;
    }

    std::vector<int64_t> generate_nospec(const std::vector<int64_t>& prompt_ids, int max_new,
                                         const std::vector<int64_t>& stop_ids, double& pf_sec,
                                         double& dec_sec, bool stream_tokens = false) {
        pf_sec = 0.0;
        dec_sec = 1e-9;
        if (max_new < 1 || prompt_ids.empty()) return {};
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids);
        pf_sec = now_sec() - t0;
        Qwen4IQEngine* s0 = stages[0];
        Qwen4IQEngine* s1 = stages[1];
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) {
            return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
        };
        out.push_back(tok);
        if (stream_tokens) {
            std::printf("T %lld\n", (long long)tok);
            std::fflush(stdout);
        }
        if (is_stop(tok) || max_new <= 1) return out;
        int cur_pos = s0->cur_pos;
        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            select_stage(0);
            CUDA_CHECK(cudaMemcpyAsync(s0->d_tok_ids, &tok, sizeof(int64_t),
                                       cudaMemcpyHostToDevice, s0->stream));
            CUDA_CHECK(cudaMemcpyAsync(s0->d_pos, &cur_pos, sizeof(int),
                                       cudaMemcpyHostToDevice, s0->stream));
            const bool sparse_step = (cur_pos + 1 > 2051);
            cudaGraphExec_t g0 = sparse_step ? s0->graph_t1_sparse : s0->graph_t1_dense;
            if (g0 != nullptr) CUDA_CHECK(cudaGraphLaunch(g0, s0->stream));
            else s0->forward_target_body(1, false, sparse_step, s0->d_pos, 0, true);
            transfer_hyper(1);
            select_stage(1);
            CUDA_CHECK(cudaMemcpyAsync(s1->d_pos, &cur_pos, sizeof(int),
                                       cudaMemcpyHostToDevice, s1->stream));
            cudaGraphExec_t g1 = sparse_step ? s1->graph_t1_sparse : s1->graph_t1_dense;
            if (g1 != nullptr) CUDA_CHECK(cudaGraphLaunch(g1, s1->stream));
            else s1->forward_target_body(1, false, sparse_step, s1->d_pos, 0, true);
            CUDA_CHECK(cudaMemcpyAsync(&tok, s1->d_out_ids, sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, s1->stream));
            CUDA_CHECK(cudaStreamSynchronize(s1->stream));
            cur_pos += 1;
            s0->cur_pos = s1->cur_pos = cur_pos;
            out.push_back(tok);
            if (stream_tokens) {
                std::printf("T %lld\n", (long long)tok);
                std::fflush(stdout);
            }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }
};

// ============================================================================
// TP2 Stage A runner: two per-rank host threads drive per-rank graphs/eager
// forwards on GPU0/GPU1; direct-push exchange kernels rendezvous per meeting.
// ============================================================================
struct TP2Runner {
    Qwen4IQEngine* ranks[2] = {nullptr, nullptr};
    int nodes[2] = {-1, -1};
    bool p2p_enabled = false;
    bool dflash_mode = false;
    uint64_t spec_steps = 0, spec_acc = 0;

    struct alignas(64) Tp2DfControl {
        int epoch;
        int base_pos;
        int64_t anchor;
        int T_exec;
        int T_use;
        int sparse;
        int tree;
        int n_acc;
        int stop;
        int leaf_sel_now;
        int extra_dirty;
        int draft_next;  // EXP-013 opt: fuse next draft into CMD_COMMIT_DRAFT (rank1)
        int inject_skip_commit;  // EXP-013 P0-4 test: rank skipping this window's commit, -1 = none
        int use_sampling;
        int record_pf_event;
        int64_t tok[8];
        TreeSpecIQ tree_spec;
        int8_t cpath[8];
        int64_t emitted[8];
        int64_t next_anchor;
        int64_t draft_block[8];
        int verify_len[22];
        int64_t verify_ids[2][8];
        float topk_v[2][8 * q4_sample::SAMPLE_TOPK];
        int topk_i[2][8 * q4_sample::SAMPLE_TOPK];
        int64_t anchor_out[2];
        unsigned long long errs[2][2];
        unsigned long long seq_after[2];
    };
    Tp2DfControl* h_ctl = nullptr;

    enum Tp2Cmd {
        CMD_NONE = 0,
        CMD_PREFILL = 1,
        CMD_DRAFT = 2,
        CMD_VERIFY = 3,
        CMD_COMMIT_DRAFT = 4,
        CMD_RECOVER_PREFILL = 5,
        CMD_NOSPEC_STEP = 6
    };
    struct PairSync {
        std::mutex m;
        std::condition_variable cv;
        uint64_t gen = 0;
        uint64_t done[2] = {0, 0};
        int cmd = CMD_NONE;
        bool quit = false;
    };
    PairSync sync;
    Tp2PleGate ple_gate;
    std::thread thr[2];
    bool workers_started = false;
    const std::vector<int64_t>* active_prompt = nullptr;

    TP2Runner(Qwen4IQEngine* r0, Qwen4IQEngine* r1) {
        ranks[0] = r0; ranks[1] = r1;
    }
    ~TP2Runner() {
        stop_workers();
        if (h_ctl) { (void)cudaFreeHost(h_ctl); h_ctl = nullptr; }
    }

    void start_workers() {
        if (workers_started) return;
        {
            std::lock_guard<std::mutex> lk(sync.m);
            sync.gen = 0;
            sync.done[0] = sync.done[1] = 0;
            sync.cmd = CMD_NONE;
            sync.quit = false;
        }
        Tp2DfControl* ctl = h_ctl;
        for (int r = 0; r < 2; ++r) {
            thr[r] = std::thread([this, ctl, r]() {
                if (pp2_bind_thread_to_numa_node(nodes[r], r == 0 ? "tp2 rank0" : "tp2 rank1", false) < 0)
                    std::exit(1);
                CUDA_CHECK(cudaSetDevice(r));
                Qwen4IQEngine* e = ranks[r];
                uint64_t seen = 0;
                // Draft body shared by CMD_DRAFT and the fused CMD_COMMIT_DRAFT (rank1 only).
                auto run_draft_body = [&]() {
                    CUDA_CHECK(cudaMemcpyAsync(e->d_df_anchor, &ctl->anchor, sizeof(int64_t),
                                               cudaMemcpyHostToDevice, e->stream));
                    CUDA_CHECK(cudaMemcpyAsync(e->d_df_ctx_len, &ctl->base_pos, sizeof(int),
                                               cudaMemcpyHostToDevice, e->stream));
                    if (ctl->extra_dirty) {
                        int n = *e->h_df_num_extra;
                        if (n > 0)
                            CUDA_CHECK(cudaMemcpyAsync(e->d_df_extra_tiles, e->h_df_extra_tiles,
                                                       (size_t)n * sizeof(int),
                                                       cudaMemcpyHostToDevice, e->stream));
                        CUDA_CHECK(cudaMemcpyAsync(e->d_df_num_extra, e->h_df_num_extra,
                                                   sizeof(int), cudaMemcpyHostToDevice, e->stream));
                    }
                    {
                        static const bool dbg_extra = []() {
                            const char* v = std::getenv("Q4SM_TP2_DEBUG_EXTRA");
                            return v != nullptr && std::strcmp(v, "1") == 0;
                        }();
                        if (dbg_extra && ctl->epoch == 0 && e->d_df_num_extra != nullptr) {
                            CUDA_CHECK(cudaStreamSynchronize(e->stream));
                            int ndev = -1;
                            CUDA_CHECK(cudaMemcpy(&ndev, e->d_df_num_extra, sizeof(int),
                                                  cudaMemcpyDeviceToHost));
                            int tiles_dev[512];
                            int nt = (ndev > 0 && ndev <= 512) ? ndev : 0;
                            if (nt > 0)
                                CUDA_CHECK(cudaMemcpy(tiles_dev, e->d_df_extra_tiles,
                                                      (size_t)nt * sizeof(int),
                                                      cudaMemcpyDeviceToHost));
                            std::printf("[TP2][EXTRA] epoch=0 device_num_extra=%d host_num_extra=%d tiles:",
                                        ndev, e->h_df_num_extra ? *e->h_df_num_extra : -1);
                            for (int i = 0; i < nt; ++i) std::printf(" %d", tiles_dev[i]);
                            std::printf("\n");
                            std::fflush(stdout);
                        }
                    }
                    bool want_leaf = (ctl->leaf_sel_now != 0);
                    bool use_graph = (e->graph_df_draft != nullptr &&
                                      e->graph_df_draft_leaf_ok == want_leaf);
                    e->sm75_leaf_sel_now = want_leaf;
                    if (use_graph) CUDA_CHECK(cudaGraphLaunch(e->graph_df_draft, e->stream));
                    else e->dflash2_draft_body(e->d_df_ctx_len, 0);
                    e->sm75_leaf_sel_now = false;
                    CUDA_CHECK(cudaMemcpyAsync(ctl->draft_block, e->d_df_block,
                                               8 * sizeof(int64_t), cudaMemcpyDeviceToHost, e->stream));
                    CUDA_CHECK(cudaMemcpyAsync(ctl->verify_len, e->d_df_verify_len,
                                               22 * sizeof(int), cudaMemcpyDeviceToHost, e->stream));
                    CUDA_CHECK(cudaStreamSynchronize(e->stream));
                };
                // Prefill body shared by CMD_PREFILL and CMD_RECOVER_PREFILL.
                auto run_prefill_body = [&](bool clear_err) {
                    if (clear_err)
                        CUDA_CHECK(cudaMemsetAsync(e->d_tp2_err, 0,
                                                   2 * sizeof(unsigned long long), e->stream));
                    e->tp2_prefill_defer_err = true;
                    const bool rec_ev = (ctl->record_pf_event != 0 && e->pf_event_timing);
                    if (rec_ev) e->prefill_event_mark();
                    const double pf_t0 = rec_ev ? now_sec() : 0.0;
                    int64_t a = e->prefill(*active_prompt, nullptr);
                    const double pf_dt = rec_ev ? (now_sec() - pf_t0) : 0.0;
                    if (rec_ev) e->prefill_event_report(active_prompt->size(), pf_dt);
                    e->tp2_prefill_defer_err = false;
                    ctl->anchor_out[r] = a;
                    if (ctl->use_sampling) {
                        CUDA_CHECK(cudaMemcpy(ctl->topk_v[r], e->d_topk_v,
                                              q4_sample::SAMPLE_TOPK * sizeof(float),
                                              cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(ctl->topk_i[r], e->d_topk_i,
                                              q4_sample::SAMPLE_TOPK * sizeof(int),
                                              cudaMemcpyDeviceToHost));
                    }
                    CUDA_CHECK(cudaMemcpy(ctl->errs[r], e->d_tp2_err,
                                          2 * sizeof(unsigned long long),
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&ctl->seq_after[r], e->d_tp2_cur_seq,
                                          sizeof(unsigned long long),
                                          cudaMemcpyDeviceToHost));
                };
                auto run_commit_body = [&](bool do_sync) {
                    int n = ctl->n_acc;
                    bool tree = (ctl->tree != 0);
                    if (ctl->inject_skip_commit == r) {
                        std::fprintf(stderr, "[TP2][INJECT] rank%d SKIPPED commit (epoch=%d n_acc=%d); peer commit launched\n",
                                     r, ctl->epoch, n);
                        std::fflush(stderr);
                        CUDA_CHECK(cudaMemsetAsync(e->d_tp2_err, 1, 1, e->stream));
                        CUDA_CHECK(cudaMemcpyAsync(ctl->errs[r], e->d_tp2_err,
                                                   2 * sizeof(unsigned long long),
                                                   cudaMemcpyDeviceToHost, e->stream));
                        if (do_sync) CUDA_CHECK(cudaStreamSynchronize(e->stream));
                        return;
                    }
                    if (ctl->inject_skip_commit >= 0 && ctl->inject_skip_commit != r) {
                        std::fprintf(stderr, "[TP2][INJECT] rank%d commit launched (epoch=%d n_acc=%d); peer skipped; controller will roll both ranks back to the confirmed prefix\n",
                                     r, ctl->epoch, n);
                        std::fflush(stderr);
                    }
                    if (tree) {
                        CUDA_CHECK(cudaMemcpyAsync(e->d_commit_path, ctl->cpath,
                                                   8 * sizeof(int8_t), cudaMemcpyHostToDevice, e->stream));
                    }
                    cudaGraphExec_t g = (n >= 1 && n <= 8)
                        ? (tree ? e->graph_commit_tree[n - 1] : e->graph_commit[n - 1]) : nullptr;
                    if (e->sm75_eager_verify || g == nullptr)
                        e->tp2_commit_verify_state_body(n, e->d_pos, 0, tree);
                    else
                        CUDA_CHECK(cudaGraphLaunch(g, e->stream));
                    {
                        static const bool inject_c = []() {
                            const char* v = std::getenv("Q4SM_TP2_INJECT_ERR_AFTER_COMMIT");
                            return v != nullptr && std::strcmp(v, "1") == 0;
                        }();
                        if (inject_c && r == 1)
                            CUDA_CHECK(cudaMemsetAsync(e->d_tp2_err, 1, 1, e->stream));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(ctl->errs[r], e->d_tp2_err,
                                               2 * sizeof(unsigned long long),
                                               cudaMemcpyDeviceToHost, e->stream));
                    if (do_sync) CUDA_CHECK(cudaStreamSynchronize(e->stream));
                };
                for (;;) {
                    int cmd = CMD_NONE;
                    {
                        std::unique_lock<std::mutex> lk(sync.m);
                        sync.cv.wait(lk, [&]() { return sync.quit || sync.gen != seen; });
                        if (sync.quit) break;
                        seen = sync.gen;
                        cmd = sync.cmd;
                    }
                    if (cmd == CMD_PREFILL) {
                        run_prefill_body(false);
                    } else if (cmd == CMD_RECOVER_PREFILL) {
                        run_prefill_body(true);
                    } else if (cmd == CMD_DRAFT) {
                        if (r == 1) run_draft_body();
                    } else if (cmd == CMD_VERIFY) {
                        int T = ctl->T_exec;
                        bool sparse = (ctl->sparse != 0);
                        bool tree = (ctl->tree != 0);
                        bool sample = (ctl->use_sampling != 0);
                        CUDA_CHECK(cudaMemcpyAsync(e->d_pos, &ctl->base_pos, sizeof(int),
                                                   cudaMemcpyHostToDevice, e->stream));
                        CUDA_CHECK(cudaMemcpyAsync(e->d_tok_ids, ctl->tok, 8 * sizeof(int64_t),
                                                   cudaMemcpyHostToDevice, e->stream));
                        if (tree) {
                            CUDA_CHECK(cudaMemcpyAsync(e->d_tree_spec, &ctl->tree_spec,
                                                       sizeof(TreeSpecIQ), cudaMemcpyHostToDevice, e->stream));
                        }
                        cudaGraphExec_t g = nullptr;
                        if (tree) {
                            if      (T == 4) g = e->graph_t4_tree_dense;
                            else if (T == 6) g = e->graph_t6_tree_dense;
                            else if (T == 8) g = e->graph_t8_tree_dense;
                        } else if (sample) {
                            if      (T == 1) g = sparse ? e->graph_t1v_sparse_s : e->graph_t1v_dense_s;
                            else if (T == 2) g = sparse ? e->graph_t2_sparse_s  : e->graph_t2_dense_s;
                            else if (T == 4) g = sparse ? e->graph_t4_sparse_s  : e->graph_t4_dense_s;
                            else if (T == 6) g = sparse ? e->graph_t6_sparse_s  : e->graph_t6_dense_s;
                            else if (T == 8) g = sparse ? e->graph_t8_sparse_s  : e->graph_t8_dense_s;
                        } else if (T == 1) {
                            g = sparse ? e->graph_t1v_sparse : e->graph_t1v_dense;
                        } else if (T == 2) {
                            g = sparse ? e->graph_t2_sparse : e->graph_t2_dense;
                        } else if (T == 4) {
                            g = sparse ? e->graph_t4_sparse : e->graph_t4_dense;
                        } else if (T == 6) {
                            g = sparse ? e->graph_t6_sparse : e->graph_t6_dense;
                        } else if (T == 8) {
                            g = sparse ? e->graph_t8_sparse : e->graph_t8_dense;
                        }
                        if (e->sm75_eager_verify || g == nullptr)
                            e->forward_target_body(T, true, sparse, e->d_pos, 0, true, tree, false, nullptr, 0, sample);
                        else
                            CUDA_CHECK(cudaGraphLaunch(g, e->stream));
                        if (sample) {
                            CUDA_CHECK(cudaMemcpyAsync(ctl->topk_v[r], e->d_topk_v,
                                                       (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(float),
                                                       cudaMemcpyDeviceToHost, e->stream));
                            CUDA_CHECK(cudaMemcpyAsync(ctl->topk_i[r], e->d_topk_i,
                                                       (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(int),
                                                       cudaMemcpyDeviceToHost, e->stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(ctl->verify_ids[r], e->d_out_ids,
                                                       (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, e->stream));
                        }
                        {
                            static const bool inject_v = []() {
                                const char* v = std::getenv("Q4SM_TP2_INJECT_ERR_AFTER_VERIFY");
                                return v != nullptr && std::strcmp(v, "1") == 0;
                            }();
                            if (inject_v && r == 1)
                                CUDA_CHECK(cudaMemsetAsync(e->d_tp2_err, 1, 1, e->stream));
                        }
                        CUDA_CHECK(cudaMemcpyAsync(ctl->errs[r], e->d_tp2_err,
                                                   2 * sizeof(unsigned long long),
                                                   cudaMemcpyDeviceToHost, e->stream));
                        CUDA_CHECK(cudaMemcpyAsync(&ctl->seq_after[r], e->d_tp2_cur_seq,
                                                   sizeof(unsigned long long),
                                                   cudaMemcpyDeviceToHost, e->stream));
                        CUDA_CHECK(cudaStreamSynchronize(e->stream));
                    } else if (cmd == CMD_COMMIT_DRAFT) {
                        bool with_draft = (r == 1 && ctl->draft_next != 0);
                        run_commit_body(!with_draft);
                        if (with_draft) run_draft_body();
                    } else if (cmd == CMD_NOSPEC_STEP) {
                        bool sparse = (ctl->sparse != 0);
                        bool sample = (ctl->use_sampling != 0);
                        CUDA_CHECK(cudaMemcpyAsync(e->d_tok_ids, &ctl->tok[0], sizeof(int64_t),
                                                   cudaMemcpyHostToDevice, e->stream));
                        CUDA_CHECK(cudaMemcpyAsync(e->d_pos, &ctl->base_pos, sizeof(int),
                                                   cudaMemcpyHostToDevice, e->stream));
                        cudaGraphExec_t g = sample
                            ? (sparse ? e->graph_t1_sparse_s : e->graph_t1_dense_s)
                            : (sparse ? e->graph_t1_sparse   : e->graph_t1_dense);
                        if (g != nullptr)
                            CUDA_CHECK(cudaGraphLaunch(g, e->stream));
                        else
                            e->forward_target_body(1, false, sparse, e->d_pos, 0, true, false, false, nullptr, 0, sample);
                        if (sample) {
                            CUDA_CHECK(cudaMemcpyAsync(ctl->topk_v[r], e->d_topk_v,
                                                       q4_sample::SAMPLE_TOPK * sizeof(float),
                                                       cudaMemcpyDeviceToHost, e->stream));
                            CUDA_CHECK(cudaMemcpyAsync(ctl->topk_i[r], e->d_topk_i,
                                                       q4_sample::SAMPLE_TOPK * sizeof(int),
                                                       cudaMemcpyDeviceToHost, e->stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(&ctl->verify_ids[r][0], e->d_out_ids,
                                                       sizeof(int64_t), cudaMemcpyDeviceToHost, e->stream));
                        }
                        CUDA_CHECK(cudaMemcpyAsync(ctl->errs[r], e->d_tp2_err,
                                                   2 * sizeof(unsigned long long),
                                                   cudaMemcpyDeviceToHost, e->stream));
                        CUDA_CHECK(cudaMemcpyAsync(&ctl->seq_after[r], e->d_tp2_cur_seq,
                                                   sizeof(unsigned long long),
                                                   cudaMemcpyDeviceToHost, e->stream));
                        CUDA_CHECK(cudaStreamSynchronize(e->stream));
                    }
                    {
                        std::lock_guard<std::mutex> lk(sync.m);
                        sync.done[r] = seen;
                        sync.cv.notify_all();
                    }
                }
            });
        }
        workers_started = true;
    }

    void stop_workers() {
        if (!workers_started) return;
        {
            std::lock_guard<std::mutex> lk(sync.m);
            sync.quit = true;
            sync.cv.notify_all();
        }
        for (int r = 0; r < 2; ++r) {
            if (thr[r].joinable()) thr[r].join();
        }
        workers_started = false;
    }

    bool dispatch_phase(int cmd) {
        std::unique_lock<std::mutex> lk(sync.m);
        if (sync.quit) return false;
        sync.cmd = cmd;
        uint64_t g = ++sync.gen;
        sync.cv.notify_all();
        sync.cv.wait(lk, [&]() { return sync.done[0] >= g && sync.done[1] >= g; });
        return true;
    }

    void fail_fatal(const char* what) {
        // Log to stderr and exit without writing ERR on stdout so serve.py sees
        // EOF/non-zero exit -> HTTP 500 server_error and never treats a fatal
        // rank/exchange fault as HTTP 400 or reuses the dying child.
        std::fprintf(stderr, "ERROR: [TP2] fatal: %s\n", what ? what : "unknown");
        std::fflush(stderr);
        stop_workers();
        std::exit(1);
    }

    void check_topk_match_or_abort(int T, const char* where) {
        const size_t n = (size_t)T * q4_sample::SAMPLE_TOPK;
        if (std::memcmp(h_ctl->topk_v[0], h_ctl->topk_v[1], n * sizeof(float)) != 0 ||
            std::memcmp(h_ctl->topk_i[0], h_ctl->topk_i[1], n * sizeof(int)) != 0) {
            for (size_t j = 0; j < n; ++j) {
                if (h_ctl->topk_i[0][j] != h_ctl->topk_i[1][j] ||
                    std::memcmp(&h_ctl->topk_v[0][j], &h_ctl->topk_v[1][j], sizeof(float)) != 0) {
                    std::fprintf(stderr, "ERROR: [TP2] %s topk64 mismatch at idx %zu: "
                                         "rank0=(%.8g,%d) rank1=(%.8g,%d)\n",
                                 where, j, h_ctl->topk_v[0][j], h_ctl->topk_i[0][j],
                                 h_ctl->topk_v[1][j], h_ctl->topk_i[1][j]);
                    break;
                }
            }
            std::fflush(stderr);
            fail_fatal(where);
        }
    }

    void init() {
        Qwen4IQEngine* r0 = ranks[0];
        Qwen4IQEngine* r1 = ranks[1];
        if (!r0 || !r1 || !r0->tp2_mode || !r1->tp2_mode || r0->tp2_rank != 0 || r1->tp2_rank != 1 ||
            r0->cuda_device != 0 || r1->cuda_device != 1) {
            std::fprintf(stderr, "ERROR: [TP2] invalid rank engines/devices\n");
            std::exit(1);
        }
        if (r0->max_seq != 65536 || r1->max_seq != 65536 || r0->kv_mode != 1 || r1->kv_mode != 1 ||
            r0->pf_chunk != 64 || r1->pf_chunk != 64) {
            std::fprintf(stderr, "ERROR: [TP2] unsupported rank configuration\n");
            std::exit(1);
        }
        if (r0->ple_direct_mode != r1->ple_direct_mode) {
            std::fprintf(stderr, "ERROR: [TP2] rank0/rank1 PLE direct-I/O mode mismatch\n");
            std::exit(1);
        }
        const bool direct_io = r0->ple_direct_mode;
        if (direct_io) {
            ranks[0]->tp2_ple_gate = &ple_gate;
            ranks[1]->tp2_ple_gate = &ple_gate;
        }
        nodes[0] = gpu_numa_node_for_device(0);
        nodes[1] = gpu_numa_node_for_device(1);
        if (nodes[0] < 0 || nodes[1] < 0) {
            std::fprintf(stderr, "ERROR: [TP2] cannot resolve GPU NUMA nodes from PCI sysfs\n");
            std::exit(1);
        }
        int can01 = 0, can10 = 0;
        CUDA_CHECK(cudaSetDevice(0));
        if (cudaDeviceCanAccessPeer(&can01, 0, 1) != cudaSuccess) { (void)cudaGetLastError(); can01 = 0; }
        CUDA_CHECK(cudaSetDevice(1));
        if (cudaDeviceCanAccessPeer(&can10, 1, 0) != cudaSuccess) { (void)cudaGetLastError(); can10 = 0; }
        if (!can01 || !can10) {
            std::fprintf(stderr, "ERROR: [TP2] peer access unavailable (can01=%d can10=%d)\n", can01, can10);
            std::exit(1);
        }
        CUDA_CHECK(cudaSetDevice(0));
        cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
        if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e0 = cudaSuccess; }
        CUDA_CHECK(cudaSetDevice(1));
        cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
        if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); e1 = cudaSuccess; }
        if (e0 != cudaSuccess || e1 != cudaSuccess) {
            std::fprintf(stderr, "ERROR: [TP2] cudaDeviceEnablePeerAccess failed (e0=%s e1=%s)\n",
                         cudaGetErrorString(e0), cudaGetErrorString(e1));
            std::exit(1);
        }
        int nat01 = 0, nat10 = 0;
        CUDA_CHECK(cudaSetDevice(0));
        {
            cudaError_t ne = cudaDeviceGetP2PAttribute(&nat01, cudaDevP2PAttrNativeAtomicSupported, 0, 1);
            if (ne != cudaSuccess) { (void)cudaGetLastError(); nat01 = 0; }
        }
        CUDA_CHECK(cudaSetDevice(1));
        {
            cudaError_t ne = cudaDeviceGetP2PAttribute(&nat10, cudaDevP2PAttrNativeAtomicSupported, 1, 0);
            if (ne != cudaSuccess) { (void)cudaGetLastError(); nat10 = 0; }
        }
        if (!nat01 || !nat10) {
            std::fprintf(stderr, "ERROR: [TP2] P2P native atomics unsupported (0->1=%d 1->0=%d); "
                                 "system-scope exchange fast path requires native atomics\n", nat01, nat10);
            std::exit(1);
        }
        p2p_enabled = true;
        ranks[0]->tp2_peer_inbox = ranks[1]->d_tp2_inbox;
        ranks[0]->tp2_peer_ready = ranks[1]->d_tp2_ready;
        ranks[0]->tp2_peer_consumed = ranks[1]->d_tp2_consumed;
        ranks[1]->tp2_peer_inbox = ranks[0]->d_tp2_inbox;
        ranks[1]->tp2_peer_ready = ranks[0]->d_tp2_ready;
        ranks[1]->tp2_peer_consumed = ranks[0]->d_tp2_consumed;
        ranks[0]->tp2_peer_sk2_part = ranks[1]->d_sk2_part;
        ranks[1]->tp2_peer_sk2_part = ranks[0]->d_sk2_part;
        ranks[0]->tp2_peer_dn_full = ranks[1]->d_tp2_dn_full;
        ranks[1]->tp2_peer_dn_full = ranks[0]->d_tp2_dn_full;
        ranks[0]->tp2_peer_ple_emb = ranks[1]->d_ple_emb;
        ranks[1]->tp2_peer_ple_emb = ranks[0]->d_ple_emb;
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaMemsetAsync(ranks[r]->d_tp2_ready, 0, TP2_INBOX_SLOTS * sizeof(uint64_t), ranks[r]->stream));
            CUDA_CHECK(cudaMemsetAsync(ranks[r]->d_tp2_consumed, 0, TP2_INBOX_SLOTS * sizeof(uint64_t), ranks[r]->stream));
            CUDA_CHECK(cudaMemsetAsync(ranks[r]->d_tp2_seq, 0, sizeof(uint64_t), ranks[r]->stream));
            CUDA_CHECK(cudaMemsetAsync(ranks[r]->d_tp2_cur_seq, 0, sizeof(uint64_t), ranks[r]->stream));
            CUDA_CHECK(cudaMemsetAsync(ranks[r]->d_tp2_err, 0, 2 * sizeof(unsigned long long), ranks[r]->stream));
            CUDA_CHECK(cudaStreamSynchronize(ranks[r]->stream));
        }
        const bool dflash_mode = r1->has_dflash;
        this->dflash_mode = dflash_mode;
        if (dflash_mode) {
            if (r0->has_dflash || !r0->tp2_verify_only || r1->tp2_verify_only) {
                std::fprintf(stderr, "ERROR: [TP2] dflash mode requires drafter on rank1 only and "
                                     "verify-only rank0 (r0.has_df=%d r0.verify=%d r1.has_df=%d r1.verify=%d)\n",
                             (int)r0->has_dflash, (int)r0->tp2_verify_only,
                             (int)r1->has_dflash, (int)r1->tp2_verify_only);
                std::exit(1);
            }
            if (!r0->d_tree_spec || !r0->d_commit_path || !r1->d_tree_spec || !r1->d_commit_path) {
                std::fprintf(stderr, "ERROR: [TP2] dflash mode missing tree/commit buffers\n");
                std::exit(1);
            }
            if (!r0->d_embed || !r1->d_embed) {
                std::fprintf(stderr, "ERROR: [TP2] dflash mode requires local embedding mapping on both ranks\n");
                std::exit(1);
            }
            if (r0->sm75_teach_mode || r1->sm75_teach_mode) {
                std::fprintf(stderr, "ERROR: [TP2] dflash mode does not support Q4SM_SM75_TEACH\n");
                std::exit(1);
            }
            if (r0->use_tree || r1->use_tree || r0->df_conf_thresh > 0.0f || r1->df_conf_thresh > 0.0f) {
                std::fprintf(stderr, "ERROR: [TP2] dflash mode supports sm75 linear/leaf verify only "
                                     "(use_tree=%d/%d df_conf=%.3f/%.3f)\n",
                             (int)r0->use_tree, (int)r1->use_tree,
                             r0->df_conf_thresh, r1->df_conf_thresh);
                std::exit(1);
            }
            if (r0->sm75_verify_T != r1->sm75_verify_T ||
                r0->sm75_conf_T_mode != r1->sm75_conf_T_mode ||
                r0->sm75_leaf_mode != r1->sm75_leaf_mode ||
                r0->sm75_eager_verify != r1->sm75_eager_verify ||
                r0->tp2_no_leaf_gdn != r1->tp2_no_leaf_gdn ||
                r0->tp2_no_lm_prefetch != r1->tp2_no_lm_prefetch ||
                r0->tp2_no_fuse_draft != r1->tp2_no_fuse_draft ||
                r0->sm75_no_extra_mode != r1->sm75_no_extra_mode ||
                r0->df_vocab_limit != r1->df_vocab_limit) {
                std::fprintf(stderr, "ERROR: [TP2] rank0/rank1 verify policy mismatch\n");
                std::exit(1);
            }
            if (r1->d_df_lm_q4 == nullptr) {
                std::fprintf(stderr, "ERROR: [TP2] rank1 DFlash2 Q4 LM-head missing (make_df_lm_q4)\n");
                std::exit(1);
            }
        } else if (r0->tp2_verify_only || r1->tp2_verify_only || r0->has_dflash || r1->has_dflash) {
            std::fprintf(stderr, "ERROR: [TP2] inconsistent nospec engines "
                                 "(r0.verify=%d r0.has_df=%d r1.verify=%d r1.has_df=%d)\n",
                         (int)r0->tp2_verify_only, (int)r0->has_dflash,
                         (int)r1->tp2_verify_only, (int)r1->has_dflash);
            std::exit(1);
        }
        if (r0->enable_sampling != r1->enable_sampling) {
            std::fprintf(stderr, "ERROR: [TP2] rank0/rank1 enable_sampling mismatch (%d vs %d)\n",
                         (int)r0->enable_sampling, (int)r1->enable_sampling);
            std::exit(1);
        }
        if (r0->enable_sampling && (!r0->w_lm_head.is_s8tc || !r1->w_lm_head.is_s8tc)) {
            std::fprintf(stderr, "ERROR: [TP2] sampling requires packed s8tc lm_head on both ranks\n");
            std::exit(1);
        }

        if (!h_ctl) {
            CUDA_CHECK(cudaHostAlloc(&h_ctl, sizeof(Tp2DfControl), cudaHostAllocDefault));
            std::memset(h_ctl, 0, sizeof(Tp2DfControl));
            h_ctl->inject_skip_commit = -1;
        }
        // Paired eager warmup with both ranks executing the same sequence, so
        // every exchange rendezvous has a peer and no capture-time warmup ever
        // waits alone. Capture itself only records kernels (no execution).
        {
            int64_t dummy[128];
            for (int i = 0; i < 128; ++i) dummy[i] = 1;
            struct WarmSpec { int T; bool verify; bool sparse; bool tree; bool lm_sample; };
            std::vector<WarmSpec> specs;
            specs.push_back({1, false, false, false, false});
            specs.push_back({1, false, true,  false, false});
            if (r0->enable_sampling) {
                specs.push_back({1, false, false, false, true});
                specs.push_back({1, false, true,  false, true});
            }
            if (dflash_mode) {
                specs.push_back({1, true, false, false, false});
                specs.push_back({1, true, true,  false, false});
                for (int T : {2, 4, 6, 8}) {
                    specs.push_back({T, true, false, false, false});
                    specs.push_back({T, true, true,  false, false});
                }
                if (r0->enable_sampling) {
                    specs.push_back({1, true, false, false, true});
                    specs.push_back({1, true, true,  false, true});
                    for (int T : {2, 4, 6, 8}) {
                        specs.push_back({T, true, false, false, true});
                        specs.push_back({T, true, true,  false, true});
                    }
                }
                for (int T : {4, 6, 8}) specs.push_back({T, true, false, true, false});
            }
            std::thread t0([&]() {
                if (pp2_bind_thread_to_numa_node(nodes[0], "tp2 rank0 warmup", false) < 0) std::exit(1);
                CUDA_CHECK(cudaSetDevice(0));
                Qwen4IQEngine* e = ranks[0];
                CUDA_CHECK(cudaMemcpyAsync(e->d_tok_ids, dummy, (size_t)e->max_verify_T * sizeof(int64_t),
                                           cudaMemcpyHostToDevice, e->stream));
                int z = 0;
                CUDA_CHECK(cudaMemcpyAsync(e->d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, e->stream));
                if (e->d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, e->stream>>>(e->d_tree_spec);
                for (const auto& sp : specs)
                    e->forward_target_body(sp.T, sp.verify, sp.sparse, e->d_pos, 0, true, sp.tree,
                                           false, nullptr, 0, sp.lm_sample);
                CUDA_CHECK(cudaStreamSynchronize(e->stream));
            });
            std::thread t1([&]() {
                if (pp2_bind_thread_to_numa_node(nodes[1], "tp2 rank1 warmup", false) < 0) std::exit(1);
                CUDA_CHECK(cudaSetDevice(1));
                Qwen4IQEngine* e = ranks[1];
                CUDA_CHECK(cudaMemcpyAsync(e->d_tok_ids, dummy, (size_t)e->max_verify_T * sizeof(int64_t),
                                           cudaMemcpyHostToDevice, e->stream));
                int z = 0;
                CUDA_CHECK(cudaMemcpyAsync(e->d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, e->stream));
                if (e->d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, e->stream>>>(e->d_tree_spec);
                for (const auto& sp : specs)
                    e->forward_target_body(sp.T, sp.verify, sp.sparse, e->d_pos, 0, true, sp.tree,
                                           false, nullptr, 0, sp.lm_sample);
                CUDA_CHECK(cudaStreamSynchronize(e->stream));
            });
            t0.join(); t1.join();
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaMemcpyAsync(ranks[r]->h_tp2_err_pin, ranks[r]->d_tp2_err,
                                           2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                           ranks[r]->stream));
                CUDA_CHECK(cudaStreamSynchronize(ranks[r]->stream));
                ranks[r]->tp2_check_err_host("paired warmup");
            }
            if (dflash_mode) {
                CUDA_CHECK(cudaSetDevice(1));
                Qwen4IQEngine* e = ranks[1];
                int z = 0; int64_t one = 1;
                CUDA_CHECK(cudaMemcpyAsync(e->d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, e->stream));
                CUDA_CHECK(cudaMemcpyAsync(e->d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, e->stream));
                e->dflash2_draft_body(e->d_df_ctx_len, 0);
                CUDA_CHECK(cudaStreamSynchronize(e->stream));
            }
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                ranks[r]->reset_state();
            }
        }
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(ranks[r]->cuda_device));
            ranks[r]->tp2_capture_no_warmup = true;
            ranks[r]->capture_graphs();
        }
        if (!direct_io && (!ranks[0]->graph_t1_dense || !ranks[0]->graph_t1_sparse ||
            !ranks[1]->graph_t1_dense || !ranks[1]->graph_t1_sparse)) {
            std::fprintf(stderr, "ERROR: [TP2] per-rank T1 graphs missing after capture\n");
            std::exit(1);
        }
        if (r0->enable_sampling && !direct_io) {
            if (!ranks[0]->graph_t1_dense_s || !ranks[0]->graph_t1_sparse_s ||
                !ranks[1]->graph_t1_dense_s || !ranks[1]->graph_t1_sparse_s) {
                std::fprintf(stderr, "ERROR: [TP2] per-rank T1 sampling graphs missing after capture\n");
                std::exit(1);
            }
        }
        if (dflash_mode) {
            // EXP-013 P1-3: with Q4SM_SM75_EAGER_VERIFY=1 capture_graphs()
            // deliberately skips verify/tree/commit graphs and CMD_VERIFY /
            // CMD_COMMIT_DRAFT fall back to eager bodies on both ranks. Only the
            // T1 ns graphs (checked above) and the rank1 draft graph are
            // mandatory then. Rank policies are enforced equal above.
            if (!ranks[0]->sm75_eager_verify && !direct_io) {
                for (int r = 0; r < 2; ++r) {
                    Qwen4IQEngine* e = ranks[r];
                    if (!e->graph_t1v_dense || !e->graph_t1v_sparse ||
                        !e->graph_t2_dense || !e->graph_t2_sparse ||
                        !e->graph_t4_dense || !e->graph_t4_sparse ||
                        !e->graph_t6_dense || !e->graph_t6_sparse ||
                        !e->graph_t8_dense || !e->graph_t8_sparse ||
                        !e->graph_t4_tree_dense || !e->graph_t6_tree_dense || !e->graph_t8_tree_dense) {
                        std::fprintf(stderr, "ERROR: [TP2] rank%d verify/tree graphs missing after capture\n", r);
                        std::exit(1);
                    }
                    if (e->enable_sampling) {
                        if (!e->graph_t1v_dense_s || !e->graph_t1v_sparse_s ||
                            !e->graph_t2_dense_s  || !e->graph_t2_sparse_s  ||
                            !e->graph_t4_dense_s  || !e->graph_t4_sparse_s  ||
                            !e->graph_t6_dense_s  || !e->graph_t6_sparse_s  ||
                            !e->graph_t8_dense_s  || !e->graph_t8_sparse_s) {
                            std::fprintf(stderr, "ERROR: [TP2] rank%d verify sampling graphs missing after capture\n", r);
                            std::exit(1);
                        }
                    }
                    for (int n = 0; n < 8; ++n) {
                        if (!e->graph_commit[n] || !e->graph_commit_tree[n]) {
                            std::fprintf(stderr, "ERROR: [TP2] rank%d commit graphs missing after capture\n", r);
                            std::exit(1);
                        }
                    }
                }
            }
            if (!direct_io && !ranks[1]->graph_df_draft) {
                std::fprintf(stderr, "ERROR: [TP2] rank1 DFlash2 draft graph missing after capture\n");
                std::exit(1);
            }
        }
        start_workers();
        for (int d = 0; d < 2; ++d) {
            CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            std::printf("[TP2] VRAM after graphs device=%d used=%.2f/%.2f GiB free=%.2f GiB\n",
                        d, (total_b - free_b) / 1073741824.0,
                        total_b / 1073741824.0, free_b / 1073741824.0);
        }
        std::printf("[TP2] transport: direct push NVLink (system-scope 64-bit release/acquire; "
                    "2 pairs x 2 slots; per-rank graphs; nodes=%d/%d; native_atomics=%d/%d)\n",
                    nodes[0], nodes[1], nat01, nat10);
        std::fflush(stdout);
    }

    std::vector<int64_t> generate_spec(const std::vector<int64_t>& prompt_ids, int max_new,
                                       const std::vector<int64_t>& stop_ids, double& pf_sec,
                                       double& dec_sec, double& avg_accept, bool stream_tokens = false) {
        if (!dflash_mode) {
            std::fprintf(stderr, "ERROR: [TP2] generate_spec requires dflash mode\n");
            std::exit(1);
        }
        if (!h_ctl || !workers_started) {
            std::fprintf(stderr, "ERROR: [TP2] control slot or persistent workers not initialized\n");
            std::exit(1);
        }
        pf_sec = 0.0; dec_sec = 1e-9; avg_accept = 1.0;
        if (max_new < 1 || prompt_ids.empty()) return {};
        Qwen4IQEngine* r0 = ranks[0];
        Qwen4IQEngine* r1 = ranks[1];
        const q4_sample::SampleConfig sample_cfg = r0->sample_cfg;
        if (r1->sample_cfg.temp != sample_cfg.temp ||
            r1->sample_cfg.top_p != sample_cfg.top_p ||
            r1->sample_cfg.top_k != sample_cfg.top_k ||
            r1->sample_cfg.seed != sample_cfg.seed) {
            std::fprintf(stderr, "ERROR: [TP2] rank0/rank1 sample_cfg mismatch\n");
            fail_fatal("sample_cfg mismatch");
        }
        const bool use_sampling = (r0->enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        Tp2DfControl* ctl = h_ctl;
        std::memset(ctl, 0, sizeof(*ctl));
        ctl->inject_skip_commit = -1;  // memset would leave rank0; -1 = none
        ctl->use_sampling = use_sampling ? 1 : 0;
        const int max_seq = r0->max_seq;
        const int max_verify_T = r0->max_verify_T;
        active_prompt = &prompt_ids;

        // EXP-013 opt profiling (env-gated, off by default): wall time the
        // main thread spends in each paired phase (worker execution + sync
        // wakeups), verify split by T_exec.
        const bool ph_timing = []() {
            const char* v = std::getenv("Q4SM_TP2_PHASE_TIMING");
            return v != nullptr && std::strcmp(v, "1") == 0;
        }();
        // EXP-013 P0-4 honest partial-commit recovery test (env-gated, off by default).
        const int inject_skip_window = []() {
            const char* v = std::getenv("Q4SM_TP2_INJECT_SKIP_COMMIT_WINDOW");
            return v != nullptr ? std::atoi(v) : -1;
        }();
        const int inject_skip_rank = []() {
            const char* v = std::getenv("Q4SM_TP2_INJECT_SKIP_COMMIT_RANK");
            return v != nullptr ? std::atoi(v) : 1;
        }();
        bool inject_fired = false;
        double ph_ms[8] = {0};
        long ph_n[8] = {0};
        double ph_verify_T_ms[9] = {0};
        long ph_verify_T_n[9] = {0};
        long ph_draft_next_n = 0;
        auto print_phase_timing = [&]() {
            if (!ph_timing) return;
            auto avg = [&](double s, long n) { return n > 0 ? s / (double)n : 0.0; };
            std::fprintf(stderr,
                "[TP2][PHASE] prefill=%.3fms draft=%.3fms/n=%ld verify=%.3fms/n=%ld commit_draft=%.3fms/n=%ld n_draft_next=%ld | verify by T:",
                avg(ph_ms[CMD_PREFILL], ph_n[CMD_PREFILL]),
                avg(ph_ms[CMD_DRAFT], ph_n[CMD_DRAFT]), ph_n[CMD_DRAFT],
                avg(ph_ms[CMD_VERIFY], ph_n[CMD_VERIFY]), ph_n[CMD_VERIFY],
                avg(ph_ms[CMD_COMMIT_DRAFT], ph_n[CMD_COMMIT_DRAFT]), ph_n[CMD_COMMIT_DRAFT],
                ph_draft_next_n);
            for (int T = 1; T <= 8; ++T)
                if (ph_verify_T_n[T] > 0)
                    std::fprintf(stderr, " T%d=%.3fms/n%ld", T, avg(ph_verify_T_ms[T], ph_verify_T_n[T]), ph_verify_T_n[T]);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        };
        auto run_phase = [&](int cmd) -> bool {
            double ph_t0 = ph_timing ? now_sec() : 0.0;
            if (!dispatch_phase(cmd)) return false;
            if (ph_timing) {
                double dt_ms = (now_sec() - ph_t0) * 1e3;
                if (cmd >= 0 && cmd < 8) { ph_ms[cmd] += dt_ms; ph_n[cmd]++; }
                if (cmd == CMD_VERIFY && ctl->T_exec >= 0 && ctl->T_exec < 9) {
                    ph_verify_T_ms[ctl->T_exec] += dt_ms;
                    ph_verify_T_n[ctl->T_exec]++;
                }
                if (cmd == CMD_COMMIT_DRAFT && ctl->draft_next != 0) ph_draft_next_n++;
            }
            return true;
        };
        auto fail_abort = [&](const char* what) {
            std::fprintf(stderr, "ERROR: [TP2] dflash transaction abort: %s (host state held at last confirmed prefix; process exits, no tokens published)\n", what);
            std::fflush(stderr);
            active_prompt = nullptr;
            fail_fatal(what);
        };
        auto check_errs = [&](const char* where) {
            if (ctl->errs[0][0] || ctl->errs[0][1] || ctl->errs[1][0] || ctl->errs[1][1]) {
                std::fprintf(stderr, "ERROR: [TP2] exchange failure/timeout at %s "
                                     "(r0=%llu/%llu r1=%llu/%llu); aborting without advancing host state or publishing tokens\n",
                             where, ctl->errs[0][0], ctl->errs[0][1],
                             ctl->errs[1][0], ctl->errs[1][1]);
                std::fflush(stderr);
                fail_abort(where);
            }
        };

        auto choose_common_prefix = [&]() {
            const int common_pos = r0->prefix_cache.common_prefix_pos(r1->prefix_cache, prompt_ids,
                r0->prefix_cache_resident_ids, r1->prefix_cache_resident_ids,
                (int)prompt_ids.size(), r0->has_dflash, r1->has_dflash);
            r0->forced_prefix_pos = common_pos;
            r1->forced_prefix_pos = common_pos;
        };
        double t0 = now_sec();
        choose_common_prefix();
        run_phase(CMD_PREFILL);
        pf_sec = now_sec() - t0;
        // Adjudicate both ranks' prefill status before the anchor is issued.
        check_errs("prefill");
        if (ctl->seq_after[0] != ctl->seq_after[1]) {
            std::fprintf(stderr, "ERROR: [TP2] prefill seq mismatch rank0=%llu rank1=%llu\n",
                         (unsigned long long)ctl->seq_after[0],
                         (unsigned long long)ctl->seq_after[1]);
            fail_abort("prefill seq mismatch");
        }
        unsigned long long prefill_seq[2] = {ctl->seq_after[0], ctl->seq_after[1]};
        int64_t anchor = 0;
        if (use_sampling) {
            check_topk_match_or_abort(1, "prefill");
            anchor = q4_sample::sample_from_dist(
                q4_sample::build_sample_dist(ctl->topk_v[0], ctl->topk_i[0], sample_cfg), rng);
        } else {
            anchor = ctl->anchor_out[0];
            if (ctl->anchor_out[0] != ctl->anchor_out[1]) {
                std::fprintf(stderr, "ERROR: [TP2] prefill rank0/rank1 anchor mismatch (%lld vs %lld)\n",
                             (long long)ctl->anchor_out[0], (long long)ctl->anchor_out[1]);
                fail_abort("prefill anchor mismatch");
            }
        }
        const std::mt19937_64 rng_after_prefill = rng;
        int cur_pos = (int)prompt_ids.size();
        if (r0->cur_pos != cur_pos || r1->cur_pos != cur_pos) {
            std::fprintf(stderr, "ERROR: [TP2] prefill cur_pos mismatch (%d/%d expected %d)\n",
                         r0->cur_pos, r1->cur_pos, cur_pos);
            fail_abort("prefill cur_pos mismatch");
        }
        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) {
            return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
        };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { std::printf("T %lld\n", (long long)anchor); std::fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) {
            active_prompt = nullptr;
            print_phase_timing();
            dec_sec = 1e-9; avg_accept = 1.0;
            return out;
        }

        std::vector<int> df_extra_tiles;
        std::unordered_set<int> df_extra_tile_set;
        bool df_extra_dirty = true;
        const bool df_extra_on = r1->has_dflash && r1->is_sm75 && r1->df_vocab_limit > 0 &&
            r1->df_vocab_limit < VOCAB_SIZE && r1->d_df_extra_tiles != nullptr &&
            r1->d_df_num_extra != nullptr;
        auto add_df_extra = [&](int64_t tok) {
            if (!df_extra_on || r1->sm75_no_extra_mode) return;
            if (tok < r1->df_vocab_limit || tok >= VOCAB_SIZE) return;
            if (tok >= 248032 && tok < 248096) return;
            int tile = (int)(tok >> 4);
            if (df_extra_tiles.size() < 512 && df_extra_tile_set.insert(tile).second) {
                df_extra_tiles.push_back(tile);
                df_extra_dirty = true;
            }
        };
        auto flush_df_extra = [&]() {
            if (!df_extra_on || !df_extra_dirty) return;
            int n = (int)df_extra_tiles.size();
            if (n > 0) std::memcpy(r1->h_df_extra_tiles, df_extra_tiles.data(), (size_t)n * sizeof(int));
            *r1->h_df_num_extra = n;
            ctl->extra_dirty = 1;
            df_extra_dirty = false;
        };
        for (int64_t t : prompt_ids) add_df_extra(t);
        add_df_extra(anchor);
        const std::vector<int> init_df_extra_tiles = df_extra_tiles;
        const std::unordered_set<int> init_df_extra_tile_set = df_extra_tile_set;
        bool replaying = false;
        std::vector<int64_t> replay_saved_out;

        const bool use_prompt_lookup = false;
        const bool leaf_bc = r1->is_sm75 && (r1->sm75_verify_T <= 0) && !r1->sm75_teach_mode &&
                             (r1->sm75_leaf_mode >= 1) && r1->has_dflash &&
                             !use_prompt_lookup && !use_sampling && r1->kv_mode == 1;
        const char* trace = std::getenv("Q4SM_SM75_TRACE_VERIFY");
        const bool trace_verify = trace && !std::strcmp(trace, "1");
        const char* ctrace_env = std::getenv("Q4SM_TP2_DF_TRACE");
        const bool ctl_trace = ctrace_env && !std::strcmp(ctrace_env, "1");
        int steps = 0, total_acc = 0;
        uint64_t stat_conf_T0[9];
        for (int t = 0; t < 9; ++t) stat_conf_T0[t] = r1->sm75_conf_T_counts[t];
        const uint64_t stat_leaf0 = r1->sm75_leaf_steps;
        const uint64_t stat_tree0 = r1->sm75_leaf_tree_steps;
        const uint64_t stat_side_sel0 = r1->sm75_leaf_side_selected;
        const uint64_t stat_side_acc_s0 = r1->sm75_leaf_side_accepted_steps;
        const uint64_t stat_side_acc_n0 = r1->sm75_leaf_side_accepted_nodes;
        int sm75_cur_T = (r1->sm75_verify_T <= 0) ? 4 : 8;
        double sm75_acc_ema = 0.0;
        int sm75_adapt_steps = 0;
        unsigned long long prev_seq[2] = {prefill_seq[0], prefill_seq[1]};
        double td0 = now_sec();
        bool have_draft = false;
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
#if defined(SIGUSR1)
            // Cancel strictly on the controller thread between complete paired
            // phases so both ranks never diverge mid-exchange (no deadlock/timeout).
            if (!replaying && q4_cancel_pending()) break;
#endif
            if (!have_draft) {
                ctl->extra_dirty = 0;
                flush_df_extra();
                ctl->epoch = steps;
                ctl->anchor = anchor;
                ctl->base_pos = cur_pos;
                ctl->leaf_sel_now = leaf_bc ? 1 : 0;
                if (!run_phase(CMD_DRAFT)) break;
            }
            have_draft = false;
            const int win_epoch = ctl->epoch;
            const int win_base = ctl->base_pos;
            const int64_t win_anchor = ctl->anchor;
            int64_t host_block[8];
            std::memcpy(host_block, ctl->draft_block, sizeof(host_block));
            int Tsel_raw = ctl->verify_len[0];
            int64_t draft_blk[8];
            std::memcpy(draft_blk, host_block, sizeof(draft_blk));
            bool leaf_tree_step = false;
            bool leaf_node_is_side[8] = {false,false,false,false,false,false,false,false};
            int leaf_side_selected_count = 0;
            int T_exec = 0, T_use = 0, step_T = 0;
            bool sparse_step = false;
            TreeSpecIQ tree_h{};
            auto prepare_linear = [&](int T_in) {
                bool sp = (cur_pos >= 2051);
                int Te = std::min(T_in, max_seq - cur_pos - 1);
                if (Te < 1) Te = 1;
                int Tu = sp ? Te : std::min(Te, 2051 - cur_pos);
                Tu = std::min(Tu, max_new - (int)out.size());
                if (Tu < 1) Tu = 1;
                T_exec = Te; T_use = Tu; sparse_step = sp;
            };
            if (leaf_bc) {
                int Tsel = Tsel_raw;
                if (!(Tsel == 2 || Tsel == 4 || Tsel == 6 || Tsel == 8)) Tsel = 8;
                int chosenT = 8;
                TreeSpecIQ th{};
                int64_t tree_tokens[8] = {0,0,0,0,0,0,0,0};
                bool has_side = false;
                bool node_is_side[8] = {false,false,false,false,false,false,false,false};
                leaf_build_tree(ctl->verify_len, host_block, r1->sm75_leaf_mode,
                                chosenT, th, tree_tokens, has_side, node_is_side);
                bool safe_bounds = (cur_pos + 8 <= 2051) &&
                                   (max_new - (int)out.size() >= 8) &&
                                   (cur_pos + 8 < max_seq);
                bool can_tree = has_side && (chosenT == 4 || chosenT == 6 || chosenT == 8) && safe_bounds;
                bool can_linear_chosen = (!has_side) && safe_bounds &&
                                          (chosenT == 2 || chosenT == 4 || chosenT == 6 || chosenT == 8);
                step_T = Tsel;
                if (can_tree) {
                    T_exec = chosenT; T_use = chosenT; step_T = chosenT;
                    sparse_step = false;
                    leaf_tree_step = true;
                    tree_h = th;
                    for (int k = 0; k < T_exec; ++k) {
                        draft_blk[k] = tree_tokens[k];
                        leaf_node_is_side[k] = node_is_side[k];
                        if (node_is_side[k]) leaf_side_selected_count++;
                    }
                } else if (can_linear_chosen) {
                    step_T = chosenT;
                    prepare_linear(chosenT);
                } else {
                    prepare_linear(Tsel);
                }
                r1->sm75_leaf_steps++;
                r1->sm75_conf_T_counts[step_T]++;
            } else {
                int T_req = (r1->sm75_verify_T > 0) ? r1->sm75_verify_T : sm75_cur_T;
                if (r1->sm75_conf_T_mode && r1->sm75_verify_T <= 0) {
                    int Tsel = Tsel_raw;
                    if (Tsel == 2 || Tsel == 4 || Tsel == 6 || Tsel == 8) {
                        T_req = Tsel;
                        r1->sm75_conf_T_counts[Tsel]++;
                    }
                }
                step_T = T_req;
                prepare_linear(T_req);
            }
            ctl->T_exec = T_exec;
            ctl->T_use = T_use;
            ctl->sparse = sparse_step ? 1 : 0;
            ctl->tree = leaf_tree_step ? 1 : 0;
            std::memcpy(ctl->tok, draft_blk, 8 * sizeof(int64_t));
            ctl->tree_spec = tree_h;
            if (!run_phase(CMD_VERIFY)) break;
            check_errs("verify");
            if (ctl->seq_after[0] != ctl->seq_after[1]) {
                std::fprintf(stderr, "ERROR: [TP2] verify seq mismatch rank0=%llu rank1=%llu\n",
                             (unsigned long long)ctl->seq_after[0],
                             (unsigned long long)ctl->seq_after[1]);
                fail_abort("verify seq mismatch");
            }
            {
                // One verify forward performs exactly 122 exchange meetings on
                // each rank (40 layers x O/GU/DN + PLE + LM); any other delta
                // means the ranks executed different meeting sequences.
                unsigned long long dsq0 = ctl->seq_after[0] - prev_seq[0];
                unsigned long long dsq1 = ctl->seq_after[1] - prev_seq[1];
                if (dsq0 != 122 || dsq1 != 122) {
                    std::fprintf(stderr, "ERROR: [TP2] verify seq delta mismatch "
                                         "rank0=%llu rank1=%llu (expected +122)\n", dsq0, dsq1);
                    fail_abort("verify seq delta mismatch");
                }
            }
            int64_t verify_ids[8] = {0,0,0,0,0,0,0,0};
            if (use_sampling) {
                check_topk_match_or_abort(T_exec, "verify");
            } else {
                for (int k = 0; k < T_exec; ++k) {
                    verify_ids[k] = ctl->verify_ids[0][k];
                    if (ctl->verify_ids[0][k] != ctl->verify_ids[1][k]) {
                        std::fprintf(stderr, "ERROR: [TP2] verify ID mismatch row %d: rank0=%lld rank1=%lld\n",
                                     k, (long long)ctl->verify_ids[0][k], (long long)ctl->verify_ids[1][k]);
                        fail_abort("verify ID mismatch");
                    }
                }
            }
            int8_t h_cpath[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            int64_t emitted[8] = {0,0,0,0,0,0,0,0};
            int n_acc = 0;
            if (leaf_tree_step) {
                int cur = 0;
                while (n_acc < T_use) {
                    h_cpath[n_acc] = (int8_t)cur;
                    int64_t pred = verify_ids[cur];
                    emitted[n_acc++] = pred;
                    if (is_stop(pred)) break;
                    int next_c = -1;
                    for (int c = cur + 1; c < T_use; ++c) {
                        if ((int)tree_h.parent[c] == cur && draft_blk[c] == pred) {
                            next_c = c;
                            break;
                        }
                    }
                    if (next_c < 0) break;
                    cur = next_c;
                }
                r1->sm75_leaf_tree_steps++;
                r1->sm75_leaf_side_selected += (uint64_t)leaf_side_selected_count;
                bool side_acc = false;
                int side_nodes_acc = 0;
                for (int k = 1; k < n_acc; ++k) {
                    int node = (int)h_cpath[k];
                    if (node >= 0 && node < 8 && leaf_node_is_side[node]) {
                        side_acc = true;
                        side_nodes_acc++;
                    }
                }
                if (side_acc) r1->sm75_leaf_side_accepted_steps++;
                r1->sm75_leaf_side_accepted_nodes += (uint64_t)side_nodes_acc;
            } else {
                // Linear verification: exact 1-RNG-call-per-token sampling when
                // use_sampling is true so TP2 dflash2 matches TP2 nospec 0-diff
                // for the same (temp, top_p, top_k, seed).
                n_acc = 1;
                if (use_sampling) {
                    for (int k = 0; k < T_use; ++k) {
                        auto dist = q4_sample::build_sample_dist(
                            ctl->topk_v[0] + (size_t)k * q4_sample::SAMPLE_TOPK,
                            ctl->topk_i[0] + (size_t)k * q4_sample::SAMPLE_TOPK,
                            sample_cfg
                        );
                        int64_t pred = q4_sample::sample_from_dist(dist, rng);
                        emitted[k] = pred;
                        if (is_stop(pred)) break;
                        if (k + 1 < T_use && pred == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                } else {
                    for (int k = 0; k < T_use; ++k) {
                        emitted[k] = verify_ids[k];
                        if (is_stop(emitted[k])) break;
                        if (k + 1 < T_use && verify_ids[k] == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                }
            }
            bool stop_flag = is_stop(emitted[n_acc - 1]);
            // trace_verify print moved below: it now reports only after
            // check_errs("commit") confirmed the window (EXP-013 P1).
            ctl->n_acc = n_acc;
            ctl->stop = stop_flag ? 1 : 0;
            std::memcpy(ctl->cpath, h_cpath, 8 * sizeof(int8_t));
            std::memcpy(ctl->emitted, emitted, sizeof(emitted));
            ctl->next_anchor = emitted[n_acc - 1];
            // EXP-013 review P1 (Stage B.1): stage this window's host-state
            // transition separately and publish it only AFTER
            // check_errs("commit") confirms both ranks. out/hist, cur_pos,
            // both ranks' cur_pos/df_ctx_len, steps, the anchor variable
            // and the draft shortlist all stay at the last confirmed
            // prefix while CMD_COMMIT_DRAFT (and any fused draft) runs.
            // ctl->anchor/base_pos/epoch below are merely staged worker
            // inputs for the fused draft; they become authoritative only
            // when the staged transition is confirmed. On failure
            // fail_abort exits with host state untouched; the P0-4
            // skip-commit injection likewise discards the pending window.
            bool stopped = false;
            std::vector<int64_t> pending_out;
            pending_out.reserve(n_acc);
            std::vector<int> pending_tiles;
            std::unordered_set<int> pending_tile_set;
            for (int k = 0; k < n_acc && (int)(out.size() + pending_out.size()) < max_new; ++k) {
                int64_t tok = emitted[k];
                pending_out.push_back(tok);
                if (df_extra_on && !r1->sm75_no_extra_mode &&
                    tok >= r1->df_vocab_limit && tok < VOCAB_SIZE &&
                    !(tok >= 248032 && tok < 248096)) {
                    int tile = (int)(tok >> 4);
                    if ((int)(df_extra_tiles.size() + pending_tiles.size()) < 512 &&
                        df_extra_tile_set.find(tile) == df_extra_tile_set.end() &&
                        pending_tile_set.insert(tile).second) {
                        pending_tiles.push_back(tile);
                    }
                }
                if (is_stop(tok)) { stopped = true; break; }
            }
            const int pending_next_pos = cur_pos + n_acc;
            const int64_t pending_anchor = emitted[n_acc - 1];
            const bool continue_after = !stopped && (int)(out.size() + pending_out.size()) < max_new &&
                                        pending_next_pos + 1 < max_seq;
            const bool inject_this_window = (inject_skip_window >= 0 && !inject_fired &&
                                             steps == inject_skip_window &&
                                             (inject_skip_rank == 0 || inject_skip_rank == 1));
            ctl->inject_skip_commit = inject_this_window ? inject_skip_rank : -1;
            ctl->draft_next = 0;
            bool fused_flushed = false;
            if (continue_after && !r1->tp2_no_fuse_draft && !inject_this_window) {
                ctl->extra_dirty = 0;
                if (df_extra_on && r1->h_df_extra_tiles != nullptr && r1->h_df_num_extra != nullptr &&
                    (!pending_tiles.empty() || df_extra_dirty)) {
                    // Stage the effective shortlist (authoritative + pending)
                    // in pinned host memory for the fused draft WITHOUT
                    // merging the pending tiles into host state yet.
                    int n_tot = (int)(df_extra_tiles.size() + pending_tiles.size());
                    if (!df_extra_tiles.empty())
                        std::memcpy(r1->h_df_extra_tiles, df_extra_tiles.data(),
                                    df_extra_tiles.size() * sizeof(int));
                    if (!pending_tiles.empty())
                        std::memcpy(r1->h_df_extra_tiles + df_extra_tiles.size(),
                                    pending_tiles.data(), pending_tiles.size() * sizeof(int));
                    *r1->h_df_num_extra = n_tot;
                    ctl->extra_dirty = 1;
                    fused_flushed = true;
                }
                ctl->epoch = steps + 1;
                ctl->anchor = pending_anchor;
                ctl->base_pos = pending_next_pos;
                ctl->leaf_sel_now = leaf_bc ? 1 : 0;
                ctl->draft_next = 1;
            }
            if (!run_phase(CMD_COMMIT_DRAFT)) break;
            const bool commit_errs_bad = ctl->errs[0][0] || ctl->errs[0][1] || ctl->errs[1][0] || ctl->errs[1][1];
            if (inject_this_window && commit_errs_bad) {
                // EXP-013 P0-4 recovery: the peer rank already committed
                // locally, the injected rank did not. Host state is still
                // at the confirmed prefix (pending window discarded, no
                // leaked step). Rebuild BOTH ranks by re-prefilling the
                // confirmed prefix, then re-execute this window.
                inject_fired = true;
                std::fprintf(stderr, "[TP2][RECOVER] partial commit at window=%d: rank%d committed, rank%d skipped; discarding pending %zu token(s); rewinding both ranks to the confirmed prefix (confirmed_out=%zu cur_pos=%d)\n",
                             steps, inject_skip_rank ^ 1, inject_skip_rank,
                             pending_out.size(), out.size(), cur_pos);
                std::fflush(stderr);
                // Deterministic replay recovery: re-prefill the ORIGINAL
                // prompt (bitwise the clean run's initial state — a
                // re-prefill of the confirmed hist is NOT equivalent,
                // prefill-shaped batches numerics differ from the
                // verify-shaped incremental state), then let the main
                // loop replay the confirmed windows through the identical
                // draft/verify/commit path. Host state rewinds to
                // just-after-initial-prefill; the saved confirmed prefix
                // is compared token-for-token at replay catch-up.
                replay_saved_out = out;
                choose_common_prefix();
                if (!run_phase(CMD_RECOVER_PREFILL)) break;
                check_errs("recover-prefill");
                if (ctl->seq_after[0] != ctl->seq_after[1]) {
                    std::fprintf(stderr, "ERROR: [TP2] recover seq mismatch rank0=%llu rank1=%llu\n",
                                 (unsigned long long)ctl->seq_after[0],
                                 (unsigned long long)ctl->seq_after[1]);
                    fail_abort("recover seq mismatch");
                }
                int64_t rec_anchor = 0;
                if (use_sampling) {
                    check_topk_match_or_abort(1, "recover-prefill");
                    std::mt19937_64 rec_rng(sample_cfg.seed);
                    rec_anchor = q4_sample::sample_from_dist(
                        q4_sample::build_sample_dist(ctl->topk_v[0], ctl->topk_i[0], sample_cfg),
                        rec_rng);
                } else {
                    if (ctl->anchor_out[0] != ctl->anchor_out[1]) {
                        std::fprintf(stderr, "ERROR: [TP2] recover anchor mismatch rank0=%lld rank1=%lld\n",
                                     (long long)ctl->anchor_out[0], (long long)ctl->anchor_out[1]);
                        fail_abort("recover anchor mismatch");
                    }
                    rec_anchor = ctl->anchor_out[0];
                }
                if (r0->cur_pos != (int)prompt_ids.size() || r1->cur_pos != (int)prompt_ids.size()) {
                    std::fprintf(stderr, "ERROR: [TP2] recover cur_pos mismatch (%d/%d expected %zu)\n",
                                 r0->cur_pos, r1->cur_pos, prompt_ids.size());
                    fail_abort("recover cur_pos mismatch");
                }
                if (rec_anchor != replay_saved_out[0]) {
                    std::fprintf(stderr, "ERROR: [TP2] recover anchor_out=%lld != initial anchor=%lld\n",
                                 (long long)rec_anchor, (long long)replay_saved_out[0]);
                    fail_abort("recover anchor_out mismatch");
                }
                std::fprintf(stderr, "[TP2][RECOVER] both ranks restored from confirmed prefix; replay prefill anchor_out=%lld initial_anchor=%lld match=%d seq=[%llu,%llu]; deterministic replay of %zu confirmed token(s), then live generation\n",
                             (long long)rec_anchor, (long long)replay_saved_out[0],
                             (int)(rec_anchor == replay_saved_out[0]),
                             (unsigned long long)ctl->seq_after[0],
                             (unsigned long long)ctl->seq_after[1],
                             replay_saved_out.size());
                std::fflush(stderr);
                // Rewind host state to just-after-initial-prefill.
                rng = rng_after_prefill;
                anchor = replay_saved_out[0];
                out.clear();
                out.push_back(anchor);
                hist = prompt_ids;
                hist.push_back(anchor);
                cur_pos = (int)prompt_ids.size();
                r0->cur_pos = r1->cur_pos = cur_pos;
                r0->df_ctx_len = r1->df_ctx_len = cur_pos;
                steps = 0;
                total_acc = 0;
                for (int t = 0; t < 9; ++t) r1->sm75_conf_T_counts[t] = stat_conf_T0[t];
                r1->sm75_leaf_steps = stat_leaf0;
                r1->sm75_leaf_tree_steps = stat_tree0;
                r1->sm75_leaf_side_selected = stat_side_sel0;
                r1->sm75_leaf_side_accepted_steps = stat_side_acc_s0;
                r1->sm75_leaf_side_accepted_nodes = stat_side_acc_n0;
                sm75_cur_T = (r1->sm75_verify_T <= 0) ? 4 : 8;
                sm75_acc_ema = 0.0;
                sm75_adapt_steps = 0;
                df_extra_tiles = init_df_extra_tiles;
                df_extra_tile_set = init_df_extra_tile_set;
                df_extra_dirty = true;  // recovery prefill reset the device shortlist; loop-top flush restages host tiles
                prev_seq[0] = ctl->seq_after[0];
                prev_seq[1] = ctl->seq_after[1];
                have_draft = false;
                replaying = true;
                if (out.size() >= replay_saved_out.size()) {
                    // Injection at window 0: the confirmed prefix is just
                    // the anchor, already rebuilt by the rewind; no replay
                    // windows are needed (the in-loop catch-up check would
                    // otherwise fire only after overshooting window 0).
                    replaying = false;
                    std::fprintf(stderr, "[TP2][RECOVER] replay catch-up: rebuilt prefix matches confirmed prefix (%zu tokens, window-0 injection, no replay windows needed); resuming live generation\n",
                                 out.size());
                    std::fflush(stderr);
                }
                continue;
            }
            check_errs("commit");
            const bool was_replaying = replaying;
            // CONFIRM: both ranks acknowledged the commit; publish the
            // staged transition into host state.
            for (int64_t tok : pending_out) {
                out.push_back(tok);
                hist.push_back(tok);
            }
            for (int tile : pending_tiles) {
                df_extra_tile_set.insert(tile);
                df_extra_tiles.push_back(tile);
            }
            df_extra_dirty = fused_flushed ? false : (df_extra_dirty || !pending_tiles.empty());
            cur_pos = pending_next_pos;
            r0->cur_pos = r1->cur_pos = cur_pos;
            r0->df_ctx_len = r1->df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            anchor = pending_anchor;
            if (trace_verify) {
                printf("SM75_VERIFY source=draft pos=%d eligible=%d commit=%d stop=%d\n",
                       win_base, T_exec, n_acc, (int)stop_flag);
                fflush(stdout);
            }
            if (ctl->draft_next) have_draft = true;
            if (ctl_trace) {
                unsigned long long ds0 = ctl->seq_after[0] - prev_seq[0];
                unsigned long long ds1 = ctl->seq_after[1] - prev_seq[1];
                printf("TP2CTL {\"epoch\":%d,\"base_pos\":%d,\"anchor\":%lld,\"T_exec\":%d,\"T_use\":%d,"
                       "\"sparse\":%d,\"tree\":%d,\"n_acc\":%d,\"stop\":%d,\"next_anchor\":%lld,"
                       "\"path\":[%d,%d,%d,%d,%d,%d,%d,%d],\"emitted\":[%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld],"
                       "\"seq\":[%llu,%llu],\"seq_delta\":[%llu,%llu]}\n",
                       win_epoch, win_base, (long long)win_anchor, T_exec, T_use,
                       ctl->sparse, ctl->tree, n_acc, ctl->stop, (long long)ctl->next_anchor,
                       (int)ctl->cpath[0], (int)ctl->cpath[1], (int)ctl->cpath[2], (int)ctl->cpath[3],
                       (int)ctl->cpath[4], (int)ctl->cpath[5], (int)ctl->cpath[6], (int)ctl->cpath[7],
                       (long long)emitted[0], (long long)emitted[1], (long long)emitted[2], (long long)emitted[3],
                       (long long)emitted[4], (long long)emitted[5], (long long)emitted[6], (long long)emitted[7],
                       (unsigned long long)ctl->seq_after[0], (unsigned long long)ctl->seq_after[1],
                       ds0, ds1);
                fflush(stdout);
            }
            prev_seq[0] = ctl->seq_after[0];
            prev_seq[1] = ctl->seq_after[1];
            if (r1->sm75_verify_T <= 0 && !r1->sm75_conf_T_mode && !leaf_bc) {
                if (n_acc >= sm75_cur_T && sm75_cur_T < 8) {
                    sm75_acc_ema = (sm75_adapt_steps == 0) ? (double)n_acc
                                                          : (0.75 * sm75_acc_ema + 0.25 * n_acc);
                    sm75_cur_T = (sm75_cur_T == 4) ? 6 : 8;
                } else {
                    sm75_acc_ema = (sm75_adapt_steps == 0) ? (double)n_acc
                                                          : (0.75 * sm75_acc_ema + 0.25 * n_acc);
                    if (sm75_cur_T == 8) {
                        if      (sm75_acc_ema < 2.45) sm75_cur_T = 4;
                        else if (sm75_acc_ema < 3.15) sm75_cur_T = 6;
                    } else if (sm75_cur_T == 6) {
                        if      (sm75_acc_ema >= 3.0) sm75_cur_T = 8;
                        else if (sm75_acc_ema < 2.45) sm75_cur_T = 4;
                    } else {
                        if (sm75_acc_ema >= 2.70) sm75_cur_T = 6;
                    }
                }
                sm75_adapt_steps++;
            }
            if (replaying && out.size() >= replay_saved_out.size()) {
                // EXP-013 P0-4: replayed prefix must reproduce the saved
                // confirmed prefix token-for-token before resuming.
                if (out != replay_saved_out) {
                    std::fprintf(stderr, "ERROR: [TP2] recover replay prefix mismatch (rebuilt %zu tokens vs confirmed %zu)\n",
                                 out.size(), replay_saved_out.size());
                    fail_abort("recover replay prefix mismatch");
                }
                replaying = false;
                std::fprintf(stderr, "[TP2][RECOVER] replay catch-up: rebuilt prefix matches confirmed prefix (%zu tokens); resuming live generation\n",
                             out.size());
                std::fflush(stderr);
            }
            if (stream_tokens && !was_replaying && !pending_out.empty()) {
                printf("T ");
                for (size_t k = 0; k < pending_out.size(); ++k)
                    printf("%s%lld", (k > 0) ? "," : "", (long long)pending_out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
        }
        if (replaying && out != replay_saved_out) {
            // Replay diverged and the loop ended (stop/max_new/max_seq)
            // before catch-up: never return an unverified rebuilt prefix.
            std::fprintf(stderr, "ERROR: [TP2] recover replay incomplete: loop ended before catch-up (rebuilt %zu vs confirmed %zu tokens)\n",
                         out.size(), replay_saved_out.size());
            fail_abort("recover replay incomplete");
        }
        double dec_end = now_sec();
        active_prompt = nullptr;
        print_phase_timing();
        dec_sec = dec_end - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        spec_steps += (uint64_t)steps;
        spec_acc += (uint64_t)total_acc;
        return out;
    }

    void run_prompt(const std::vector<int64_t>& prompt, int max_new,
                    const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
                    std::vector<int64_t>& out, bool stream_tokens = false) {
        if (!h_ctl || !workers_started) {
            std::fprintf(stderr, "ERROR: [TP2] control slot or persistent workers not initialized\n");
            std::exit(1);
        }
        pf_sec = 0.0;
        dec_sec = 1e-9;
        out.clear();
        if (max_new < 1 || prompt.empty()) return;

        Qwen4IQEngine* r0 = ranks[0];
        Qwen4IQEngine* r1 = ranks[1];
        const int common_pos = r0->prefix_cache.common_prefix_pos(r1->prefix_cache, prompt,
            r0->prefix_cache_resident_ids, r1->prefix_cache_resident_ids,
            (int)prompt.size(), r0->has_dflash, r1->has_dflash);
        r0->forced_prefix_pos = common_pos;
        r1->forced_prefix_pos = common_pos;
        const q4_sample::SampleConfig sample_cfg = r0->sample_cfg;
        if (r1->sample_cfg.temp != sample_cfg.temp ||
            r1->sample_cfg.top_p != sample_cfg.top_p ||
            r1->sample_cfg.top_k != sample_cfg.top_k ||
            r1->sample_cfg.seed != sample_cfg.seed) {
            std::fprintf(stderr, "ERROR: [TP2] rank0/rank1 sample_cfg mismatch\n");
            fail_fatal("sample_cfg mismatch");
        }
        const bool use_sampling = (r0->enable_sampling && sample_cfg.temp > 0.0f);
        std::mt19937_64 rng(sample_cfg.seed);
        Tp2DfControl* ctl = h_ctl;
        std::memset(ctl, 0, sizeof(*ctl));
        ctl->inject_skip_commit = -1;
        ctl->use_sampling = use_sampling ? 1 : 0;
        ctl->record_pf_event = 1;
        active_prompt = &prompt;

        auto fail_abort = [&](const char* what) {
            std::fprintf(stderr, "ERROR: [TP2] nospec abort: %s\n", what);
            std::fflush(stderr);
            active_prompt = nullptr;
            fail_fatal(what);
        };
        auto check_errs = [&](const char* where) {
            if (ctl->errs[0][0] || ctl->errs[0][1] || ctl->errs[1][0] || ctl->errs[1][1]) {
                std::fprintf(stderr, "ERROR: [TP2] exchange failure/timeout at %s "
                                     "(r0=%llu/%llu r1=%llu/%llu)\n",
                             where, ctl->errs[0][0], ctl->errs[0][1],
                             ctl->errs[1][0], ctl->errs[1][1]);
                std::fflush(stderr);
                fail_abort(where);
            }
        };

        double t0 = now_sec();
        if (!dispatch_phase(CMD_PREFILL)) {
            active_prompt = nullptr;
            return;
        }
        pf_sec = now_sec() - t0;
        check_errs("nospec-prefill");
        if (ctl->seq_after[0] != ctl->seq_after[1]) {
            std::fprintf(stderr, "ERROR: [TP2] nospec prefill seq mismatch rank0=%llu rank1=%llu\n",
                         (unsigned long long)ctl->seq_after[0],
                         (unsigned long long)ctl->seq_after[1]);
            fail_abort("nospec prefill seq mismatch");
        }
        unsigned long long prev_seq[2] = {ctl->seq_after[0], ctl->seq_after[1]};
        int64_t tok = 0;
        if (use_sampling) {
            check_topk_match_or_abort(1, "nospec-prefill");
            tok = q4_sample::sample_from_dist(
                q4_sample::build_sample_dist(ctl->topk_v[0], ctl->topk_i[0], sample_cfg), rng);
        } else {
            if (ctl->anchor_out[0] != ctl->anchor_out[1]) {
                std::fprintf(stderr, "ERROR: [TP2] nospec prefill anchor mismatch (%lld vs %lld)\n",
                             (long long)ctl->anchor_out[0], (long long)ctl->anchor_out[1]);
                fail_abort("nospec prefill anchor mismatch");
            }
            tok = ctl->anchor_out[0];
        }
        int cur_pos = (int)prompt.size();
        if (r0->cur_pos != cur_pos || r1->cur_pos != cur_pos) {
            std::fprintf(stderr, "ERROR: [TP2] nospec prefill cur_pos mismatch (%d/%d expected %d)\n",
                         r0->cur_pos, r1->cur_pos, cur_pos);
            fail_abort("nospec prefill cur_pos mismatch");
        }

        out.reserve(max_new);
        auto is_stop = [&](int64_t t) {
            return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
        };
        out.push_back(tok);
        if (stream_tokens) { std::printf("T %lld\n", (long long)tok); std::fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) {
            active_prompt = nullptr;
            dec_sec = 1e-9;
            return;
        }

        double td0 = now_sec();
        const int max_seq = r0->max_seq;
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
#if defined(SIGUSR1)
            if (q4_cancel_pending()) break;
#endif
            ctl->tok[0] = tok;
            ctl->base_pos = cur_pos;
            ctl->sparse = (cur_pos + 1 > 2051) ? 1 : 0;
            if (!dispatch_phase(CMD_NOSPEC_STEP)) break;
            check_errs("nospec-decode");
            if (ctl->seq_after[0] != ctl->seq_after[1] ||
                ctl->seq_after[0] - prev_seq[0] != 122 ||
                ctl->seq_after[1] - prev_seq[1] != 122) {
                std::fprintf(stderr, "ERROR: [TP2] nospec seq delta mismatch "
                                     "rank0=%llu rank1=%llu (expected +122)\n",
                             (unsigned long long)(ctl->seq_after[0] - prev_seq[0]),
                             (unsigned long long)(ctl->seq_after[1] - prev_seq[1]));
                fail_abort("nospec seq delta mismatch");
            }
            prev_seq[0] = ctl->seq_after[0];
            prev_seq[1] = ctl->seq_after[1];
            if (use_sampling) {
                check_topk_match_or_abort(1, "nospec-decode");
                tok = q4_sample::sample_from_dist(
                    q4_sample::build_sample_dist(ctl->topk_v[0], ctl->topk_i[0], sample_cfg), rng);
            } else {
                if (ctl->verify_ids[0][0] != ctl->verify_ids[1][0]) {
                    std::fprintf(stderr, "ERROR: [TP2] nospec decode ID mismatch: rank0=%lld rank1=%lld\n",
                                 (long long)ctl->verify_ids[0][0], (long long)ctl->verify_ids[1][0]);
                    fail_abort("nospec decode ID mismatch");
                }
                tok = ctl->verify_ids[0][0];
            }
            cur_pos += 1;
            r0->cur_pos = r1->cur_pos = cur_pos;
            out.push_back(tok);
            if (stream_tokens) { std::printf("T %lld\n", (long long)tok); std::fflush(stdout); }
            if (is_stop(tok)) break;
        }
        active_prompt = nullptr;
        dec_sec = now_sec() - td0;
    }
};

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::string err;
    if (!parse_i64_csv_strict(s, v, err)) {
        std::fprintf(stderr, "ERROR: invalid integer list '%s': %s\n", s.c_str(), err.c_str());
        std::exit(1);
    }
    return v;
}

#ifdef Q4IQ_S24_PP2
namespace q4iq::glm_s24 { int pp2_cli(int argc, char** argv); }
#endif

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-pp2") == 0) {
#ifdef Q4IQ_S24_PP2
        return glm_s24::pp2_cli(argc, argv);
#else
        std::fprintf(stderr, "GLM S24 requires a PP2 build\n");
        return 1;
#endif
    }
#if defined(Q4IQ_S24_PROBES) || defined(Q4IQ_S24_PP2)
    // Native S24 input probe. Return before Qwen defaults or CUDA initialization.
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-embed") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::embedding);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-mhc") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::mhc);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-trunk") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::trunk);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-greedy") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::greedy);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-block7") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::block7);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-block4") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::block4);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-block3") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::block3);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-mla") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::mla);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-dense") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::dense_stack);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-block0") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::block0);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-kda") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::kda);
    if (argc > 1 && std::strcmp(argv[1], "--glm-s24-q") == 0)
        return glm_s24::input_cli(argc, argv, glm_s24::Probe::query);
#endif

    std::string model_path   = "/root/models/qwen4_iq.q4iq";
    std::string ple_path     = "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_logits  = "";
    std::string mode;
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    const char* ple_io_env = std::getenv("Q4SM_PLE_IO");
    std::string ple_io = ple_io_env ? ple_io_env : "resident";
    size_t ple_cache_mb = 256;
    unsigned ple_prefetch_threads = 4;
    if (const char* v = std::getenv("Q4SM_PLE_CACHE_MB")) {
        const long n = std::strtol(v, nullptr, 10);
        if (n > 0 && n <= 65536) ple_cache_mb = size_t(n);
    }
    if (const char* v = std::getenv("Q4SM_PLE_PREFETCH_THREADS")) {
        const long n = std::strtol(v, nullptr, 10);
        if (n > 0 && n <= 32) ple_prefetch_threads = unsigned(n);
    }
#ifdef _WIN32
    int max_seq = 65536, max_new = 128, kv_mode = -1, vram_res = 768, force_vram = 0, df_vocab = 98304;
#else
    int max_seq = 65536, max_new = 128, kv_mode = -1, vram_res = 384, force_vram = 0, df_vocab = 98304;
#endif
    float cvec_scale = 1.0f, df_conf = -1.0f;
    bool use_tree = true;
    float tree_temp = 1.25f, tree_temp_sample = 1.60f, tree_decay = 0.95f, tree_stop_p = -1.0f;
    int tree_max_width = 4, suffix_ngram = 12;
    bool profile_step = false;
    bool no_wy = false;
    bool embed_uva = false;
    bool serve_stdin = false;
    bool allow_sampling = false;
    int prefix_cache_slots = 0;
    bool pp2 = false;
    bool tp2 = false;
    bool pp2_overlap = false;
    q4_sample::SampleConfig sample_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        auto cli_int = [&](const char* flag) -> int {
            const std::string s = next();
            int v = 0;
            std::string err;
            if (!parse_cli_int(s, v, err)) {
                std::fprintf(stderr, "ERROR: %s: %s\n", flag, err.c_str());
                std::exit(1);
            }
            return v;
        };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--ple-io")          ple_io       = next();
        else if (a == "--ple-cache-mb")    ple_cache_mb = size_t(cli_int("--ple-cache-mb"));
        else if (a == "--ple-prefetch-threads") ple_prefetch_threads = unsigned(cli_int("--ple-prefetch-threads"));
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = cli_int("--df-vocab");
        else if (a == "--df-conf")         df_conf      = std::stof(next());
        else if (a == "--no-tree")         use_tree     = false;
        else if (a == "--tree-temp")       tree_temp    = std::stof(next());
        else if (a == "--tree-temp-sample") tree_temp_sample = std::stof(next());
        else if (a == "--tree-decay")      tree_decay   = std::stof(next());
        else if (a == "--tree-max-width")  tree_max_width = cli_int("--tree-max-width");
        else if (a == "--tree-stop-p")     tree_stop_p  = std::stof(next());
        else if (a == "--suffix-n")        suffix_ngram = cli_int("--suffix-n");
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-logits")         dump_logits = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--embed-uva")       embed_uva    = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--allow-sampling")  allow_sampling = true;
        else if (a == "--prefix-cache-slots") prefix_cache_slots = cli_int("--prefix-cache-slots");
        else if (a == "--pp2")             pp2          = true;
        else if (a == "--tp2")             tp2          = true;
        else if (a == "--pp2-overlap")     pp2_overlap  = true;
        else if (a == "--temp")            { sample_cfg.temp = std::stof(next()); if (sample_cfg.temp > 0.0f) allow_sampling = true; }
        else if (a == "--top-p")           sample_cfg.top_p = std::stof(next());
        else if (a == "--top-k")           sample_cfg.top_k = cli_int("--top-k");
        else if (a == "--seed")            sample_cfg.seed  = (uint64_t)std::stoull(next());
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = cli_int("--max-seq");
        else if (a == "--max-new")         max_new      = cli_int("--max-new");
        else if (a == "--vram-reserve-mb") vram_res     = cli_int("--vram-reserve-mb");
        else if (a == "--force-vram-mb")   force_vram   = cli_int("--force-vram-mb");
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    if (ple_io != "resident" && ple_io != "direct") {
        std::fprintf(stderr, "ERROR: --ple-io must be resident or direct\n");
        return 1;
    }
    if (ple_cache_mb < 1 || ple_cache_mb > 65536) {
        std::fprintf(stderr, "ERROR: --ple-cache-mb must be in [1, 65536]\n");
        return 1;
    }
    if (ple_prefetch_threads < 1 || ple_prefetch_threads > 32) {
        std::fprintf(stderr, "ERROR: --ple-prefetch-threads must be in [1, 32]\n");
        return 1;
    }
    if (prefix_cache_slots < 0 || prefix_cache_slots > 32) {
        std::fprintf(stderr, "ERROR: --prefix-cache-slots must be between 0 and 32\n");
        return 1;
    }
    if (pp2_overlap && !pp2) {
        std::fprintf(stderr, "ERROR: --pp2-overlap requires --pp2\n");
        return 1;
    }
    if (pp2 && tp2) {
        std::fprintf(stderr, "ERROR: --pp2 and --tp2 are mutually exclusive\n");
        return 1;
    }

    {
        std::string verr;
        if (!validate_max_seq(max_seq, verr)) {
            std::fprintf(stderr, "ERROR: --max-seq: %s\n", verr.c_str());
            return 1;
        }
        if (!validate_max_new(max_new, verr)) {
            std::fprintf(stderr, "ERROR: --max-new: %s\n", verr.c_str());
            return 1;
        }
    }

    cudaDeviceProp cli_prop{};
    int cli_device = 0;
    CUDA_CHECK(cudaGetDevice(&cli_device));
    CUDA_CHECK(cudaGetDeviceProperties(&cli_prop, cli_device));
    if (mode.empty()) mode = (serve_stdin && cli_prop.major == 7 && cli_prop.minor == 5) ? "nospec" : "both";
    if (cli_prop.major == 7 && cli_prop.minor == 5) {
        const bool speculative = mode == "dflash2" || mode == "hybrid";
        if ((mode != "nospec" && !speculative) || (speculative && dflash_path.empty())
            || profile_step || df_conf > 0.0f) {
            fprintf(stderr, "ERROR: sm_75 supports --mode nospec, or --mode dflash2 or hybrid with --dflash; "
                            "tree, adaptive verify and --profile-step are unsupported.\n");
            return 1;
        }
        use_tree = false;
        df_conf = 0.0f;
    }

    if (pp2) {
        auto pp2_fail = [](const std::string& msg) -> int {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        };
        if (!(cli_prop.major == 7 && cli_prop.minor == 5))
            return pp2_fail("--pp2 currently supports sm_75 only");
        const bool pp2_dflash = (mode == "dflash2");
        if (mode == "nospec") {
            if (!dflash_path.empty())
                return pp2_fail("--pp2 --mode nospec does not accept --dflash");
        } else if (mode == "dflash2") {
            if (dflash_path.empty())
                return pp2_fail("--pp2 --mode dflash2 requires --dflash");
        } else {
            return pp2_fail("--pp2 supports --mode nospec or --mode dflash2 only (hybrid unsupported)");
        }
        if (!cvec_path.empty())
            return pp2_fail("--pp2 prototype does not support --cvec");
        if (serve_stdin)
            return pp2_fail("--pp2 prototype does not support --serve-stdin (use --ids-file)");
        if (profile_step || !dump_prof.empty() || !dump_logits.empty())
            return pp2_fail("--pp2 prototype does not support profiling/logits dumps");
        if (allow_sampling || sample_cfg.temp != 0.0f)
            return pp2_fail("--pp2 prototype requires greedy temp=0 (sampling unsupported)");
        if (kv_mode != 1)
            return pp2_fail("--pp2 prototype requires --kv int8");
        if (!embed_uva)
            return pp2_fail("--pp2 prototype requires --embed-uva");
        if (max_seq != 65536)
            return pp2_fail("--pp2 prototype requires --max-seq 65536");
        if (ids_file.empty())
            return pp2_fail("--pp2 prototype requires --ids-file");
        if (!ids_list_str.empty())
            return pp2_fail("--pp2 prototype does not support --ids-list");
        int pp2_dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&pp2_dev_count));
        if (pp2_dev_count < 2)
            return pp2_fail("--pp2 requires two visible CUDA devices (CUDA_VISIBLE_DEVICES=0,1)");
        const int node0 = gpu_numa_node_for_device(0);
        const int node1 = gpu_numa_node_for_device(1);
        if (node0 < 0 || node1 < 0)
            return pp2_fail("--pp2 cannot resolve GPU NUMA nodes from PCI sysfs");
        auto s0 = std::make_unique<Qwen4IQEngine>();
        auto s1 = std::make_unique<Qwen4IQEngine>();
        auto pp2_configure = [&](Qwen4IQEngine* e, int stage) {
            e->serve_stdin_mode = false;
            e->df_vocab_limit = df_vocab;
            e->use_tree = false;
            e->df_conf_thresh = 0.0f;
            e->disable_wy = no_wy;
            e->force_embed_uva = embed_uva;
            e->enable_sampling = false;
            e->sample_cfg = sample_cfg;
            e->ple_direct_mode = (ple_io == "direct");
            e->ple_cache_mb = ple_cache_mb;
            e->ple_prefetch_threads = ple_prefetch_threads;
            e->pp2_stage_mode = true;
            e->pp2_stage = stage;
            e->pp2_verify_only = (stage == 0 && pp2_dflash);
            e->pp2_layer_begin = (stage == 0) ? 0 : Qwen4IQEngine::PP2_SPLIT_LAYER;
            e->pp2_layer_end = (stage == 0) ? Qwen4IQEngine::PP2_SPLIT_LAYER : NUM_LAYERS;
        };
        std::thread init_stage0([&]() {
            if (pp2_bind_thread_to_numa_node(node0, "stage0 init") < 0) std::exit(1);
            CUDA_CHECK(cudaSetDevice(0));
            pp2_configure(s0.get(), 0);
            s0->init(model_path, ple_path, dflash_path, cvec_path, exp_prof,
                     max_seq, kv_mode, vram_res, force_vram, cvec_scale);
        });
        init_stage0.join();
        std::thread init_stage1([&]() {
            if (pp2_bind_thread_to_numa_node(node1, "stage1 init") < 0) std::exit(1);
            CUDA_CHECK(cudaSetDevice(1));
            pp2_configure(s1.get(), 1);
            s1->init(model_path, ple_path, dflash_path, cvec_path, exp_prof,
                     max_seq, kv_mode, vram_res, force_vram, cvec_scale);
        });
        init_stage1.join();
        if (pp2_bind_thread_to_numa_node(node0, "control thread") < 0)
            return pp2_fail("--pp2 failed to bind control thread to GPU0 NUMA node");
        for (int d = 0; d < 2; ++d) {
            CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            std::printf("[PP2] VRAM after init device=%d used=%.2f/%.2f GiB free=%.2f GiB\n",
                        d, (total_b - free_b) / 1073741824.0,
                        total_b / 1073741824.0, free_b / 1073741824.0);
        }
        PP2Runner runner(s0.get(), s1.get(), pp2_overlap, pp2_dflash);
        runner.init();
        std::printf("PP2_ACTIVE split=20+20 %s sm75 overlap=%d p2p=%d\n",
                    pp2_dflash ? "dflash2" : "nospec", (int)pp2_overlap, (int)runner.p2p_enabled);
        std::fflush(stdout);

        std::vector<int64_t> pp2_stop_ids = parse_i64_csv(stop_str);
        std::ifstream pp2_ifs(ids_file);
        if (!pp2_ifs)
            return pp2_fail("--pp2 cannot open --ids-file " + ids_file);
        std::vector<std::vector<int64_t>> pp2_prompts;
        std::string pp2_line;
        while (std::getline(pp2_ifs, pp2_line)) {
            if (!pp2_line.empty()) pp2_prompts.push_back(parse_i64_csv(pp2_line));
        }
        if (pp2_prompts.empty())
            return pp2_fail("--pp2 --ids-file is empty");
        for (size_t pi = 0; pi < pp2_prompts.size(); ++pi) {
            std::string verr;
            if (!validate_prompt_ids(pp2_prompts[pi], max_seq, VOCAB_SIZE, verr)) {
                std::fprintf(stderr, "ERROR: --pp2 prompt %zu: %s\n", pi, verr.c_str());
                return 1;
            }
        }
        for (size_t pi = 0; pi < pp2_prompts.size(); ++pi) {
            const auto& pr = pp2_prompts[pi];
            std::printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
            if (pp2_dflash) {
                double pf_s = 0.0, dec_s = 0.0, avg_acc = 1.0;
                const uint64_t steps_before = runner.spec_steps;
                const uint64_t acc_before = runner.spec_acc;
                std::vector<int64_t> out = runner.generate_spec(
                    pr, max_new, pp2_stop_ids, pf_s, dec_s, avg_acc, false);
                const uint64_t psteps = runner.spec_steps - steps_before;
                const uint64_t pacc = runner.spec_acc - acc_before;
                const double dec_tps = (out.size() > 1) ? ((double)(out.size() - 1) / dec_s) : 0.0;
                const double pf_tps = (pf_s > 0.0) ? ((double)pr.size() / pf_s) : 0.0;
                std::printf("[PP2_DFLASH2_PROMPT] idx=%zu steps=%llu acc=%llu avg=%.4f\n",
                            pi, (unsigned long long)psteps, (unsigned long long)pacc,
                            psteps ? (double)pacc / (double)psteps : 1.0);
                std::printf("[DFLASH2] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                            out.size(), dec_tps, avg_acc, pf_tps, pf_s);
                for (size_t k = 0; k < std::min<size_t>(16, out.size()); ++k)
                    std::printf(" %lld", (long long)out[k]);
                std::printf("\nALL_DFLASH2_IDS:");
                for (size_t k = 0; k < out.size(); ++k)
                    std::printf("%s%lld", k ? "," : "", (long long)out[k]);
                std::printf("\n");
            } else {
                double pf_s = 0.0, dec_s = 0.0;
                std::vector<int64_t> out = runner.generate_nospec(
                    pr, max_new, pp2_stop_ids, pf_s, dec_s, false);
                const double dec_tps = (out.size() > 1) ? ((double)(out.size() - 1) / dec_s) : 0.0;
                const double pf_tps = (pf_s > 0.0) ? ((double)pr.size() / pf_s) : 0.0;
                std::printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                            out.size(), dec_tps, pf_tps, pf_s);
                for (size_t k = 0; k < std::min<size_t>(16, out.size()); ++k)
                    std::printf(" %lld", (long long)out[k]);
                std::printf("\nALL_NOSPEC_IDS:");
                for (size_t k = 0; k < out.size(); ++k)
                    std::printf("%s%lld", k ? "," : "", (long long)out[k]);
                std::printf("\n");
            }
            std::fflush(stdout);
        }
        if (pp2_dflash) {
            unsigned long long tot = 0;
            for (int t = 0; t < 9; ++t) tot += s1->sm75_conf_T_counts[t];
            std::printf("[PP2_DFLASH2_STATS] steps=%llu total_acc=%llu avg_accept=%.4f "
                        "leaf_steps=%llu tree_steps=%llu "
                        "side_selected=%llu side_accepted_steps=%llu side_accepted_nodes=%llu "
                        "T2=%llu T4=%llu T6=%llu T8=%llu T_total=%llu "
                        "graphs=%d t2=%d t4=%d t6=%d t8=%d tree4=%d tree6=%d tree8=%d eager=%d "
                        "stage0_drafter=%d stage1_drafter=%d\n",
                        (unsigned long long)runner.spec_steps,
                        (unsigned long long)runner.spec_acc,
                        runner.spec_steps ? (double)runner.spec_acc / (double)runner.spec_steps : 1.0,
                        (unsigned long long)s1->sm75_leaf_steps,
                        (unsigned long long)s1->sm75_leaf_tree_steps,
                        (unsigned long long)s1->sm75_leaf_side_selected,
                        (unsigned long long)s1->sm75_leaf_side_accepted_steps,
                        (unsigned long long)s1->sm75_leaf_side_accepted_nodes,
                        (unsigned long long)s1->sm75_conf_T_counts[2],
                        (unsigned long long)s1->sm75_conf_T_counts[4],
                        (unsigned long long)s1->sm75_conf_T_counts[6],
                        (unsigned long long)s1->sm75_conf_T_counts[8],
                        tot,
                        (int)!s1->sm75_eager_verify,
                        (int)(s1->graph_t2_dense != nullptr),
                        (int)(s1->graph_t4_dense != nullptr),
                        (int)(s1->graph_t6_dense != nullptr),
                        (int)(s1->graph_t8_dense != nullptr),
                        (int)(s1->graph_t4_tree_dense != nullptr),
                        (int)(s1->graph_t6_tree_dense != nullptr),
                        (int)(s1->graph_t8_tree_dense != nullptr),
                        (int)s1->sm75_eager_verify,
                        (int)s0->has_dflash, (int)s1->has_dflash);
            std::fflush(stdout);
        }
        return 0;
    }

    if (tp2) {
        auto tp2_fail = [](const std::string& msg) -> int {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        };
        if (!(cli_prop.major == 7 && cli_prop.minor == 5))
            return tp2_fail("--tp2 supports sm_75 only");
        const bool tp2_dflash = (mode == "dflash2");
        if (mode == "nospec") {
            if (!dflash_path.empty())
                return tp2_fail("--tp2 --mode nospec does not accept --dflash");
        } else if (mode == "dflash2") {
            if (dflash_path.empty())
                return tp2_fail("--tp2 --mode dflash2 requires --dflash");
        } else {
            return tp2_fail("--tp2 supports --mode nospec or --mode dflash2 only");
        }
        if (!cvec_path.empty())
            return tp2_fail("--tp2 does not support --cvec");
        if (profile_step || !dump_prof.empty() || !dump_logits.empty())
            return tp2_fail("--tp2 does not support profiling/logits dumps");
        if (!std::isfinite(sample_cfg.temp) || sample_cfg.temp < 0.0f)
            return tp2_fail("--tp2 --temp must be finite and >= 0");
        if (!std::isfinite(sample_cfg.top_p) || sample_cfg.top_p < 0.0f || sample_cfg.top_p > 1.0f)
            return tp2_fail("--tp2 --top-p must be finite and in [0, 1]");
        if (sample_cfg.top_k < 0)
            return tp2_fail("--tp2 --top-k must be >= 0");
        if (kv_mode != 1)
            return tp2_fail("--tp2 requires --kv int8");
        if (max_seq != 65536)
            return tp2_fail("--tp2 requires --max-seq 65536");
        int tp2_dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&tp2_dev_count));
        if (tp2_dev_count < 2)
            return tp2_fail("--tp2 requires two visible CUDA devices (CUDA_VISIBLE_DEVICES=0,1)");
        const int node0 = gpu_numa_node_for_device(0);
        const int node1 = gpu_numa_node_for_device(1);
        if (node0 < 0 || node1 < 0)
            return tp2_fail("--tp2 cannot resolve GPU NUMA nodes from PCI sysfs");

        auto s0 = std::make_unique<Qwen4IQEngine>();
        auto s1 = std::make_unique<Qwen4IQEngine>();
        auto tp2_configure = [&](Qwen4IQEngine* e, int rank) {
            e->serve_stdin_mode = serve_stdin;
            e->df_vocab_limit = df_vocab;
            e->use_tree = false;
            e->df_conf_thresh = 0.0f;
            e->disable_wy = no_wy;
            e->force_embed_uva = embed_uva;
            e->enable_sampling = allow_sampling;
            e->sample_cfg = sample_cfg;
            e->ple_direct_mode = (ple_io == "direct");
            e->ple_cache_mb = ple_cache_mb;
            e->ple_prefetch_threads = ple_prefetch_threads;
            e->tp2_mode = true;
            e->tp2_rank = rank;
            e->tp2_verify_only = (rank == 0 && tp2_dflash);
            e->prefix_cache_slots = prefix_cache_slots;
        };
        std::thread init_r0([&]() {
            if (pp2_bind_thread_to_numa_node(node0, "tp2 rank0 init") < 0) std::exit(1);
            CUDA_CHECK(cudaSetDevice(0));
            tp2_configure(s0.get(), 0);
            s0->init(model_path, ple_path, dflash_path, cvec_path, exp_prof,
                     max_seq, kv_mode, vram_res, force_vram, cvec_scale);
        });
        std::thread init_r1([&]() {
            if (pp2_bind_thread_to_numa_node(node1, "tp2 rank1 init") < 0) std::exit(1);
            CUDA_CHECK(cudaSetDevice(1));
            tp2_configure(s1.get(), 1);
            s1->init(model_path, ple_path, dflash_path, cvec_path, exp_prof,
                     max_seq, kv_mode, vram_res, force_vram, cvec_scale);
        });
        init_r0.join();
        init_r1.join();
        for (int d = 0; d < 2; ++d) {
            CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            std::printf("[TP2] VRAM after init device=%d used=%.2f/%.2f GiB free=%.2f GiB\n",
                        d, (total_b - free_b) / 1073741824.0,
                        total_b / 1073741824.0, free_b / 1073741824.0);
        }
        TP2Runner runner(s0.get(), s1.get());
        runner.init();
        std::printf("TP2_ACTIVE ranks=2 %s p2p=%d kv=int8 max_seq=65536\n",
                    tp2_dflash ? "dflash2" : "nospec", (int)runner.p2p_enabled);
        std::fflush(stdout);
        std::vector<int64_t> tp2_stop_ids = parse_i64_csv(stop_str);
        if (serve_stdin) {
            const auto default_sample = s0->sample_cfg;
            auto greedy_sample = default_sample;
            greedy_sample.temp = 0.0f;
            s0->sample_cfg = greedy_sample;
            s1->sample_cfg = greedy_sample;
            std::vector<int64_t> w_ids = {9707, 1879};
            double wp = 0.0, wd = 0.0, wa = 1.0;
            std::vector<int64_t> w_out;
            runner.run_prompt(w_ids, 4, tp2_stop_ids, wp, wd, w_out, false);
            if (tp2_dflash) {
                runner.generate_spec(w_ids, 8, tp2_stop_ids, wp, wd, wa, false);
            }
            runner.spec_steps = 0;
            runner.spec_acc = 0;
            for (int t = 0; t < 9; ++t) s1->sm75_conf_T_counts[t] = 0;
            s1->sm75_leaf_steps = 0;
            s1->sm75_leaf_tree_steps = 0;
            s1->sm75_leaf_side_selected = 0;
            s1->sm75_leaf_side_accepted_steps = 0;
            s1->sm75_leaf_side_accepted_nodes = 0;
            s0->sample_cfg = default_sample;
            s1->sample_cfg = default_sample;
#if defined(SIGUSR1)
            std::signal(SIGUSR1, q4_on_cancel_signal);
            std::printf("CAPS cancel_sigusr1 delta_prompt\n");
            std::fflush(stdout);
#else
            std::printf("CAPS delta_prompt\n");
            std::fflush(stdout);
#endif
            std::printf("READY\n");
            std::fflush(stdout);
            std::vector<int64_t> last_prompt_ids;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                if (line == "QUIT") break;
                std::istringstream iss(line);
                std::string cmd, req_mode, req_stops_str, req_ids_str, crc_text;
                int req_max_new = 512;
                size_t delta_prefix_len = 0;
                uint32_t delta_prefix_crc = 0;
                bool is_delta_prompt = false;
                s0->sample_cfg = default_sample;
                s1->sample_cfg = default_sample;
                if (!(iss >> cmd)) {
                    std::printf("ERR bad_request\n");
                    std::fflush(stdout);
                    continue;
                }
                if (cmd == "GEN_S" || cmd == "GEN_DS") {
                    is_delta_prompt = cmd == "GEN_DS";
                    float r_temp = 0.0f, r_top_p = 1.0f;
                    int r_top_k = 0;
                    uint64_t r_seed = 42ULL;
                    if (!(iss >> req_mode >> req_max_new >> r_temp >> r_top_p >> r_top_k >> r_seed >> req_stops_str)) {
                        std::printf("ERR bad_request\n");
                        std::fflush(stdout);
                        continue;
                    }
                    if (is_delta_prompt) {
                        unsigned long long plen = 0;
                        try {
                            if (!(iss >> plen >> crc_text >> req_ids_str)) throw std::runtime_error("bad delta header");
                            delta_prefix_len = (size_t)plen;
                            delta_prefix_crc = (uint32_t)std::stoul(crc_text, nullptr, 16);
                        } catch (...) {
                            std::printf("ERR bad_request\n");
                            std::fflush(stdout);
                            continue;
                        }
                    } else if (!(iss >> req_ids_str)) {
                        std::printf("ERR bad_request\n");
                        std::fflush(stdout);
                        continue;
                    }
                    if (!std::isfinite(r_temp) || r_temp < 0.0f ||
                        !std::isfinite(r_top_p) || r_top_p < 0.0f || r_top_p > 1.0f ||
                        r_top_k < 0) {
                        std::printf("ERR bad_sample_params\n");
                        std::fflush(stdout);
                        continue;
                    }
                    if (r_temp > 0.0f && !s0->enable_sampling) {
                        std::printf("ERR sampling_requires_allow_sampling\n");
                        std::fflush(stdout);
                        continue;
                    }
                    q4_sample::SampleConfig sc;
                    sc.temp = r_temp;
                    sc.top_p = r_top_p;
                    sc.top_k = r_top_k;
                    sc.seed = r_seed;
                    s0->sample_cfg = sc;
                    s1->sample_cfg = sc;
                } else if (cmd == "GEN" || cmd == "GEN_D") {
                    is_delta_prompt = cmd == "GEN_D";
                    if (!(iss >> req_mode >> req_max_new >> req_stops_str)) {
                        std::printf("ERR bad_request\n");
                        std::fflush(stdout);
                        continue;
                    }
                    if (is_delta_prompt) {
                        unsigned long long plen = 0;
                        try {
                            if (!(iss >> plen >> crc_text >> req_ids_str)) throw std::runtime_error("bad delta header");
                            delta_prefix_len = (size_t)plen;
                            delta_prefix_crc = (uint32_t)std::stoul(crc_text, nullptr, 16);
                        } catch (...) {
                            std::printf("ERR bad_request\n");
                            std::fflush(stdout);
                            continue;
                        }
                    } else if (!(iss >> req_ids_str)) {
                        std::printf("ERR bad_request\n");
                        std::fflush(stdout);
                        continue;
                    }
                } else {
                    std::printf("ERR bad_request\n");
                    std::fflush(stdout);
                    continue;
                }
                if (req_mode != "nospec" && !(req_mode == "dflash2" && tp2_dflash)) {
                    std::printf("ERR unsupported_mode_tp2\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int64_t> req_prompt;
                {
                    std::string perr;
                    bool valid = true;
                    if (is_delta_prompt) {
                        std::vector<int64_t> suffix;
                        if (req_ids_str != "-" && !parse_i64_csv_strict(req_ids_str, suffix, perr)) valid = false;
                        if (valid && !reconstruct_delta_prompt(last_prompt_ids, delta_prefix_len,
                                                               delta_prefix_crc, suffix, req_prompt)) {
                            std::printf("ERR prefix_mismatch\n");
                            std::fflush(stdout);
                            continue;
                        }
                    } else {
                        valid = parse_i64_csv_strict(req_ids_str, req_prompt, perr);
                    }
                    if (!valid || !validate_prompt_ids(req_prompt, s0->max_seq, VOCAB_SIZE, perr)) {
                        std::printf("ERR bad_prompt %s\n", perr.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                }
                int avail = s0->max_seq - (int)req_prompt.size() - 16;
                if (avail < 1) {
                    std::printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), s0->max_seq);
                    std::fflush(stdout);
                    continue;
                }
                if (req_max_new < 1) {
                    std::printf("ERR bad_max_new %d\n", req_max_new);
                    std::fflush(stdout);
                    continue;
                }
                if (req_max_new > avail) req_max_new = avail;
                std::vector<int64_t> req_stops = tp2_stop_ids;
                if (req_stops_str != "-") {
                    std::string perr;
                    if (!parse_i64_csv_strict(req_stops_str, req_stops, perr)) {
                        std::printf("ERR bad_stop_ids %s\n", perr.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                }
                // Only accepted requests advance the delta reference.
                last_prompt_ids = req_prompt;
                double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
                std::vector<int64_t> out;
#if defined(SIGUSR1)
                g_q4_cancel_req = 0;  // clear any late SIGUSR1 from the previous request
#endif
                if (req_mode == "nospec" || !tp2_dflash) {
                    runner.run_prompt(req_prompt, req_max_new, req_stops, pf_s, dec_s, out, true);
                } else {
                    out = runner.generate_spec(req_prompt, req_max_new, req_stops, pf_s, dec_s, avg_acc, true);
                }
                double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
                double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
                std::printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
                std::fflush(stdout);
            }
            runner.stop_workers();
            return 0;
        }

        std::vector<std::vector<int64_t>> tp2_prompts;
        if (!ids_file.empty()) {
            std::ifstream ifs(ids_file);
            if (!ifs)
                return tp2_fail("--tp2 cannot open --ids-file " + ids_file);
            std::string line;
            while (std::getline(ifs, line)) {
                if (!line.empty()) tp2_prompts.push_back(parse_i64_csv(line));
            }
        } else if (!ids_list_str.empty()) {
            std::stringstream ss(ids_list_str);
            std::string item;
            while (std::getline(ss, item, ';')) {
                if (!item.empty()) tp2_prompts.push_back(parse_i64_csv(item));
            }
        } else {
            tp2_prompts.push_back(parse_i64_csv(ids_str));
        }
        if (tp2_prompts.empty())
            return tp2_fail("--tp2 prompt list is empty");
        for (size_t pi = 0; pi < tp2_prompts.size(); ++pi) {
            std::string verr;
            if (!validate_prompt_ids(tp2_prompts[pi], max_seq, VOCAB_SIZE, verr)) {
                std::fprintf(stderr, "ERROR: --tp2 prompt %zu: %s\n", pi, verr.c_str());
                return 1;
            }
        }
        for (size_t pi = 0; pi < tp2_prompts.size(); ++pi) {
            const auto& pr = tp2_prompts[pi];
            std::printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
            double pf_s = 0.0, dec_s = 0.0;
            std::vector<int64_t> out;
            if (tp2_dflash) {
                double avg_acc = 1.0;
                const uint64_t psteps = runner.spec_steps;
                const uint64_t pacc = runner.spec_acc;
                out = runner.generate_spec(pr, max_new, tp2_stop_ids, pf_s, dec_s, avg_acc, false);
                const double dec_tps = (out.size() > 1) ? ((double)(out.size() - 1) / dec_s) : 0.0;
                const double pf_tps = (pf_s > 0.0) ? ((double)pr.size() / pf_s) : 0.0;
                const uint64_t steps = runner.spec_steps - psteps;
                const uint64_t acc = runner.spec_acc - pacc;
                std::printf("[TP2_DFLASH2_PROMPT] idx=%zu steps=%llu acc=%llu avg=%.4f\n",
                            pi, (unsigned long long)steps, (unsigned long long)acc,
                            steps ? (double)acc / (double)steps : 1.0);
                std::printf("[DFLASH2] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                            out.size(), dec_tps, avg_acc, pf_tps, pf_s);
                for (size_t k = 0; k < std::min<size_t>(16, out.size()); ++k)
                    std::printf(" %lld", (long long)out[k]);
                std::printf("\nALL_DFLASH2_IDS:");
                for (size_t k = 0; k < out.size(); ++k)
                    std::printf("%s%lld", k ? "," : "", (long long)out[k]);
                std::printf("\n");
            } else {
                runner.run_prompt(pr, max_new, tp2_stop_ids, pf_s, dec_s, out);
                const double dec_tps = (out.size() > 1) ? ((double)(out.size() - 1) / dec_s) : 0.0;
                const double pf_tps = (pf_s > 0.0) ? ((double)pr.size() / pf_s) : 0.0;
                std::printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                            out.size(), dec_tps, pf_tps, pf_s);
                for (size_t k = 0; k < std::min<size_t>(16, out.size()); ++k)
                    std::printf(" %lld", (long long)out[k]);
                std::printf("\nALL_NOSPEC_IDS:");
                for (size_t k = 0; k < out.size(); ++k)
                    std::printf("%s%lld", k ? "," : "", (long long)out[k]);
                std::printf("\n");
            }
            std::fflush(stdout);
        }
        if (tp2_dflash) {
            Qwen4IQEngine* e1 = s1.get();
            unsigned long long tot = 0;
            for (int t = 0; t < 9; ++t) tot += e1->sm75_conf_T_counts[t];
            std::printf("[TP2_DFLASH2_STATS] steps=%llu total_acc=%llu avg_accept=%.4f "
                        "leaf_steps=%llu tree_steps=%llu "
                        "side_selected=%llu side_accepted_steps=%llu side_accepted_nodes=%llu "
                        "T2=%llu T4=%llu T6=%llu T8=%llu T_total=%llu "
                        "graphs=%d t1v=%d t2=%d t4=%d t6=%d t8=%d tree4=%d tree6=%d tree8=%d eager=%d "
                        "rank0_drafter=%d rank1_drafter=%d df_lm_q4=%d\n",
                        (unsigned long long)runner.spec_steps,
                        (unsigned long long)runner.spec_acc,
                        runner.spec_steps ? (double)runner.spec_acc / (double)runner.spec_steps : 1.0,
                        (unsigned long long)e1->sm75_leaf_steps,
                        (unsigned long long)e1->sm75_leaf_tree_steps,
                        (unsigned long long)e1->sm75_leaf_side_selected,
                        (unsigned long long)e1->sm75_leaf_side_accepted_steps,
                        (unsigned long long)e1->sm75_leaf_side_accepted_nodes,
                        (unsigned long long)e1->sm75_conf_T_counts[2],
                        (unsigned long long)e1->sm75_conf_T_counts[4],
                        (unsigned long long)e1->sm75_conf_T_counts[6],
                        (unsigned long long)e1->sm75_conf_T_counts[8],
                        tot,
                        (int)!e1->sm75_eager_verify,
                        (int)(e1->graph_t1v_dense != nullptr),
                        (int)(e1->graph_t2_dense != nullptr),
                        (int)(e1->graph_t4_dense != nullptr),
                        (int)(e1->graph_t6_dense != nullptr),
                        (int)(e1->graph_t8_dense != nullptr),
                        (int)(e1->graph_t4_tree_dense != nullptr),
                        (int)(e1->graph_t6_tree_dense != nullptr),
                        (int)(e1->graph_t8_tree_dense != nullptr),
                        (int)e1->sm75_eager_verify,
                        (int)s0->has_dflash, (int)s1->has_dflash,
                        (int)(e1->d_df_lm_q4 != nullptr));
            std::fflush(stdout);
        }
        runner.stop_workers();
        return 0;
    }

    Qwen4IQEngine eng;
    eng.prefix_cache_slots = prefix_cache_slots;
    eng.serve_stdin_mode = serve_stdin;
    eng.df_vocab_limit = df_vocab;
    eng.use_tree = use_tree && (tree_temp > 0.0f);
    eng.tree_temp = tree_temp;
    eng.tree_temp_sample = tree_temp_sample;
    eng.tree_decay = tree_decay;
    eng.tree_max_width = tree_max_width;
    eng.tree_stop_p = tree_stop_p;
    eng.suffix_ngram = suffix_ngram;
    eng.df_conf_thresh = (df_conf >= 0.0f) ? df_conf : (eng.use_tree ? 0.0f : 0.35f);
    if (eng.df_conf_thresh > 0.0f) eng.use_tree = false;
    eng.disable_wy = no_wy;
    eng.force_embed_uva = embed_uva;
    eng.enable_sampling = allow_sampling;
    eng.sample_cfg = sample_cfg;
    eng.ple_direct_mode = (ple_io == "direct");
    eng.ple_cache_mb = ple_cache_mb;
    eng.ple_prefetch_threads = ple_prefetch_threads;
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = parse_i64_csv(stop_str);

    if (!dump_logits.empty()) {
        std::vector<std::vector<int64_t>> kprompts;
        if (!ids_file.empty()) {
            std::ifstream ifs(ids_file);
            if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
            std::string line;
            while (std::getline(ifs, line)) {
                if (!line.empty()) kprompts.push_back(parse_i64_csv(line));
            }
        } else {
            kprompts.push_back(parse_i64_csv(ids_str));
        }
        if (kprompts.empty()) {
            std::fprintf(stderr, "ERROR: dump: no prompts (empty ids input)\n");
            return 1;
        }
        for (size_t pi = 0; pi < kprompts.size(); ++pi) {
            std::string verr;
            if (!validate_prompt_ids(kprompts[pi], max_seq, VOCAB_SIZE, verr)) {
                std::fprintf(stderr, "ERROR: dump prompt %zu: %s\n", pi, verr.c_str());
                return 1;
            }
        }
        eng.dump_logits(kprompts, dump_logits);
        return 0;
    }

    if (serve_stdin) {
        const auto default_sample = eng.sample_cfg;
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, !eng.is_sm75, wp, wd, wa, false);
        if (eng.sm75_conf_T_mode) {
            for (int t = 0; t < 9; ++t) eng.sm75_conf_T_counts[t] = 0;
        }
        eng.sm75_leaf_steps = 0;
        eng.sm75_leaf_tree_steps = 0;
        eng.sm75_leaf_side_selected = 0;
        eng.sm75_leaf_side_accepted_steps = 0;
        eng.sm75_leaf_side_accepted_nodes = 0;
        if (eng.router_hist_enabled) eng.router_hist_reset();
#if defined(SIGUSR1)
        // Capability handshake gates SIGUSR1 and delta-prompt IPC in serve.py.
        std::signal(SIGUSR1, q4_on_cancel_signal);
        printf("CAPS cancel_sigusr1 delta_prompt\n");
#else
        printf("CAPS delta_prompt\n");
#endif
        fflush(stdout);
        printf("READY\n");
        fflush(stdout);
        std::vector<int64_t> last_prompt_ids;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str, crc_text;
            int req_max_new = 512;
            size_t delta_prefix_len = 0;
            uint32_t delta_prefix_crc = 0;
            bool is_delta_prompt = false;
            eng.sample_cfg = default_sample;
            if (!(iss >> cmd)) {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            if (cmd == "GEN_S" || cmd == "GEN_DS") {
                is_delta_prompt = cmd == "GEN_DS";
                float r_temp = 0.0f, r_top_p = 1.0f;
                int r_top_k = 0;
                uint64_t r_seed = 42ULL;
                if (!(iss >> req_mode >> req_max_new >> r_temp >> r_top_p >> r_top_k >> r_seed >> req_stops_str)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                if (is_delta_prompt) {
                    unsigned long long plen = 0;
                    try {
                        if (!(iss >> plen >> crc_text >> req_ids_str)) throw std::runtime_error("bad delta header");
                        delta_prefix_len = (size_t)plen;
                        delta_prefix_crc = (uint32_t)std::stoul(crc_text, nullptr, 16);
                    } catch (...) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                } else if (!(iss >> req_ids_str)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                if (eng.is_sm75 && r_temp > 0.0f && !eng.enable_sampling) {
                    printf("ERR sampling_requires_allow_sampling\n");
                    fflush(stdout);
                    continue;
                }
                eng.sample_cfg.temp  = r_temp;
                eng.sample_cfg.top_p = r_top_p;
                eng.sample_cfg.top_k = r_top_k;
                eng.sample_cfg.seed  = r_seed;
            } else if (cmd == "GEN" || cmd == "GEN_D") {
                is_delta_prompt = cmd == "GEN_D";
                if (!(iss >> req_mode >> req_max_new >> req_stops_str)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                if (is_delta_prompt) {
                    unsigned long long plen = 0;
                    try {
                        if (!(iss >> plen >> crc_text >> req_ids_str)) throw std::runtime_error("bad delta header");
                        delta_prefix_len = (size_t)plen;
                        delta_prefix_crc = (uint32_t)std::stoul(crc_text, nullptr, 16);
                    } catch (...) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                } else if (!(iss >> req_ids_str)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
            } else {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            const bool req_speculative = req_mode == "dflash2" || req_mode == "hybrid";
            if (eng.is_sm75 && req_mode != "nospec" && !(req_speculative && eng.has_dflash)) {
                printf("ERR unsupported_mode_sm75\n");
                fflush(stdout);
                continue;
            }
            std::vector<int64_t> req_prompt;
            {
                std::string perr;
                bool valid = true;
                if (is_delta_prompt) {
                    std::vector<int64_t> suffix;
                    if (req_ids_str != "-" && !parse_i64_csv_strict(req_ids_str, suffix, perr)) valid = false;
                    if (valid && !reconstruct_delta_prompt(last_prompt_ids, delta_prefix_len,
                                                           delta_prefix_crc, suffix, req_prompt)) {
                        printf("ERR prefix_mismatch\n");
                        fflush(stdout);
                        continue;
                    }
                } else {
                    valid = parse_i64_csv_strict(req_ids_str, req_prompt, perr);
                }
                if (!valid || !validate_prompt_ids(req_prompt, eng.max_seq, VOCAB_SIZE, perr)) {
                    printf("ERR bad_prompt %s\n", perr.c_str());
                    fflush(stdout);
                    continue;
                }
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                fflush(stdout);
                continue;
            }
            if (req_max_new < 1) {
                printf("ERR bad_max_new %d\n", req_max_new);
                fflush(stdout);
                continue;
            }
            if (req_max_new > avail) req_max_new = avail;
            std::vector<int64_t> req_stops = stop_ids;
            if (req_stops_str != "-") {
                std::string perr;
                if (!parse_i64_csv_strict(req_stops_str, req_stops, perr)) {
                    printf("ERR bad_stop_ids %s\n", perr.c_str());
                    fflush(stdout);
                    continue;
                }
            }
            // Only accepted requests advance the delta reference.
            last_prompt_ids = req_prompt;
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
#if defined(SIGUSR1)
            g_q4_cancel_req = 0;  // clear any late SIGUSR1 from the previous request
#endif
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            fflush(stdout);
            if (eng.router_hist_enabled) eng.router_hist_flush_request();
        }
        bool hist_ok = true;
        if (eng.router_hist_enabled) hist_ok = eng.router_hist_write();
        if (eng.debug_log) {
            if (eng.sm75_conf_T_mode) {
                unsigned long long tot = 0;
                for (int t = 0; t < 9; ++t) tot += eng.sm75_conf_T_counts[t];
                printf("CONF_T_FREQ T2=%llu T4=%llu T6=%llu T8=%llu total=%llu\n",
                       (unsigned long long)eng.sm75_conf_T_counts[2],
                       (unsigned long long)eng.sm75_conf_T_counts[4],
                       (unsigned long long)eng.sm75_conf_T_counts[6],
                       (unsigned long long)eng.sm75_conf_T_counts[8], tot);
                fflush(stdout);
            }
            if (eng.sm75_leaf_mode > 0) {
                printf("LEAF_STATS mode=%d steps=%llu tree_steps=%llu side_selected_nodes=%llu side_accepted_steps=%llu side_accepted_nodes=%llu\n",
                       eng.sm75_leaf_mode,
                       (unsigned long long)eng.sm75_leaf_steps,
                       (unsigned long long)eng.sm75_leaf_tree_steps,
                       (unsigned long long)eng.sm75_leaf_side_selected,
                       (unsigned long long)eng.sm75_leaf_side_accepted_steps,
                       (unsigned long long)eng.sm75_leaf_side_accepted_nodes);
                fflush(stdout);
            }
            if (eng.sm75_leaf_mode > 0) {
                fprintf(stderr, "sm75_tree_steps=%llu\n", (unsigned long long)eng.sm75_leaf_tree_steps);
                fflush(stderr);
            }
        }
        return hist_ok ? 0 : 1;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    if (prompts.empty()) {
        std::fprintf(stderr, "ERROR: no prompts (empty ids input)\n");
        return 1;
    }
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        std::string verr;
        if (!validate_prompt_ids(prompts[pi], max_seq, VOCAB_SIZE, verr)) {
            std::fprintf(stderr, "ERROR: prompt %zu: %s\n", pi, verr.c_str());
            return 1;
        }
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    if (eng.debug_log) {
        if (eng.sm75_conf_T_mode) {
            unsigned long long tot = 0;
            for (int t = 0; t < 9; ++t) tot += eng.sm75_conf_T_counts[t];
            printf("CONF_T_FREQ T2=%llu T4=%llu T6=%llu T8=%llu total=%llu\n",
                   (unsigned long long)eng.sm75_conf_T_counts[2],
                   (unsigned long long)eng.sm75_conf_T_counts[4],
                   (unsigned long long)eng.sm75_conf_T_counts[6],
                   (unsigned long long)eng.sm75_conf_T_counts[8], tot);
        }
        if (eng.sm75_leaf_mode > 0) {
            fprintf(stderr, "sm75_tree_steps=%llu\n", (unsigned long long)eng.sm75_leaf_tree_steps);
            fflush(stderr);
        }
    }
    return 0;
}
