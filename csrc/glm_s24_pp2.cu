// Short native S24 pipeline. Host duties: checked GGUF I/O, expert staging,
// scheduling, and transporting IDs. All inference arithmetic runs on device.
#include <algorithm>
#include "glm_s24_gpu_experts.cuh"
#include "glm_s24_warp_q8k.cuh"
#include "glm_s24_greedy.cuh"
#include "glm_s24_stile.cuh"
#include "glm_s24_q4k.cuh"
#include "glm_s24_input.hpp"
#include "glm_s24_pp2_input.hpp"
#include "cpu_lane140.h"
#include "host_bank140.hpp"
#include <unordered_map>
#include <memory>
#include <chrono>
#include <iostream>
#include <cstdlib>
#ifdef Q4SM_S24_NVTX
#include <nvtx3/nvToolsExt.h>
#endif
#include "glm_s24_cache.hpp"
#include "glm_s24_placement.hpp"
#include "glm_s24_wave.hpp"

namespace q4iq::glm_s24::gpu {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__device__ inline float act_exp(float x) { return detail::activation_exp(x); }
} // namespace q4iq::glm_s24::gpu
#include "glm_s24_copy_lane.cuh"
#include "glm_s24_gpu_mix.cuh"
#include "glm_s24_gpu_kda.cuh"

namespace q4iq::glm_s24::gpu {
constexpr size_t stream_bytes = sizeof(Input);

__global__ void embed(const Byte* row, float* residual) {
    int i = blockIdx.x*256 + threadIdx.x;
    int j = threadIdx.x;
    const Byte* b = row + blockIdx.x * 210;
    int lo = (b[64*(j/128)+32*((j/32)%2)+j%32] >> (4*((j/64)%2))) & 15;
    int hi = (b[128+32*(j/128)+j%32] >> (2*((j/32)%4))) & 3;
    float v = fp16(b+208) * int8_t(b[192+j/16]) * (lo+16*hi-32);
    for (int s = 0; s < 4; ++s) residual[s*4096+i] = v;
}

__global__ void norm(float* x, const float* w, int n) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(x[i]*x[i]);
    float inv = 1.f/sqrtf(float(sum/n) + 1.e-5f);
    for (int i = 0; i < n; ++i) x[i] = x[i]*inv*w[i];
}
__global__ void mean4(const float* x, float* y) {
    int i = blockIdx.x*256 + threadIdx.x;
    y[i] = (x[i]+x[i+4096]+x[i+8192]+x[i+12288])*.25f;
}
__global__ void accumulate(float* sum, const float* y, const float* weights, int slot) {
    int i = blockIdx.x*256 + threadIdx.x;
    sum[i] += weights ? y[i]*weights[slot] : y[i];
}

// All three KDA QKV projections share one encoded input.
__global__ void kda_qkv_12(const Byte* q0, const Byte* q1, const Byte* q2,
                           const Byte* codes, float* qkv) {
    const Byte* w = blockIdx.y==0 ? q0 : blockIdx.y==1 ? q1 : q2;
    ::gemv_row<12,true>(w,codes,qkv+blockIdx.y*8192,8192,16*144,16);
}
__global__ void qkv_compare(const float* a, const float* b, unsigned* mismatches) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < 3*8192 && __float_as_uint(a[i]) != __float_as_uint(b[i]))
        atomicAdd(mismatches,1u);
}

// All complete four-token groups fit in the selected set for this short path.
__global__ void attend(const float* absorbed, const float* cache, int n, float* result) {
    int h = blockIdx.x, j = threadIdx.x;
    __shared__ float p[pp2_positions];
    if (j < pp2_positions) {
        float lanes[8]{};
        if (j < n)
            for (int i = 0; i < 512; ++i)
                lanes[i%8] = fmaf(absorbed[h*512+i],cache[j*512+i],lanes[i%8]);
        p[j] = mix_detail::sum8(lanes)/16.f;
    }
    __syncthreads();
    if (j == 0) {
        float peak = p[0];
        for (int i = 1; i < n; ++i) peak = fmaxf(peak,p[i]);
        for (int i = 0; i < n; ++i) p[i] = act_exp(p[i]-peak);
        // GGML AVX2 softmax adds zero-padded eight-lane reductions in double.
        double sum = 0;
        for (int i = 0; i < n; i += 8) sum += mix_detail::sum8(p+i);
        for (int i = 0; i < n; ++i) p[i] *= float(1./sum);
    }
    __syncthreads();
    float lanes[8]{};
    for (int i = 0; i < n; ++i)
        lanes[i%8] = fmaf(p[i],cache[i*512+j],lanes[i%8]);
    result[h*512+j] = mix_detail::sum8(lanes);
}

// A device-written counter is read back only after the stream completes.
__global__ void mark(unsigned* counter, const float* residual) {
    if (!isfinite(residual[0])) *counter = ~0u;
    else if (*counter != ~0u) ++*counter;
}

struct Work {
    float residual[16384], mid[16384], normalized[4096], post[4], comb[16], tmp[8192];
    float proj[4096], gate[8*2048], up[8*2048], down[8*4096], sum[4096], weights[8];
    int ids[8];
    float qkv[3*8192], low[1536], f[8192], g[8192], beta[64], gated[8192];
    float absorbed[64*512], combined[64*512], values[64*256], logits[vocab];
    alignas(4) Byte codes[32768/32*34 + 32768/256*292];
    // Largest routed slice is IQ3_XXS down (98 bytes per 256 weights).
    Byte expert[4096 * (2048 / 256) * 98];
    float reference[4096];
    float shared_buf[8192];
    unsigned completed, rms_replays;
};
struct State {
    ExpertSlots slots;
    ExpertPlacement placement;
    Byte* peer_pool{};
    Byte* pool{};
    float *history{}, *scan{}, *conv{}, *cache{};
    std::array<uint8_t,120> valid{};
};

using Clock = std::chrono::steady_clock;
inline double ms(Clock::duration d) {
    return std::chrono::duration<double,std::milli>(d).count();
}

// Profile only the first decode step of each request. Adjacent CUDA
// timestamps measure stream intervals including any host submission gaps.
// Report host waits separately: these overlap GPU work and are not additive.
struct DecodeTrace {
    enum Phase { inv_rms, projection, sinkhorn, mix_norm, kda_path,
                 kda_qkv, kda_fgb, kda_filter, kda_scan, kda_output,
                 mla_path, merge_attn, dense, probability, selection, readback, routed,
                 shared, merge_ffn, head, phases };
    // Two mixes, KDA, attention merge, four route stages, shared FFN and merge.
    static constexpr int sparse_kda_intervals = 2*4 + 5 + 1 + 4 + 2;
    static constexpr int max_intervals = 24*sparse_kda_intervals + 1; // plus head
    std::vector<cudaEvent_t> marks;
    std::vector<Phase> labels;
    bool active = false;
    Clock::duration id_wait{};
    void init() {
        marks.reserve(1+max_intervals);
        labels.reserve(max_intervals);
        for (int i=0; i<1+max_intervals; ++i) {
            cudaEvent_t event;
            check(cudaEventCreate(&event));
            marks.push_back(event);
        }
    }
    void begin() {
        if (marks.empty()) return;
        active = true;
        id_wait = {};
        labels.clear();
        check(cudaEventRecord(marks.front()));
    }
    void end_phase(Phase phase) {
        if (!active) return;
        labels.push_back(phase);
        check(cudaEventRecord(marks.at(labels.size())));
    }
    void report(int dev) {
        if (labels.empty()) return;
        check(cudaEventSynchronize(marks.at(labels.size())));
        double totals[phases]{};
        for (size_t i=0; i<labels.size(); ++i) {
            float elapsed;
            check(cudaEventElapsedTime(&elapsed,marks[i],marks[i+1]));
            totals[labels[i]] += elapsed;
        }
        labels.clear();
        totals[kda_path] = totals[kda_qkv]+totals[kda_fgb]+totals[kda_filter]
                         + totals[kda_scan]+totals[kda_output];
        double attention = totals[inv_rms]+totals[projection]+totals[sinkhorn]+totals[mix_norm]
                         + totals[kda_path]+totals[mla_path]+totals[merge_attn];
        std::fprintf(stderr,"s24 detail rank=%d inv_rms_ms=%.3f projection_ms=%.3f sinkhorn_ms=%.3f "
                     "mix_norm_ms=%.3f kda_ms=%.3f mla_ms=%.3f merge_attn_ms=%.3f "
                     "probability_ms=%.3f selection_ms=%.3f kda_qkv_ms=%.3f kda_fgb_ms=%.3f "
                     "kda_filter_ms=%.3f kda_scan_ms=%.3f kda_output_ms=%.3f\n",
                     dev,totals[inv_rms],totals[projection],totals[sinkhorn],totals[mix_norm],
                     totals[kda_path],totals[mla_path],totals[merge_attn],totals[probability],
                     totals[selection],totals[kda_qkv],totals[kda_fgb],totals[kda_filter],
                     totals[kda_scan],totals[kda_output]);
        std::fprintf(stderr,"s24 profile rank=%d attention_ms=%.3f dense_ms=%.3f router_ms=%.3f "
                     "readback_ms=%.3f routed_ms=%.3f shared_ms=%.3f merge_ms=%.3f head_ms=%.3f "
                     "host_id_wait_ms=%.3f\n",dev,attention,totals[dense],totals[probability]+totals[selection],
                     totals[readback],totals[routed],totals[shared],totals[merge_ffn],totals[head],ms(id_wait));
    }
};

// Optional single-request diagnostic for the pinned GGML test. Never
// capture a serving request or enable these synchronous reads in timings.
struct StateDump {
    struct Close { void operator()(FILE* f) const { std::fclose(f); } };
    std::unique_ptr<FILE,Close> file;
    std::vector<float> scratch;
    void write(const float* data, size_t count) {
        const auto offset = scratch.size();
        scratch.resize(offset+count);
        check(cudaMemcpy(scratch.data()+offset,data,count*sizeof(float),cudaMemcpyDeviceToHost));
        if (file) flush_to(file.get());
    }
    // While the second rank emits position p-1, buffer rank zero's p.
    void flush_to(FILE* dest) {
        if (std::fwrite(scratch.data(),sizeof(float),scratch.size(),dest)!=scratch.size())
            throw std::runtime_error("failed to write PP2 state");
        scratch.clear();
    }
};

// One immutable copy per GGUF matrix. Both ranks may read the same
// matrix concurrently, including when LFU moves a slot to the peer.
// Construct before Rank so both copy streams drain before unpinning.
class HostBank {
    struct Block {
        Byte* ptr{};        // visible expert matrix start
        size_t bytes{};     // 288 * stride
        void* map_base{};   // split mmap base including guard pages
        size_t map_bytes{};
        bool split{};
    };
    std::unordered_map<const ExpertMatrix*, Block> data;
    size_t split_matrices_ = 0;
    long long proof_n0_ = 0, proof_n1_ = 0, proof_other_ = 0;
    static void pread_all(int fd, uint64_t start, void* dst, size_t len) {
        size_t done = 0;
        while (done < len) {
            const ssize_t got = ::pread(fd, static_cast<Byte*>(dst)+done, len-done,
                                        static_cast<off_t>(start+done));
            if (got < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("incomplete expert half slice");
            }
            if (got == 0) throw std::runtime_error("incomplete expert half slice");
            done += static_cast<size_t>(got);
        }
    }
    static void load_split_half(const ExpertMatrix& m, Byte* ptr, int cpu, int second) {
        if (!q4sm140::pin_current_thread(cpu))
            throw std::runtime_error("cannot pin host-bank loader thread");
        int node = -1;
        std::string nerr;
        if (!q4sm140::current_numa_node(node, nerr))
            throw std::runtime_error("host-bank loader NUMA lookup: " + nerr);
        const int want_node = second ? 1 : 0;
        if (node != want_node)
            throw std::runtime_error("host-bank loader CPU is not on its target NUMA node");
        if (!q4sm140::bind_split_half(ptr, m.stride, 288, second, want_node, nerr))
            throw std::runtime_error("host-bank split mbind: " + nerr);
        const int fd = fileno(m.file);
        if (fd < 0) throw std::runtime_error("invalid expert shard file");
        const size_t half = m.stride / 2;
        const uint64_t max_off = uint64_t(std::numeric_limits<off_t>::max());
        for (int id=0; id<288; ++id) {
            detail::validate_expert_read(m.file,m.stride,id);
            const uint64_t start = m.offset + uint64_t(id)*m.stride + (second ? half : 0);
            const size_t len = second ? m.stride-half : half;
            if (start > max_off || len > max_off - start)
                throw std::runtime_error("invalid expert half slice offset");
            pread_all(fd,start,ptr+size_t(id)*m.stride+(second?half:0),len);
        }
    }
public:
    ~HostBank() {
        for (auto& kv : data) {
            Block& b = kv.second;
            if (b.split) {
                if (b.ptr) (void)cudaHostUnregister(b.ptr);
                if (b.map_base && b.map_bytes) (void)munmap(b.map_base,b.map_bytes);
            } else if (b.ptr) {
                (void)cudaFreeHost(b.ptr);
            }
        }
    }
    size_t load(const ExpertMatrix& m, bool split=false, int cpu0=0, int cpu1=14) {
        detail::validate_expert_read(m.file,m.stride,287);
        if (m.stride > sizeof(Work::expert))
            throw std::runtime_error("oversized expert");
        const size_t bytes = 288*m.stride;
        if (!split) {
            Byte* ptr = nullptr;
            check(cudaHostAlloc(&ptr,bytes,cudaHostAllocPortable));
            try {
                for (int id=0; id<288; ++id)
                    m.pread_into(id,ptr+id*m.stride,m.stride);
            } catch (...) {
                cudaFreeHost(ptr);
                throw;
            }
            data.emplace(&m,Block{ptr,bytes,nullptr,0,false});
            return bytes;
        }
        const long page = sysconf(_SC_PAGESIZE);
        if (page != 4096 || m.stride % 8192 != 0)
            throw std::runtime_error("host-bank split requires 4 KiB pages and page-aligned halves");
        const size_t guard = size_t(page);
        void* raw = mmap(nullptr,bytes+2*guard,PROT_READ|PROT_WRITE,
                         MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (raw == MAP_FAILED) throw std::runtime_error("host-bank mmap failed");
        Byte* ptr = static_cast<Byte*>(raw)+guard;
        if (mprotect(raw,guard,PROT_NONE)!=0 ||
            mprotect(static_cast<Byte*>(raw)+guard+bytes,guard,PROT_NONE)!=0 ||
            madvise(ptr,bytes,MADV_NOHUGEPAGE)!=0) {
            munmap(raw,bytes+2*guard);
            throw std::runtime_error("host-bank guard/madvise failed");
        }
        std::exception_ptr err0, err1;
        std::thread a([&]{ try { load_split_half(m,ptr,cpu0,0); } catch(...) { err0=std::current_exception(); } });
        std::thread b([&]{ try { load_split_half(m,ptr,cpu1,1); } catch(...) { err1=std::current_exception(); } });
        a.join(); b.join();
        if (err0 || err1) {
            munmap(raw,bytes+2*guard);
            if (err0) std::rethrow_exception(err0);
            std::rethrow_exception(err1);
        }
        q4sm140::PlacementCount pc;
        std::string perr;
        if (!q4sm140::verify_split_placement(ptr,bytes,m.stride,288,page,pc,perr)) {
            munmap(raw,bytes+2*guard);
            throw std::runtime_error("host-bank pre-register placement: "+perr);
        }
        check(cudaHostRegister(ptr,bytes,cudaHostRegisterPortable));
        const long long n0=pc.node0_pages, n1=pc.node1_pages, other=pc.other_pages;
        if (!q4sm140::verify_split_placement(ptr,bytes,m.stride,288,page,pc,perr)) {
            (void)cudaHostUnregister(ptr);
            munmap(raw,bytes+2*guard);
            throw std::runtime_error("host-bank post-register placement: "+perr);
        }
        if (pc.node0_pages!=n0 || pc.node1_pages!=n1 || pc.other_pages!=other) {
            (void)cudaHostUnregister(ptr);
            munmap(raw,bytes+2*guard);
            throw std::runtime_error("host-bank placement changed across registration");
        }
        proof_n0_ += pc.node0_pages;
        proof_n1_ += pc.node1_pages;
        proof_other_ += pc.other_pages;
        ++split_matrices_;
        data.emplace(&m,Block{ptr,bytes,raw,bytes+2*guard,true});
        return bytes;
    }
    const Byte* slice(const ExpertMatrix& m, int id) const {
        detail::validate_expert_read(m.file,m.stride,id);
        return data.at(&m).ptr+id*m.stride;
    }
    bool split_enabled() const { return split_matrices_ != 0; }
    size_t split_matrices() const { return split_matrices_; }
    long long proof_node0_pages() const { return proof_n0_; }
    long long proof_node1_pages() const { return proof_n1_; }
    long long proof_other_pages() const { return proof_other_; }
};

struct Rank {
    const HostBank* resident = nullptr;
    StateDump* dump = nullptr;
    StateDump* router_dump = nullptr;
    DecodeTrace trace;
    bool verify_groups = false;
    bool stile = false;
    bool verify_qkv = false;
    bool log_routes = false;
    bool guarded_rms = false;
    bool packed_iq = false;
    bool packed_q4k = false;
    bool warp_q8k = false;
    bool parallel_greedy = false;
    bool parallel_route = false;
    Rank* peer{};
    float* ordered{};
    bool decoding = false;
    int request_id = 0;
    int assisted = 0, returned = 0;
    std::vector<std::array<int,10>> pending_routes;
    void emit_routes() {
        for (const auto& a : pending_routes)
            std::fprintf(stderr,"s24 route %d %d %d %d %d %d %d %d %d %d\n",
                         a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]);
        pending_routes.clear();
    }
    int checked_groups = 0, checked_experts = 0, checked_qkv = 0;
    unsigned* qkv_mismatch{};
    Clock::duration reads{}, copies{};
    size_t staged_bytes = 0, hits = 0, misses = 0;
    int dev;
    Work* w{};
    std::vector<void*> allocations;
    std::unordered_map<const void*,void*> weights;
    std::array<State,45> state{};
    std::vector<uint8_t> stage;
    struct HostSlot {
        Byte* data{};
        cudaEvent_t consumed{};
    };
    HostSlot host[2]{};
    CopyLane lane;
    Byte* transfer[2]{};
    float* shared_result{};
    // Q4SM-140 CPU cold-expert lane state (inactive when cpu_lane is false).
    CpuPool140* cpu_pool = nullptr;
    bool cpu_lane = false;
    bool cpu_group = false;
    size_t cpu_groups = 0;
    float* cpu_norm_host{};
    struct CpuStage { float* data{}; cudaEvent_t done{}; bool used{}; };
    static constexpr int cpu_stage_count = 32;
    std::array<CpuStage,cpu_stage_count> cpu_stage{};
    int cpu_stage_next = 0;
    size_t cpu_calls = 0, cache_misses = 0, promotions = 0;
    size_t cpu_norm_bytes = 0, cpu_activation_bytes = 0;
    Clock::duration cpu_compute{};
    void init_cpu_lane() {
        check(cudaMallocHost(&cpu_norm_host,sizeof(float)*4096));
        for (auto& st : cpu_stage) {
            check(cudaMallocHost(&st.data,sizeof(float)*4096));
            check(cudaEventCreateWithFlags(&st.done,cudaEventDisableTiming));
            st.used = false;
        }
    }
    void init_lane() {
        lane.init();
        for (int i=0; i<2; ++i) {
            transfer[i] = static_cast<Byte*>(allocate(sizeof(w->expert)));
            lane.release(i); // order initial memset before first upload
        }
        shared_result = static_cast<float*>(allocate(4096*sizeof(float)));
    }
    unsigned next_host = 0;
    Clock::duration reuse_wait{};
    size_t uploads = 0;
    void init_pinned() {
        for (auto& slot : host) {
            check(cudaMallocHost(&slot.data,sizeof(w->expert)));
            check(cudaEventCreateWithFlags(&slot.consumed,cudaEventDisableTiming));
        }
    }
    explicit Rank(int d) : dev(d) {}
    Rank(const Rank&) = delete;
    ~Rank() {
        if (!allocations.empty()) {
            cudaSetDevice(dev);
            lane.close();
            // Also covers an exception between enqueue and event record.
            if (host[0].data) cudaStreamSynchronize(nullptr);
            for (auto& slot : host) {
                if (slot.consumed) cudaEventDestroy(slot.consumed);
                if (slot.data) cudaFreeHost(slot.data);
            }
            for (auto event : trace.marks) cudaEventDestroy(event);
            for (void* p : allocations) cudaFree(p);
        }
        if (cpu_norm_host) { (void)cudaFreeHost(cpu_norm_host); cpu_norm_host = nullptr; }
        for (auto& st : cpu_stage) {
            if (st.done) (void)cudaEventDestroy(st.done);
            if (st.data) (void)cudaFreeHost(st.data);
            st.done = nullptr; st.data = nullptr;
        }
    }
    void* allocate(size_t bytes, const void* from = nullptr) {
        void* p;
        check(cudaMalloc(&p,bytes));
        allocations.push_back(p);
        if (from) check(cudaMemcpy(p,from,bytes,cudaMemcpyHostToDevice));
        else check(cudaMemset(p,0,bytes));
        return p;
    }
    void init() {
        check(cudaSetDevice(dev));
        int access = 0;
        check(cudaDeviceCanAccessPeer(&access,dev,1-dev));
        if (!access) throw std::runtime_error("PP2 peer path unavailable");
        check(cudaDeviceEnablePeerAccess(1-dev,0));
        w = static_cast<Work*>(allocate(sizeof(Work)));
    }
    void reset() {
        check(cudaSetDevice(dev));
        check(cudaMemset(w,0,sizeof(Work)));
        for (auto& s : state) {
            if (s.cache) check(cudaMemset(s.cache,0,pp2_positions*512*sizeof(float)));
            if (s.history) check(cudaMemset(s.history,0,9*8192*sizeof(float)));
            if (s.scan) check(cudaMemset(s.scan,0,8192*128*sizeof(float)));
            // s.conv contains immutable convolution weights.
        }
        reads = copies = reuse_wait = Clock::duration{};
        uploads = 0;
        assisted = returned = 0;
        checked_groups = checked_experts = checked_qkv = 0;
        if (verify_qkv) check(cudaMemset(qkv_mismatch,0,sizeof(unsigned)));
        hits = misses = staged_bytes = 0;
        cpu_calls = cache_misses = promotions = cpu_groups = 0;
        cpu_norm_bytes = cpu_activation_bytes = 0;
        cpu_compute = Clock::duration{};
    }
    void load(const std::vector<WeightTarget>& targets, size_t first, size_t end) {
        for (size_t i = first; i < end; ++i) {
            const auto& t = targets[i];
            if (!t.experts) weights.emplace(t.dest,allocate(t.bytes,t.dest));
        }
    }
    template<class T> auto ptr(const std::vector<T>& v) {
        using P = std::conditional_t<std::is_same_v<T,float>,float,Byte>;
        return static_cast<const P*>(weights.at(v.data()));
    }
    void layer_state(int l, const KdaWeights* k) {
        State& s = state[l];
        if (!k) {
            s.cache = static_cast<float*>(allocate(pp2_positions*512*sizeof(float)));
            return;
        }
        s.history = static_cast<float*>(allocate(9*8192*sizeof(float)));
        s.scan = static_cast<float*>(allocate(8192*128*sizeof(float)));
        s.conv = static_cast<float*>(allocate(3*8192*4*sizeof(float)));
        for (int i = 0; i < 3; ++i)
            check(cudaMemcpy(s.conv+i*8192*4,ptr(k->conv[i]),8192*4*sizeof(float),cudaMemcpyDeviceToDevice));
    }
    // Single dispatch point for all PP2 Q8_K activation encodes. The default
    // path keeps the original encode<false> launch geometry exactly; the
    // opt-in warp path launches one warp per contiguous 256-float block on
    // the same default stream (one launch per encode call sits at each caller).
    void encode_q8k(const float* x, int count, dim3 grid, dim3 block) {
        if (warp_q8k)
            encode_warp_q8k<<<count,32>>>(x,w->codes,count);
        else
            encode<false><<<grid,block>>>(x,w->codes,count);
    }
    template<int type, bool scalar = false>
    void project(const Byte* matrix, const float* x, float* y, int cols, int rows, int heads = 1) {
        constexpr int size = type==8 ? 34 : type==12 ? 144 : type==14 ? 210 :
                             type==16 ? 66 : type==18 ? 98 : 82;
        const int blocks = cols/(type==8 ? 32 : 256);
        const int stride = blocks*(type==8 ? 34 : 292);
        if (size_t(stride)*heads > sizeof(w->codes)) throw std::runtime_error("activation too large");
        if constexpr (type == 8)
            encode<true><<<(blocks*heads+127)/128,128>>>(x,w->codes,blocks*heads);
        else
            encode_q8k(x,blocks*heads,dim3((blocks*heads+127)/128),dim3(128));
        check(cudaGetLastError());
        for (int h = 0; h < heads; ++h) {
            if constexpr (type==12 && !scalar) {
                if (packed_q4k) {
                    q4k_project<false><<<(rows+15)/16,128>>>(matrix+size_t(h)*rows*blocks*size,
                        nullptr,nullptr,w->codes+h*stride,y+h*rows,rows,blocks);
                    continue;
                }
            }
            ::kernel<type,true><<<(rows+3)/4,32>>>(matrix+size_t(h)*rows*blocks*size,
                w->codes+h*stride,y+h*rows,rows,blocks*size,blocks,stride);
        }
        check(cudaGetLastError());
    }
    void prepare(const AttentionWeights& m, const float* x) {
        mix(trace,x,ptr(m.fn.values),ptr(m.base.values),ptr(m.scale.values),ptr(m.norm.values),
            w->post,w->comb,w->normalized,w->tmp,guarded_rms ? &w->rms_replays : nullptr);
    }
    void recurrent(const KdaWeights& k, State& s) {
        encode_q8k(w->normalized,16,dim3(1),dim3(128));
        check(cudaGetLastError());
        if (packed_q4k)
            q4k_project<true><<<dim3(512,3),128>>>(ptr(k.qkv[0]),ptr(k.qkv[1]),ptr(k.qkv[2]),
                                                   w->codes,w->qkv,8192,16);
        else kda_qkv_12<<<dim3(2048,3),32>>>(ptr(k.qkv[0]),ptr(k.qkv[1]),ptr(k.qkv[2]),
                                        w->codes,w->qkv);
        check(cudaGetLastError());
        trace.end_phase(DecodeTrace::kda_qkv);
        if (verify_qkv) {
            // w->down is unused until after the attention merge; reuse it for
            // the reference QKV outputs and compare on device.
            for (int i=0; i<3; ++i)
                project<12,true>(ptr(k.qkv[i]),w->normalized,w->down+i*8192,4096,8192);
            qkv_compare<<<(3*8192+255)/256,256>>>(w->qkv,w->down,qkv_mismatch);
            check(cudaGetLastError());
            ++checked_qkv;
        }
        project<8>(ptr(k.fa),w->normalized,w->low,4096,128);
        project<8>(ptr(k.fb),w->low,w->f,128,8192);
        project<8>(ptr(k.ga),w->normalized,w->low,4096,128);
        project<8>(ptr(k.gb),w->low,w->g,128,8192);
        project<8>(ptr(k.beta),w->normalized,w->beta,4096,64);
        trace.end_phase(DecodeTrace::kda_fgb);
        kda_filter(w->qkv,s.conv,s.history);
        trace.end_phase(DecodeTrace::kda_filter);
        kda_scan(w->qkv,s.scan,w->f,w->g,w->beta,ptr(k.bias),ptr(k.decay),ptr(k.norm),w->gated);
        trace.end_phase(DecodeTrace::kda_scan);
        project<12>(ptr(k.output),w->gated,w->proj,8192,4096);
        trace.end_phase(DecodeTrace::kda_output);
    }
    void mla(const MlaWeights& m, State& s, int pos) {
        project<12>(ptr(m.qa),w->normalized,w->low,4096,1536);
        norm<<<1,1>>>(w->low,ptr(m.qnorm),1536);
        float* kv = s.cache+512*pos;
        project<12>(ptr(m.kva),w->normalized,kv,4096,512);
        norm<<<1,1>>>(kv,ptr(m.kvnorm),512);
        project<12>(ptr(m.qb),w->low,w->qkv,1536,16384);
        project<14>(ptr(m.kb),w->qkv,w->absorbed,256,512,64);
        attend<<<64,512>>>(w->absorbed,s.cache,pos+1,w->combined);
        project<14>(ptr(m.vb),w->combined,w->values,512,256,64);
        project<12>(ptr(m.output),w->values,w->proj,16384,4096);
    }
    void cache_layer(int l, const MoeWeights& m, int capacity, bool lfu) {
        State& s = state[l];
        s.slots.configure(capacity,lfu);
        if (!capacity) return;
        if (stile && (m.gate.stride!=StileMatrix<16>::bytes ||
                      m.up.stride!=StileMatrix<16>::bytes ||
                      m.down.stride!=(m.down_type==ExpertDown::iq2_s ?
                                      StileMatrix<22>::bytes : StileMatrix<18>::bytes)))
            throw std::runtime_error("incompatible S24 STile strides");
        size_t bytes = capacity * (m.gate.stride + m.up.stride + m.down.stride);
        void* pool = nullptr;
        check(cudaMalloc(&pool,bytes));
        allocations.push_back(pool);
        s.pool = static_cast<Byte*>(pool);
    }
    void shared_expert(const MoeWeights& m, float* gate, float* up, float* down) {
        project<12>(ptr(m.shared_gate),w->normalized,gate,4096,2048);
        project<12>(ptr(m.shared_up),w->normalized,up,4096,2048);
        swiglu<<<8,256>>>(gate,up);
        project<12>(ptr(m.shared_down),gate,down,2048,4096);
    }
    void pinned_expert(const ExpertMatrix& bank, int id, Byte* dest, int i,
                       const MoeWeights* parallel) {
        auto& slot = host[i];
        // Host reuse waits only for DMA. Device reuse also waits for pack.
        const auto wait = Clock::now();
        // Immutable sources need no host reuse fence. Device-slot fences
        // and ready events still order transfers, projections and packing.
        if (!resident) check(cudaEventSynchronize(slot.consumed));
        const auto start = Clock::now();
        reuse_wait += start-wait;
#ifdef Q4SM_S24_NVTX
        nvtxRangePushA(dev ? "s24.read1" : "s24.read0");
#endif
        const Byte* source = slot.data;
        if (resident) source = resident->slice(bank,id);
        else if (peer && decoding) bank.pread_into(id,slot.data,sizeof(w->expert));
        else bank.read_into(id,slot.data,sizeof(w->expert));
#ifdef Q4SM_S24_NVTX
        nvtxRangePop();
#endif
        const auto loaded = Clock::now();
        reads += loaded-start;
        staged_bytes += bank.stride;
        if (lane.stream) lane.acquire(i);
        check(cudaMemcpyAsync(dest,source,bank.stride,cudaMemcpyHostToDevice,lane.stream));
        check(cudaEventRecord(slot.consumed,lane.stream));
        copies += Clock::now()-loaded;
        ++uploads;
        // On the last down upload, only gate[0:2048] is live after SwiGLU.
        // The shared output must survive any remaining grouped hits.
        if (parallel) shared_expert(*parallel,w->up,w->down,shared_result);
        if (lane.stream) lane.ready(slot.consumed);
        if (verify_groups) {
            stage.resize(bank.stride);
            check(cudaMemcpy(stage.data(),dest,bank.stride,cudaMemcpyDeviceToHost));
            if (resident) bank.pread_into(id,slot.data,sizeof(w->expert));
            if (std::memcmp(stage.data(),slot.data,bank.stride))
                throw std::runtime_error("pinned expert transfer mismatch");
        }
    }
    void pageable_expert(const ExpertMatrix& bank, int id, Byte* dest) {
        const auto start = Clock::now();
        bank.read(id,stage);
        const auto loaded = Clock::now();
        reads += loaded-start;
        staged_bytes += stage.size();
        if (stage.size()>sizeof(w->expert)) throw std::runtime_error("oversized expert");
        check(cudaMemcpy(dest,stage.data(),stage.size(),cudaMemcpyHostToDevice));
        // Blocking API time includes waiting for prior device work.
        copies += Clock::now()-loaded;
    }
    // Only the cache slot is tiled. Project from raw GGUF in route order.
    template<int type>
    void miss_projection(const ExpertMatrix& bank, int id, Byte* slot,
                         const float* x, float* y, const MoeWeights* parallel = nullptr) {
        constexpr int cols = type==16 ? 4096 : 2048;
        constexpr int rows = type==16 ? 2048 : 4096;
        const int i = next_host;
        Byte* raw = lane.stream ? transfer[i] : (stile ? w->expert : slot);
        if (host[0].data) {
            next_host ^= 1;
            pinned_expert(bank,id,raw,i,parallel);
        } else pageable_expert(bank,id,raw);
        project<type>(raw,x,y,cols,rows);
        if (stile) check(pack_stile<type>(raw,slot));
        if (lane.stream) lane.release(i);
    }
    // Only for verification: reread the original GGUF rather than trusting
    // the layout being tested. Diagnostic reads are outside cache accounting.
    const Byte* reference_matrix(const ExpertMatrix& bank, int id, const Byte* cached) {
        if (!stile) return cached;
        bank.read(id,stage);
        if (stage.size()>sizeof(w->expert)) throw std::runtime_error("oversized expert");
        check(cudaMemcpy(w->expert,stage.data(),stage.size(),cudaMemcpyHostToDevice));
        return w->expert;
    }
    template<bool raw, bool packed>
    void grouped_projections(ExpertBatch batch, ExpertDown type, int count) {
        constexpr int rows = packed ? 16 : 4;
        constexpr int threads = rows * 8;
        // All gate/up projections consume the same normalized vector.
        encode_q8k(w->normalized,16,dim3(1),dim3(32));
        grouped_gate_up<raw,packed><<<dim3(2048/rows,count,2),threads>>>(batch,w->codes,w->gate,w->up);
        swiglu<<<8*count,256>>>(w->gate,w->up);
        encode_q8k(w->gate,8*count,dim3(1),dim3(64));
        if (type==ExpertDown::iq2_s)
            grouped_down<22,raw,packed><<<dim3(4096/rows,count),threads>>>(batch,w->codes,w->down);
        else
            grouped_down<18,raw,packed><<<dim3(4096/rows,count),threads>>>(batch,w->codes,w->down);
    }
    template<bool raw>
    void grouped(ExpertBatch batch, const MoeWeights& m, const int* ids, int first, int count) {
        const ExpertDown type = m.down_type;
        static_assert(sizeof(w->codes) >= 8*8*292);
        if (verify_groups) {
            check(cudaMemcpy(w->reference,w->sum,sizeof(w->sum),cudaMemcpyDeviceToDevice));
            for (int i=0; i<count; ++i) {
                project<16>(reference_matrix(m.gate,ids[first+i],batch.gate[i]),w->normalized,w->gate,4096,2048);
                project<16>(reference_matrix(m.up,ids[first+i],batch.up[i]),w->normalized,w->up,4096,2048);
                swiglu<<<8,256>>>(w->gate,w->up);
                const Byte* down = reference_matrix(m.down,ids[first+i],batch.down[i]);
                if (type==ExpertDown::iq2_s) project<22>(down,w->gate,w->down,2048,4096);
                else project<18>(down,w->gate,w->down,2048,4096);
                accumulate<<<16,256>>>(w->reference,w->down,w->weights,first+i);
            }
        }
        if (!raw && packed_iq) grouped_projections<false,true>(batch,type,count);
        else grouped_projections<raw,false>(batch,type,count);
        grouped_sum<<<16,256>>>(w->sum,w->down,w->weights+first,count);
        check(cudaGetLastError());
        if (verify_groups) {
            float expected[4096], actual[4096];
            check(cudaMemcpy(expected,w->reference,sizeof(expected),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actual,w->sum,sizeof(actual),cudaMemcpyDeviceToHost));
            if (std::memcmp(expected,actual,sizeof(actual)))
                throw std::runtime_error("grouped expert sum differs from serial");
            ++checked_groups;
            checked_experts += count;
        }
    }
    struct RouteJob {
        int order, id;
        bool hit;
        Byte* slot;
    };
    struct RouteList {
        RouteJob jobs[8];
        int count = 0, last_miss = -1;
    };
    // Even when LFU reuses a slot twice in one layer, each physical
    // location has exactly one writer stream and consumes jobs in order.
    void run_list(const RouteList& list, const MoeWeights& m, Rank& home) {
        const bool local = this==&home;
        if (!local) {
            check(cudaSetDevice(dev));
            check(cudaMemcpyPeerAsync(w->normalized,dev,home.w->normalized,home.dev,
                                      sizeof(w->normalized),nullptr));
        }
        for (int i=0; i<list.count;) {
            const auto& job = list.jobs[i];
            int n = 1;
            if (job.hit) {
                while (i+n<list.count && list.jobs[i+n].hit) ++n;
                ExpertBatch batch{};
                for (int j=0; j<n; ++j) {
                    batch.gate[j] = list.jobs[i+j].slot;
                    batch.up[j] = batch.gate[j]+m.gate.stride;
                    batch.down[j] = batch.up[j]+m.up.stride;
                }
                grouped_projections<false,true>(batch,m.down_type,n);
                hits += n;
            } else {
                ++misses;
                Byte* up = job.slot+m.gate.stride;
                Byte* down = up+m.up.stride;
                miss_projection<16>(m.gate,job.id,job.slot,w->normalized,w->gate);
                miss_projection<16>(m.up,job.id,up,w->normalized,w->up);
                swiglu<<<8,256>>>(w->gate,w->up);
                const MoeWeights* parallel = local && i==list.last_miss ? &m : nullptr;
                if (m.down_type==ExpertDown::iq2_s)
                    miss_projection<22>(m.down,job.id,down,w->gate,w->down,parallel);
                else miss_projection<18>(m.down,job.id,down,w->gate,w->down,parallel);
            }
            for (int j=0; j<n; ++j) {
                float* dst = home.ordered + 4096*list.jobs[i+j].order;
                const float* src = w->down + 4096*j;
                if (local) check(cudaMemcpyAsync(dst,src,sizeof(w->sum),cudaMemcpyDeviceToDevice));
                else check(cudaMemcpyPeerAsync(dst,home.dev,src,dev,sizeof(w->sum),nullptr));
            }
            i += n;
        }
        if (local) {
            if (list.last_miss<0) shared_expert(m,w->gate,w->up,shared_result);
        } else {
            // Peer outputs must be visible before the owner enqueues its sum.
            check(cudaStreamSynchronize(nullptr));
        }
    }
    template<int type>
    void admit_matrix(const ExpertMatrix& bank, int id, Byte* dst) {
        const int i = next_host;
        next_host ^= 1;
        Byte* raw = transfer[i];
        pinned_expert(bank,id,raw,i,nullptr);
        check(pack_stile<type>(raw,dst));
        lane.release(i);
    }
    // Q4SM-140 exact CPU cold-expert execution inside the PP2 engine.
    // Cache table state/frequencies stay identical to the accepted engine.
    // A cold selection is computed on the shared 28-core CPU pool and only its
    // 4096-float activation is copied to the owning GPU. An invalid slot that
    // is hit again is promoted (uploaded + STile-packed) on the owner GPU for
    // future GPU hits. GPU valid hits and the additively independent shared
    // expert are queued before CPU work so they overlap dependency-safe work.
    void experts_cpu(int l, int pos, State& s, const RouterWeights& r,
                     const MoeWeights& m, const int* ids) {
        (void)r;
        if (!cpu_pool || !resident || !peer)
            throw std::runtime_error("CPU lane requires pool, host bank and PP2 peer");
        const size_t stride = m.gate.stride + m.up.stride + m.down.stride;
        struct HitJob { int order, id; Byte* ptr; };
        struct CpuJob { int order, id, slot; bool promote; };
        HitJob gpu_jobs[8];
        CpuJob cpu_jobs[8];
        int ngpu = 0, ncpu = 0;
        int promoted_slots[8]{};
        int npromoted = 0;
        for (int i=0; i<8; ++i) {
            const int id = ids[i];
            auto [slot,hit] = s.slots.access(id);
            if (slot < 0 || slot >= int(s.valid.size()))
                throw std::runtime_error("invalid CPU lane slot");
            bool gpu_ready = hit && s.valid[slot];
            for (int k=0; k<npromoted; ++k)
                if (promoted_slots[k] == slot) gpu_ready = false;
            if (gpu_ready) {
                const int remote = s.placement.locate(slot,true,false);
                Byte* ptr = remote>=0 ? s.peer_pool+size_t(remote)*stride
                                      : s.pool+size_t(slot)*stride;
                gpu_jobs[ngpu++] = {i,id,ptr};
            } else {
                bool promote = false;
                if (!hit) {
                    ++cache_misses;
                    s.valid[slot] = 0;
                } else if (!s.valid[slot]) {
                    // Entry survived in the LFU table and is selected again:
                    // promote it to a home resident slot for subsequent hits.
                    s.valid[slot] = 1;
                    promote = true;
                    ++promotions;
                    promoted_slots[npromoted++] = slot;
                }
                // CPU-served slots are never left on the peer pool.
                (void)s.placement.locate(slot,false,false);
                cpu_jobs[ncpu++] = {i,id,slot,promote};
            }
        }
        if (ncpu > 0) {
            check(cudaMemcpy(cpu_norm_host,w->normalized,sizeof(float)*4096,
                             cudaMemcpyDeviceToHost));
            cpu_norm_bytes += sizeof(float)*4096;
        }
        float* shared_buf = w->shared_buf;
        shared_expert(m,shared_buf,shared_buf+2048,shared_buf+4096);
        if (ngpu > 0) {
            ExpertBatch batch{};
            for (int j=0; j<ngpu; ++j) {
                batch.gate[j] = gpu_jobs[j].ptr;
                batch.up[j] = batch.gate[j]+m.gate.stride;
                batch.down[j] = batch.up[j]+m.up.stride;
            }
            grouped_projections<false,true>(batch,m.down_type,ngpu);
            for (int j=0; j<ngpu; ++j)
                check(cudaMemcpyAsync(ordered+size_t(4096)*gpu_jobs[j].order,
                                      w->down+size_t(4096)*j,sizeof(float)*4096,
                                      cudaMemcpyDeviceToDevice,nullptr));
        }
        for (int j=0; j<ncpu; ++j) {
            if (!cpu_jobs[j].promote) continue;
            Byte* slot = s.pool + size_t(cpu_jobs[j].slot)*stride;
            Byte* up = slot + m.gate.stride;
            Byte* down = up + m.up.stride;
            admit_matrix<16>(m.gate,cpu_jobs[j].id,slot);
            admit_matrix<16>(m.up,cpu_jobs[j].id,up);
            if (m.down_type==ExpertDown::iq2_s)
                admit_matrix<22>(m.down,cpu_jobs[j].id,down);
            else
                admit_matrix<18>(m.down,cpu_jobs[j].id,down);
        }
        const int down_type = m.down_type==ExpertDown::iq2_s ? 22 : 18;
        auto take_stage = [&](int& idx) -> CpuStage& {
            idx = cpu_stage_next;
            cpu_stage_next = (cpu_stage_next+1)%cpu_stage_count;
            CpuStage& stg = cpu_stage[idx];
            if (stg.used) { check(cudaEventSynchronize(stg.done)); stg.used = false; }
            return stg;
        };
        if (cpu_group && ncpu > 0) {
            if (ncpu > 8) throw std::runtime_error("CPU_GROUP supports at most 8 experts");
            CpuGroupExpert gex[8];
            float* down_ptrs[8];
            int stage_idx[8];
            for (int j=0; j<ncpu; ++j) {
                const CpuJob& job = cpu_jobs[j];
                gex[j] = {resident->slice(m.gate,job.id), resident->slice(m.up,job.id),
                          resident->slice(m.down,job.id)};
                down_ptrs[j] = take_stage(stage_idx[j]).data;
            }
            cpu140_set_context(cpu_pool,dev,l,cpu_jobs[0].order,ncpu,pos,request_id);
            const auto t0 = Clock::now();
            cpu140_compute_group(cpu_pool,ncpu,gex,down_type,cpu_norm_host,down_ptrs);
            cpu_compute += Clock::now()-t0;
            ++cpu_groups;
            for (int j=0; j<ncpu; ++j) {
                const CpuJob& job = cpu_jobs[j];
                CpuStage& stg = cpu_stage[stage_idx[j]];
                check(cudaMemcpyAsync(ordered+size_t(4096)*job.order,stg.data,
                                      sizeof(float)*4096,cudaMemcpyHostToDevice,nullptr));
                check(cudaEventRecord(stg.done,nullptr));
                stg.used = true;
                ++cpu_calls;
                cpu_activation_bytes += sizeof(float)*4096;
            }
        } else {
            for (int j=0; j<ncpu; ++j) {
                const CpuJob& job = cpu_jobs[j];
                int stage_idx = 0;
                CpuStage& stg = take_stage(stage_idx);
                const Byte* gate = resident->slice(m.gate,job.id);
                const Byte* up = resident->slice(m.up,job.id);
                const Byte* down = resident->slice(m.down,job.id);
                cpu140_set_context(cpu_pool, dev, l, job.order, ncpu, pos, request_id);
                const auto t0 = Clock::now();
                cpu140_compute_expert(cpu_pool,gate,up,down,down_type,cpu_norm_host,stg.data);
                cpu_compute += Clock::now()-t0;
                ++cpu_calls;
                check(cudaMemcpyAsync(ordered+size_t(4096)*job.order,stg.data,
                                      sizeof(float)*4096,cudaMemcpyHostToDevice,nullptr));
                check(cudaEventRecord(stg.done,nullptr));
                stg.used = true;
                cpu_activation_bytes += sizeof(float)*4096;
            }
        }
        hits += size_t(ngpu);
        misses += size_t(ncpu);
        grouped_sum<<<16,256>>>(w->sum,ordered,w->weights,8);
        check(cudaGetLastError());
        if (verify_groups) {
            check(cudaMemset(w->reference,0,sizeof(w->reference)));
            for (int i=0; i<8; ++i) {
                project<16>(reference_matrix(m.gate,ids[i],nullptr),w->normalized,w->gate,4096,2048);
                project<16>(reference_matrix(m.up,ids[i],nullptr),w->normalized,w->up,4096,2048);
                swiglu<<<8,256>>>(w->gate,w->up);
                const Byte* down = reference_matrix(m.down,ids[i],nullptr);
                if (m.down_type==ExpertDown::iq2_s) project<22>(down,w->gate,w->down,2048,4096);
                else project<18>(down,w->gate,w->down,2048,4096);
                accumulate<<<16,256>>>(w->reference,w->down,w->weights,i);
            }
            float expected[4096], actual[4096];
            check(cudaMemcpy(expected,w->reference,sizeof(expected),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actual,w->sum,sizeof(actual),cudaMemcpyDeviceToHost));
            if (std::memcmp(expected,actual,sizeof(actual)))
                throw std::runtime_error("CPU lane ordered expert sum differs from raw oracle");
            ++checked_groups;
            checked_experts += 8;
        }
        trace.end_phase(DecodeTrace::routed);
        accumulate<<<16,256>>>(w->sum,shared_buf+4096,nullptr,0);
        check(cudaGetLastError());
    }
    void parallel_experts(State& s, const MoeWeights& m, const int* ids) {
        RouteList lists[2]{};
        const size_t stride = m.gate.stride+m.up.stride+m.down.stride;
        int misses_here = 0;
        for (int i=0; i<8; ++i) {
            auto [slot,hit] = s.slots.access(ids[i]);
            const bool prefer_peer = !hit && (misses_here++ % 2 == 0);
            int remote = s.placement.locate(slot,hit,prefer_peer);
            auto& list = lists[remote>=0];
            if (!hit) list.last_miss = list.count;
            Byte* ptr = remote>=0 ? s.peer_pool+remote*stride : s.pool+slot*stride;
            list.jobs[list.count++] = {i,ids[i],hit,ptr};
        }
        if (lists[1].count) {
            ++assisted;
            returned += lists[1].count;
            prefill_wave([&]{ run_list(lists[0],m,*this); },
                         [&]{ peer->run_list(lists[1],m,*this); });
        } else run_list(lists[0],m,*this);
        grouped_sum<<<16,256>>>(w->sum,ordered,w->weights,8);
        if (verify_groups) {
            // Independent raw GGUF oracle covers both hits and misses,
            // including any slot evicted a second time within this route.
            check(cudaMemset(w->reference,0,sizeof(w->reference)));
            for (int i=0; i<8; ++i) {
                project<16>(reference_matrix(m.gate,ids[i],nullptr),w->normalized,w->gate,4096,2048);
                project<16>(reference_matrix(m.up,ids[i],nullptr),w->normalized,w->up,4096,2048);
                swiglu<<<8,256>>>(w->gate,w->up);
                const Byte* down = reference_matrix(m.down,ids[i],nullptr);
                if (m.down_type==ExpertDown::iq2_s) project<22>(down,w->gate,w->down,2048,4096);
                else project<18>(down,w->gate,w->down,2048,4096);
                accumulate<<<16,256>>>(w->reference,w->down,w->weights,i);
            }
            float expected[4096], actual[4096];
            check(cudaMemcpy(expected,w->reference,sizeof(expected),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actual,w->sum,sizeof(actual),cudaMemcpyDeviceToHost));
            if (std::memcmp(expected,actual,sizeof(actual)))
                throw std::runtime_error("parallel expert sum differs from serial");
            ++checked_groups;
            checked_experts += 8-misses_here;
        }
        trace.end_phase(DecodeTrace::routed);
        accumulate<<<16,256>>>(w->sum,shared_result,nullptr,0);
    }
    void experts(int l, int pos, State& s, const RouterWeights& r, const MoeWeights& m) {
        route(trace,w->normalized,ptr(r.gate),ptr(r.bias),w->ids,w->weights,w->tmp,parallel_route);
        // One record per sparse block in position-major order. Capture
        // probabilities before the expert scratch space is reused.
        if (router_dump) {
            router_dump->write(w->mid,16384);
            router_dump->write(w->normalized,4096);
            router_dump->write(w->tmp + mix_detail::route_prob,288);
            router_dump->write(w->weights,8);
        }
        int ids[8];
        const auto start = trace.active ? Clock::now() : Clock::time_point{};
        check(cudaMemcpy(ids,w->ids,sizeof(ids),cudaMemcpyDeviceToHost));
        if (trace.active) trace.id_wait += Clock::now()-start;
        trace.end_phase(DecodeTrace::readback);
        // Offline placement experiments only. Reuse the existing host copy.
        if (log_routes)
            pending_routes.push_back({pos,l,ids[0],ids[1],ids[2],ids[3],ids[4],ids[5],ids[6],ids[7]});
        check(cudaMemset(w->sum,0,sizeof(w->sum)));
        if (cpu_lane) {
            experts_cpu(l,pos,s,r,m,ids);
            return;
        }
        if (peer && decoding) {
            parallel_experts(s,m,ids);
            return;
        }
        bool shared_done = false;
        for (int first=0; first<8;) {
            // Group hits only. On a miss, submit each projection immediately
            // so the device can compute while the host reads the next matrix.
            const int count = s.slots.resident_prefix(ids+first,8-first);
            const size_t stride = m.gate.stride + m.up.stride + m.down.stride;
            if (!count) {
                const int id = ids[first];
                auto [index,hit] = s.slots.access(id);
                if (hit) throw std::logic_error("inconsistent cache miss");
                ++misses;
                Byte *gate = w->expert, *up = gate, *down = gate;
                if (index >= 0) {
                    if (peer) s.placement.locate(index,false,false);
                    gate = s.pool + index*stride;
                    up = gate + m.gate.stride;
                    down = up + m.up.stride;
                }
                miss_projection<16>(m.gate,id,gate,w->normalized,w->gate);
                miss_projection<16>(m.up,id,up,w->normalized,w->up);
                swiglu<<<8,256>>>(w->gate,w->up);
                // After this admission, a fully resident suffix cannot evict.
                const int left = 7-first;
                shared_done = lane.stream && (!left || s.slots.resident_prefix(ids+first+1,left)==left);
                const MoeWeights* parallel = shared_done ? &m : nullptr;
                if (m.down_type==ExpertDown::iq2_s)
                    miss_projection<22>(m.down,id,down,w->gate,w->down,parallel);
                else miss_projection<18>(m.down,id,down,w->gate,w->down,parallel);
                accumulate<<<16,256>>>(w->sum,w->down,w->weights,first);
                ++first;
                continue;
            }
            ExpertBatch batch{};
            for (int i=0; i<count; ++i) {
                auto [index,hit] = s.slots.access(ids[first+i]);
                if (!hit) throw std::logic_error("resident expert evicted within group");
                ++hits;
                // A warm follow-up prompt may hit a peer-resident tile.
                // Read via peer access without duplicating or moving it.
                int remote = peer ? s.placement.locate(index,true,false) : -1;
                batch.gate[i] = remote<0 ? s.pool+index*stride : s.peer_pool+remote*stride;
                batch.up[i] = batch.gate[i] + m.gate.stride;
                batch.down[i] = batch.up[i] + m.up.stride;
            }
            if (stile) grouped<false>(batch,m,ids,first,count);
            else grouped<true>(batch,m,ids,first,count);
            first += count;
        }
        trace.end_phase(DecodeTrace::routed);
        if (!shared_done) shared_expert(m,w->gate,w->up,w->down);
        accumulate<<<16,256>>>(w->sum,shared_done ? shared_result : w->down,nullptr,0);
    }
    void step(int l, int pos, DenseLayer* dense, SparseLayer* sparse) {
        prepare(dense ? dense->attention : sparse->router.attention,w->residual);
        if (dense) recurrent(dense->recurrent,state[l]);
        else if (l%4==3) mla(sparse->router.mla,state[l],pos);
        else recurrent(sparse->kda,state[l]);
        if (dump) dump->write(w->proj,4096);
        if (!dense && l%4==3) trace.end_phase(DecodeTrace::mla_path);
        merge(w->residual,w->post,w->comb,w->proj,w->mid);
        trace.end_phase(DecodeTrace::merge_attn);
        prepare(dense ? dense->ffn.mix : sparse->router.ffn,w->mid);
        if (dense) {
            project<14>(ptr(dense->ffn.gate),w->normalized,w->gate,4096,12288);
            project<14>(ptr(dense->ffn.up),w->normalized,w->up,4096,12288);
            swiglu<<<48,256>>>(w->gate,w->up);
            project<14>(ptr(dense->ffn.down),w->gate,w->sum,12288,4096);
        } else experts(l,pos,state[l],sparse->router,sparse->experts);
        trace.end_phase(dense ? DecodeTrace::dense : DecodeTrace::shared);
        merge(w->mid,w->post,w->comb,w->sum,w->residual);
        if (router_dump && !dense) router_dump->write(w->residual,16384);
        mark<<<1,1>>>(&w->completed,w->residual);
        trace.end_phase(DecodeTrace::merge_ffn);
        check(cudaGetLastError());
    }
    int predict(const HeadWeights& head) {
        mean4<<<16,256>>>(w->residual,w->normalized);
        norm<<<1,1>>>(w->normalized,ptr(head.norm),4096);
        project<14>(ptr(head.output),w->normalized,w->logits,4096,vocab);
        if (parallel_greedy)
            greedy_parallel<<<1,256>>>(w->logits,w->ids,vocab);
        else
            greedy<<<1,1>>>(w->logits,w->ids);
        int token;
        check(cudaMemcpy(&token,w->ids,sizeof(token),cudaMemcpyDeviceToHost));
        if (token < 0 || token >= vocab) throw std::runtime_error("nonfinite logits");
        return token;
    }
};

void generate(const std::array<const char*,3>& paths, std::vector<int64_t> ids, int count) {
    auto start = Clock::now();
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    if (devices != 2) throw std::runtime_error("exactly two visible SM75 GPUs required");
    for (int i=0; i<2; ++i) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,i));
        if (prop.major!=7 || prop.minor!=5 || std::strcmp(prop.name,"Quadro RTX 6000"))
            throw std::runtime_error("expected Quadro RTX 6000 SM75");
        std::fprintf(stderr,"s24 rank=%d device=%s pci=%04x:%02x:%02x\n",
                     i,prop.name,prop.pciDomainID,prop.pciBusID,prop.pciDeviceID);
    }

    int capacity = 0;
    if (const char* value = std::getenv("Q4SM_S24_EXPERT_SLOTS")) {
        char* end = nullptr;
        long parsed = std::strtol(value,&end,10);
        if (end == value || *end || parsed < 0 || parsed > 120)
            throw std::invalid_argument("Q4SM_S24_EXPERT_SLOTS must be 0..120");
        capacity = int(parsed);
    }
    const char* policy = std::getenv("Q4SM_S24_CACHE_POLICY");
    if (policy && std::strcmp(policy,"lru") && std::strcmp(policy,"lfu"))
        throw std::invalid_argument("Q4SM_S24_CACHE_POLICY must be lru or lfu");
    const bool lfu = capacity && policy && !std::strcmp(policy,"lfu");
    if (lfu) std::fprintf(stderr,"s24 cache_policy=lfu\n");
    const char* layout = std::getenv("Q4SM_S24_STILE");
    if (layout && std::strcmp(layout,"0") && std::strcmp(layout,"1"))
        throw std::invalid_argument("Q4SM_S24_STILE must be 0 or 1");
    const bool stile = capacity && layout && !std::strcmp(layout,"1");
    if (stile) std::fprintf(stderr,"s24 expert_layout=stile\n");
    const char* staging = std::getenv("Q4SM_S24_PINNED");
    if (staging && std::strcmp(staging,"0") && std::strcmp(staging,"1"))
        throw std::invalid_argument("Q4SM_S24_PINNED must be 0 or 1");
    const bool pinned = capacity && staging && !std::strcmp(staging,"1");
    if (pinned) std::fprintf(stderr,"s24 staging=pinned_double\n");
    const char* mode = std::getenv("Q4SM_S24_PROFILE");
    const bool profile = mode && !std::strcmp(mode,"1");
    const char* io_mode = std::getenv("Q4SM_S24_LOG_IO");
    const bool log_io = io_mode && !std::strcmp(io_mode,"1");
    const char* pipeline = std::getenv("Q4SM_S24_PIPELINE");
    if (pipeline && std::strcmp(pipeline,"0") && std::strcmp(pipeline,"1"))
        throw std::invalid_argument("Q4SM_S24_PIPELINE must be 0 or 1");
    const bool overlap = pipeline && !std::strcmp(pipeline,"1");
    const char* rms = std::getenv("Q4SM_S24_GUARDED_RMS");
    if (rms && std::strcmp(rms,"0") && std::strcmp(rms,"1"))
        throw std::invalid_argument("Q4SM_S24_GUARDED_RMS must be 0 or 1");
    const char* dp4a = std::getenv("Q4SM_S24_GROUPED_DP4A");
    if (dp4a && std::strcmp(dp4a,"0") && std::strcmp(dp4a,"1"))
        throw std::invalid_argument("Q4SM_S24_GROUPED_DP4A must be 0 or 1");
    const bool packed_iq = stile && dp4a && !std::strcmp(dp4a,"1");
    if (packed_iq) std::fprintf(stderr,"s24 grouped_dp4a=1\n");
    const char* lane = std::getenv("Q4SM_S24_COPY_LANE");
    if (lane && std::strcmp(lane,"0") && std::strcmp(lane,"1"))
        throw std::invalid_argument("Q4SM_S24_COPY_LANE must be 0 or 1");
    const bool copy_lane = pinned && stile && lane && !std::strcmp(lane,"1");
    if (copy_lane) std::fprintf(stderr,"s24 copy_lane=1\n");
    const char* q4k = std::getenv("Q4SM_S24_Q4K_DP4A");
    if (q4k && std::strcmp(q4k,"0") && std::strcmp(q4k,"1"))
        throw std::invalid_argument("Q4SM_S24_Q4K_DP4A must be 0 or 1");
    const bool packed_q4k = q4k && !std::strcmp(q4k,"1");
    if (packed_q4k) std::fprintf(stderr,"s24 q4k_dp4a=1\n");
    const char* ep = std::getenv("Q4SM_S24_EXPERT_PARALLEL");
    if (ep && std::strcmp(ep,"0") && std::strcmp(ep,"1"))
        throw std::invalid_argument("Q4SM_S24_EXPERT_PARALLEL must be 0 or 1");
    const bool parallel = ep && !std::strcmp(ep,"1");
    if (parallel && !(copy_lane && packed_iq && capacity==96 && lfu))
        throw std::invalid_argument("expert parallel requires LFU96, STile, pinned, COPY_LANE and GROUPED_DP4A");
    if (parallel) std::fprintf(stderr,"s24 expert_parallel=1\n");
    const char* bank = std::getenv("Q4SM_S24_HOST_BANK");
    if (bank && std::strcmp(bank,"0") && std::strcmp(bank,"1"))
        throw std::invalid_argument("Q4SM_S24_HOST_BANK must be 0 or 1");
    const bool resident = bank && !std::strcmp(bank,"1");
    if (resident && !parallel)
        throw std::invalid_argument("host bank requires EXPERT_PARALLEL");
    const char* greedy_env = std::getenv("Q4SM_S24_PARALLEL_GREEDY");
    if (greedy_env && std::strcmp(greedy_env,"0") && std::strcmp(greedy_env,"1"))
        throw std::invalid_argument("Q4SM_S24_PARALLEL_GREEDY must be 0 or 1");
    const bool parallel_greedy = greedy_env && !std::strcmp(greedy_env,"1");
    if (parallel_greedy) std::fprintf(stderr,"s24 parallel_greedy=1\n");
    const char* route_env = std::getenv("Q4SM_S24_PARALLEL_ROUTE");
    if (route_env && std::strcmp(route_env,"0") && std::strcmp(route_env,"1"))
        throw std::invalid_argument("Q4SM_S24_PARALLEL_ROUTE must be 0 or 1");
    const bool parallel_route = route_env && !std::strcmp(route_env,"1");
    if (parallel_route) std::fprintf(stderr,"s24 parallel_route=1\n");
    const char* warp_q8k_env = std::getenv("Q4SM_S24_WARP_Q8K");
    if (warp_q8k_env && std::strcmp(warp_q8k_env,"0") && std::strcmp(warp_q8k_env,"1"))
        throw std::invalid_argument("Q4SM_S24_WARP_Q8K must be 0 or 1");
    const bool warp_q8k_mode = warp_q8k_env && !std::strcmp(warp_q8k_env,"1");
    if (warp_q8k_mode) std::fprintf(stderr,"s24 warp_q8k=1\n");
    const char* cpu_env = std::getenv("Q4SM_S24_CPU_LANE");
    if (cpu_env && std::strcmp(cpu_env,"0") && std::strcmp(cpu_env,"1"))
        throw std::invalid_argument("Q4SM_S24_CPU_LANE must be 0 or 1");
    const bool cpu_lane = cpu_env && !std::strcmp(cpu_env,"1");
    if (cpu_lane && !(parallel && copy_lane && resident && stile && pinned && packed_iq &&
                      capacity==96 && lfu))
        throw std::invalid_argument("CPU lane requires accepted LFU96 STile pinned COPY_LANE GROUPED_DP4A EXPERT_PARALLEL HOST_BANK");
    int cpu_threads = 28;
    if (const char* value = std::getenv("Q4SM_S24_CPU_THREADS")) {
        if (std::strcmp(value, "28") && std::strcmp(value, "48") && std::strcmp(value, "56"))
            throw std::invalid_argument("Q4SM_S24_CPU_THREADS must be 28, 48 or 56");
        cpu_threads = std::atoi(value);
    }
    std::string cpu_cpus = cpu_threads == 48 ? "0-11,28-39,14-25,42-53" :
                           (cpu_threads == 56 ? "0-13,28-41,14-27,42-55" : "0-13,14-27");
    if (const char* value = std::getenv("Q4SM_S24_CPU_CPUS")) {
        if (!*value) throw std::invalid_argument("Q4SM_S24_CPU_CPUS must not be empty");
        cpu_cpus = value;
    }
    int loader_cpu0 = 0, loader_cpu1 = cpu_threads / 2;
    {
        std::vector<int> listed;
        const char* p = cpu_cpus.c_str();
        while (true) {
            while (*p == ' ') ++p;
            char* end = nullptr;
            const long a = std::strtol(p, &end, 10);
            if (end == p || a < 0 || a > 4096) throw std::invalid_argument("invalid CPU list");
            int b = int(a);
            p = end;
            if (*p == '-') {
                ++p;
                const long v = std::strtol(p, &end, 10);
                if (end == p || v < a || v > 4096) throw std::invalid_argument("invalid CPU list");
                b = int(v); p = end;
            }
            for (int c = int(a); c <= b; ++c) listed.push_back(c);
            if (*p == ',') { ++p; continue; }
            if (*p == '\0') break;
            throw std::invalid_argument("invalid CPU list");
        }
        if (int(listed.size()) != cpu_threads)
            throw std::invalid_argument("CPU list length does not match Q4SM_S24_CPU_THREADS");
        std::vector<int> sorted = listed;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument("CPU list contains duplicate logical CPUs");
        loader_cpu0 = listed.front();
        loader_cpu1 = listed[listed.size() / 2];
    }
    const char* group_env = std::getenv("Q4SM_S24_CPU_GROUP");
    if (group_env && std::strcmp(group_env,"0") && std::strcmp(group_env,"1"))
        throw std::invalid_argument("Q4SM_S24_CPU_GROUP must be 0 or 1");
    const bool cpu_group = group_env && !std::strcmp(group_env,"1");
    if (cpu_group && !cpu_lane)
        throw std::invalid_argument("CPU_GROUP requires CPU_LANE=1");
    if (cpu_group) std::fprintf(stderr,"s24 cpu_group=1\n");
    constexpr int split = 24;
    std::array<DenseLayer,3> dense;
    std::array<SparseLayer,45> sparse;
    std::vector<WeightTarget> targets;
    std::array<size_t,46> starts;
    for (int l=0; l<45; ++l) {
        starts[l] = targets.size();
        if (l<3) add_targets(targets,l,dense[l].attention,nullptr,&dense[l].recurrent,&dense[l].ffn);
        else {
            auto& s = sparse[l];
            add_targets(targets,l,s.router.attention,nullptr,l%4==3 ? nullptr : &s.kda,
                        nullptr,&s.router,&s.experts);
        }
    }
    starts[45] = targets.size();
    HeadWeights head;
    head.norm.resize(width);
    head.output.resize(size_t(vocab)*(width/256));
    targets.push_back({"output_norm.weight", GGML_TYPE_F32, {width},head.norm.data(),width*sizeof(float)});
    targets.push_back({"output.weight", GGML_TYPE_Q6_K, {width,vocab},head.output.data(),
                       head.output.size()*sizeof(block_q6_K_wire)});
    Embedding input(paths,targets);

    StateDump router_dump;
    if (count && std::getenv("Q4SM_S24_ROUTER_DUMP")) {
        router_dump.file.reset(std::fopen(std::getenv("Q4SM_S24_ROUTER_DUMP"),"wbx"));
        if (!router_dump.file) throw std::runtime_error("cannot create PP2 router dump");
    }
    StateDump dump;
    if (count && std::getenv("Q4SM_S24_STATE_DUMP")) {
        dump.file.reset(std::fopen(std::getenv("Q4SM_S24_STATE_DUMP"),"wbx"));
        if (!dump.file) throw std::runtime_error("cannot create PP2 state dump");
    }
    StateDump pending_state, pending_router;
    HostBank host_bank;
    Rank ranks[2] = {Rank(0),Rank(1)};
    for (auto& r : ranks) {
        r.init();
        r.guarded_rms = rms && !std::strcmp(rms,"1");
        if (router_dump.file) r.router_dump = overlap && !r.dev ? &pending_router : &router_dump;
        if (dump.file) r.dump = overlap && !r.dev ? &pending_state : &dump;
        if (pinned) r.init_pinned();
        if (copy_lane) r.init_lane();
        r.cpu_lane = cpu_lane;
        r.cpu_group = cpu_group;
        if (cpu_lane) r.init_cpu_lane();
        const char* verify = std::getenv("Q4SM_S24_VERIFY_GROUPS");
        r.stile = stile;
        r.packed_iq = packed_iq;
        r.packed_q4k = packed_q4k;
        r.warp_q8k = warp_q8k_mode;
        r.parallel_greedy = parallel_greedy;
        r.parallel_route = parallel_route;
        r.verify_groups = verify && !std::strcmp(verify,"1");
        const char* routes = std::getenv("Q4SM_S24_LOG_ROUTES");
        r.log_routes = routes && !std::strcmp(routes,"1");
        const char* verify_qkv = std::getenv("Q4SM_S24_VERIFY_QKV");
        r.verify_qkv = verify_qkv && !std::strcmp(verify_qkv,"1");
        if (r.verify_qkv)
            r.qkv_mismatch = static_cast<unsigned*>(r.allocate(sizeof(unsigned)));
        if (profile) r.trace.init();
        int start = r.dev ? split : 0, end = r.dev ? 45 : split;
        for (int l=start; l<end; ++l) {
            r.load(targets,starts[l],starts[l+1]);
            if (l>=3) r.cache_layer(l,sparse[l].experts,capacity,lfu);
            r.layer_state(l,l<3 ? &dense[l].recurrent : l%4==3 ? nullptr : &sparse[l].kda);
        }
        if (r.dev) r.load(targets,starts[45],targets.size());
    }

    if (parallel) {
        for (auto& r : ranks) {
            r.peer = &ranks[1-r.dev];
            check(cudaSetDevice(r.dev));
            r.ordered = static_cast<float*>(r.allocate(sizeof(r.w->down)));
            // This rank backs overflow locations for the opposite half.
            for (int l=r.dev ? 3 : split; l<(r.dev ? split : 45); ++l) {
                const auto& m = sparse[l].experts;
                const size_t stride = m.gate.stride+m.up.stride+m.down.stride;
                void* pool = nullptr;
                check(cudaMalloc(&pool,ExpertPlacement::capacity*stride));
                r.allocations.push_back(pool);
                r.peer->state[l].peer_pool = static_cast<Byte*>(pool);
            }
        }
    }
    if (resident) {
        const auto preload = Clock::now();
        size_t bytes = 0;
        for (int l=3; l<45; ++l) {
            const auto& m = sparse[l].experts;
            for (const auto* matrix : {&m.gate,&m.up,&m.down})
                bytes += host_bank.load(*matrix,cpu_lane,loader_cpu0,loader_cpu1);
        }
        if (cpu_lane) {
            const long long want_each = 10501632; // 21,003,264 pages total / 2 nodes
            if (host_bank.split_matrices() != 126 ||
                host_bank.proof_node0_pages() != want_each ||
                host_bank.proof_node1_pages() != want_each ||
                host_bank.proof_other_pages() != 0)
                throw std::runtime_error("host bank split placement verification failed");
            std::fprintf(stderr,"s24 host_bank_placement=split matrices=%zu node0_pages=%lld node1_pages=%lld other_pages=%lld verified=1\n",
                         host_bank.split_matrices(),host_bank.proof_node0_pages(),
                         host_bank.proof_node1_pages(),host_bank.proof_other_pages());
        }
        for (auto& r : ranks) r.resident = &host_bank;
        const double ms = std::chrono::duration<double,std::milli>(Clock::now()-preload).count();
        std::fprintf(stderr,"s24 host_bank=1 bytes=%zu preload_ms=%.3f\n",bytes,ms);
    }
    CpuPool140* cpu_pool_ptr = nullptr;
    std::unique_ptr<CpuPool140,void(*)(CpuPool140*)> cpu_pool_owner(nullptr,cpu140_pool_destroy);
    if (cpu_lane) {
        const auto create = Clock::now();
        cpu_pool_ptr = cpu140_pool_create(cpu_cpus.c_str(),0);
        if (!cpu_pool_ptr) throw std::runtime_error("cpu140 pool create failed");
        cpu_pool_owner.reset(cpu_pool_ptr);
        if (cpu140_pool_threads(cpu_pool_ptr) != cpu_threads ||
            cpu140_pool_half_threads(cpu_pool_ptr) != cpu_threads / 2)
            throw std::runtime_error("CPU lane worker count/half does not match Q4SM_S24_CPU_THREADS");
        if (cpu140_pool_verify(cpu_pool_ptr) != 0)
            throw std::runtime_error("CPU pool pin/flag verification failed");
        for (auto& r : ranks) r.cpu_pool = cpu_pool_ptr;
        const double ms = std::chrono::duration<double,std::milli>(Clock::now()-create).count();
        std::fprintf(stderr,"s24 cpu_lane=1 threads=%d half=%d cpus=%s create_ms=%.3f verify=0\n",
                     cpu140_pool_threads(cpu_pool_ptr),cpu140_pool_half_threads(cpu_pool_ptr),
                     cpu_cpus.c_str(),ms);
    }
    const bool serving = count==0;
    bool first_request = true;
    do {
        if (serving) {
            std::string line;
            if (!std::getline(std::cin,line)) break;
            ids = parse_request(line,count);
            if (!first_request) {
                start = Clock::now();
                for (auto& r : ranks) r.reset();
            }
            first_request = false;
        }
        static int request_seq = 0;
        ++request_seq;
        for (auto& r : ranks) {
            r.request_id = request_seq;
            check(cudaSetDevice(r.dev));
            check(cudaDeviceSynchronize());
        }
        const auto ready = Clock::now();
        auto first_token = ready;
        size_t pre_hits = 0, pre_bytes = 0;
        double sync_ms = 0, peer_ms = 0;
        int prompt = int(ids.size());
        Clock::duration rank_time[2]{}, concurrent{};
        std::vector<double> prefill_steps, decode_steps;
        auto second = [&](int pos) {
            check(cudaSetDevice(1));
            if (profile && pos==prompt) ranks[1].trace.begin();
            for (int l=split; l<45; ++l) ranks[1].step(l,pos,nullptr,&sparse[l]);
            if (ranks[1].log_routes) ranks[1].emit_routes();
        };
        for (int pos=0; pos<prompt+count-1; ++pos) {
            const auto step_begin = Clock::now();
            if (parallel) for (auto& rank : ranks) rank.decoding = pos>=prompt;
            check(cudaSetDevice(0));
            // Read the embedding before either rank seeks an expert shard.
            auto row = input.packed(int(ids[pos]));
            auto* first = ranks[0].w;
            const bool tracing = profile && pos==prompt;
            const bool measure = profile && pos<prompt;
            Clock::time_point begin0{}, end0{}, begin1{}, end1{};
            auto produce = [&] {
                if (measure) begin0 = Clock::now();
                check(cudaMemcpy(first->expert,row.data(),sizeof(row),cudaMemcpyHostToDevice));
                embed<<<16,256>>>(first->expert,first->residual);
                if (tracing) ranks[0].trace.begin();
                for (int l=0; l<split; ++l) ranks[0].step(l,pos,l<3 ? &dense[l] : nullptr,&sparse[l]);
                auto boundary = tracing ? Clock::now() : Clock::time_point{};
                check(cudaDeviceSynchronize());
                if (tracing) sync_ms = ms(Clock::now()-boundary);
                if (measure) end0 = Clock::now();
            };
            auto consume = [&](int previous) {
                if (measure) begin1 = Clock::now();
                second(previous);
                // Complete all reads of the previous residual before reuse.
                check(cudaDeviceSynchronize());
                if (measure) end1 = Clock::now();
            };
            if (overlap && pos>0 && pos<prompt) {
                prefill_wave(produce,[&] { consume(pos-1); });
                if (measure) {
                    rank_time[1] += end1-begin1;
                    auto both = std::min(end0,end1)-std::max(begin0,begin1);
                    if (both > Clock::duration{}) concurrent += both;
                }
            } else produce();
            if (measure) rank_time[0] += end0-begin0;
            if (overlap && dump.file) pending_state.flush_to(dump.file.get());
            if (overlap && router_dump.file) pending_router.flush_to(router_dump.file.get());
            if (ranks[0].log_routes) ranks[0].emit_routes();
            auto boundary = tracing ? Clock::now() : Clock::time_point{};
            check(cudaMemcpyPeer(ranks[1].w->residual,1,first->residual,0,stream_bytes));
            if (tracing) peer_ms = ms(Clock::now()-boundary);
            // Drain the final prompt position before sampling. Decode has
            // a token dependency and always follows the serial path.
            if (overlap && pos<prompt-1) {
                (pos<prompt ? prefill_steps : decode_steps).push_back(ms(Clock::now()-step_begin));
                continue;
            }
            if (measure) {
                consume(pos);
                rank_time[1] += end1-begin1;
            } else second(pos);
            if (pos>=prompt-1) ids.push_back(ranks[1].predict(head));
            if (tracing) {
                ranks[1].trace.end_phase(DecodeTrace::head);
                for (auto& r : ranks) r.trace.active = false;
            }
            // predict returns a host ID, so the first token includes the output head.
            if (pos==prompt-1) {
                first_token = Clock::now();
                pre_hits = ranks[0].hits+ranks[1].hits;
                pre_bytes = ranks[0].staged_bytes+ranks[1].staged_bytes;
            }
            (pos<prompt ? prefill_steps : decode_steps).push_back(ms(Clock::now()-step_begin));
        }
        if (router_dump.file && std::fflush(router_dump.file.get()))
            throw std::runtime_error("PP2 router flush");
        const auto end = Clock::now();
        for (auto& r : ranks) {
            check(cudaSetDevice(r.dev));
            r.trace.report(r.dev);
            if (r.dump) {
                for (auto& s : r.state) {
                    if (s.cache) dump.write(s.cache,(prompt+count-1)*512);
                    if (s.scan) {
                        dump.write(s.history,9*8192);
                        dump.write(s.scan,8192*128);
                    }
                }
                if (std::fflush(dump.file.get())) throw std::runtime_error("PP2 state flush");
            }
            if (parallel && log_io)
                std::fprintf(stderr,"s24 parallel rank=%d assisted=%d returned=%d activation_bytes=%zu output_bytes=%zu\n",
                             r.dev,r.assisted,r.returned,r.assisted*sizeof(r.w->normalized),r.returned*sizeof(r.w->sum));
            if (pinned && (r.cpu_lane ? r.uploads != 3*r.promotions : r.uploads != 3*r.misses))
                throw std::runtime_error("incomplete pinned uploads");
            if (pinned && log_io)
                std::fprintf(stderr,"s24 pinned rank=%d uploads=%zu reuse_wait_ms=%.3f verified=%zu\n",
                             r.dev,r.uploads,ms(r.reuse_wait),r.verify_groups ? r.uploads : size_t(0));
            if (r.cpu_lane) {
                if (cpu140_pool_verify(r.cpu_pool) != 0)
                    throw std::runtime_error("CPU pool verification failed after request");
                const double cms = ms(r.cpu_compute);
                std::fprintf(stderr,"s24 cpu_lane rank=%d threads=%d half=%d calls=%zu cache_misses=%zu promotions=%zu gpu_hits=%zu cpu_ms=%.3f cpu_ms_per_call=%.3f activation_bytes=%zu norm_d2h_bytes=%zu weight_bytes=%zu uploads=%zu groups=%zu\n",
                             r.dev,cpu140_pool_threads(r.cpu_pool),cpu140_pool_half_threads(r.cpu_pool),
                             r.cpu_calls,r.cache_misses,r.promotions,r.hits,cms,
                             r.cpu_calls ? cms/double(r.cpu_calls) : 0.0,
                             r.cpu_activation_bytes,r.cpu_norm_bytes,r.staged_bytes,r.uploads,r.cpu_groups);
            }
            if (log_io)
                std::fprintf(stderr,"s24 io rank=%d misses=%zu expert_bytes=%zu read_ms=%.3f h2d_call_ms=%.3f\n",
                             r.dev,r.misses,r.staged_bytes,ms(r.reads),ms(r.copies));
            if (r.verify_groups)
                std::fprintf(stderr,"s24 serial_check rank=%d groups=%d experts=%d width=4096\n",
                             r.dev,r.checked_groups,r.checked_experts);
            if (r.verify_qkv) {
                unsigned mismatches = 0;
                check(cudaMemcpy(&mismatches,r.qkv_mismatch,sizeof(mismatches),
                                 cudaMemcpyDeviceToHost));
                std::fprintf(stderr,"s24 qkv_check rank=%d calls=%d mismatches=%u width=24576\n",
                             r.dev,r.checked_qkv,mismatches);
                if (mismatches)
                    throw std::runtime_error("QKV combined projection differs from project<12>");
            }
            unsigned completed = 0;
            check(cudaMemcpy(&completed,&r.w->completed,sizeof(completed),cudaMemcpyDeviceToHost));
            unsigned expected = (r.dev ? 45-split : split)*(prompt+count-1);
            if (r.guarded_rms && log_io) {
                unsigned replays;
                check(cudaMemcpy(&replays,&r.w->rms_replays,sizeof(replays),cudaMemcpyDeviceToHost));
                std::fprintf(stderr,"s24 guarded_rms rank=%d reductions=%u replays=%u\n",
                             r.dev,4*expected,replays);
            }
            if (completed!=expected) throw std::runtime_error("incomplete or nonfinite rank output");
            std::fprintf(stderr,"s24 rank=%d device_layer_steps=%u peer_bytes=%zu\n",
                         r.dev,completed,stream_bytes*(prompt+count-1));
        }
        if (profile)
            std::fprintf(stderr,"s24 prefill pipeline=%d rank0_ms=%.3f rank1_ms=%.3f concurrent_ms=%.3f\n",
                         int(overlap),ms(rank_time[0]),ms(rank_time[1]),ms(concurrent));
        if (profile && count>1)
            std::fprintf(stderr,"s24 boundary host_sync_ms=%.3f host_peer_ms=%.3f\n",sync_ms,peer_ms);
        const size_t hits = ranks[0].hits+ranks[1].hits;
        const size_t misses = ranks[0].misses+ranks[1].misses;
        if (hits+misses != size_t(prompt+count-1)*42*8)
            throw std::runtime_error("incomplete routed expert count");
        std::fprintf(stderr,"s24 cache slots=%d prefill_hits=%zu decode_hits=%zu misses=%zu "
                     "prefill_bytes=%zu decode_bytes=%zu\n",capacity,pre_hits,hits-pre_hits,misses,
                     pre_bytes,ranks[0].staged_bytes+ranks[1].staged_bytes-pre_bytes);
        std::fprintf(stderr,"s24 timing prompt=%d decoded=%d setup_ms=%.3f prefill_ms=%.3f decode_ms=%.3f "
                     "expert_bytes=%zu read_ms=%.3f h2d_call_ms=%.3f\n",
                     prompt,count-1,ms(ready-start),ms(first_token-ready),count>1 ? ms(end-first_token) : 0.,
                     ranks[0].staged_bytes+ranks[1].staged_bytes,ms(ranks[0].reads+ranks[1].reads),
                     ms(ranks[0].copies+ranks[1].copies));
        auto pct = [](std::vector<double> v, double p) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(),v.end());
            size_t idx = size_t(std::ceil(p*double(v.size())));
            if (idx < 1) idx = 1;
            if (idx > v.size()) idx = v.size();
            return v[idx-1];
        };
        std::fprintf(stderr,"s24 steps prompt=%d decoded=%d prefill_p50_ms=%.3f prefill_p95_ms=%.3f "
                     "decode_p50_ms=%.3f decode_p95_ms=%.3f\n",
                     prompt,count-1,pct(prefill_steps,0.50),pct(prefill_steps,0.95),
                     pct(decode_steps,0.50),pct(decode_steps,0.95));
        for (int i=0; i<count; ++i) std::printf("%d%c",int(ids[prompt+i]),i+1==count?'\n':' ');
        std::fflush(stdout);
    } while (serving);
}
} // namespace q4iq::glm_s24::gpu

namespace q4iq::glm_s24 {
int pp2_cli(int argc, char** argv) {
    try {
        bool serving = argc==6 && !std::strcmp(argv[5],"--serve");
        bool explicit_count = argc==9 && !std::strcmp(argv[7],"--tokens");
        if (!serving && ((!explicit_count && argc!=7) || std::strcmp(argv[5],"--ids")))
            throw std::runtime_error("expected three S24 shards --serve or --ids CSV [--tokens 1..17]");
        int count = serving ? 0 : explicit_count ? gpu::token_count(argv[8]) : 1;
        std::vector<int64_t> ids;
        if (!serving) ids = gpu::prompt_ids(argv[6],count);
        gpu::generate({argv[2],argv[3],argv[4]},ids,count);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"GLM S24 PP2: %s\n",e.what());
        return 1;
    }
}
} // namespace q4iq::glm_s24
