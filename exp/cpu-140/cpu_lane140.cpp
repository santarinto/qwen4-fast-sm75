#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "cpu_lane140.h"
#include "expert137.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <ctime>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace cpu137;

#ifdef CPU140_TESTING
int cpu140_test_fail_spawn_at = -1;
std::atomic<int> cpu140_test_spawned{0};
std::atomic<int> cpu140_test_joined{0};
#endif

namespace {

thread_local int t_ctx_rank = -1, t_ctx_layer = -1, t_ctx_order = -1, t_ctx_ncpu = 0, t_ctx_pos = -1, t_ctx_req = -1;

inline uint64_t ns_now() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline uint64_t proc_cpu_now() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

std::vector<int> parse_cpus(const char* spec) {
    if (!spec || !*spec) throw std::runtime_error("cpu140: empty cpu list");
    std::vector<int> out;
    std::string s(spec);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string part = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (part.empty()) throw std::runtime_error("cpu140: empty cpu token");
        size_t dash = part.find('-');
        if (dash == std::string::npos) {
            out.push_back(std::stoi(part));
        } else {
            int a = std::stoi(part.substr(0, dash));
            int b = std::stoi(part.substr(dash + 1));
            if (b < a) throw std::runtime_error("cpu140: bad cpu range");
            for (int c = a; c <= b; ++c) out.push_back(c);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

struct SpinBarrier {
    int n;
    std::atomic<int> count{0};
    std::atomic<int> gen{0};
    explicit SpinBarrier(int n_) : n(n_) {}
    void wait() {
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            count.store(0, std::memory_order_release);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) __builtin_ia32_pause();
        }
    }
};

struct TraceRec {
    uint64_t seq = 0;
    int rank = -1, layer = -1, order = -1, ncpu = 0, pos = -1, req = -1;
    int mode = 0, n = 0, down_type = 0, threads = 0;
    double wall_us = 0, lock_wait_us = 0, encode_us = 0;
    double wake_us = 0, gu_us = 0, bar1_us = 0, sw_us = 0, bar2_us = 0, dn_us = 0, tail_us = 0;
    double proc_cpu_us = 0;
};

struct TraceState {
    bool enabled = false;
    std::string path;
    std::vector<TraceRec> recs;
    std::mutex mu;
    std::atomic<uint64_t> seq{0};
    uint64_t clock_cost_ns = 0;
    TraceState() {
        const char* p = std::getenv("Q141_CPU_TRACE_FILE");
        if (p && *p) { enabled = true; path = p; recs.reserve(65536); }
        const uint64_t a = ns_now();
        for (int i = 0; i < 100000; ++i) (void)ns_now();
        const uint64_t b = ns_now();
        clock_cost_ns = (b - a) / 100000ull;
    }
    void push(const TraceRec& r) {
        if (!enabled) return;
        std::lock_guard<std::mutex> lk(mu);
        recs.push_back(r);
    }
    ~TraceState() {
        if (!enabled) return;
        if (!path.empty()) {
            if (FILE* f = std::fopen(path.c_str(), "w")) {
                std::fprintf(f, "seq,rank,layer,order,ncpu,pos,req,mode,n,down_type,threads,wall_us,lock_wait_us,encode_us,wake_us,gu_us,bar1_us,sw_us,bar2_us,dn_us,tail_us,proc_cpu_us\n");
                for (const auto& r : recs)
                    std::fprintf(f, "%llu,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                        (unsigned long long)r.seq, r.rank, r.layer, r.order, r.ncpu, r.pos, r.req, r.mode, r.n,
                        r.down_type, r.threads, r.wall_us, r.lock_wait_us, r.encode_us,
                        r.wake_us, r.gu_us, r.bar1_us, r.sw_us, r.bar2_us, r.dn_us, r.tail_us, r.proc_cpu_us);
                std::fclose(f);
            }
        }
        std::fprintf(stderr, "q141 cpu trace: calls=%zu clock_cost_ns=%.1f\n", recs.size(), (double)(int64_t)clock_cost_ns);
    }
};

static constexpr int kMaxThreads = 64;
static constexpr int kMaxGroup = 8;

struct PoolState {
    int nthreads = 0;
    int half = 0;
    std::vector<int> cpus;
    std::vector<std::thread> threads;
    std::mutex call_mu;
    std::atomic<uint64_t> generation{0};
    std::atomic<uint64_t> completed{0};
    std::atomic<int> remaining{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> verify_job{false};
    std::atomic<int> bad{0};
    int job_mode = 1;   // 1 singleton, 2 group
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    int down_type = 22;
    const float* x = nullptr;
    float* down_out = nullptr;
    // group job fields
    int group_n = 0;
    const uint8_t* g_gate[kMaxGroup]{};
    const uint8_t* g_up[kMaxGroup]{};
    const uint8_t* g_down[kMaxGroup]{};
    float* g_down_out[kMaxGroup]{};
    alignas(32) Q8KBlock x_codes[16];
    alignas(32) Q8KBlock hidden_codes[8];
    alignas(32) float gate_buf[2048];
    alignas(32) float up_buf[2048];
    alignas(32) float hidden_buf[2048];
    alignas(32) Q8KBlock group_hidden_codes[kMaxGroup * 8];
    alignas(32) float group_gate_buf[kMaxGroup * 2048];
    alignas(32) float group_up_buf[kMaxGroup * 2048];
    alignas(32) float group_hidden_buf[kMaxGroup * 2048];
    SpinBarrier bar_gateup;
    SpinBarrier bar_hidden;
    std::mutex job_error_mu;
    std::exception_ptr job_error;
    std::atomic<bool> job_failed{false};
    std::unique_ptr<TraceState> trace;
    // worker trace timestamps, one slot per worker
    uint64_t w_wake[kMaxThreads]{}, w_gu_end[kMaxThreads]{}, w_bar1[kMaxThreads]{};
    uint64_t w_sw_beg[kMaxThreads]{}, w_sw_end[kMaxThreads]{}, w_bar2[kMaxThreads]{};
    uint64_t w_dn_end[kMaxThreads]{};
    explicit PoolState(int n) : bar_gateup(n), bar_hidden(n) {}
};

inline void balanced_range(int total, int parts, int rank, int& begin, int& end) {
    const int base = total / parts;
    const int rem = total % parts;
    begin = rank * base + std::min(rank, rem);
    end = begin + base + (rank < rem ? 1 : 0);
}

inline bool thread_exact_cpu(int cpu) {
    cpu_set_t actual;
    CPU_ZERO(&actual);
    if (sched_getaffinity(0, sizeof(actual), &actual) != 0) return false;
    return CPU_COUNT(&actual) == 1 && CPU_ISSET(cpu, &actual) && sched_getcpu() == cpu;
}

inline void record_job_error(PoolState* S) {
    std::lock_guard<std::mutex> lock(S->job_error_mu);
    if (!S->job_error) S->job_error = std::current_exception();
    S->job_failed.store(true, std::memory_order_release);
}

inline void reset_job_error(PoolState* S) {
    std::lock_guard<std::mutex> lock(S->job_error_mu);
    S->job_error = nullptr;
    S->job_failed.store(false, std::memory_order_release);
}

inline void rethrow_job_error(PoolState* S) {
    std::exception_ptr error;
    {
        std::lock_guard<std::mutex> lock(S->job_error_mu);
        error = S->job_error;
    }
    if (error) std::rethrow_exception(error);
}

inline void worker_singleton(PoolState* S, int tid, bool tr) {
    const int half = S->half;
    const int socket = tid >= half ? 1 : 0;
    const int peer = tid - socket * half;
    const uint8_t* gate = S->gate;
    const uint8_t* up = S->up;
    const uint8_t* down = S->down;
    const int dt = S->down_type;
    if (tr) S->w_wake[tid] = ns_now();
    int begin, end;
    balanced_range(1024, half, peer, begin, end);
    try {
        for (int row = begin; row < end; ++row) {
            const int r = socket * 1024 + row;
            project_avx2<16, 16, 1>(gate + size_t(r) * (16 * 66), 16 * 66, S->x_codes,
                                    S->gate_buf + r);
            project_avx2<16, 16, 1>(up + size_t(r) * (16 * 66), 16 * 66, S->x_codes,
                                    S->up_buf + r);
        }
    } catch (...) {
        record_job_error(S);
    }
    if (tr) S->w_gu_end[tid] = ns_now();
    S->bar_gateup.wait();
    if (tr) S->w_bar1[tid] = ns_now();
    const uint64_t swb = tr ? ns_now() : 0;
    if (!S->job_failed.load(std::memory_order_acquire)) {
        try {
            for (int b = tid; b < 8; b += S->nthreads) {
                const int off = b * 256;
                swiglu_avx2(S->gate_buf + off, S->up_buf + off, S->hidden_buf + off, 256);
                q8k_encode_avx2(S->hidden_buf + off, 1, S->hidden_codes + b);
            }
        } catch (...) {
            record_job_error(S);
        }
    }
    if (tr) { S->w_sw_beg[tid] = swb; S->w_sw_end[tid] = ns_now(); }
    S->bar_hidden.wait();
    if (tr) S->w_bar2[tid] = ns_now();
    if (!S->job_failed.load(std::memory_order_acquire)) {
        try {
            if (dt == 22) {
                balanced_range(2048, half, peer, begin, end);
                for (int row = begin; row < end; ++row) {
                    const int r = socket * 2048 + row;
                    project_avx2<22, 8, 1>(down + size_t(r) * (8 * 82), 8 * 82,
                                           S->hidden_codes, S->down_out + r);
                }
            } else {
                balanced_range(2048, half, peer, begin, end);
                for (int row = begin; row < end; ++row) {
                    const int r = socket * 2048 + row;
                    project_avx2<18, 8, 1>(down + size_t(r) * (8 * 98), 8 * 98,
                                           S->hidden_codes, S->down_out + r);
                }
            }
        } catch (...) {
            record_job_error(S);
        }
    }
    if (tr) S->w_dn_end[tid] = ns_now();
}

inline void worker_group(PoolState* S, int tid, bool tr) {
    const int half = S->half;
    const int socket = tid >= half ? 1 : 0;
    const int peer = tid - socket * half;
    const int n = S->group_n;
    const int dt = S->down_type;
    if (tr) S->w_wake[tid] = ns_now();
    // Phase 1: flattened row-local half of gate/up across all selected experts.
    int begin, end;
    balanced_range(n * 1024, half, peer, begin, end);
    try {
        for (int q = begin; q < end; ++q) {
            const int j = q / 1024;
            const int row = socket * 1024 + (q % 1024);
            const uint8_t* gate = S->g_gate[j];
            const uint8_t* up = S->g_up[j];
            project_avx2<16, 16, 1>(gate + size_t(row) * (16 * 66), 16 * 66, S->x_codes,
                                    S->group_gate_buf + size_t(j) * 2048 + row);
            project_avx2<16, 16, 1>(up + size_t(row) * (16 * 66), 16 * 66, S->x_codes,
                                    S->group_up_buf + size_t(j) * 2048 + row);
        }
    } catch (...) {
        record_job_error(S);
    }
    if (tr) S->w_gu_end[tid] = ns_now();
    S->bar_gateup.wait();
    if (tr) S->w_bar1[tid] = ns_now();
    // Phase 2: SwiGLU + hidden Q8_K blocks flattened across experts and blocks.
    const uint64_t swb = tr ? ns_now() : 0;
    if (!S->job_failed.load(std::memory_order_acquire)) {
        try {
            for (int b = tid; b < n * 8; b += S->nthreads) {
                const int j = b / 8;
                const int blk = b % 8;
                const int off = j * 2048 + blk * 256;
                swiglu_avx2(S->group_gate_buf + off, S->group_up_buf + off,
                            S->group_hidden_buf + off, 256);
                q8k_encode_avx2(S->group_hidden_buf + off, 1, S->group_hidden_codes + b);
            }
        } catch (...) {
            record_job_error(S);
        }
    }
    if (tr) { S->w_sw_beg[tid] = swb; S->w_sw_end[tid] = ns_now(); }
    S->bar_hidden.wait();
    if (tr) S->w_bar2[tid] = ns_now();
    // Phase 3: flattened row-local half of down across all selected experts.
    balanced_range(n * 2048, half, peer, begin, end);
    if (!S->job_failed.load(std::memory_order_acquire)) {
        try {
            if (dt == 22) {
                for (int q = begin; q < end; ++q) {
                    const int j = q / 2048;
                    const int row = socket * 2048 + (q % 2048);
                    const uint8_t* down = S->g_down[j];
                    project_avx2<22, 8, 1>(down + size_t(row) * (8 * 82), 8 * 82,
                                           S->group_hidden_codes + j * 8,
                                           S->g_down_out[j] + row);
                }
            } else {
                for (int q = begin; q < end; ++q) {
                    const int j = q / 2048;
                    const int row = socket * 2048 + (q % 2048);
                    const uint8_t* down = S->g_down[j];
                    project_avx2<18, 8, 1>(down + size_t(row) * (8 * 98), 8 * 98,
                                           S->group_hidden_codes + j * 8,
                                           S->g_down_out[j] + row);
                }
            }
        } catch (...) {
            record_job_error(S);
        }
    }
    if (tr) S->w_dn_end[tid] = ns_now();
}

void worker(PoolState* S, int tid) {
    {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(S->cpus[tid], &s);
        if (sched_setaffinity(0, sizeof(s), &s) != 0 || !thread_exact_cpu(S->cpus[tid]))
            S->bad.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t seen = 0;
    for (;;) {
        uint64_t spins = 0;
        while (S->generation.load(std::memory_order_acquire) == seen) {
            if (S->stop.load(std::memory_order_acquire)) return;
            if (spins < 2000000) {
                __builtin_ia32_pause();
                ++spins;
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        }
        if (S->stop.load(std::memory_order_acquire)) return;
        const uint64_t gen = S->generation.load(std::memory_order_acquire);
        seen = gen;
        if (S->verify_job.load(std::memory_order_relaxed)) {
            if (!thread_exact_cpu(S->cpus[tid]) || std::fegetround() != FE_TONEAREST ||
                (_mm_getcsr() & (0x6000 | 0x8000 | 0x40)) != 0)
                S->bad.fetch_add(1, std::memory_order_relaxed);
            if (S->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
                S->completed.store(gen, std::memory_order_release);
            continue;
        }
        const bool tr = S->trace && S->trace->enabled;
        if (S->job_mode == 2) worker_group(S, tid, tr);
        else worker_singleton(S, tid, tr);
        if (S->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
            S->completed.store(gen, std::memory_order_release);
    }
}

void fill_trace_record(PoolState* S, TraceRec& rec, uint64_t t_pub, uint64_t t_done,
                       uint64_t t_enc0, uint64_t t_enc1, uint64_t t_lock0, uint64_t t_lock1,
                       uint64_t t_enter, uint64_t cpu0) {
    const int nt = S->nthreads;
    uint64_t min_wake = ~0ull, max_gu = 0, max_bar1 = 0, min_sw_beg = ~0ull, max_sw_end = 0;
    uint64_t max_bar2 = 0, min_bar2 = ~0ull, max_dn = 0;
    for (int t = 0; t < nt; ++t) {
        min_wake = std::min(min_wake, S->w_wake[t]);
        max_gu = std::max(max_gu, S->w_gu_end[t]);
        max_bar1 = std::max(max_bar1, S->w_bar1[t]);
        min_sw_beg = std::min(min_sw_beg, S->w_sw_beg[t]);
        max_sw_end = std::max(max_sw_end, S->w_sw_end[t]);
        max_bar2 = std::max(max_bar2, S->w_bar2[t]);
        min_bar2 = std::min(min_bar2, S->w_bar2[t]);
        max_dn = std::max(max_dn, S->w_dn_end[t]);
    }
    rec.seq = S->trace->seq.fetch_add(1, std::memory_order_relaxed) + 1;
    rec.rank = t_ctx_rank; rec.layer = t_ctx_layer; rec.order = t_ctx_order; rec.ncpu = t_ctx_ncpu; rec.pos = t_ctx_pos; rec.req = t_ctx_req;
    rec.mode = S->job_mode; rec.n = (S->job_mode == 2 ? S->group_n : 1);
    rec.down_type = S->down_type; rec.threads = nt;
    rec.wall_us = (double)(t_done - t_enter) / 1000.0;
    rec.lock_wait_us = (double)(t_lock1 - t_lock0) / 1000.0;
    rec.encode_us = (double)(t_enc1 - t_enc0) / 1000.0;
    rec.wake_us = min_wake > t_pub ? (double)(min_wake - t_pub) / 1000.0 : 0.0;
    rec.gu_us = (double)(max_gu - min_wake) / 1000.0;
    rec.bar1_us = (double)(max_bar1 - max_gu) / 1000.0;
    rec.sw_us = (double)(max_sw_end - min_sw_beg) / 1000.0;
    rec.bar2_us = (double)(max_bar2 - max_sw_end) / 1000.0;
    rec.dn_us = (double)(max_dn - min_bar2) / 1000.0;
    rec.tail_us = t_done > max_dn ? (double)(t_done - max_dn) / 1000.0 : 0.0;
    rec.proc_cpu_us = (double)(proc_cpu_now() - cpu0) / 1000.0;
}

void publish_and_wait(PoolState* S, bool verify_only, uint64_t t_enter, uint64_t t_lock0,
                      uint64_t t_lock1, uint64_t t_enc0, uint64_t t_enc1, uint64_t cpu0) {
    S->verify_job.store(verify_only, std::memory_order_relaxed);
    S->remaining.store(S->nthreads, std::memory_order_relaxed);
    const uint64_t gen = S->generation.load(std::memory_order_relaxed) + 1;
    const bool tr = !verify_only && S->trace && S->trace->enabled;
    const uint64_t t_pub = tr ? ns_now() : 0;
    S->generation.store(gen, std::memory_order_release);
    while (S->completed.load(std::memory_order_acquire) != gen) __builtin_ia32_pause();
    if (tr) {
        const uint64_t t_done = ns_now();
        TraceRec rec;
        fill_trace_record(S, rec, t_pub, t_done, t_enc0, t_enc1, t_lock0, t_lock1, t_enter, cpu0);
        S->trace->push(rec);
    }
}

void dispatch_job(PoolState* S, bool verify_only, const uint8_t* gate, const uint8_t* up,
                  const uint8_t* down, int down_type, const float* x, float* down_out) {
    const bool tr = !verify_only && S->trace && S->trace->enabled;
    const uint64_t t_enter = tr ? ns_now() : 0;
    const uint64_t cpu0 = tr ? proc_cpu_now() : 0;
    const uint64_t t_lock0 = tr ? ns_now() : 0;
    std::unique_lock<std::mutex> call(S->call_mu);
    const uint64_t t_lock1 = tr ? ns_now() : 0;
    if (!verify_only) {
        if (!gate || !up || !down || !x || !down_out) throw std::runtime_error("cpu140: null arg");
        if (down_type != 18 && down_type != 22) throw std::runtime_error("cpu140: bad down type");
        const uint64_t t_enc0 = tr ? ns_now() : 0;
        q8k_encode_avx2(x, 16, S->x_codes);
        const uint64_t t_enc1 = tr ? ns_now() : 0;
        S->job_mode = 1;
        S->gate = gate; S->up = up; S->down = down;
        S->down_type = down_type; S->x = x; S->down_out = down_out;
        reset_job_error(S);
        publish_and_wait(S, false, t_enter, t_lock0, t_lock1, t_enc0, t_enc1, cpu0);
        rethrow_job_error(S);
        return;
    }
    S->job_mode = 1;
    reset_job_error(S);
    publish_and_wait(S, true, t_enter, t_lock0, t_lock1, 0, 0, cpu0);
}

void dispatch_group_job(PoolState* S, int n, const CpuGroupExpert* experts, int down_type,
                        const float* x, float* const* down_out) {
    if (n < 1 || n > kMaxGroup) throw std::runtime_error("cpu140: group size 1..8");
    if (down_type != 18 && down_type != 22) throw std::runtime_error("cpu140: bad down type");
    if (!experts || !x || !down_out) throw std::runtime_error("cpu140: null group arg");
    for (int i = 0; i < n; ++i)
        if (!experts[i].gate || !experts[i].up || !experts[i].down || !down_out[i])
            throw std::runtime_error("cpu140: null group expert");
    const bool tr = S->trace && S->trace->enabled;
    const uint64_t t_enter = tr ? ns_now() : 0;
    const uint64_t cpu0 = tr ? proc_cpu_now() : 0;
    const uint64_t t_lock0 = tr ? ns_now() : 0;
    std::unique_lock<std::mutex> call(S->call_mu);
    const uint64_t t_lock1 = tr ? ns_now() : 0;
    const uint64_t t_enc0 = tr ? ns_now() : 0;
    q8k_encode_avx2(x, 16, S->x_codes);
    const uint64_t t_enc1 = tr ? ns_now() : 0;
    S->job_mode = 2;
    S->group_n = n;
    S->down_type = down_type;
    S->x = x;
    for (int i = 0; i < n; ++i) {
        S->g_gate[i] = experts[i].gate;
        S->g_up[i] = experts[i].up;
        S->g_down[i] = experts[i].down;
        S->g_down_out[i] = down_out[i];
    }
    reset_job_error(S);
    publish_and_wait(S, false, t_enter, t_lock0, t_lock1, t_enc0, t_enc1, cpu0);
    rethrow_job_error(S);
}

} // namespace

struct CpuPool140 {
    PoolState* p;
};

void stop_and_join(PoolState* S) {
    S->stop.store(true, std::memory_order_release);
    for (auto& t : S->threads) {
        if (!t.joinable()) continue;
        t.join();
#ifdef CPU140_TESTING
        cpu140_test_joined.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    S->threads.clear();
}

CpuPool140* cpu140_pool_create(const char* cpus_csv, int nthreads) {
    try {
        std::vector<int> cpus = parse_cpus(cpus_csv);
        if (nthreads <= 0) nthreads = int(cpus.size());
        if (nthreads < 2 || (nthreads & 1) || nthreads > kMaxThreads || nthreads != int(cpus.size()))
            throw std::runtime_error("cpu140: invalid thread/cpu count");
        std::unique_ptr<PoolState> S(new PoolState(nthreads));
        S->nthreads = nthreads;
        S->half = nthreads / 2;
        S->cpus = cpus;
        S->trace.reset(new TraceState());
        std::unique_ptr<CpuPool140> P(new CpuPool140{nullptr});
        try {
            for (int t = 0; t < nthreads; ++t) {
#ifdef CPU140_TESTING
                if (cpu140_test_fail_spawn_at >= 0 && t == cpu140_test_fail_spawn_at)
                    throw std::runtime_error("injected worker thread creation failure");
#endif
                S->threads.emplace_back(worker, S.get(), t);
#ifdef CPU140_TESTING
                cpu140_test_spawned.fetch_add(1, std::memory_order_relaxed);
#endif
            }
            dispatch_job(S.get(), true, nullptr, nullptr, nullptr, 22, nullptr, nullptr);
        } catch (...) {
            stop_and_join(S.get());
            S->trace.reset();
            throw;
        }
        P->p = S.release();
        return P.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cpu140_pool_create: %s\n", e.what());
        return nullptr;
    }
}

void cpu140_pool_destroy(CpuPool140* p) {
    if (!p) return;
    PoolState* S = p->p;
    stop_and_join(S);
    S->trace.reset();
    delete S;
    delete p;
}

int cpu140_pool_threads(const CpuPool140* p) { return p ? p->p->nthreads : 0; }
int cpu140_pool_half_threads(const CpuPool140* p) { return p ? p->p->half : 0; }

int cpu140_pool_verify(CpuPool140* p) {
    if (!p) return 1;
    try {
        dispatch_job(p->p, true, nullptr, nullptr, nullptr, 22, nullptr, nullptr);
    } catch (...) {
        return 1;
    }
    return p->p->bad.load(std::memory_order_acquire) == 0 ? 0 : 1;
}

void cpu140_set_context(CpuPool140* p, int rank, int layer, int order, int ncpu, int pos, int req) {
    (void)p;
    t_ctx_rank = rank; t_ctx_layer = layer; t_ctx_order = order; t_ctx_ncpu = ncpu;
    t_ctx_pos = pos; t_ctx_req = req;
}

void cpu140_pool_set_trace(CpuPool140* p, int enabled) {
    if (!p || !p->p->trace) return;
    p->p->trace->enabled = enabled != 0;
}

void cpu140_compute_expert(CpuPool140* p, const uint8_t* gate, const uint8_t* up,
                           const uint8_t* down, int down_type, const float* x,
                           float* down_out) {
    if (!p) throw std::runtime_error("cpu140: null pool");
    dispatch_job(p->p, false, gate, up, down, down_type, x, down_out);
}

void cpu140_compute_stages(CpuPool140* p, const uint8_t* gate, const uint8_t* up,
                           const uint8_t* down, int down_type, const float* x,
                           float* gate_out, float* up_out, float* hidden_out,
                           uint8_t* x_codes_out, uint8_t* hidden_codes_out,
                           float* down_out) {
    if (!p) throw std::runtime_error("cpu140: null pool");
    PoolState* S = p->p;
    dispatch_job(S, false, gate, up, down, down_type, x, down_out);
    if (gate_out) std::memcpy(gate_out, S->gate_buf, sizeof(float) * 2048);
    if (up_out) std::memcpy(up_out, S->up_buf, sizeof(float) * 2048);
    if (hidden_out) std::memcpy(hidden_out, S->hidden_buf, sizeof(float) * 2048);
    if (x_codes_out) std::memcpy(x_codes_out, S->x_codes, sizeof(Q8KBlock) * 16);
    if (hidden_codes_out) std::memcpy(hidden_codes_out, S->hidden_codes, sizeof(Q8KBlock) * 8);
}

void cpu140_compute_group(CpuPool140* p, int n, const CpuGroupExpert* experts,
                          int down_type, const float* x, float* const* down_out) {
    if (!p) throw std::runtime_error("cpu140: null pool");
    dispatch_group_job(p->p, n, experts, down_type, x, down_out);
}

void cpu140_compute_group_stages(CpuPool140* p, int n, const CpuGroupExpert* experts,
                                 int down_type, const float* x, float* const* down_out,
                                 float* const* gate_out, float* const* up_out,
                                 float* const* hidden_out, uint8_t* x_codes_out,
                                 uint8_t* const* hidden_codes_out) {
    if (!p) throw std::runtime_error("cpu140: null pool");
    PoolState* S = p->p;
    dispatch_group_job(S, n, experts, down_type, x, down_out);
    for (int j = 0; j < n; ++j) {
        if (gate_out && gate_out[j]) std::memcpy(gate_out[j], S->group_gate_buf + size_t(j) * 2048, sizeof(float) * 2048);
        if (up_out && up_out[j]) std::memcpy(up_out[j], S->group_up_buf + size_t(j) * 2048, sizeof(float) * 2048);
        if (hidden_out && hidden_out[j]) std::memcpy(hidden_out[j], S->group_hidden_buf + size_t(j) * 2048, sizeof(float) * 2048);
        if (hidden_codes_out && hidden_codes_out[j]) std::memcpy(hidden_codes_out[j], S->group_hidden_codes + j * 8, sizeof(Q8KBlock) * 8);
    }
    if (x_codes_out) std::memcpy(x_codes_out, S->x_codes, sizeof(Q8KBlock) * 16);
}
