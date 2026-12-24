#pragma once
// Q4SM-140 NUMA split placement helpers for the single shared pinned HostBank.
// No CUDA dependency; included by the engine and by the host-bank probe.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace q4sm140 {

struct PlacementCount {
    long long node0_pages = 0;
    long long node1_pages = 0;
    long long other_pages = 0;
    long long regions = 0;
};

inline bool pin_current_thread(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) return false;
    cpu_set_t got;
    CPU_ZERO(&got);
    if (sched_getaffinity(0, sizeof(got), &got) != 0) return false;
    return CPU_COUNT(&got) == 1 && CPU_ISSET(cpu, &got) && sched_getcpu() == cpu;
}

// Sum page counts from /proc/self/numa_maps for every VMA inside [base, base+bytes).
inline bool read_mapping_placement(void* base, size_t bytes, PlacementCount& out,
                                   std::string& err) {
    out = PlacementCount{};
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t hi = lo + bytes;
    std::ifstream in("/proc/self/numa_maps");
    if (!in) { err = "cannot open /proc/self/numa_maps"; return false; }
    std::string line;
    while (std::getline(in, line)) {
        const char* s = line.c_str();
        char* end = nullptr;
        errno = 0;
        const unsigned long long addr = std::strtoull(s, &end, 16);
        if (end == s || errno != 0) continue;
        const uintptr_t a = static_cast<uintptr_t>(addr);
        if (a < lo || a >= hi) continue;
        ++out.regions;
        const char* p = end;
        while (*p) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            const char* tok = p;
            while (*p && *p != ' ' && *p != '\t') ++p;
            const size_t n = static_cast<size_t>(p - tok);
            if (n >= 4 && tok[0] == 'N') {
                char* e2 = nullptr;
                errno = 0;
                const long node = std::strtol(std::string(tok + 1, n - 1).c_str(), &e2, 10);
                (void)e2;
                const char* eq = static_cast<const char*>(std::memchr(tok, '=', n));
                if (node >= 0 && eq) {
                    const long long pages = std::strtoll(eq + 1, nullptr, 10);
                    if (node == 0) out.node0_pages += pages;
                    else if (node == 1) out.node1_pages += pages;
                    else out.other_pages += pages;
                }
            }
        }
    }
    return true;
}

// Verify that every region [base + k*stride, +stride) has its first half pages
// on node 0 and second half pages on node 1, for experts regions.
inline bool verify_split_placement(void* base, size_t bytes, size_t stride,
                                   int experts, long long page_size,
                                   PlacementCount& out, std::string& err) {
    if (!read_mapping_placement(base, bytes, out, err)) return false;
    if (stride % 2 != 0 || (stride / 2) % static_cast<size_t>(page_size) != 0 ||
        stride % static_cast<size_t>(page_size) != 0) {
        err = "stride not page/half aligned"; return false;
    }
    if (static_cast<size_t>(experts) * stride != bytes) {
        err = "size/stride mismatch"; return false;
    }
    const long long half_pages = static_cast<long long>(stride / 2 / static_cast<size_t>(page_size));
    const long long want = half_pages * experts;
    if (out.node0_pages != want || out.node1_pages != want || out.other_pages != 0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "placement mismatch want_each=%lld got_n0=%lld got_n1=%lld other=%lld regions=%lld",
                      want, out.node0_pages, out.node1_pages, out.other_pages, out.regions);
        err = buf;
        return false;
    }
    return true;
}

} // namespace q4sm140
