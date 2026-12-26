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
#include <limits>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif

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

inline bool current_numa_node(int& node, std::string& err) {
#if defined(__linux__) && defined(SYS_getcpu)
    unsigned int cpu = 0, n = 0;
    if (syscall(SYS_getcpu, &cpu, &n, nullptr) != 0) {
        err = std::string("getcpu failed: ") + std::strerror(errno);
        return false;
    }
    node = static_cast<int>(n);
    return true;
#else
    (void)node;
    err = "NUMA node lookup unavailable on this platform";
    return false;
#endif
}

// Bind each expert's first or second half with MPOL_BIND before first touch.
inline bool bind_split_half(void* base, size_t stride, int experts, int second,
                            int node, std::string& err) {
    if (!base || experts <= 0 || stride == 0 || (stride & 1) != 0) {
        err = "invalid split range";
        return false;
    }
    if (node < 0 || node >= 64) {
        err = "invalid NUMA node";
        return false;
    }
#if defined(__linux__) && defined(SYS_mbind)
    const size_t half = stride / 2;
    const size_t offset = second ? half : 0;
    const size_t len = second ? stride - half : half;
    unsigned long nodemask = 1UL << static_cast<unsigned>(node);
    for (int id = 0; id < experts; ++id) {
        void* addr = static_cast<uint8_t*>(base) + static_cast<size_t>(id) * stride + offset;
        if ((reinterpret_cast<uintptr_t>(addr) & 4095u) != 0 || len == 0) {
            err = "split range not page aligned";
            return false;
        }
        if (syscall(SYS_mbind, addr, len, MPOL_BIND, &nodemask, 64UL, 0U) != 0) {
            err = std::string("mbind failed: ") + std::strerror(errno);
            return false;
        }
    }
    return true;
#else
    (void)base; (void)stride; (void)experts; (void)second; (void)node;
    err = "mbind unavailable on this platform";
    return false;
#endif
}

inline bool query_page_nodes(void* base, size_t page_size, size_t pages,
                             std::vector<int>& nodes, std::string& err) {
    if (!base || page_size == 0 || pages == 0) {
        err = "invalid page query";
        return false;
    }
    nodes.assign(pages, -1);
#if defined(__linux__) && defined(SYS_move_pages)
    std::vector<const void*> addrs(pages);
    uint8_t* p = static_cast<uint8_t*>(base);
    for (size_t i = 0; i < pages; ++i)
        addrs[i] = p + i * page_size;
    const long rc = syscall(SYS_move_pages, 0, static_cast<unsigned long>(pages),
                            addrs.data(), nullptr, nodes.data(), 0);
    if (rc != 0) {
        err = std::string("move_pages query failed: ") + std::strerror(errno);
        return false;
    }
    for (size_t i = 0; i < pages; ++i) {
        if (nodes[i] < 0) {
            err = "move_pages query returned an error status";
            return false;
        }
    }
    return true;
#else
    (void)base; (void)page_size; (void)pages; (void)nodes;
    err = "move_pages unavailable on this platform";
    return false;
#endif
}

// Pure deterministic validator: every expert's first half pages must be on
// node 0 and every second half page on node 1. Aggregate totals alone are not
// sufficient because an interleaved mapping can match the totals.
inline bool verify_split_page_nodes(const std::vector<int>& nodes,
                                    long long experts, long long pages_per_expert,
                                    PlacementCount& out, std::string& err) {
    out = PlacementCount{};
    if (experts <= 0 || pages_per_expert <= 0 || (pages_per_expert & 1) != 0) {
        err = "invalid page geometry";
        return false;
    }
    if (nodes.size() != static_cast<size_t>(experts * pages_per_expert)) {
        err = "page node count does not match geometry";
        return false;
    }
    const long long half = pages_per_expert / 2;
    out.regions = experts;
    for (long long e = 0; e < experts; ++e) {
        for (long long p = 0; p < pages_per_expert; ++p) {
            const int node = nodes[static_cast<size_t>(e * pages_per_expert + p)];
            if (node == 0) ++out.node0_pages;
            else if (node == 1) ++out.node1_pages;
            else ++out.other_pages;
            const int want = p < half ? 0 : 1;
            if (node != want) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "placement mismatch expert=%lld page=%lld want_node=%d got_node=%d",
                              e, p, want, node);
                err = buf;
                return false;
            }
        }
    }
    return true;
}

// Query actual per-page NUMA placement and verify the documented split-half
// contract, not just aggregate page totals.
inline bool verify_split_placement(void* base, size_t bytes, size_t stride,
                                   int experts, long long page_size,
                                   PlacementCount& out, std::string& err) {
    out = PlacementCount{};
    if (!base || page_size <= 0 || experts <= 0 || stride == 0 ||
        (stride & 1) != 0 ||
        stride % static_cast<size_t>(page_size) != 0 ||
        (stride / 2) % static_cast<size_t>(page_size) != 0) {
        err = "stride not page/half aligned";
        return false;
    }
    if (static_cast<size_t>(experts) * stride != bytes) {
        err = "size/stride mismatch";
        return false;
    }
    if (reinterpret_cast<uintptr_t>(base) % static_cast<uintptr_t>(page_size) != 0) {
        err = "base not page aligned";
        return false;
    }
    const size_t pages_per_expert = stride / static_cast<size_t>(page_size);
    const size_t pages = bytes / static_cast<size_t>(page_size);
    if (pages * static_cast<size_t>(page_size) != bytes) {
        err = "size not page aligned";
        return false;
    }
    std::vector<int> nodes;
    if (!query_page_nodes(base, static_cast<size_t>(page_size), pages, nodes, err)) return false;
    return verify_split_page_nodes(nodes, experts, static_cast<long long>(pages_per_expert), out, err);
}

} // namespace q4sm140
