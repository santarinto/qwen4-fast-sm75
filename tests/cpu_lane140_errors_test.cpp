#include "cpu_lane140.h"

#include <sched.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#ifdef CPU140_TESTING
extern int cpu140_test_fail_spawn_at;
extern std::atomic<int> cpu140_test_spawned;
extern std::atomic<int> cpu140_test_joined;
#endif

static int pick_cpus(int want, char* out, size_t cap) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    int got = 0;
    size_t used = 0;
    out[0] = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE && got < want; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        int n = std::snprintf(out + used, cap - used, "%s%d", got ? "," : "", cpu);
        if (n < 0 || size_t(n) >= cap - used) return 0;
        used += size_t(n);
        ++got;
    }
    return got;
}

static int fail(const char* msg) {
    std::fprintf(stderr, "CPU_LANE140_ERROR_TEST_FAIL: %s\n", msg);
    return 1;
}

int main() {
    char cpus2[128];
    if (pick_cpus(2, cpus2, sizeof(cpus2)) < 2) return fail("need two allowed CPUs");
    CpuPool140* pool = cpu140_pool_create(cpus2, 2);
    if (!pool) return fail("pool create");
    if (cpu140_pool_verify(pool) != 0) return fail("initial pool verify");

    const size_t gate_bytes = size_t(2048) * 16 * 66;
    const size_t down_bytes = size_t(4096) * 8 * 98;  // IQ3_XXS down_type=18
    std::vector<uint8_t> gate(gate_bytes, 0), up(gate_bytes, 0), down(down_bytes, 0);
    std::vector<float> x(4096, 0.f), out(4096, 0.f);
    auto poison_scale = [](std::vector<uint8_t>& buf) {
        buf[0] = 0x00;
        buf[1] = 0x7c;  // FP16 exponent 31 -> nonfinite scale
    };
    auto clear_scale = [](std::vector<uint8_t>& buf) {
        buf[0] = 0;
        buf[1] = 0;
    };
    auto run_singleton = [&](uint8_t* g, uint8_t* u, uint8_t* d) {
        cpu140_compute_expert(pool, g, u, d, 18, x.data(), out.data());
    };
    auto expect_error_then_recover = [&](const char* label, auto&& action) {
        bool threw = false;
        try {
            action();
        } catch (const std::exception& e) {
            threw = std::strstr(e.what(), "nonfinite") != nullptr;
        }
        if (!threw) return false;
        if (cpu140_pool_verify(pool) != 0) return false;
        return true;
    };

    // Singleton phase-1 exception (gate scale) and phase-3 exception (down scale).
    poison_scale(gate);
    if (!expect_error_then_recover("singleton gate", [&] {
            run_singleton(gate.data(), up.data(), down.data());
        })) return fail("singleton gate exception/recovery");
    clear_scale(gate);
    run_singleton(gate.data(), up.data(), down.data());

    poison_scale(down);
    if (!expect_error_then_recover("singleton down", [&] {
            run_singleton(gate.data(), up.data(), down.data());
        })) return fail("singleton down exception/recovery");
    clear_scale(down);
    run_singleton(gate.data(), up.data(), down.data());

    // Grouped phase-1 and phase-3 exceptions with n=2.
    std::vector<uint8_t> gate1(gate_bytes, 0), up1(gate_bytes, 0), down1(down_bytes, 0);
    std::vector<float> out0(4096, 0.f), out1(4096, 0.f);
    CpuGroupExpert ex[2] = {
        {gate.data(), up.data(), down.data()},
        {gate1.data(), up1.data(), down1.data()},
    };
    float* outs[2] = {out0.data(), out1.data()};
    poison_scale(gate1);
    if (!expect_error_then_recover("group gate", [&] {
            cpu140_compute_group(pool, 2, ex, 18, x.data(), outs);
        })) return fail("group gate exception/recovery");
    clear_scale(gate1);
    cpu140_compute_group(pool, 2, ex, 18, x.data(), outs);

    // A group can fail in phase 3 after both phase barriers have already run.
    poison_scale(down1);
    if (!expect_error_then_recover("group down", [&] {
            cpu140_compute_group(pool, 2, ex, 18, x.data(), outs);
        })) return fail("group down exception/recovery");
    clear_scale(down1);
    cpu140_compute_group(pool, 2, ex, 18, x.data(), outs);
    if (cpu140_pool_verify(pool) != 0) return fail("final pool verify");
    cpu140_pool_destroy(pool);

#ifdef CPU140_TESTING
    // Partial worker creation failure must join every previously started
    // worker and free both PoolState/CpuPool140 allocations.
    char cpus4[128];
    int n4 = pick_cpus(4, cpus4, sizeof(cpus4));
    const int fail_at = n4 >= 4 ? 2 : 1;
    const int n_spawn = n4 >= 4 ? 4 : 2;
    if (n4 < 2) return fail("need CPUs for rollback test");
    char cpusN[128];
    pick_cpus(n_spawn, cpusN, sizeof(cpusN));
    const int spawned0 = cpu140_test_spawned.load();
    const int joined0 = cpu140_test_joined.load();
    cpu140_test_fail_spawn_at = fail_at;
    CpuPool140* failed = cpu140_pool_create(cpusN, n_spawn);
    cpu140_test_fail_spawn_at = -1;
    if (failed) return fail("injected partial pool creation unexpectedly succeeded");
    if (cpu140_test_spawned.load() - spawned0 != fail_at)
        return fail("rollback spawned count");
    if (cpu140_test_joined.load() - joined0 != fail_at)
        return fail("rollback joined count");
    CpuPool140* recovered = cpu140_pool_create(cpusN, n_spawn);
    if (!recovered) return fail("pool create after rollback");
    if (cpu140_pool_verify(recovered) != 0) return fail("verify after rollback recovery");
    cpu140_pool_destroy(recovered);
    if (cpu140_test_spawned.load() - spawned0 != fail_at + n_spawn)
        return fail("recovered spawned count");
    if (cpu140_test_joined.load() - joined0 != fail_at + n_spawn)
        return fail("recovered joined count");
#endif
    std::printf("CPU_LANE140_ERROR_TEST_PASS\n");
    return 0;
}
