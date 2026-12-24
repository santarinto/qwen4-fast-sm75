// Standalone CPU fixture for the per-layer S24 expert-slot LRU.
#include "glm_s24_cache.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

using q4iq::glm_s24::ExpertSlots;

// Independent LRU model: the oldest slot is always at the front.
struct ReferenceSlots {
    std::vector<int> ids, order;
    void configure(int capacity) {
        ids.assign(capacity, -1);
        order.clear();
        for (int i=0; i<capacity; ++i) order.push_back(i);
    }
    std::pair<int,bool> access(int id) {
        if (order.empty()) return {-1,false};
        auto it = std::find(ids.begin(),ids.end(),id);
        const bool hit = it != ids.end();
        const int index = hit ? int(it-ids.begin()) : order.front();
        ids[index] = id;
        order.erase(std::find(order.begin(),order.end(),index));
        order.push_back(index);
        return {index,hit};
    }
};

// Independent model of 103-replay.py frequency(cap, 0): a Python dict-like
// resident order with cumulative per-ID counts and LRU tie-breaking.
struct ReferenceLfu {
    int capacity = 0;
    std::vector<std::pair<int,std::uint64_t>> pool;
    std::array<std::uint64_t,288> frequency{};
    std::uint64_t tick = 0;
    void configure(int cap) {
        capacity = cap;
        pool.clear();
        frequency.fill(0);
        tick = 0;
    }
    bool access(int id) {
        assert(id >= 0 && id < 288);
        if (capacity == 0) return false;
        for (auto& item : pool) {
            if (item.first == id) {
                item.second = ++tick;
                ++frequency[id];
                return true;
            }
        }
        if (int(pool.size()) == capacity) {
            std::size_t victim = 0;
            for (std::size_t i=1; i<pool.size(); ++i) {
                const auto& candidate = pool[i];
                const auto& current = pool[victim];
                if (frequency[candidate.first] < frequency[current.first] ||
                    (frequency[candidate.first] == frequency[current.first] &&
                     candidate.second < current.second)) {
                    victim = i;
                }
            }
            pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(victim));
        }
        pool.emplace_back(id, ++tick);
        ++frequency[id];
        return false;
    }
};

template <typename Exception, typename Fn>
static void expect_throw(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const Exception&) {
        threw = true;
    }
    assert(threw);
}

static void expect_disabled(ExpertSlots& slots) {
    auto r = slots.access(0);
    assert(r.first == -1 && !r.second);
    r = slots.access(287);
    assert(r.first == -1 && !r.second);
    expect_throw<std::out_of_range>([&] { (void) slots.access(-1); });
    expect_throw<std::out_of_range>([&] { (void) slots.access(288); });
}

static void expect_miss(ExpertSlots& slots, int expert, int capacity) {
    auto r = slots.access(expert);
    assert(!r.second);
    assert(r.first >= 0 && r.first < capacity);
}

int main() {
    // Default construction and capacity 0 are both disabled.
    {
        ExpertSlots slots;
        expect_disabled(slots);
        expect_throw<std::invalid_argument>([&] { slots.configure(-1); });
        expect_throw<std::invalid_argument>([&] { slots.configure(121); });
        slots.configure(0);
        expect_disabled(slots);
    }

    // Invalid expert ids are rejected after configuration too.
    {
        ExpertSlots slots;
        slots.configure(2);
        expect_throw<std::out_of_range>([&] { (void) slots.access(-1); });
        expect_throw<std::out_of_range>([&] { (void) slots.access(288); });
        (void) slots.access(0);
        (void) slots.access(287);
    }

    // LRU eviction honors recency; hits keep their slot and refresh it.
    {
        ExpertSlots slots;
        slots.configure(3);
        auto a = slots.access(10);
        auto b = slots.access(20);
        auto c = slots.access(30);
        assert(!a.second && !b.second && !c.second);
        assert(a.first != b.first && a.first != c.first && b.first != c.first);
        assert(a.first >= 0 && a.first < 3);
        assert(b.first >= 0 && b.first < 3);
        assert(c.first >= 0 && c.first < 3);

        auto hit = slots.access(10);
        assert(hit.second && hit.first == a.first);

        auto d = slots.access(40);
        assert(!d.second && d.first == b.first);  // 20 is older than 10 and 30

        auto evicted = slots.access(20);
        assert(!evicted.second && evicted.first == c.first);  // 30 was LRU
        hit = slots.access(10);
        assert(hit.second && hit.first == a.first);
        hit = slots.access(40);
        assert(hit.second && hit.first == d.first);
    }

    // configure() resets state even when the capacity is unchanged or resized.
    {
        ExpertSlots slots;
        slots.configure(2);
        expect_miss(slots, 10, 2);
        expect_miss(slots, 20, 2);
        auto hit = slots.access(10);
        assert(hit.second);

        slots.configure(2);
        auto after_reset = slots.access(20);
        assert(!after_reset.second);
        assert(after_reset.first >= 0 && after_reset.first < 2);
        auto first = slots.access(10);
        assert(!first.second);

        slots.configure(3);
        expect_miss(slots, 10, 3);
        expect_miss(slots, 20, 3);
        expect_miss(slots, 30, 3);
        auto miss = slots.access(40);
        assert(!miss.second);
        auto evicted = slots.access(10);
        assert(!evicted.second);
    }

    // Separate instances are independent per layer.
    {
        ExpertSlots layer0;
        ExpertSlots layer1;
        layer0.configure(2);
        layer1.configure(2);

        auto a0 = layer0.access(1);
        auto b0 = layer0.access(2);
        auto a1 = layer1.access(1);
        auto b1 = layer1.access(2);
        assert(!a0.second && !b0.second && !a1.second && !b1.second);

        auto hit0 = layer0.access(1);
        assert(hit0.second && hit0.first == a0.first);
        auto c0 = layer0.access(3);
        assert(!c0.second && c0.first == b0.first);  // evicts layer0 expert 2 only

        auto hit0_after = layer0.access(1);
        assert(hit0_after.second && hit0_after.first == a0.first);
        auto hit1_a = layer1.access(1);
        auto hit1_b = layer1.access(2);
        assert(hit1_a.second && hit1_a.first == a1.first);
        assert(hit1_b.second && hit1_b.first == b1.first);

        layer0.configure(1);
        auto layer0_reset = layer0.access(1);
        assert(!layer0_reset.second);
        auto layer1_still = layer1.access(1);
        assert(layer1_still.second && layer1_still.first == a1.first);
    }

    // Maximum supported capacity and LRU order across all 120 slots.
    {
        ExpertSlots slots;
        slots.configure(120);
        bool seen[120] = {};
        int slot0 = -1;
        int slot1 = -1;
        for (int expert = 0; expert < 120; ++expert) {
            auto r = slots.access(expert);
            assert(!r.second);
            assert(r.first >= 0 && r.first < 120);
            assert(!seen[r.first]);
            seen[r.first] = true;
            if (expert == 0) slot0 = r.first;
            if (expert == 1) slot1 = r.first;
        }
        for (bool used : seen) assert(used);

        auto hit = slots.access(0);
        assert(hit.second && hit.first == slot0);
        auto evicted = slots.access(120);
        assert(!evicted.second && evicted.first == slot1);  // expert 1 is now LRU
        assert(slots.access(0).second);
        assert(slots.access(120).second);
        auto gone = slots.access(1);
        assert(!gone.second);

        auto top = slots.access(287);
        assert(!top.second && top.first >= 0 && top.first < 120);
    }

    // batch_size validates 1..8, covers every capacity and clamps at tails.
    {
        ExpertSlots slots;
        for (int bad : {-1, 0, 9, 100})
            expect_throw<std::invalid_argument>([&] { (void) slots.batch_size(bad); });
        for (int capacity = 0; capacity <= 120; ++capacity) {
            slots.configure(capacity);
            for (int remaining = 1; remaining <= 8; ++remaining) {
                const int expected = capacity == 0 ? 1 : std::min(remaining, capacity);
                assert(slots.batch_size(remaining) == expected);
            }
            for (int bad : {-2, 0, 9})
                expect_throw<std::invalid_argument>([&] { (void) slots.batch_size(bad); });
        }
        slots.configure(3);
        assert(slots.batch_size(1) == 1);
        assert(slots.batch_size(2) == 2);
        assert(slots.batch_size(3) == 3);
        assert(slots.batch_size(8) == 3);
        slots.configure(120);
        assert(slots.batch_size(8) == 8);
    }

    // Grouped batch accesses track actual LRU through churn with no stale slots.
    {
        std::vector<int> sequence;
        for (int block = 0; block < 80; ++block)
            for (int k = 0; k < 8; ++k)
                sequence.push_back((block * 37 + k * 11) % 288);
        for (int capacity = 0; capacity <= 120; ++capacity) {
            ExpertSlots slots;
            ReferenceSlots reference;
            slots.configure(capacity);
            reference.configure(capacity);
            std::size_t pos = 0;
            while (pos < sequence.size()) {
                const int remaining = 8 - int(pos % 8);
                const int batch = slots.batch_size(remaining);
                const int expected_batch =
                    capacity == 0 ? 1 : std::min(remaining, capacity);
                assert(batch == expected_batch);
                std::vector<bool> used(static_cast<std::size_t>(capacity), false);
                for (int i = 0; i < batch; ++i) {
                    const int expert = sequence[pos + static_cast<std::size_t>(i)];
                    const auto got = slots.access(expert);
                    const auto want = reference.access(expert);
                    assert(got.first == want.first && got.second == want.second);
                    if (capacity == 0) {
                        assert(got.first == -1 && !got.second);
                    } else {
                        assert(got.first >= 0 && got.first < capacity);
                        assert(!used[static_cast<std::size_t>(got.first)]);
                        used[static_cast<std::size_t>(got.first)] = true;
                    }
                }
                pos += static_cast<std::size_t>(batch);
            }
            for (int expert = 0; expert < 288; ++expert) {
                const auto got = slots.access(expert);
                const auto want = reference.access(expert);
                assert(got.first == want.first && got.second == want.second);
            }
        }
    }

    // resident_prefix validation and disabled behavior.
    {
        ExpertSlots slots;
        slots.configure(2);
        int valid[3] = {0, 1, 2};
        expect_throw<std::invalid_argument>(
            [&] { (void) slots.resident_prefix(nullptr, 1); });
        expect_throw<std::invalid_argument>(
            [&] { (void) slots.resident_prefix(valid, 0); });
        expect_throw<std::invalid_argument>(
            [&] { (void) slots.resident_prefix(valid, 9); });
        (void) slots.access(0);
        int bad_first[1] = {-1};
        expect_throw<std::out_of_range>(
            [&] { (void) slots.resident_prefix(bad_first, 1); });
        int bad_second[2] = {0, 288};
        expect_throw<std::out_of_range>(
            [&] { (void) slots.resident_prefix(bad_second, 2); });
        int miss_then_bad[2] = {1, 288};
        assert(slots.resident_prefix(miss_then_bad, 2) == 0);
        ExpertSlots disabled;
        int ids[3] = {0, 1, 288};
        assert(disabled.resident_prefix(ids, 3) == 0);
        expect_throw<std::invalid_argument>(
            [&] { (void) disabled.resident_prefix(nullptr, 1); });
    }

    // resident_prefix must not refresh recency; later eviction stays original.
    {
        ExpertSlots slots;
        slots.configure(3);
        auto a = slots.access(10);
        (void) slots.access(20);
        (void) slots.access(30);
        int hits[2] = {10, 20};
        assert(slots.resident_prefix(hits, 2) == 2);
        auto d = slots.access(40);
        assert(!d.second && d.first == a.first);  // 10 remains the LRU victim

        ExpertSlots partial;
        partial.configure(3);
        auto p10 = partial.access(10);
        (void) partial.access(20);
        (void) partial.access(30);
        int mixed[2] = {20, 99};
        assert(partial.resident_prefix(mixed, 2) == 1);
        auto pd = partial.access(40);
        assert(!pd.second && pd.first == p10.first);  // 10 still oldest
    }

    // resident_prefix equals serial access on mixed hits/misses/tails for all capacities.
    {
        const int seed[8] = {0, 13, 26, 39, 52, 65, 78, 91};
        for (int capacity = 0; capacity <= 120; ++capacity) {
            for (int remaining = 1; remaining <= 8; ++remaining) {
                const int limit = capacity == 0 ? 1 : std::min(remaining, capacity);
                for (int pattern = 0; pattern < 4; ++pattern) {
                    int ids[8] = {};
                    for (int k = 0; k < 8; ++k)
                        ids[k] = seed[k];
                    if (pattern == 1) {
                        ids[0] = 200 + remaining;  // first miss
                    } else if (pattern == 2 && limit >= 3) {
                        ids[2] = 200 + remaining;  // two hits then miss
                    } else if (pattern == 3 && limit >= 2) {
                        ids[1] = 200 + remaining;  // hit then miss
                    }
                    if (limit < 8) ids[limit] = 288;  // outside batch; must not inspect

                    ExpertSlots actual, serial;
                    actual.configure(capacity);
                    serial.configure(capacity);
                    const int seed_limit = actual.batch_size(8);
                    for (int i = 0; i < seed_limit; ++i) {
                        const auto a = actual.access(seed[i]);
                        const auto b = serial.access(seed[i]);
                        assert(a.first == b.first && a.second == b.second);
                    }
                    const int got = actual.resident_prefix(ids, remaining);
                    int expected = limit;
                    std::vector<std::pair<int, bool>> serial_results;
                    serial_results.reserve(static_cast<std::size_t>(limit));
                    for (int i = 0; i < limit; ++i) {
                        const auto r = serial.access(ids[i]);
                        if (!r.second && expected == limit) expected = i;
                        serial_results.push_back(r);
                    }
                    assert(got == expected);
                    for (int i = 0; i < limit; ++i) {
                        const auto r = actual.access(ids[i]);
                        assert(r.first == serial_results[static_cast<std::size_t>(i)].first &&
                               r.second == serial_results[static_cast<std::size_t>(i)].second);
                    }
                }
            }
        }
    }

    // LFU fills empty slots first and breaks count ties by LRU.
    {
        ExpertSlots slots;
        slots.configure(3, true);
        const auto a = slots.access(10);
        const auto b = slots.access(20);
        const auto c = slots.access(30);
        assert(!a.second && !b.second && !c.second);
        assert(a.first != b.first && a.first != c.first && b.first != c.first);
        int all[3] = {10, 20, 30};
        assert(slots.resident_prefix(all, 3) == 3);
        assert(slots.access(10).second);
        assert(slots.access(20).second);
        assert(slots.access(30).second);
        const auto d = slots.access(40);
        assert(!d.second && d.first == a.first);  // all count 2: evict oldest slot 10
        assert(slots.access(40).second);          // raise 40 to count 2; 20 is oldest
        const auto e = slots.access(50);
        assert(!e.second && e.first == b.first);  // all count 2: evict oldest slot 20
    }

    // LFU frequency outweighs recency; equal frequency uses LRU.
    {
        ExpertSlots slots;
        slots.configure(2, true);
        (void) slots.access(10);
        assert(slots.access(10).second);  // expert 10 count 2, but older than 20
        const auto b = slots.access(20);  // expert 20 count 1, newest
        const auto c = slots.access(30);
        assert(!c.second && c.first == b.first);  // count 1 beats older count 2

        ExpertSlots tie;
        tie.configure(2, true);
        const auto t1 = tie.access(10);
        (void) tie.access(20);
        assert(tie.access(10).second);
        assert(tie.access(20).second);    // both count 2; 10 is older
        const auto t3 = tie.access(30);
        assert(!t3.second && t3.first == t1.first);
    }

    // Cumulative counts survive eviction and are not reset on readmission.
    {
        ExpertSlots slots;
        slots.configure(2, true);
        const auto a = slots.access(10);
        const auto b = slots.access(20);
        assert(!a.second && !b.second);
        assert(slots.access(10).second);  // 10 count 2, last older
        assert(slots.access(20).second);  // 20 count 2, last newer
        const auto c = slots.access(30);
        assert(!c.second && c.first == a.first);  // tie -> evict older 10, count 2 retained
        const auto a2 = slots.access(10);
        assert(!a2.second && a2.first == c.first);  // evict 30 (count 1); 10 becomes count 3
        int r10[1] = {10}, r20[1] = {20}, r30[1] = {30};
        assert(slots.resident_prefix(r10, 1) == 1);
        assert(slots.resident_prefix(r20, 1) == 1);
        assert(slots.resident_prefix(r30, 1) == 0);
        const auto d = slots.access(40);
        assert(!d.second && d.first == b.first);  // evict 20 (count 2), 10 survived (count 3)
        assert(slots.resident_prefix(r10, 1) == 1);
        assert(slots.resident_prefix(r20, 1) == 0);
    }

    // Prefix probes and batch_size never update LFU frequency or recency.
    {
        ExpertSlots recency;
        recency.configure(2, true);
        const auto old = recency.access(20);  // count 1, oldest
        const auto newer = recency.access(10);  // count 1, newer
        int probe_old[1] = {20};
        for (int i = 0; i < 50; ++i) {
            assert(recency.resident_prefix(probe_old, 1) == 1);
            assert(recency.batch_size(8) == 2);
        }
        const auto evicted = recency.access(30);
        assert(!evicted.second && evicted.first == old.first);  // not newer

        ExpertSlots frequency;
        frequency.configure(2, true);
        (void) frequency.access(10);
        const auto b = frequency.access(20);
        assert(frequency.access(10).second);  // 10 count 2, 20 count 1
        int probe_20[1] = {20};
        for (int i = 0; i < 50; ++i)
            assert(frequency.resident_prefix(probe_20, 1) == 1);
        const auto fv = frequency.access(30);
        assert(!fv.second && fv.first == b.first);  // 20 was not promoted by probes
        (void) newer;
    }

    // configure() resets LFU counts and recency; switching modes resets state.
    {
        ExpertSlots slots;
        slots.configure(2, true);
        (void) slots.access(10);
        (void) slots.access(10);  // old count 2
        (void) slots.access(20);  // old count 1
        slots.configure(2, true);
        const auto a = slots.access(10);  // new count 1, oldest
        const auto b = slots.access(20);  // new count 1
        assert(!a.second && !b.second);
        const auto c = slots.access(30);
        assert(!c.second && c.first == a.first);  // reset counts => LRU tie evicts 10

        slots.configure(2, false);  // switch back to default LRU resets counts
        const auto l1 = slots.access(10);
        const auto l2 = slots.access(20);
        assert(!l1.second && !l2.second);
        const auto l3 = slots.access(30);
        assert(!l3.second && l3.first == l1.first);
    }

    // Disabled cache is unchanged under LFU configuration.
    {
        ExpertSlots disabled;
        disabled.configure(0, true);
        expect_disabled(disabled);
        int ids[2] = {0, 1};
        assert(disabled.resident_prefix(ids, 2) == 0);
        assert(disabled.batch_size(8) == 1);
        expect_throw<std::invalid_argument>([&] { disabled.configure(-1, true); });
        expect_throw<std::invalid_argument>([&] { disabled.configure(121, true); });
    }

    // Random traces match the independent frequency(cap, 0) model, including 96.
    {
        const std::vector<int> capacities = {1, 2, 3, 4, 8, 96, 120};
        std::uint32_t state = 0x9e3779b9u;
        auto next = [&]() {
            state = state * 1664525u + 1013904223u;
            return state;
        };
        for (const int capacity : capacities) {
            ExpertSlots actual;
            ReferenceLfu want;
            actual.configure(capacity, true);
            want.configure(capacity);
            std::vector<int> id_in_slot(static_cast<std::size_t>(capacity), -1);
            std::vector<int> slot_of(288, -1);
            for (int step = 0; step < 10000; ++step) {
                const int id = int((next() >> 8) % 288u);
                const auto got = actual.access(id);
                const bool want_hit = want.access(id);
                assert(got.second == want_hit);
                assert(got.first >= 0 && got.first < capacity);
                if (got.second) {
                    assert(slot_of[static_cast<std::size_t>(id)] == got.first);
                    assert(id_in_slot[static_cast<std::size_t>(got.first)] == id);
                } else {
                    assert(slot_of[static_cast<std::size_t>(id)] == -1);
                    const int old_id = id_in_slot[static_cast<std::size_t>(got.first)];
                    if (old_id >= 0) slot_of[static_cast<std::size_t>(old_id)] = -1;
                    id_in_slot[static_cast<std::size_t>(got.first)] = id;
                    slot_of[static_cast<std::size_t>(id)] = got.first;
                }
            }
            for (int id = 0; id < 288; ++id) {
                int one[1] = {id};
                const bool resident = actual.resident_prefix(one, 1) == 1;
                bool expected = false;
                for (const auto& item : want.pool)
                    if (item.first == id) expected = true;
                assert(resident == expected);
            }
        }
    }

    return 0;
}
