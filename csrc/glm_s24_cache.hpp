#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace q4iq::glm_s24 {

// One table per sparse layer. The caller owns the device storage and uses
// a single stream for both eviction overwrites and consumers of the old slot.
class ExpertSlots {
    struct Entry { int id = -1; std::uint64_t last = 0; };
    std::vector<Entry> slots;
    std::uint64_t tick = 0;
    bool lfu = false;
    std::array<std::uint64_t,288> frequency{};
public:
    void configure(int capacity, bool lfu=false) {
        if (capacity < 0 || capacity > 120)
            throw std::invalid_argument("expected 0..120 expert slots per layer");
        slots.assign(capacity, Entry{});
        tick = 0;
        this->lfu = lfu;
        frequency.fill(0);
    }
    int batch_size(int remaining) const {
        if (remaining < 1 || remaining > 8)
            throw std::invalid_argument("expected 1..8 remaining experts");
        if (slots.empty()) return 1;
        const int capacity = int(slots.size());
        return remaining < capacity ? remaining : capacity;
    }
    int resident_prefix(const int* ids, int remaining) const {
        if (!ids) throw std::invalid_argument("null expert id pointer");
        const int limit = batch_size(remaining);
        if (slots.empty()) return 0;
        int count = 0;
        for (; count < limit; ++count) {
            const int id = ids[count];
            if (id < 0 || id >= 288) throw std::out_of_range("invalid expert id");
            bool found = false;
            for (const Entry& entry : slots) {
                if (entry.id == id) {
                    found = true;
                    break;
                }
            }
            if (!found) break;
        }
        return count;
    }
    std::pair<int,bool> access(int id) {
        if (id < 0 || id >= 288) throw std::out_of_range("invalid expert id");
        if (slots.empty()) return {-1,false};
        if (!lfu) {
            int victim = 0;
            for (int i=0; i<int(slots.size()); ++i) {
                if (slots[i].id == id) {
                    slots[i].last = ++tick;
                    return {i,true};
                }
                if (slots[i].last < slots[victim].last) victim = i;
            }
            slots[victim] = {id,++tick};
            return {victim,false};
        }
        int empty = -1;
        for (int i=0; i<int(slots.size()); ++i) {
            if (slots[i].id == id) {
                slots[i].last = ++tick;
                ++frequency[id];
                return {i,true};
            }
            if (slots[i].id < 0 && empty < 0) empty = i;
        }
        int victim = empty;
        if (victim < 0) {
            victim = 0;
            for (int i=1; i<int(slots.size()); ++i) {
                const int candidate = slots[i].id;
                const int current = slots[victim].id;
                if (frequency[candidate] < frequency[current] ||
                    (frequency[candidate] == frequency[current] &&
                     slots[i].last < slots[victim].last)) {
                    victim = i;
                }
            }
        }
        slots[victim] = {id,++tick};
        ++frequency[id];
        return {victim,false};
    }
};

} // namespace q4iq::glm_s24
