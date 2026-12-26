#pragma once
#include <array>
#include <cstdint>

namespace q4iq::glm_s24 {

// One logical LFU table, one live location per entry. Only confirmed
// decode misses may move to the other GPU. No hot weight migration.
struct ExpertPlacement {
    static constexpr int capacity = 16;
    std::array<unsigned char,96> remote{};
    uint32_t used = 0;
    // Returns the peer index, or -1 for the home slot.
    int locate(int slot, bool hit, bool prefer_peer) {
        auto& entry = remote.at(slot);
        if (!hit) {
            if (entry) used &= ~(1u << (entry-1));
            entry = 0;
            if (prefer_peer) {
                for (int i=0; i<capacity; ++i) {
                    if (used & (1u<<i)) continue;
                    entry = i+1;
                    used |= 1u<<i;
                    break;
                }
            }
        }
        return int(entry)-1;
    }
};
}
