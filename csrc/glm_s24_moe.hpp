#pragma once
#include "glm_s24_expert.hpp"
#include "glm_s24_mla.hpp"
#include <cerrno>
#include <cstdio>
#include <limits>
#include <unistd.h>

namespace q4iq::glm_s24 {

namespace detail {

inline void validate_expert_read(FILE* file, std::size_t stride, int id) {
    if (!file || !stride || id < 0 || id >= 288)
        throw std::runtime_error("invalid expert slice");
}

inline void read_expert_slice(FILE* file, uint64_t offset,
                              std::size_t stride, int id, uint8_t* dst) {
    // PP2 ranks can share a shard. The seek and read must be atomic together.
    flockfile(file);
    const bool ok = fseeko(file, int64_t(offset + id * stride), SEEK_SET) == 0 &&
                    std::fread(dst, 1, stride, file) == stride;
    funlockfile(file);
    if (!ok)
        throw std::runtime_error("incomplete expert slice");
}

inline void pread_expert_slice(FILE* file, uint64_t offset,
                               std::size_t stride, int id, uint8_t* dst) {
    const int fd = fileno(file);
    if (fd < 0)
        throw std::runtime_error("invalid expert slice");
    const uint64_t id64 = static_cast<uint64_t>(id);
    if (id64 > 0 &&
        stride > (std::numeric_limits<uint64_t>::max() - offset) / id64)
        throw std::runtime_error("invalid expert slice");
    const uint64_t start = offset + id64 * stride;
    const uint64_t max_offset =
        static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (start > max_offset || stride > max_offset - start)
        throw std::runtime_error("invalid expert slice");
    std::size_t done = 0;
    while (done < stride) {
        const ssize_t got = ::pread(fd, dst + done, stride - done,
                                    static_cast<off_t>(start + done));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("incomplete expert slice");
        }
        if (got == 0)
            throw std::runtime_error("incomplete expert slice");
        done += static_cast<std::size_t>(got);
    }
}

} // namespace detail

// The owning shard stays open in Embedding. Only the selected expert is
// materialized, and its three buffers are reused for the next slot.
struct ExpertMatrix {
    FILE* file = nullptr;
    uint64_t offset = 0;
    std::size_t stride = 0;

    void read(int id, std::vector<uint8_t>& bytes) const {
        detail::validate_expert_read(file, stride, id);
        bytes.resize(stride);
        detail::read_expert_slice(file, offset, stride, id, bytes.data());
    }

    void read_into(int id, uint8_t* dst, std::size_t capacity) const {
        detail::validate_expert_read(file, stride, id);
        if (!dst || capacity < stride)
            throw std::runtime_error("invalid expert destination");
        detail::read_expert_slice(file, offset, stride, id, dst);
    }

    void pread_into(int id, uint8_t* dst, std::size_t capacity) const {
        detail::validate_expert_read(file, stride, id);
        if (!dst || capacity < stride)
            throw std::runtime_error("invalid expert destination");
        detail::pread_expert_slice(file, offset, stride, id, dst);
    }
};

struct MoeWeights {
    ExpertMatrix gate, up, down;
    ExpertDown down_type = ExpertDown::iq3_xxs;
    std::vector<std::array<QueryBlock, 16>> shared_gate, shared_up;
    std::vector<std::array<QueryBlock, 8>> shared_down;
};

struct MoeTrace {
    Hidden routed, shared;
    Input output;
};
static_assert(sizeof(MoeTrace) == sizeof(float) * (2 + streams) * width);

struct MoeBlockTrace {
    std::array<int32_t, 8> ids;
    std::array<float, 8> weights;
    MoeTrace moe;
};
static_assert(sizeof(MoeBlockTrace) == 16 * sizeof(float) + sizeof(MoeTrace));

inline void moe_step(const MoeWeights& w, const Routing& route, const Input& mid,
                     const AttentionInput& mix, MoeTrace& t) {
    std::vector<uint8_t> gate, up, down;
    t.routed.fill(0.f);
    for (int slot = 0; slot < 8; ++slot) {
        const int id = route.ids[slot];
        w.gate.read(id, gate);
        w.up.read(id, up);
        w.down.read(id, down);
        Hidden y;
        routed_expert(gate, up, down, route.norm, y, w.down_type);
        for (int i = 0; i < width; ++i) t.routed[i] += y[i] * route.weights[slot];
    }
    std::array<detail::QueryActivation, 16> encoded;
    for (int i = 0; i < 16; ++i)
        encoded[i] = detail::encode_query_block(route.norm.data() + i*256);
    std::array<float, 2048> act;
    for (int i = 0; i < 2048; ++i) {
        const float g = std::min(detail::query_dot(w.shared_gate[i], encoded), 10.f);
        const float u = std::clamp(detail::query_dot(w.shared_up[i], encoded), -10.f, 10.f);
        act[i] = g / (1.f + std::exp(-g)) * u;
        if (!std::isfinite(act[i])) throw std::runtime_error("nonfinite shared FFN");
    }
    std::array<detail::QueryActivation, 8> hidden;
    for (int i = 0; i < 8; ++i) hidden[i] = detail::encode_query_block(act.data() + i*256);
    Hidden sum;
    for (int i = 0; i < width; ++i) {
        t.shared[i] = detail::query_dot(w.shared_down[i], hidden);
        sum[i] = t.shared[i] + t.routed[i];
    }
    detail::merge_streams(mid, mix, sum, t.output);
}

} // namespace q4iq::glm_s24
