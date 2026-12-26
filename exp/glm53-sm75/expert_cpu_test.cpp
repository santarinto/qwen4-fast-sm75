// Focused CPU check for routed_expert IQ2_S down against pinned GGML dots.
#include "glm_s24_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4iq::glm_s24;

namespace {

struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 32);
    }
};

std::vector<uint8_t> fill_weights(std::size_t bytes, std::size_t block_bytes,
                                  uint64_t seed) {
    static const uint16_t scales[] = {
        0x2c00, 0xb000, 0x3000, 0x3400, 0x2e66, 0xae66, 0x3800, 0xb800
    };
    Rng rng{seed};
    std::vector<uint8_t> w(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
        w[i] = static_cast<uint8_t>(rng.next());
    for (std::size_t off = 0; off < bytes; off += block_bytes) {
        const uint16_t bits = scales[(off / block_bytes) % 8];
        w[off] = static_cast<uint8_t>(bits);
        w[off + 1] = static_cast<uint8_t>(bits >> 8);
    }
    return w;
}

std::vector<float> fill_floats(std::size_t n, uint64_t seed) {
    Rng rng{seed};
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        int x = int(rng.next() % 2001) - 1000;
        if (x == 0) x = 1;
        v[i] = float(x) / 500.f;
    }
    return v;
}

using QuantFn = void (*)(const float*, uint8_t*, int64_t);
using DotsFn = int (*)(int, int, int, int, const void*, const void*, float*);
using InitFn = void (*)();

std::vector<uint8_t> quantize_q8_k(QuantFn quant, const std::vector<float>& x) {
    std::vector<uint8_t> codes(x.size() / 256 * 292);
    quant(x.data(), codes.data(), static_cast<int64_t>(x.size()));
    return codes;
}

std::vector<float> ggml_dots(DotsFn dots, int type, int cols, int rows,
                             const std::vector<uint8_t>& w,
                             const std::vector<uint8_t>& x) {
    std::vector<float> out(rows);
    if (dots(type, cols, rows, 1, w.data(), x.data(), out.data()) != 0)
        throw std::runtime_error("GGML dots failed");
    return out;
}

float max_error(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size())
        throw std::runtime_error("size mismatch");
    float err = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i]))
            throw std::runtime_error("nonfinite comparison value");
        err = std::max(err, std::abs(got[i] - want[i]));
    }
    return err;
}

bool nonzero(const std::vector<float>& v) {
    for (float x : v) if (x != 0) return true;
    return false;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename Fn>
std::string expect_error(Fn fn) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    throw std::runtime_error("expected exception");
}

uint64_t fnv1a(const float* data, std::size_t count) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < count * sizeof(float); ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s path/to/q8_ops.so\n", argv[0]);
        return 2;
    }
    void* handle = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    auto init = reinterpret_cast<InitFn>(dlsym(handle, "ggml_cpu_init"));
    auto quant = reinterpret_cast<QuantFn>(dlsym(handle, "quantize_row_q8_K"));
    auto dots = reinterpret_cast<DotsFn>(dlsym(handle, "dots"));
    if (!init || !quant || !dots) {
        std::fprintf(stderr, "missing GGML oracle symbol\n");
        return 2;
    }
    init(); // Required before GGML CPU type traits and vec_dot dispatch.

    try {
        const auto gate = fill_weights(detail::expert_gate_bytes,
                                       detail::iq2_xxs_block_bytes,
                                       0x1111111111111111ULL);
        const auto up = fill_weights(detail::expert_gate_bytes,
                                     detail::iq2_xxs_block_bytes,
                                     0x2222222222222222ULL);
        const auto down_s = fill_weights(detail::expert_down_iq2_s_bytes,
                                         detail::iq2_s_block_bytes,
                                         0x3333333333333333ULL);
        const auto down_3 = fill_weights(detail::expert_down_bytes,
                                         detail::iq3_xxs_block_bytes,
                                         0x4444444444444444ULL);
        const auto xf = fill_floats(width, 0x5555555555555555ULL);
        const auto yf = fill_floats(detail::expert_width, 0x6666666666666666ULL);

        Hidden x{}, out_s{}, out_default{}, out_explicit{};
        for (std::size_t i = 0; i < width; ++i) x[i] = xf[i];

        // Raw IQ2_S down projection against GGML vec_dot type 22.
        const auto y_codes = quantize_q8_k(quant, yf);
        const auto want_down_s = ggml_dots(dots, 22, detail::expert_width, width,
                                           down_s, y_codes);
        std::array<detail::QueryActivation, detail::expert_down_blocks> encoded_y;
        for (std::size_t b = 0; b < encoded_y.size(); ++b)
            encoded_y[b] = detail::encode_query_block(yf.data() + 256 * b);
        std::array<float, width> got_down_s{};
        detail::expert_iq2_s_project<detail::expert_down_blocks, width>(
            down_s, encoded_y, got_down_s);
        const std::vector<float> got_down_s_vec(got_down_s.begin(), got_down_s.end());
        const float raw_err = max_error(got_down_s_vec, want_down_s);
        require(std::isfinite(raw_err) && raw_err <= 1e-4f, "IQ2_S down error");
        require(nonzero(got_down_s_vec), "zero IQ2_S down result");
        std::printf("iq2_s_down rows=%zu max_abs=%.9g\n", got_down_s_vec.size(), raw_err);

        // Full routed expert with IQ2_S down versus GGML gate/up/down dots.
        const auto x_codes = quantize_q8_k(quant, xf);
        const auto gate_ref = ggml_dots(dots, 16, width, detail::expert_width,
                                        gate, x_codes);
        const auto up_ref = ggml_dots(dots, 16, width, detail::expert_width,
                                      up, x_codes);
        std::vector<float> hidden_ref(detail::expert_width);
        for (std::size_t i = 0; i < hidden_ref.size(); ++i) {
            const float g = std::min(gate_ref[i], 10.f);
            hidden_ref[i] =
                g / (1.f + std::exp(-g)) * std::clamp(up_ref[i], -10.f, 10.f);
        }
        const auto h_codes = quantize_q8_k(quant, hidden_ref);
        const auto want_routed_s = ggml_dots(dots, 22, detail::expert_width, width,
                                             down_s, h_codes);
        routed_expert(gate, up, down_s, x, out_s, ExpertDown::iq2_s);
        const std::vector<float> got_routed_s(out_s.begin(), out_s.end());
        const float routed_err = max_error(got_routed_s, want_routed_s);
        require(std::isfinite(routed_err) && routed_err <= 1e-4f,
                "IQ2_S routed error");
        require(nonzero(got_routed_s), "zero IQ2_S routed result");
        std::printf("iq2_s_routed rows=%zu max_abs=%.9g\n",
                    got_routed_s.size(), routed_err);

        // Default and explicit IQ3_XXS stay bit-identical to the old path.
        const auto want_routed_3 = ggml_dots(dots, 18, detail::expert_width, width,
                                             down_3, h_codes);
        routed_expert(gate, up, down_3, x, out_default);
        routed_expert(gate, up, down_3, x, out_explicit, ExpertDown::iq3_xxs);
        require(std::memcmp(out_default.data(), out_explicit.data(),
                            sizeof(out_default)) == 0,
                "IQ3_XXS default differs from explicit");
        const uint64_t hash = fnv1a(out_default.data(), out_default.size());
        require(hash == 0x33e0117b2e11cc0fULL, "IQ3_XXS baseline digest changed");
        const std::vector<float> got_routed_3(out_default.begin(), out_default.end());
        const float routed3_err = max_error(got_routed_3, want_routed_3);
        require(std::isfinite(routed3_err) && routed3_err <= 1e-4f,
                "IQ3_XXS routed error");
        require(nonzero(got_routed_3), "zero IQ3_XXS routed result");
        std::printf("iq3_xxs_routed rows=%zu max_abs=%.9g digest=%016llx\n",
                    got_routed_3.size(), routed3_err,
                    static_cast<unsigned long long>(hash));

        // Wrong lengths and invalid enums.
        auto rejected = [&](const std::string& got, const char* expected) {
            require(got == expected, (std::string("wrong error: ") + got).c_str());
        };
        auto gate_bad = gate; gate_bad.pop_back();
        auto up_bad = up; up_bad.push_back(0);
        auto down_s_bad = down_s; down_s_bad.pop_back();
        auto down_3_bad = down_3; down_3_bad.push_back(0);
        rejected(expect_error([&] {
            routed_expert(gate_bad, up, down_s, x, out_s, ExpertDown::iq2_s);
        }), "bad routed expert gate size");
        rejected(expect_error([&] {
            routed_expert(gate, up_bad, down_s, x, out_s, ExpertDown::iq2_s);
        }), "bad routed expert up size");
        rejected(expect_error([&] {
            routed_expert(gate, up, down_s_bad, x, out_s, ExpertDown::iq2_s);
        }), "bad routed expert down size");
        rejected(expect_error([&] {
            routed_expert(gate, up, down_3, x, out_s, ExpertDown::iq2_s);
        }), "bad routed expert down size");
        rejected(expect_error([&] {
            routed_expert(gate, up, down_s, x, out_s);
        }), "bad routed expert down size");
        rejected(expect_error([&] {
            routed_expert(gate, up, down_3_bad, x, out_default);
        }), "bad routed expert down size");
        rejected(expect_error([&] {
            routed_expert(gate, up, down_s, x, out_s,
                          static_cast<ExpertDown>(99));
        }), "bad routed expert down type");

        // Nonfinite scale and nonfinite activation checks.
        auto down_s_inf = down_s;
        down_s_inf[0] = 0x00;
        down_s_inf[1] = 0x7c;
        rejected(expect_error([&] {
            routed_expert(gate, up, down_s_inf, x, out_s, ExpertDown::iq2_s);
        }), "nonfinite IQ2_S scale");
        Hidden x_inf = x;
        x_inf[17] = std::numeric_limits<float>::quiet_NaN();
        rejected(expect_error([&] {
            routed_expert(gate, up, down_s, x_inf, out_s, ExpertDown::iq2_s);
        }), "nonfinite routed expert input");

        std::printf("PASS expert_cpu_test synthetic IQ2_S/IQ3_XXS checks\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        dlclose(handle);
        return 1;
    }
    dlclose(handle);
    return 0;
}
