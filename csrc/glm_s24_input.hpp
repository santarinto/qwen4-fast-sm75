#pragma once
// GLM-5.3-Flash Maya-S24 input boundary. The Qwen Q4IQ layout and its
// vocabulary do not apply. The short path skips the optional MTP layer.
#include "glm_s24_moe.hpp"
#include "glm_s24_head.hpp"
#include "input_validation.hpp"
#include "moe_q6k_stile.hpp"
#include "ple_gguf.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace q4iq::glm_s24 {

constexpr int tensor_count = 1412;
using PackedRow = std::array<block_q6_K_wire, width / 256>;
static_assert(sizeof(PackedRow) == 3360);

namespace detail {

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

// The first shard contains a tokenizer (~9 MiB of header in S24).
constexpr uint64_t header_limit = 32ULL << 20;
using Reader = ple_detail::Reader;

inline uint64_t metadata(Reader& r, int shard, uint64_t count, bool mhc) {
    std::unordered_set<std::string> seen;
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < count; ++i) {
        std::string key;
        uint32_t type;
        require(r.str(key) && r.u32(type), "truncated metadata header");
        require(seen.insert(key).second, "duplicate metadata: " + key);
        if (key == "general.architecture") {
            std::string arch;
            require(type == 8 && r.str(arch) &&
                    (arch == "glm5-next" || (shard > 0 && arch == "glm5next")), key);
        } else if (key == "split.no" || key == "split.count") {
            uint16_t value;
            require(type == 2 && r.read_exact(&value, sizeof value) &&
                    value == (key == "split.no" ? shard : 3), key);
        } else if (mhc && key == "glm5-next.hyper_connection.sinkhorn_iterations") {
            uint32_t value;
            require(type == 4 && r.u32(value) && value == sinkhorn_steps, key);
        } else if (mhc && (key == "glm5-next.hyper_connection.epsilon" ||
                           key == "glm5-next.attention.layer_norm_rms_epsilon")) {
            float value;
            const float expected = key == "glm5-next.hyper_connection.epsilon" ? hc_eps : rms_eps;
            require(type == 6 && r.read_exact(&value, sizeof value) && value == expected, key);
        } else if (key == "general.alignment") {
            uint32_t value;
            require(type == 4 && r.u32(value) && value == 32, key);
            alignment = value;
        } else {
            static constexpr std::pair<const char*, uint32_t> expected[] = {
                {"split.tensors.count", tensor_count}, {"glm5-next.embedding_length", width},
                {"glm5-next.vocab_size", vocab}, {"glm5-next.hyper_connection.count", streams},
                {"glm5-next.block_count", 46}, {"glm5-next.nextn_predict_layers", 1},
            };
            bool matched = false;
            for (const auto& item : expected) {
                if (key != item.first) continue;
                uint32_t value;
                require(type == (key == "split.tensors.count" ? 5u : 4u) &&
                        r.u32(value) && value == item.second, key);
                matched = true;
                break;
            }
            if (!matched) require(ple_detail::skip_value(r, type, 0, header_limit), "invalid metadata: " + key);
        }
    }
    for (const char* key : {"general.architecture", "split.no", "split.count", "split.tensors.count"})
        require(seen.count(key), std::string("missing ") + key);
    if (shard == 0 && mhc) {
        for (const char* key : {"glm5-next.hyper_connection.sinkhorn_iterations",
                                "glm5-next.hyper_connection.epsilon",
                                "glm5-next.attention.layer_norm_rms_epsilon"})
            require(seen.count(key), std::string("missing ") + key);
    }
    if (shard == 0) {
        for (const char* key : {"glm5-next.embedding_length", "glm5-next.vocab_size",
                                "glm5-next.hyper_connection.count", "glm5-next.block_count",
                                "glm5-next.nextn_predict_layers"})
            require(seen.count(key), std::string("missing ") + key);
    }
    return alignment;
}

// Validate storage for every descriptor, including draft-only Q2_K/Q3_K.
// This is not a declaration of engine kernel support for these types.
inline uint64_t tensor_bytes(uint32_t type, const uint64_t* ne, uint32_t rank) {
    uint64_t block = ggml_blck_size(type), size = ggml_type_size(type);
    if (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
        block = 256;
        size = type == GGML_TYPE_Q2_K ? 84 : 110;
    }
    require(block && size && ne[0] % block == 0, "invalid GGUF row");
    for (uint32_t d = 0; d < rank; ++d)
        require(ne[d] && ple_checked_mul_u64(size, d ? ne[d] : ne[d]/block, size), "bad tensor size");
    return size;
}

} // namespace detail

// Typed destinations are allocated from the known model contract, never
// from untrusted GGUF lengths. Read only after shard bounds checks.
struct WeightTarget {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> shape;
    void* dest;
    std::size_t bytes;
    ExpertMatrix* experts = nullptr;
};

struct DenseLayer {
    AttentionWeights attention;
    KdaWeights recurrent;
    DenseWeights ffn;
};

constexpr int dense_count = 3;
using DenseOutputs = std::array<Input, dense_count>;
static_assert(sizeof(DenseOutputs) == dense_count * sizeof(Input));

inline void add_targets(std::vector<WeightTarget>& result, int layer, AttentionWeights& attention,
                        QueryWeights* query, KdaWeights* kda, DenseWeights* dense,
                        RouterWeights* router = nullptr, MoeWeights* moe = nullptr) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    auto add = [&](std::string name, auto& v, std::size_t n, uint32_t type, std::vector<uint64_t> shape) {
        v.resize(n);
        result.push_back({prefix + name, type, shape, v.data(), n * sizeof(v[0])});
    };
    auto mix = [&](AttentionWeights& w) {
        for (auto* t : w.tensors()) {
            std::vector<uint64_t> shape{uint64_t(t->cols)};
            if (t->rows > 1) shape.push_back(t->rows);
            add(t->name, t->values, t->cols * t->rows, GGML_TYPE_F32, shape);
        }
    };
    mix(attention);
    if (router) {
        auto& w = router->mla;
        mix(router->ffn);
        if (moe) {
            auto bank = [&](const char* name, ExpertMatrix& matrix, uint32_t type, uint64_t cols, uint64_t rows) {
                const std::size_t bytes = (cols / 256) * rows * 288 * ggml_type_size(type);
                result.push_back({prefix + name, type, {cols, rows, 288}, nullptr, bytes, &matrix});
            };
            bank("ffn_gate_exps.weight", moe->gate, GGML_TYPE_IQ2_XXS, width, 2048);
            bank("ffn_up_exps.weight", moe->up, GGML_TYPE_IQ2_XXS, width, 2048);
            // S24 changes only the routed down projection in blocks 7..40.
            const bool iq2s = layer >= 7 && layer <= 40;
            moe->down_type = iq2s ? ExpertDown::iq2_s : ExpertDown::iq3_xxs;
            bank("ffn_down_exps.weight", moe->down, iq2s ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_XXS,
                 2048, width);
            add("ffn_gate_shexp.weight", moe->shared_gate, 2048, GGML_TYPE_Q4_K, {width, 2048});
            add("ffn_up_shexp.weight", moe->shared_up, 2048, GGML_TYPE_Q4_K, {width, 2048});
            add("ffn_down_shexp.weight", moe->shared_down, width, GGML_TYPE_Q4_K, {2048, width});
        }
        add("ffn_gate_inp.weight", router->gate, width * 288, GGML_TYPE_F32, {width, 288});
        add("exp_probs_b.bias", router->bias, 288, GGML_TYPE_F32, {288});
        if (!kda) {
            add("attn_q_a.weight", w.qa, 1536, GGML_TYPE_Q4_K, {width, 1536});
            add("attn_kv_a_mqa.weight", w.kva, 512, GGML_TYPE_Q4_K, {width, 512});
            add("attn_q_b.weight", w.qb, 16384, GGML_TYPE_Q4_K, {1536, 16384});
            add("attn_output.weight", w.output, width, GGML_TYPE_Q4_K, {16384, width});
            add("attn_k_b.weight", w.kb, 64 * 512, GGML_TYPE_Q6_K, {256, 512, 64});
            add("attn_v_b.weight", w.vb, 64 * 512, GGML_TYPE_Q6_K, {512, 256, 64});
            add("attn_q_a_norm.weight", w.qnorm, 1536, GGML_TYPE_F32, {1536});
            add("attn_kv_a_norm.weight", w.kvnorm, 512, GGML_TYPE_F32, {512});
            return;
        }
    }
    if (query) add("attn_q.weight", *query, query_width, GGML_TYPE_Q4_K, {width, query_width});
    if (dense) {
        mix(dense->mix);
        constexpr int blocks = (dense_width / 256) * width;
        add("ffn_gate.weight", dense->gate, blocks, GGML_TYPE_Q6_K, {width, dense_width});
        add("ffn_up.weight", dense->up, blocks, GGML_TYPE_Q6_K, {width, dense_width});
        add("ffn_down.weight", dense->down, blocks, GGML_TYPE_Q6_K, {dense_width, width});
    }
    if (!kda) return;
    auto& w = *kda;
    for (int i = 0; i < 3; ++i) {
        const std::string suffix = std::string(1, "qkv"[i]) + ".weight";
        add("attn_" + suffix, w.qkv[i], query_width, GGML_TYPE_Q4_K, {width, query_width});
        add("ssm_conv1d_" + suffix, w.conv[i], 4 * query_width, GGML_TYPE_F32, {4, 1, query_width});
    }
    auto q8 = [&](const char* name, auto& v, uint64_t cols, uint64_t rows) {
        add(name, v, rows * cols / 32, GGML_TYPE_Q8_0, {cols, rows});
    };
    q8("ssm_f_a.weight", w.fa, width, head_width);
    q8("ssm_f_b.weight", w.fb, head_width, query_width);
    q8("ssm_g_a.weight", w.ga, width, head_width);
    q8("ssm_g_b.weight", w.gb, head_width, query_width);
    q8("ssm_beta.weight", w.beta, width, head_count);
    add("ssm_a", w.decay, head_count, GGML_TYPE_F32, {head_count});
    add("ssm_dt.bias", w.bias, query_width, GGML_TYPE_F32, {query_width});
    add("ssm_norm.weight", w.norm, head_width, GGML_TYPE_F32, {head_width});
    add("attn_output.weight", w.output, width, GGML_TYPE_Q4_K, {query_width, width});
}

class Embedding {
    struct Close { void operator()(FILE* f) const { std::fclose(f); } };
    using File = std::unique_ptr<FILE, Close>;
    std::array<File, 3> files;
    FILE* table = nullptr;
    uint64_t offset = 0;

    void index(const char* path, int shard, std::unordered_set<std::string>& names,
               const std::vector<WeightTarget>& extra) {
        using detail::require;
        File file(std::fopen(path, "rb"));
        require(bool(file), std::string("cannot open ") + path);
        detail::Reader r;
        r.f = file.get();
        uint64_t length;
        std::string error;
        if (!ple_file_size(r.f, length, error)) throw std::runtime_error(error);
        r.size = std::min(length, detail::header_limit);
        uint32_t magic, version;
        uint64_t nt, nkv;
        require(r.u32(magic) && magic == 0x46554747 && r.u32(version) && version == 3 &&
                r.u64(nt) && nt && nt <= tensor_count - names.size() &&
                r.u64(nkv) && nkv <= ple_detail::kMaxKvCount, "invalid S24 GGUF header");
        const uint64_t alignment = detail::metadata(r, shard, nkv, !extra.empty());
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        bool found = false;
        std::vector<std::pair<const WeightTarget*, uint64_t>> reads;
        for (uint64_t i = 0; i < nt; ++i) {
            std::string name;
            uint32_t rank, type;
            uint64_t ne[4]{}, start, end;
            require(r.str(name) && !name.empty() && names.insert(name).second, "invalid or duplicate tensor");
            require(r.u32(rank) && rank >= 1 && rank <= 4, "bad tensor rank");
            for (uint32_t j = 0; j < rank; ++j) require(r.u64(ne[j]), "truncated tensor dimensions");
            require(r.u32(type) && r.u64(start) && start % alignment == 0, "bad tensor descriptor");
            if (name == "token_embd.weight") {
                require(rank == 2 && ne[0] == width && ne[1] == vocab && type == GGML_TYPE_Q6_K, name);
                found = true;
                offset = start;
            }
            for (const auto& w : extra) {
                if (name != w.name) continue;
                require(type == w.type && rank == w.shape.size() &&
                        std::equal(w.shape.begin(), w.shape.end(), ne) &&
                        detail::tensor_bytes(type, ne, rank) == w.bytes, name);
                reads.emplace_back(&w, start);
            }
            require(ple_checked_add_u64(start, detail::tensor_bytes(type, ne, rank), end), "tensor end overflow");
            intervals.emplace_back(start, end);
        }
        const uint64_t data = (r.pos + alignment - 1) / alignment * alignment;
        std::sort(intervals.begin(), intervals.end());
        uint64_t prev = 0;
        for (auto interval : intervals) {
            require(interval.first >= prev, "overlapping tensors");
            require(data <= length && interval.second <= length - data, "tensor out of bounds");
            prev = interval.second;
        }
        for (auto [w, start] : reads) {
            if (w->experts) {
                *w->experts = {r.f, data + start, w->bytes / 288};
                continue;
            }
            require(fseeko(r.f, int64_t(data + start), SEEK_SET) == 0 &&
                    std::fread(w->dest, 1, w->bytes, r.f) == w->bytes, w->name);
            if (w->type == GGML_TYPE_F32) {
                const auto* x = static_cast<const float*>(w->dest);
                require(std::all_of(x, x + w->bytes / sizeof(float), [](float v) { return std::isfinite(v); }),
                        "nonfinite " + w->name);
            }
        }
        if (found) {
            offset += data;
            table = r.f;
        }
        files[shard] = std::move(file);
    }

public:
    explicit Embedding(const std::array<const char*, 3>& shards,
                       const std::vector<WeightTarget>& extra = {}) {
        std::unordered_set<std::string> names;
        for (int i = 0; i < 3; ++i) index(shards[i], i, names, extra);
        for (const auto& w : extra) detail::require(names.count(w.name), "missing " + w.name);
        detail::require(names.size() == tensor_count && table, "incomplete S24 token_embd table");
    }

    PackedRow packed(int token) {
        detail::require(token >= 0 && token < vocab, "token outside vocabulary");
        PackedRow row;
        detail::require(fseeko(table, int64_t(offset + token * sizeof row), SEEK_SET) == 0 &&
                        std::fread(&row, sizeof row, 1, table) == 1, "cannot read Q6_K row");
        return row;
    }

    void forward(int token, Input& out) {
        const auto row = packed(token);
        float* dest = out.data();
        for (const auto& b : row) {
            const float d = detail::scale(b.d, "nonfinite Q6_K scale");
            for (int k = 0; k < 256; ++k)
                *dest++ = d * b.scales[k / 16] * (q6k_wire_code(b, k) - 32);
        }
        for (int lane = 1; lane < streams; ++lane)
            std::copy_n(out.data(), width, out.data() + lane * width);
    }
};

// Each sparse layer has one attention mechanism and its own causal state.
// Keep destinations stable from GGUF indexing until the last token.
struct SparseLayer {
    RouterWeights router;
    MoeWeights experts;
    KdaWeights kda;
    std::unique_ptr<KdaState> recurrent;
    std::unique_ptr<MlaState> cache;

    void bind(int layer, bool with_experts, std::vector<WeightTarget>& extra) {
        if (layer % 4 == 3) cache = std::make_unique<MlaState>();
        else recurrent = std::make_unique<KdaState>();
        add_targets(extra, layer, router.attention, nullptr, recurrent ? &kda : nullptr,
                    nullptr, &router, with_experts ? &experts : nullptr);
    }

    void step(const Input& residual, AttentionInput& mix, KdaTrace& scratch,
              RouterTrace& route, MoeTrace* out) {
        prepare_attention(router.attention, residual, mix);
        if (cache) mla_step(router.mla, mix.norm, *cache, route.attention);
        else kda_step(kda, mix, *recurrent, scratch);
        const Hidden& projection = cache ? route.attention.output : scratch.output;
        Input mid;
        route_projected(router, residual, projection, route.routing, mid, mix);
        if (out) moe_step(experts, route.routing, mid, mix, *out);
    }
};

enum class Probe { embedding, mhc, query, kda, block0, dense_stack, mla, block3, block4, block7, trunk, greedy };

inline int input_cli(int argc, char** argv, Probe probe) {
    const bool mhc = probe != Probe::embedding;
    const bool query = probe == Probe::query;
    const bool full = probe == Probe::trunk || probe == Probe::greedy;
    const int last = full ? 44 : probe == Probe::block7 ? 7 : (probe == Probe::block4 ? 4 : 3);
    const bool moe = last > 3 || probe == Probe::block3;
    const bool mla = moe || probe == Probe::mla;
    const bool stack = mla || probe == Probe::dense_stack;
    const bool dense = stack || probe == Probe::block0;
    const int count = stack ? dense_count : 1;
    const bool kda = dense || probe == Probe::kda;
    try {
        const bool two = probe == Probe::greedy && argc == 9 &&
                         std::strcmp(argv[7], "--tokens") == 0 && std::strcmp(argv[8], "2") == 0;
        detail::require((argc == 7 || two) && std::strcmp(argv[5], "--ids") == 0,
                        std::string("usage: ") + argv[1] + " SHARD1 SHARD2 SHARD3 --ids CSV");
        std::vector<int64_t> ids;
        std::string error;
        if (!parse_i64_csv_strict(argv[6], ids, error) || !validate_prompt_ids(ids, full ? mla_prefix_limit - int(two) : (mla ? 8 : 512), vocab, error))
            throw std::runtime_error(error);
        std::array<DenseLayer, dense_count> layers;
        std::vector<KdaState> states(kda ? count : 0);
        QueryWeights matrix;
        std::vector<WeightTarget> extra;
        for (int l = 0; mhc && l < count; ++l) {
            auto& w = layers[l];
            add_targets(extra, l, w.attention, query ? &matrix : nullptr,
                        kda ? &w.recurrent : nullptr, dense ? &w.ffn : nullptr);
        }
        std::vector<SparseLayer> sparse(mla ? last - dense_count + 1 : 0);
        for (int layer = dense_count; mla && layer <= last; ++layer)
            sparse[layer - dense_count].bind(layer, moe, extra);

        std::vector<RouterTrace> routes(mla ? (moe ? 1 : ids.size()) : 0);
        std::vector<MoeTrace> expert_rows(probe == Probe::block3 ? ids.size() : 0);
        HeadWeights head;
        if (full) {
            head.norm.resize(width);
            head.output.resize(size_t(vocab) * (width / 256));
            extra.push_back({"output_norm.weight", GGML_TYPE_F32, {width},
                             head.norm.data(), width * sizeof(float)});
            extra.push_back({"output.weight", GGML_TYPE_Q6_K, {width, vocab},
                             head.output.data(), head.output.size() * sizeof(block_q6_K_wire)});
        }
        const int first_trace = full ? (probe == Probe::trunk ? 8 : 45) : last == 7 ? 5 : 4;
        const int trace_count = last - first_trace + 1;
        std::vector<MoeBlockTrace> records(trace_count * ids.size());
        // Alternate unreported layers so the input never aliases the output.
        std::vector<MoeTrace> scratch(last > 3 ? 2 : 0);
        Embedding embedding({argv[2], argv[3], argv[4]}, extra);
        // Buffer the whole result so a bad row never emits a partial trace.
        std::vector<Input> activations(mhc ? 1 : ids.size());
        std::vector<AttentionInput> prepared(query || kda ? 1 : (mhc ? ids.size() : 0));
        std::vector<DenseOutputs> outputs(mla ? 1 : (stack ? ids.size() : 0));
        std::vector<DenseTrace> blocks(stack ? 1 : (dense ? ids.size() : 0));
        std::vector<KdaTrace> traces(dense ? 1 : (kda ? ids.size() : 0));
        std::vector<Query> projected(query ? ids.size() : 0);
        const auto prompt_size = ids.size();
        std::vector<float> logits;
        for (size_t i = 0; i < ids.size(); ++i) {
            Input& in = activations[mhc ? 0 : i];
            embedding.forward(int(ids[i]), in);
            if (!mhc) continue;
            auto& mix = prepared[query || kda ? 0 : i];
            const Input* residual = &in;
            for (int l = 0; l < count; ++l) {
                const auto& w = layers[l];
                prepare_attention(w.attention, *residual, mix);
                if (query) project_query(matrix, mix, projected[i]);
                if (!kda) break;
                auto& trace = traces[dense ? 0 : i];
                kda_step(w.recurrent, mix, states[l], trace);
                if (!dense) break;
                auto& block = blocks[stack ? 0 : i];
                dense_step(w.ffn, *residual, mix, trace.output, block);
                if (stack) {
                    outputs[mla ? 0 : i][l] = block.output;
                    residual = &outputs[mla ? 0 : i][l];
                }
            }
            if (!mla) continue;
            if (!moe) {
                sparse.front().step(*residual, mix, traces[0], routes[i], nullptr);
                continue;
            }
            for (int layer = dense_count; layer <= last; ++layer) {
                MoeBlockTrace* record = layer >= first_trace
                    ? &records[i * trace_count + layer - first_trace] : nullptr;
                MoeTrace& out = record ? record->moe : (last == 3 ? expert_rows[i] : scratch[layer % 2]);
                sparse[layer - dense_count].step(*residual, mix, traces[0], routes[0], &out);
                if (record) {
                    record->ids = routes[0].routing.ids;
                    record->weights = routes[0].routing.weights;
                }
                residual = &out.output;
            }
            if (full && i + 1 == ids.size()) {
                logits = output_head(head, *residual);
                // The next iteration consumes the first greedy ID with the
                // same KDA histories and MLA caches as its causal prefix.
                if (two && ids.size() == prompt_size)
                    ids.push_back(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
        }
#ifdef _WIN32
        detail::require(_setmode(_fileno(stdout), _O_BINARY) != -1, "binary stdout failed");
#endif
        if (probe == Probe::greedy) {
            if (two) detail::require(std::printf("%d ", int(ids.back())) > 0, "token write failed");
            const auto best = std::max_element(logits.begin(), logits.end());
            detail::require(std::printf("%d\n", int(best - logits.begin())) > 0 &&
                            std::fflush(stdout) == 0, "token write failed");
            return 0;
        }
        size_t written;
        if (trace_count) written = std::fwrite(records.data(), trace_count * sizeof(MoeBlockTrace),
                                               ids.size(), stdout);
        else if (moe) written = std::fwrite(expert_rows.data(), sizeof(MoeTrace), ids.size(), stdout);
        else if (mla) written = std::fwrite(routes.data(), sizeof(RouterTrace), ids.size(), stdout);
        else if (stack) written = std::fwrite(outputs.data(), sizeof(DenseOutputs), ids.size(), stdout);
        else if (dense) written = std::fwrite(blocks.data(), sizeof(DenseTrace), ids.size(), stdout);
        else if (kda) {
            written = std::fwrite(traces.data(), sizeof(KdaTrace), ids.size(), stdout);
            detail::require(written == ids.size() &&
                            std::fwrite(states[0].scan.data(), sizeof(float), states[0].scan.size(), stdout) ==
                            states[0].scan.size(), "KDA write failed");
        } else if (query) written = std::fwrite(projected.data(), sizeof(Query), ids.size(), stdout);
        else if (mhc) written = std::fwrite(prepared.data(), sizeof(AttentionInput), ids.size(), stdout);
        else written = std::fwrite(activations.data(), sizeof(Input), ids.size(), stdout);
        if (full) detail::require(std::fwrite(logits.data(), sizeof(float), logits.size(), stdout)
                                  == logits.size(), "logits write failed");
        detail::require(written == ids.size() && std::fflush(stdout) == 0, "activation write failed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GLM S24 input: %s\n", e.what());
        return 1;
    }
}

} // namespace q4iq::glm_s24
