#pragma once
#include <cstdint>

struct CpuPool140;
struct CpuGroupExpert {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
};

// cpus_csv e.g. "0-13,14-27": first half socket0, second half socket1.
CpuPool140* cpu140_pool_create(const char* cpus_csv, int nthreads);
void cpu140_pool_destroy(CpuPool140* p);
int cpu140_pool_threads(const CpuPool140* p);
int cpu140_pool_half_threads(const CpuPool140* p);
int cpu140_pool_verify(CpuPool140* p);   // 0 iff all workers still pinned/flags ok
// Raw GGUF expert slices (gate/up IQ2_XXS, down IQ2_S/IQ3_XXS), x[4096].
// down_type is 18 (IQ3_XXS) or 22 (IQ2_S); writes down_out[4096].
void cpu140_compute_expert(CpuPool140* p, const uint8_t* gate, const uint8_t* up,
                           const uint8_t* down, int down_type, const float* x,
                           float* down_out);
// Diagnostic/parity entry: also returns stage arrays and Q8_K code bytes.
void cpu140_compute_stages(CpuPool140* p, const uint8_t* gate, const uint8_t* up,
                           const uint8_t* down, int down_type, const float* x,
                           float* gate_out, float* up_out, float* hidden_out,
                           uint8_t* x_codes_out, uint8_t* hidden_codes_out,
                           float* down_out);
// Exact grouped cold-expert dispatch: n in 1..8 experts (all same down_type and x),
// one input quantization, row-local half matrices flattened across the 28 workers,
// group-level barriers, per-expert separate outputs in the input (router) order.
void cpu140_compute_group(CpuPool140* p, int n, const CpuGroupExpert* experts,
                          int down_type, const float* x, float* const* down_out);
// Diagnostic group entry: returns per-expert stages and hidden Q8_K bytes plus shared x codes.
void cpu140_compute_group_stages(CpuPool140* p, int n, const CpuGroupExpert* experts,
                                 int down_type, const float* x, float* const* down_out,
                                 float* const* gate_out, float* const* up_out,
                                 float* const* hidden_out, uint8_t* x_codes_out,
                                 uint8_t* const* hidden_codes_out);
// Trace context (thread-local, caller sets before a call) and trace on/off toggle.
void cpu140_set_context(CpuPool140* p, int rank, int layer, int order, int ncpu, int pos, int req);
void cpu140_pool_set_trace(CpuPool140* p, int enabled);
