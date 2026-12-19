// Host-only model check for the directed GU fixtures of
// tests/sm75_tp2_q6k_stile_test.cu (no GPU needed; nvcc is used only for
// the CUDA half/bf16 host conversions and the production silu_bitexact_f32).
//
// It fills G/U/X with the test's own fill code, decodes the raw Q6_K wire
// blocks, replays the raw q8_pf lane order (kbx then kbx+4 per lane, xor
// shuffle tree), the bit-exact SiLU, BF16 rounding and the PF Q8_1
// quantizer, and requires the expected constants used by the GPU test
// (vec-rne, vec-inner-fma, vec-outer-fma, fusion) to match bit for bit.
//
// Build/run (any host):
//   nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75
//     tests/sm75_tp2_q6k_vector_host_model.cu -o vec_model && ./vec_model
#define main test_main
#include "sm75_tp2_q6k_stile_test.cu"
#undef main
static float inner_term(const block_q6_K_wire& b, int sub8, const block_q8_1& x, float acc) {
    const float d = h2f_bits(b.d);
    const float sc0 = d * (float)b.scales[2*sub8], sc1 = d * (float)b.scales[2*sub8+1];
    int s0 = 0, s1 = 0;
    for (int j = 0; j < 16; ++j) s0 += (q6k_wire_code(b, 32*sub8+j) - 32) * x.qs[j];
    for (int j = 16; j < 32; ++j) s1 += (q6k_wire_code(b, 32*sub8+j) - 32) * x.qs[j];
    uint16_t ds[2]; std::memcpy(ds, &x.ds, 4);
    return std::fma(std::fma(sc0, (float)s0, sc1 * (float)s1), h2f_bits(ds[0]), acc);
}
static float row_dot(const uint8_t* mat, int row, const block_q8_1* x) {
    const block_q6_K_wire* r = reinterpret_cast<const block_q6_K_wire*>(mat + (size_t)row * GU_RB);
    float lane[32];
    for (int l = 0; l < 32; ++l) {
        const int sb0 = l >> 3, sub8 = l & 7;
        float acc = 0.f;
        acc = inner_term(r[sb0], sub8, x[sb0*8+sub8], acc);
        acc = inner_term(r[sb0+4], sub8, x[(sb0+4)*8+sub8], acc);
        lane[l] = acc;
    }
    for (int off = 16; off > 0; off >>= 1) { float t[32]; for (int l=0;l<32;++l) t[l]=lane[l]+lane[l^off]; std::memcpy(lane,t,sizeof t); }
    return lane[0];
}
int main() {
    int fails = 0;
    for (int data : {DATA_VEC_RNE, DATA_VEC_INNER, DATA_VEC_OUTER, DATA_FUSION}) {
        AlignedBuffer raw(BLOB_BYTES);
        fill_matrix(raw.ptr, GU_N, GU_K, 1, data, 0);
        fill_matrix(raw.ptr + UP_OFF, GU_N, GU_K, 2, data, 1);
        std::vector<block_q8_1> x(64);
        fill_activations(x, 3, data, 64, true);
        float v[32];
        float g0 = 0, u0 = 0;
        for (int r = 0; r < 32; ++r) {
            const float g = row_dot(raw.ptr, r, x.data()), u = row_dot(raw.ptr + UP_OFF, r, x.data());
            if (r == 0) { g0 = g; u0 = u; }
            v[r] = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
        }
        float amax = 0; for (float a : v) amax = std::fmax(amax, std::fabs(a));
        const float d = amax * (1.0f / 127.0f);
        int8_t qs[32]; int sum = 0;
        for (int r = 0; r < 32; ++r) { int q = amax > 0 ? (int)std::nearbyint(v[r] * (127.0f / amax)) : 0; q = std::max(-127, std::min(127, q)); qs[r] = (int8_t)q; sum += q; }
        const uint16_t ds0 = f2h_bits(d), ds1 = f2h_bits(d * (float)sum);
        std::printf("%-14s g0=0x%08x u0=0x%08x ds=(0x%04x,0x%04x) qs=", data_name(data),
                    sm75_test::copy_bits<uint32_t>(g0), sm75_test::copy_bits<uint32_t>(u0), ds0, ds1);
        for (int r = 0; r < 10; ++r) std::printf("%d,", qs[r]);
        std::printf("\n");
        VecExpect e;
        if (vec_expect(data, e)) {
            bool ok = ds0 == e.ds0 && ds1 == e.ds1;
            for (int r = 0; r < 32; ++r) ok &= qs[r] == (r < e.nq ? e.qs[r] : 0);
            if (e.g_row0) ok &= sm75_test::copy_bits<uint32_t>(g0) == e.g_row0;
            if (e.u_row0) ok &= sm75_test::copy_bits<uint32_t>(u0) == e.u_row0;
            std::printf("  expect %s\n", ok ? "MATCH" : "MISMATCH");
            fails += !ok;
        } else {
            const FusionExpect fe = fusion_expect();
            const bool ok = g0 == fe.low && u0 == fe.low;
            std::printf("  fusion %s\n", ok ? "MATCH" : "MISMATCH"); fails += !ok;
        }
        // ds.y of activation blocks
        for (int b : {0, 32}) { uint16_t ds[2]; std::memcpy(ds, &x[b].ds, 4); std::printf("  X[%d] ds=(0x%04x,0x%04x) sum=%d\n", b, ds[0], ds[1], qs_sum(x[b])); }
    }
    // Finite-set activation ds.y sanity
    std::vector<block_q8_1> x(64 * 4);
    fill_activations(x, 7, DATA_FINITE, 64, true);
    int bad = 0; for (auto& b : x) { uint16_t ds[2]; std::memcpy(ds, &b.ds, 4); bad += !half_bits_finite(ds[1]) || !half_bits_positive(ds[0]); }
    std::printf("finite X ds bad=%d\n", bad);
    return fails + bad;
}
