// Exercise the engine dispatcher with deterministic wire-format weights.
#define main iq_engine_cli_main
#include "../csrc/engine_iq.cu"
#undef main
#include "sm75_quant_reference.hpp"
#include <memory>

template<class T> T* device_array(size_t count) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

static float weight(int gt, const uint8_t* p, int k) {
    if (gt == GGML_TYPE_IQ3_S) return sm75_test::iq3s_value(p, k);
    float d = sm75_test::half_value(p[0] + 256 * p[1]);
    int g = k / 32;
    if (gt == GGML_TYPE_IQ4_XS) {
        constexpr int table[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        int sc = ((p[4 + g / 2] >> (4 * (g % 2))) & 15)
               | ((((p[2] + 256 * p[3]) >> (2 * g)) & 3) << 4);
        int u = p[8 + g * 16 + k % 16];
        return d * (sc - 32) * table[(u >> (4 * (k / 16 % 2))) & 15];
    }
    int i = 2 + 2 * (k / 8), code = p[i] + 256 * p[i+1];
    int mag = (h_iq2xs_grid[code & 511] >> (8 * (k % 8))) & 255;
    int sc = (p[66 + g] >> (4 * (k / 16 % 2))) & 15;
    return d * (0.5f + sc) * 0.25f * mag * ((h_ksigns_iq2xs[code >> 9] >> (k % 8)) & 1 ? -1 : 1);
}

static void run(Qwen4IQEngine& eng, int gt, const char* format, int n, int k,
                int batch_filter, const std::string& output_filter) {
    const int max_b = batch_filter ? batch_filter : 64;
    int bytes = gt == GGML_TYPE_IQ3_S ? sizeof(block_iq3_s) :
                gt == GGML_TYPE_IQ2_XS ? sizeof(block_iq2_xs) : sizeof(block_iq4_xs);
    size_t rb = k / 256 * bytes;
    std::vector<uint8_t> raw(n * rb);
    std::mt19937 gen(42);
    for (size_t i = 0; i < raw.size(); i += bytes) {
        raw[i] = 0;
        raw[i+1] = (gen() & 1) ? 0x24 : 0x20;
        for (int j = 2; j < bytes; ++j) raw[i+j] = gen();
    }
    auto w = device_array<uint8_t>(raw.size());
    CUDA_CHECK(cudaMemcpy(w, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    uint8_t* packed = nullptr;
    if (gt == GGML_TYPE_IQ4_XS) {
        int tiles = ((n+15)/16) * (k/32);
        packed = device_array<uint8_t>(tiles * sizeof(s8tc_tile_iq4_xs));
        k_repack_to_s8tc<GGML_TYPE_IQ4_XS><<<(tiles+3)/4,128>>>(w, packed, n, k, rb);
    }
    std::vector<__nv_bfloat16> host_x(max_b * k, __float2bfloat16(0));
    // Two exactly representable nonzeros per Q8 block, one in each scale half.
    auto lane = [](int t, int g, int h) { return (t*7 + g*3 + h*5) % 16 + 16*h; };
    auto value = [](int t, int g, int h) { return (h ? 127 : 2 + t) * ((g+t+h)%2 ? -1.f : 1.f) / ((g+t)%3 == 0 ? 128 : 64); };
    for (int t=0; t<max_b; ++t) for (int g=0; g<k/32; ++g) for (int h=0; h<2; ++h)
        host_x[t*k + 32*g + lane(t,g,h)] = __float2bfloat16(value(t,g,h));
    auto x = device_array<__nv_bfloat16>(host_x.size());
    CUDA_CHECK(cudaMemcpy(x, host_x.data(), host_x.size()*sizeof(*x), cudaMemcpyHostToDevice));
    auto q = device_array<block_q8_1>(max_b*k/32);
    auto y = device_array<float>(max_b*n);
    std::vector<float> ref(max_b*n), got(max_b*n);
    for (int t=0; t<max_b; ++t) for (int r=0; r<n; ++r)
        for (int g=0; g<k/32; ++g) for (int h=0; h<2; ++h) {
            int c = 32*g + lane(t,g,h);
            ref[t*n+r] += value(t,g,h) * weight(gt, raw.data()+r*rb+(c/256)*bytes, c%256);
        }

    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<__nv_bfloat16> bf(max_b*n);
    for (int b : {1,8,16,32,64}) {
        if (batch_filter && b != batch_filter) continue;
        for (bool tc : {false,true}) {
            eng.force_sm75_mmq = tc;
            GMat mat{tc && packed ? packed : w, uint32_t(gt), n, k, rb, raw.size(), tc && packed};
            for (bool out_f32 : {true,false}) {
                const char* out_type = out_f32 ? "f32" : "bf16";
                if (!output_filter.empty() && output_filter != out_type) continue;
                auto launch = [&] {
                    k_quantize_bf16_to_q8_1<<<dim3(b,k/128),128>>>(x,q,k);
                    eng.matmul_iq(mat,x,q,y,b,out_f32);
                };
                void* host = out_f32 ? static_cast<void*>(got.data()) : static_cast<void*>(bf.data());
                size_t size = size_t(n)*b*(out_f32 ? sizeof(float) : sizeof(bf[0]));
                CUDA_CHECK(cudaMemset(y, 0xff, size));
                launch();
                CUDA_CHECK(cudaMemcpy(host,y,size,cudaMemcpyDeviceToHost));
                for (int i=0; i<n*b; ++i) {
                    float expected = ref[i];
                    float tol = 0.002f + 0.00002f*fabsf(expected);
                    float actual = out_f32 ? got[i] : __bfloat162float(bf[i]);
                    float lo = expected - tol, hi = expected + tol;
                    if (!out_f32) {
                        // Preserve the exact rounded FP32 comparison when both outputs run.
                        lo = __bfloat162float(__float2bfloat16(output_filter.empty() ? got[i] : lo));
                        hi = __bfloat162float(__float2bfloat16(output_filter.empty() ? got[i] : hi));
                    }
                    if (!(actual >= lo && actual <= hi)) {
                        fprintf(stderr,"mismatch %s tc=%d B=%d %s i=%d expected=[%g,%g] actual=%g\n",
                                format,tc,b,out_type,i,lo,hi,actual);
                        std::exit(1);
                    }
                }
                CUDA_CHECK(cudaEventRecord(begin));
                for (int j=0; j<50; ++j) launch();
                CUDA_CHECK(cudaEventRecord(end));
                CUDA_CHECK(cudaEventSynchronize(end));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms,begin,end));
                printf("%s,%s,%d,%d,%d,%s,%.3f,%.3f\n",format,tc?"s8tc":"dp4a",
                       n,k,b,out_type,ms*1000/50,ms*1e6/50/b);
            }
        }
    }
    CUDA_CHECK(cudaEventDestroy(begin)); CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaFree(y)); CUDA_CHECK(cudaFree(q)); CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(packed)); CUDA_CHECK(cudaFree(w));
}

int main(int argc, char** argv) {
    const std::pair<int, const char*> formats[] = {
        {GGML_TYPE_IQ3_S, "IQ3_S"}, {GGML_TYPE_IQ4_XS, "IQ4_XS"}, {GGML_TYPE_IQ2_XS, "IQ2_XS"}
    };
    std::string format_filter = argc > 1 ? argv[1] : "";
    std::string batch_arg = argc > 2 ? argv[2] : "";
    std::string output_filter = argc > 3 ? argv[3] : "";
    int batch_filter = 0;
    for (int b : {1,8,16,32,64})
        if (batch_arg == std::to_string(b)) batch_filter = b;
    bool help = argc == 2 && format_filter == "--help";
    if (help || argc > 4 ||
        (argc > 1 && std::none_of(std::begin(formats), std::end(formats),
                                  [&](const auto& f) { return format_filter == f.second; })) ||
        (argc > 2 && !batch_filter) || (argc > 3 && output_filter != "f32" && output_filter != "bf16")) {
        fprintf(help ? stdout : stderr, "Usage: bench [IQ3_S|IQ4_XS|IQ2_XS [1|8|16|32|64 [f32|bf16]]]\n");
        return help ? 0 : 2;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    if (prop.major!=7 || prop.minor!=5) { fprintf(stderr,"Expected sm_75\n"); return 1; }
    auto eng = std::make_unique<Qwen4IQEngine>();
    eng->is_sm75 = true;
    eng->stream = nullptr;
    puts("format,mode,N,K,B,out_type,us,ns_per_token");
    for (auto [gt, format] : formats) {
        if (!format_filter.empty() && format_filter != format) continue;
        constexpr std::pair<int,int> shapes[] = {{8192,256},{2048,512},{512,2048},{260,8192},{2048,4096}};
        for (auto nk : shapes)
            run(*eng,gt,format,nk.first,nk.second,batch_filter,output_filter);
    }
}
