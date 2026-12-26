// Q4SM-105. Both layouts use PP2's grouped kernels. No host arithmetic in the timed path.
#include "glm_s24_gpu_experts.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace q4iq::glm_s24::gpu;
void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

struct DeviceBytes {
    Byte* data{};
    explicit DeviceBytes(size_t size) { check(cudaMalloc(&data,size)); }
    DeviceBytes(const DeviceBytes&) = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;
    ~DeviceBytes() { cudaFree(data); }
};

void read_exact(const std::string& name, void* dst, size_t bytes) {
    std::ifstream in(name, std::ios::binary);
    if (!in.read(static_cast<char*>(dst),bytes) || in.peek()!=EOF)
        throw std::runtime_error("bad fixture length: "+name);
}

struct Inputs { float x[4096], weights[8], reference[4096]; };
struct Outputs { float gate[8*2048], up[8*2048], down[8*4096], sum[4096]; };
struct Scratch {
    Inputs input;
    Outputs out;
    alignas(4) Byte codes[8*8*292];
};

ExpertBatch upload(const std::string& path, Byte* dst, int stride) {
    std::vector<Byte> bytes(8*stride);
    read_exact(path,bytes.data(),bytes.size());
    check(cudaMemcpy(dst,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    ExpertBatch batch{};
    for (int i=0;i<8;++i) {
        batch.gate[i]=dst+i*stride;
        batch.up[i]=batch.gate[i]+2048*16*66;
        batch.down[i]=batch.up[i]+2048*16*66;
    }
    return batch;
}

template<bool raw>
void start(ExpertBatch batch, Scratch* w) {
    encode<false><<<1,32>>>(w->input.x,w->codes,16);
    grouped_gate_up<raw><<<dim3(512,8,2),32>>>(batch,w->codes,w->out.gate,w->out.up);
}

template<bool raw>
void finish_batch(ExpertBatch batch, Scratch* w, int kind) {
    swiglu<<<64,256>>>(w->out.gate,w->out.up);
    encode<false><<<1,64>>>(w->out.gate,w->codes,64);
    if (kind==22)
        grouped_down<22,raw><<<dim3(1024,8),32>>>(batch,w->codes,w->out.down);
    else
        grouped_down<18,raw><<<dim3(1024,8),32>>>(batch,w->codes,w->out.down);
    grouped_sum<<<16,256>>>(w->out.sum,w->out.down,w->input.weights,8);
    check(cudaGetLastError());
}

template<bool raw>
void run(ExpertBatch batch, Scratch* w, int kind) {
    check(cudaMemsetAsync(w->out.sum,0,sizeof(w->out.sum)));
    start<raw>(batch,w);
    finish_batch<raw>(batch,w,kind);
}

void compare(const float* a, const float* b, int count, const char* label) {
    for (int i=0;i<count;++i)
        if (!std::isfinite(a[i]) || std::memcmp(a+i,b+i,sizeof(float)))
            throw std::runtime_error(std::string(label)+" mismatch at "+std::to_string(i));
}

void test(int dev, int layer, bool timing) {
    check(cudaSetDevice(dev));
    int kind=layer>=41 ? 18 : 22;
    int stride=2*2048*16*66 + 4096*8*(kind==22 ? 82 : 98);
    std::string name=std::to_string(layer);
    Inputs in;
    read_exact("inputs/"+name+".input",&in,sizeof(in));
    DeviceBytes a(8*stride), b(8*stride), state(sizeof(Scratch));
    auto* w=reinterpret_cast<Scratch*>(state.data);
    check(cudaMemcpy(&w->input,&in,sizeof(in),cudaMemcpyHostToDevice));
    auto gguf=upload("fixtures/"+name+".raw",a.data,stride);
    auto tile=upload("fixtures/"+name+".tile",b.data,stride);
    if (!timing) {
        Outputs ref,got;
        start<true>(gguf,w);
        check(cudaMemcpy(ref.gate,w->out.gate,sizeof(ref.gate),cudaMemcpyDeviceToHost));
        start<false>(tile,w);
        check(cudaMemcpy(got.gate,w->out.gate,sizeof(got.gate),cudaMemcpyDeviceToHost));
        compare(ref.gate,got.gate,8*2048,"gate");
        run<true>(gguf,w,kind);
        check(cudaMemcpy(&ref,&w->out,sizeof(ref),cudaMemcpyDeviceToHost));
        run<false>(tile,w,kind);
        check(cudaMemcpy(&got,&w->out,sizeof(got),cudaMemcpyDeviceToHost));
        compare(ref.gate,got.gate,8*2048,"swiglu");
        compare(ref.up,got.up,8*2048,"up");
        compare(ref.down,got.down,8*4096,"down");
        compare(ref.sum,got.sum,4096,"sum");
        float error=0;
        for (int i=0;i<4096;++i) {
            float diff=std::abs(in.reference[i]-ref.sum[i]);
            if (!std::isfinite(diff) || diff>1e-4f+1e-4f*std::abs(in.reference[i]))
                throw std::runtime_error("GGML routed sum mismatch");
            error=std::max(error,diff);
        }
        std::printf("PASS %d %d %d %.9g\n",dev,layer,kind,error);
        return;
    }
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int i=0;i<8;++i) { run<true>(gguf,w,kind); run<false>(tile,w,kind); }
    check(cudaDeviceSynchronize());
    for (int pair=0;pair<12;++pair) {
        for (int j=0;j<2;++j) {
            bool raw=(pair%2)==j;
            check(cudaEventRecord(begin));
            for (int k=0;k<16;++k) {
                if (raw) run<true>(gguf,w,kind);
                else run<false>(tile,w,kind);
            }
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms=0;
            check(cudaEventElapsedTime(&ms,begin,end));
            std::printf("TIME %d %d %d %s %.6f\n",dev,layer,pair,raw?"gguf":"stile",ms/16);
        }
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}
} // namespace

int main() {
    try {
        int n=0;
        check(cudaGetDeviceCount(&n));
        if (n!=2) throw std::runtime_error("expected two GPUs");
        for (int dev=0;dev<2;++dev) {
            cudaDeviceProp p{};
            check(cudaGetDeviceProperties(&p,dev));
            if (p.major!=7 || p.minor!=5 || std::strcmp(p.name,"Quadro RTX 6000"))
                throw std::runtime_error("expected RTX 6000 SM75");
            std::printf("GPU %d %04x:%02x:%02x\n",dev,p.pciDomainID,p.pciBusID,p.pciDeviceID);
        }
        for (bool timing : {false,true})
            for (int layer : {8,23,24,41,44})
                for (int dev=0;dev<2;++dev) {
                    test(dev,layer,timing);
                    std::fflush(stdout);
                }
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
