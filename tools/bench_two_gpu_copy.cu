#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::array<size_t, 12> sizes{64, 2304, 4096, 8192, 16384, 32768, 41984, 65536, 131072, 262144, 1048576, 16777216};
constexpr int warmups = 20;

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}
#define CUDA(call) check((call), #call)

int peer(int src, int dst) {
    int accessible = 0;
    CUDA(cudaDeviceCanAccessPeer(&accessible, src, dst));
    return accessible;
}

struct Endpoint {
    int device;
    void* data = nullptr;
    cudaStream_t stream = nullptr;
    explicit Endpoint(int index) : device(index) {
        select();
        CUDA(cudaMalloc(&data, sizes.back()));
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    void select() const { CUDA(cudaSetDevice(device)); }
    ~Endpoint() {
        cudaSetDevice(device);
        if (stream) cudaStreamDestroy(stream);
        if (data) cudaFree(data);
    }
};

class PinnedBuffer {
    void* addr_;
public:
    explicit PinnedBuffer(int node) : addr_(mmap(nullptr, sizes.back(), PROT_READ | PROT_WRITE,
                                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)) {
        if (addr_ == MAP_FAILED) throw std::runtime_error("mmap for NUMA staging failed");
        try {
            if (madvise(addr_, sizes.back(), MADV_DONTFORK) != 0)
                throw std::runtime_error("madvise for NUMA staging failed");
            std::memset(addr_, 0, sizes.back());
            verify_node(node);
            CUDA(cudaHostRegister(addr_, sizes.back(), cudaHostRegisterPortable));
        } catch (...) {
            munmap(addr_, sizes.back());
            throw;
        }
    }
    ~PinnedBuffer() {
        cudaHostUnregister(addr_);
        munmap(addr_, sizes.back());
    }
    void* data() const { return addr_; }

private:
    void verify_node(int node) const {
        std::ifstream map("/proc/self/numa_maps");
        std::string line;
        while (std::getline(map, line)) {
            std::istringstream fields(line);
            uintptr_t address = 0;
            fields >> std::hex >> address;
            if (address != reinterpret_cast<uintptr_t>(addr_)) continue;
            std::string field;
            std::set<int> nodes;
            while (fields >> field) {
                size_t equal = field.find('=');
                if (equal != std::string::npos && equal > 1 && field[0] == 'N' &&
                    std::stoll(field.substr(equal + 1)) > 0)
                    nodes.insert(std::stoi(field.substr(1, equal - 1)));
            }
            if (nodes == std::set<int>{node}) return;
            break;
        }
        throw std::runtime_error("staging mapping was not first-touched entirely on NUMA node " +
                                 std::to_string(node));
    }
};

void copy(Endpoint& src, Endpoint& dst, void* staging, size_t size) {
    src.select();
    if (staging) {
        CUDA(cudaMemcpyAsync(staging, src.data, size, cudaMemcpyDeviceToHost, src.stream));
        CUDA(cudaStreamSynchronize(src.stream));
        dst.select();
        CUDA(cudaMemcpyAsync(dst.data, staging, size, cudaMemcpyHostToDevice, dst.stream));
        CUDA(cudaStreamSynchronize(dst.stream));
    } else {
        CUDA(cudaMemcpyPeerAsync(dst.data, dst.device, src.data, src.device, size, src.stream));
        CUDA(cudaStreamSynchronize(src.stream));
    }
}

void measure(Endpoint& src, Endpoint& dst, void* staging, int node, int samples) {
    const char* route = staging ? "host" : "peer";
    src.select();
    if (!staging) CUDA(cudaDeviceEnablePeerAccess(dst.device, 0));
    std::vector<unsigned char> probe(sizes.back());
    for (size_t size : sizes) {
        src.select();
        CUDA(cudaMemsetAsync(src.data, 0xA5, size, src.stream));
        CUDA(cudaStreamSynchronize(src.stream));
        dst.select();
        CUDA(cudaMemsetAsync(dst.data, 0, size, dst.stream));
        CUDA(cudaStreamSynchronize(dst.stream));
        for (int i = 0; i < warmups; ++i) copy(src, dst, staging, size);
        // Reset destination (and host staging) after warmup: the readback
        // below then verifies a timed transfer, not warmup leftovers. For
        // the host route, poisoning staging also catches a missing D2H leg.
        dst.select();
        CUDA(cudaMemsetAsync(dst.data, 0, size, dst.stream));
        CUDA(cudaStreamSynchronize(dst.stream));
        if (staging) std::memset(staging, 0, size);
        std::vector<double> times;
        times.reserve(samples);
        for (int i = 0; i < samples; ++i) {
            auto start = std::chrono::steady_clock::now();
            copy(src, dst, staging, size);
            auto stop = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
        }
        dst.select();
        CUDA(cudaMemcpy(probe.data(), dst.data, size, cudaMemcpyDeviceToHost));
        if (!std::all_of(probe.begin(), probe.begin() + size,
                         [](unsigned char byte) { return byte == 0xA5; }))
            throw std::runtime_error("copy verification failed");
        for (int i = 0; i < samples; ++i)
            std::printf("sample\t%s\t%d\t%d\t%d\t%zu\t%d\t%.6f\n",
                        route, src.device, dst.device, node, size, i, times[i]);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        int count = 0;
        CUDA(cudaGetDeviceCount(&count));
        if (count != 2) throw std::runtime_error("exactly two CUDA devices must be visible");
        if (argc == 2 && std::strcmp(argv[1], "--probe") == 0) {
            for (int i = 0; i < count; ++i) {
                char bus[32];
                CUDA(cudaDeviceGetPCIBusId(bus, sizeof(bus), i));
                std::printf("gpu\t%d\t%s\npeer\t%d\t%d\t%d\n", i, bus, i, 1-i, peer(i, 1-i));
            }
            return 0;
        }
        if (argc != 4 || (std::strcmp(argv[1], "peer") && std::strcmp(argv[1], "host")))
            throw std::runtime_error("usage: bench_two_gpu_copy --probe | {host NODE|peer -1} SAMPLES");
        const bool direct = std::strcmp(argv[1], "peer") == 0;
        auto parse_int = [](const char* s) {
            size_t pos = 0;
            const int v = std::stoi(s, &pos);
            if (pos != std::strlen(s)) throw std::runtime_error("trailing text in numeric argument");
            return v;
        };
        const int node = parse_int(argv[2]);
        const int samples = parse_int(argv[3]);
        if (samples < 1 || samples > 10000 || (direct ? node != -1 : node < 0))
            throw std::runtime_error("invalid NUMA node or sample count");

        Endpoint gpu0(0), gpu1(1);
        if (direct) {
            if (peer(0, 1)) measure(gpu0, gpu1, nullptr, -1, samples);
            else std::puts("skip\tpeer\t0\t1\tcudaDeviceCanAccessPeer=0");
            if (peer(1, 0)) measure(gpu1, gpu0, nullptr, -1, samples);
            else std::puts("skip\tpeer\t1\t0\tcudaDeviceCanAccessPeer=0");
        } else {
            gpu0.select();
            PinnedBuffer buffer(node);
            measure(gpu0, gpu1, buffer.data(), node, samples);
            measure(gpu1, gpu0, buffer.data(), node, samples);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
