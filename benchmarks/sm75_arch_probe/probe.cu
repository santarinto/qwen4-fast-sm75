// Synthetic TU102 instruction and memory probes. No engine dependencies.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

constexpr int threads = 128, rounds = 256;
using U = unsigned;

// Both cases perform 8*8*32 MACs per warp per step. Independent fragments
// expose instruction throughput; constant operands deliberately exclude packing.
template<bool four, bool pack = false>
__global__ void mma(U* out, U a, U b, U odd = 0) {
    int x[4] = {}, y[4] = {};
#pragma unroll 1
    for (int i = 0; i < rounds; ++i) {
        U act = b;
        if constexpr (pack) {
            // Merge the low four bits of two byte streams into even/odd
            // nibbles. Alternate the even bytes between 0 and 1 each step.
            b ^= 0x01010101u;
            U hi;
            asm volatile("shl.b32 %0,%1,4;" : "=r"(hi) : "r"(odd));
            asm volatile("lop3.b32 %0,%1,%2,0x0f0f0f0f,0xe4;"
                         : "=r"(act) : "r"(b), "r"(hi));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (four) {
                asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                             "{%0,%1},{%2},{%3},{%0,%1};"
                             : "+r"(x[j]), "+r"(y[j]) : "r"(a), "r"(act));
            } else {
#pragma unroll
                for (int k = 0; k < 2; ++k)
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                                 "{%0,%1},{%2},{%3},{%0,%1};"
                                 : "+r"(x[j]), "+r"(y[j]) : "r"(a), "r"(b));
            }
        }
    }
    U sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) sum += x[j] + y[j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

// One 8x8 b16 matrix is 32 words. At x1, groups of four lanes
// receive adjacent words of one row; all Turing lanes supply valid row addresses.
template<bool matrix>
__global__ void shared_load(U* out) {
    __shared__ __align__(16) U tile[threads];
    int t = threadIdx.x, lane = t % 32, base = t - lane;
    tile[t] = t + 1;
    __syncthreads();
    U addr = static_cast<U>(__cvta_generic_to_shared(tile + base +
                                (matrix ? (lane % 8) * 4 : lane)));
    U sum = 0;
#pragma unroll 1
    for (int i = 0; i < rounds; ++i) {
        U v;
        if constexpr (matrix)
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                         : "=r"(v) : "r"(addr) : "memory");
        else
            asm volatile("ld.volatile.shared.b32 %0,[%1];" : "=r"(v) : "r"(addr) : "memory");
        sum += v;
    }
    out[blockIdx.x * blockDim.x + t] = sum;
}

// Same number of coalesced word loads for every power-of-two working set.
// A prime stride in units of blocks visits all blocks before wrapping.
template<bool l2only>
__global__ void cache_read(const U* in, U* out, U mask) {
    U t = blockIdx.x * blockDim.x + threadIdx.x, sum = 0;
#pragma unroll 1
    for (int i = 0; i < rounds; ++i) {
        const U* p = in + ((t + U(i * 1021 * threads)) & mask);
        U v;
        if constexpr (l2only)
            asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
        else
            asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
        sum += v;
    }
    out[t] = sum;
}

// Independent dependency chains: bit permutation of packed data and scale FMA.
// The controls isolate each chain with the same grid and output traffic.
template<int mode>
__global__ void mix(U* out, float scale) {
    U t = blockIdx.x * blockDim.x + threadIdx.x, bits = t;
    float f = 1;
#pragma unroll 1
    for (int i = 0; i < rounds; ++i) {
        if constexpr (mode != 1)
            asm volatile("prmt.b32 %0,%0,%1,0x4210;" : "+r"(bits) : "r"(t));
        if constexpr (mode != 0)
            asm volatile("fma.rn.f32 %0,%0,%1,1.0;" : "+f"(f) : "f"(scale));
    }
    out[t] = bits ^ __float_as_uint(f);
}

template<class Launch, class Expected>
void sample(const char* name, int kib, int carve, int n, U* out, Launch launch, Expected expected) {
    cudaEvent_t a,b;
    CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
    launch(); CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
    float times[11];
    for (float& ms : times) {
        CUDA(cudaEventRecord(a));
        for (int i = 0; i < 8; ++i) launch();
        CUDA(cudaGetLastError()); CUDA(cudaEventRecord(b)); CUDA(cudaEventSynchronize(b));
        CUDA(cudaEventElapsedTime(&ms,a,b)); ms /= 8;
    }
    std::vector<U> result(n);
    CUDA(cudaMemcpy(result.data(),out,n*sizeof(U),cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) if (result[i] != expected(i)) {
        std::fprintf(stderr,"%s failed at lane index %d\n",name,i); std::exit(2);
    }
    std::sort(times,times+11);
    std::printf("%s,%d,%d,%d,%.6f,%.6f,%.6f\n",name,kib,carve,n,times[1],times[5],times[9]);
    CUDA(cudaEventDestroy(a)); CUDA(cudaEventDestroy(b));
}

int main() {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop,0));
    if (prop.major != 7 || prop.minor != 5) { std::fprintf(stderr,"Select an sm_75 GPU\n"); return 1; }
    std::fprintf(stderr,"%s, %d SMs, L2 %d bytes\n",prop.name,prop.multiProcessorCount,prop.l2CacheSize);
    int blocks = prop.multiProcessorCount * 32, n = blocks * threads;
    constexpr U words = 32u * 1024 * 1024 / sizeof(U);
    std::vector<U> host(words);
    for (U i=0;i<words;++i) host[i] = i * 2654435761u;
    U *in, *out;
    CUDA(cudaMalloc(&in,words*sizeof(U))); CUDA(cudaMalloc(&out,n*sizeof(U)));
    CUDA(cudaMemcpy(in,host.data(),words*sizeof(U),cudaMemcpyHostToDevice));
    std::puts("case,working_set_KiB,preferred_smem_pct,threads,p10_ms,median_ms,p90_ms");
    auto dot = [](int){return U(32 * rounds * 8);};
    sample("s8",0,-1,n,out,[&]{mma<false><<<blocks,threads>>>(out,0x01010101,0x01010101);},dot);
    sample("s4",0,-1,n,out,[&]{mma<true><<<blocks,threads>>>(out,0x11111111,0x11111111);},dot);
    // Across two K steps the unpacked activation sums are 32 and 48.
    sample("s4_pack",0,-1,n,out,[&]{mma<true,true><<<blocks,threads>>>(out,0x11111111,0x01010101,0x02020202);},
           [](int){return U(40 * rounds * 8);});
    auto fragment = [](int i){return U((i%threads+1)*rounds);};
    sample("lds",0,-1,n,out,[&]{shared_load<false><<<blocks,threads>>>(out);},fragment);
    sample("ldmatrix",0,-1,n,out,[&]{shared_load<true><<<blocks,threads>>>(out);},fragment);
    // 0x4210 selects bytes 0,1,2 of bits and byte 0 of t. With scale=1,
    // the final float is exactly 257. Both chains are deterministic.
    auto perm = [](U t){ return (t & 0xffffffu) | (t << 24); };
    auto floatbits = [](float f){ U u; std::memcpy(&u,&f,sizeof(u)); return u; };
    sample("perm",0,-1,n,out,[&]{mix<0><<<blocks,threads>>>(out,1);},
           [&](int i){return perm(i)^floatbits(1);});
    sample("fma",0,-1,n,out,[&]{mix<1><<<blocks,threads>>>(out,1);},
           [&](int i){return U(i)^floatbits(1+rounds);});
    sample("perm_fma",0,-1,n,out,[&]{mix<2><<<blocks,threads>>>(out,1);},
           [&](int i){return perm(i)^floatbits(1+rounds);});
    for (int kib : {32,512,4096,8192,32768}) {
        U mask = kib * 256u - 1;
        auto expect = [=](int i){
            // For small sets the sequence wraps repeatedly. Compute in unsigned arithmetic.
            U sum = 0;
            for (int j=0;j<rounds;++j) sum += ((U(i)+U(j*1021*threads)) & mask)*2654435761u;
            return sum;
        };
        for (int carve : {0,100}) {
            CUDA(cudaFuncSetAttribute(cache_read<false>,cudaFuncAttributePreferredSharedMemoryCarveout,carve));
            CUDA(cudaFuncSetAttribute(cache_read<true>,cudaFuncAttributePreferredSharedMemoryCarveout,carve));
            sample("ca",kib,carve,n,out,[&]{cache_read<false><<<blocks,threads>>>(in,out,mask);},expect);
            sample("cg",kib,carve,n,out,[&]{cache_read<true><<<blocks,threads>>>(in,out,mask);},expect);
        }
    }
    CUDA(cudaFree(in)); CUDA(cudaFree(out));
}
