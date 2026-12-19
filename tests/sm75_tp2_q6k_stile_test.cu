// Exact-sized CUDA byte/decode test for the compact Q6_K 3360-byte tile.
// Build: nvcc -O3 -std=c++17 -Icsrc -arch=sm_75 -Xptxas=-warn-spills \
//   tests/sm75_tp2_q6k_stile_test.cu -o .cache/q6k_stile_test
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../csrc/moe_q6k_stile.hpp"
#include "../csrc/ggml_iq_common.cuh"
using namespace q4iq;

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) { \
 std::fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); return 2; } } while(0)

__global__ void compare_q6_dot(const uint8_t* raw,const uint8_t* compact,
                                const block_q8_1* x,float* raw_acc,float* compact_acc) {
    const int row=blockIdx.x, lane=threadIdx.x, g=lane&7;
    float a=0.0f,b=0.0f;
    dot256_sub8_q6_K<1>(raw+(size_t)row*210u,0,g,x,0,&a);
    dot256_sub8_q6_K_compact<1>(compact,row, g,x,0,0,&b);
    raw_acc[(size_t)row*32+lane]=a;
    compact_acc[(size_t)row*32+lane]=b;
}

__global__ void decode_tiles(const uint8_t* __restrict__ stile,int ntiles,
                             const int* __restrict__ counts,int nwork,
                             int8_t* __restrict__ qout,int8_t* __restrict__ sout,
                             int* __restrict__ writes) {
    const int item=blockIdx.x;
    if(item>=nwork) return;
    const int count=counts[item];
    if(count<=0) return;
    const int tile_id=item%ntiles;
    const int idx=threadIdx.x+blockIdx.y*blockDim.x;
    if(idx>=16*256) return;
    const int row=idx/256, k=idx&255, group=k>>5, j=k&31;
    const size_t base=(size_t)tile_id*3360u;
    const size_t qo=base+((size_t)group*16+row)*24u;
    const uint8_t lb=stile[qo+j/2], hb=stile[qo+16+j/4];
    const unsigned lo=(j&1)?lb>>4:lb&15u;
    const unsigned hi=(hb>>(2*(j&3)))&3u;
    qout[(size_t)item*4096+idx]=(int8_t)((int)(lo|(hi<<4))-32);
    const size_t so=base+3072u+((size_t)group*16+row)*2u+(j&16?1:0);
    sout[(size_t)item*4096+idx]=(int8_t)stile[so];
    atomicAdd(writes+item,1);
}

int main() {
    using namespace q4iq;
    constexpr int NT=3, NW=5;
    std::vector<uint8_t> raw((size_t)NT*16*210), packed((size_t)NT*3360);
    for(size_t i=0;i<raw.size();++i) raw[i]=(uint8_t)(i*37u+11u);
    for(int t=0;t<NT;++t) {
        std::vector<uint8_t> one(16*210),out(3360);
        std::memcpy(one.data(),raw.data()+(size_t)t*16*210,one.size());
        if(!repack_q6k_to_stile(one.data(),one.size(),out.data(),16,1)) return 3;
        std::memcpy(packed.data()+(size_t)t*3360,out.data(),3360);
    }
    // Avoid exceptional half values in the activation and weight scales for the
    // integer-dot equivalence check; retain signed scale coverage in decode tests.
    for(int r=0;r<16;++r) {
        const size_t off=(size_t)r*210u;
        raw[off+208]=0x00; raw[off+209]=0x3c;
    }
    for(int t=0;t<NT;++t) {
        std::vector<uint8_t> one(16*210),out(3360);
        std::memcpy(one.data(),raw.data()+(size_t)t*16*210,one.size());
        if(!repack_q6k_to_stile(one.data(),one.size(),out.data(),16,1)) return 3;
        std::memcpy(packed.data()+(size_t)t*3360,out.data(),3360);
    }
    const int hcounts[NW]={1,3,0,2,1};
    int *dc=nullptr,*dw=nullptr; uint8_t *dp=nullptr; int8_t *dq=nullptr,*ds=nullptr;
    CK(cudaMalloc(&dc,sizeof(hcounts))); CK(cudaMalloc(&dw,NW*sizeof(int)));
    CK(cudaMalloc(&dp,packed.size())); CK(cudaMalloc(&dq,(size_t)NW*4096)); CK(cudaMalloc(&ds,(size_t)NW*4096));
    CK(cudaMemcpy(dc,hcounts,sizeof(hcounts),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp,packed.data(),packed.size(),cudaMemcpyHostToDevice)); CK(cudaMemset(dw,0,NW*sizeof(int)));
    decode_tiles<<<dim3(NW,16),256>>>(dp,NT,dc,NW,dq,ds,dw);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<int8_t> q((size_t)NW*4096),s(q.size()); std::vector<int>w(NW);
    CK(cudaMemcpy(q.data(),dq,q.size(),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.data(),ds,s.size(),cudaMemcpyDeviceToHost)); CK(cudaMemcpy(w.data(),dw,NW*sizeof(int),cudaMemcpyDeviceToHost));
    for(int item=0;item<NW;++item) {
        const int expected=hcounts[item]?4096:0;
        if(w[item]!=expected) { std::fprintf(stderr,"writes[%d]=%d expected %d\n",item,w[item],expected); return 1; }
        if(!expected) continue;
        const int tile=item%NT;
        for(int r=0;r<16;++r) {
            q6k_block_wire b{}; std::memcpy(&b,raw.data()+(size_t)tile*16*210+(size_t)r*210,210);
            for(int k=0;k<256;++k) {
                const size_t at=(size_t)item*4096+(size_t)r*256+k;
                const int g=k>>5,j=k&31;
                const int ip=g>>2,qg=g&3,ql=64*ip+32*(qg&1),qh=32*ip;
                const int code=(((b.ql[ql+j]>>(qg>=2?4:0))&15)|(((b.qh[qh+j]>>(2*qg))&3)<<4))-32;
                if(q[at]!=code||s[at]!=b.scales[k>>4]) { std::fprintf(stderr,"parity item=%d row=%d k=%d\n",item,r,k); return 1; }
            }
        }
    }
    std::vector<block_q8_1> hx(8);
    for(int k=0;k<8;++k) {
        for(int j=0;j<32;++j) hx[k].qs[j]=(int8_t)(j*13-k*7);
        const uint16_t dsbits[2]={0x3c00,0x0000}; std::memcpy(&hx[k].ds,dsbits,4);
    }
    uint8_t *drow=nullptr,*dtile=nullptr; block_q8_1 *dx=nullptr; float *dra=nullptr,*dca=nullptr;
    CK(cudaMalloc(&drow,16*210)); CK(cudaMalloc(&dtile,3360)); CK(cudaMalloc(&dx,8*sizeof(block_q8_1)));
    CK(cudaMalloc(&dra,16*32*sizeof(float))); CK(cudaMalloc(&dca,16*32*sizeof(float)));
    CK(cudaMemcpy(drow,raw.data(),16*210,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtile,packed.data(),3360,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx,hx.data(),8*sizeof(block_q8_1),cudaMemcpyHostToDevice));
    compare_q6_dot<<<16,32>>>(drow,dtile,dx,dra,dca); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> ha(16*32),hb(16*32); CK(cudaMemcpy(ha.data(),dra,ha.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(),dca,hb.size()*sizeof(float),cudaMemcpyDeviceToHost));
    if(std::memcmp(ha.data(),hb.data(),ha.size()*sizeof(float))!=0) { std::fprintf(stderr,"Q6_K DP4A compact/raw mismatch\\n"); return 1; }
    CK(cudaFree(drow)); CK(cudaFree(dtile)); CK(cudaFree(dx)); CK(cudaFree(dra)); CK(cudaFree(dca));
    CK(cudaFree(dc)); CK(cudaFree(dw)); CK(cudaFree(dp)); CK(cudaFree(dq)); CK(cudaFree(ds));
    std::puts("PASS sm75_tp2_q6k_stile_test"); return 0;
}
