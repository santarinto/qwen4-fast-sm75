#pragma once
// One warp per absorbed query. Keys are gathered in causal order by the host.
// Online softmax keeps only 16 values per lane, independent of selected length.
__global__ void attend(const float *q, const float *kv, float *out, int count) {
    const int lane = threadIdx.x, base = blockIdx.x*512 + lane;
    float acc[16] = {}, maximum = -INFINITY, norm = 0;
    for (int t=0; t<count; ++t) {
        const float *v = kv + t*512 + lane;
        float score = 0;
        #pragma unroll
        for (int i=0; i<16; ++i) score += q[base+32*i]*v[32*i];
        for (int d=16; d; d>>=1) score += __shfl_down_sync(0xffffffff,score,d);
        score = __shfl_sync(0xffffffff,score,0) / 16.0f; // sqrt(256), not sqrt(512)
        float next = fmaxf(maximum, score);
        float old = expf(maximum-next), fresh = expf(score-next);
        norm = old*norm + fresh;
        maximum = next;
        #pragma unroll
        for (int i=0; i<16; ++i) acc[i] = old*acc[i] + fresh*v[32*i];
    }
    for (int i=0; i<16; ++i) out[base+32*i] = acc[i]/norm;
}

extern "C" int latent(int device, const float *q, const float *kv, float *out, int heads, int count) {
    if (device<0 || device>1 || heads<1 || heads>64 || count<1 || count>2051) return -1;
    TRY(cudaSetDevice(device));
    Buffer Q, K, O;
    size_t nq=heads*512*sizeof(float), nk=count*512*sizeof(float);
    TRY(cudaMalloc(&Q.ptr,nq));
    TRY(cudaMalloc(&K.ptr,nk));
    TRY(cudaMalloc(&O.ptr,nq));
    TRY(cudaMemcpy(Q.ptr,q,nq,cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(K.ptr,kv,nk,cudaMemcpyHostToDevice));
    attend<<<heads,32>>>((float*)Q.ptr,(float*)K.ptr,(float*)O.ptr,count);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out,O.ptr,nq,cudaMemcpyDeviceToHost));
    return 0;
}
