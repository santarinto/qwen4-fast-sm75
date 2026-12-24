#pragma once

namespace q4iq::glm_s24::gpu::route_order {
#ifdef __CUDACC__
#define Q4SM_ROUTE_FN __host__ __device__ inline
#else
#define Q4SM_ROUTE_FN inline
#endif

// The pinned GGML CPU argsort uses descending libstdc++ std::sort.
// It is unstable. Equal biased scores can have different raw probabilities,
// so even a tie *inside* the top eight changes the FP32 accumulation order.
// Reproduce that permutation on device, including its depth-limit case.
Q4SM_ROUTE_FN void exchange(int& a, int& b) {
    int t = a;
    a = b;
    b = t;
}

Q4SM_ROUTE_FN void sift(int* a, int n, int root, const float* score) {
    const int item = a[root];
    int hole = root;
    while (2*hole + 1 < n) {
        int child = 2*hole + 1;
        if (child+1 < n && score[a[child+1]] <= score[a[child]]) ++child;
        a[hole] = a[child];
        hole = child;
    }
    while (hole > root && score[item] < score[a[(hole-1)/2]]) {
        a[hole] = a[(hole-1)/2];
        hole = (hole-1)/2;
    }
    a[hole] = item;
}

Q4SM_ROUTE_FN void resolve(const float* score, int* ids) {
    int a[288];
    for (int i=0; i<288; ++i) a[i] = i;
    // Only visit partitions intersecting the requested prefix. Each split
    // consumes one of 2*floor(log2(288)) levels.
    struct Range { int lo, hi, depth; };
    Range todo[17];
    todo[0] = {0,288,16};
    int pending = 1;
    while (pending) {
        const auto part = todo[--pending];
        const int lo = part.lo, hi = part.hi;
        if (hi-lo <= 16) {
            for (int i=lo+1; i<hi; ++i) {
                int j=i, x=a[i];
                while (j>lo && score[x] > score[a[j-1]]) {
                    a[j] = a[j-1];
                    --j;
                }
                a[j] = x;
            }
        } else if (!part.depth) {
            for (int j=(hi-lo)/2-1; j>=0; --j) sift(a+lo,hi-lo,j,score);
            for (int n=hi-lo-1; n>0; --n) {
                exchange(a[lo],a[lo+n]);
                sift(a+lo,n,0,score);
            }
        } else {
            // Median of second, middle and last. The tie convention for
            // the pivot affects the permutation even outside the top eight.
            int x=lo+1, y=(lo+hi)/2, z=hi-1;
            const float u=score[a[x]], v=score[a[y]], w=score[a[z]];
            int pivot = u>v ? (v>w ? y : (u>w ? z : x))
                            : (u>w ? x : (v>w ? z : y));
            exchange(a[lo],a[pivot]);
            const float cut=score[a[lo]];
            int left=lo+1, right=hi-1;
            while (true) {
                while (score[a[left]] > cut) ++left;
                while (score[a[right]] < cut) --right;
                if (left >= right) break;
                exchange(a[left],a[right]);
                ++left;
                --right;
            }
            if (left < 8) todo[pending++] = {left,hi,part.depth-1};
            todo[pending++] = {lo,left,part.depth-1};
        }
    }
    for (int k=0; k<8; ++k) ids[k] = a[k];
}

Q4SM_ROUTE_FN void select(const float* score, int* ids) {
    bool used[288]{};
    for (int k=0; k<8; ++k) {
        int best=-1;
        bool tie=false;
        for (int i=0; i<288; ++i) {
            if (used[i]) continue;
            if (best < 0 || score[i] > score[best]) {
                best=i;
                tie=false;
            } else if (score[i] == score[best]) {
                tie=true;
            }
        }
        if (tie) {
            resolve(score,ids);
            return;
        }
        used[best]=true;
        ids[k]=best;
    }
}

#undef Q4SM_ROUTE_FN
} // namespace q4iq::glm_s24::gpu::route_order
