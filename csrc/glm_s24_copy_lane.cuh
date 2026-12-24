#pragma once

// Must be included after q4iq::glm_s24::gpu::check(cudaError_t) is declared.
// Every operation must run with the owning rank's CUDA device current.
#include <cuda_runtime.h>

namespace q4iq::glm_s24::gpu {

// Two-slot copy fence for one PP2 rank. The nonblocking copy stream has no
// implicit ordering with the legacy default compute stream, so dependencies
// are explicit:
//   acquire(i) -> copy_stream waits for default-stream release(i)
//   ready(ev)  -> default_stream waits for copy-stream uploaded event ev
//   release(i) -> records released[i] after default-stream consumers of slot i
struct CopyLane {
    cudaStream_t stream{};
    cudaEvent_t released[2]{};

    void init() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&released[0], cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&released[1], cudaEventDisableTiming));
    }

    void acquire(int i) {
        check(cudaStreamWaitEvent(stream, released[i], 0));
    }

    void ready(cudaEvent_t uploaded) {
        check(cudaStreamWaitEvent(nullptr, uploaded, 0));
    }

    void release(int i) {
        check(cudaEventRecord(released[i], nullptr));
    }

    void close() noexcept {
        if (stream || released[0] || released[1]) {
            if (stream) (void)cudaStreamSynchronize(stream);
            (void)cudaStreamSynchronize(nullptr);
            for (cudaEvent_t& event : released) {
                if (event) {
                    (void)cudaEventDestroy(event);
                    event = nullptr;
                }
            }
            if (stream) {
                (void)cudaStreamDestroy(stream);
                stream = nullptr;
            }
        }
    }
};

} // namespace q4iq::glm_s24::gpu
