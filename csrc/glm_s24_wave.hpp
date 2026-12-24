#pragma once
#include <exception>
#include <thread>
#include <utility>

namespace q4iq::glm_s24::gpu {

// Run a() on the caller and b() on a worker thread, join both, then propagate
// any exception from either side. No CUDA dependency.
template <class A, class B>
void prefill_wave(A&& a, B&& b) {
    std::exception_ptr worker_error;
    std::thread worker([&] {
        try {
            std::forward<B>(b)();
        } catch (...) {
            worker_error = std::current_exception();
        }
    });
    std::exception_ptr caller_error;
    try {
        std::forward<A>(a)();
    } catch (...) {
        caller_error = std::current_exception();
    }
    worker.join();
    if (caller_error) std::rethrow_exception(caller_error);
    if (worker_error) std::rethrow_exception(worker_error);
}

} // namespace q4iq::glm_s24::gpu
