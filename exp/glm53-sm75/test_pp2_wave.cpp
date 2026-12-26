// CPU-only tests for the two-thread prefill wave helper.
#include "glm_s24_wave.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

using namespace std::chrono_literals;
using q4iq::glm_s24::gpu::prefill_wave;

namespace {

template <class Ready>
bool wait_until(Ready&& ready, std::chrono::milliseconds timeout = 2000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

} // namespace

int main() {
    // Each side must actually make progress while the other has started.
    {
        std::atomic<bool> a_started{false}, b_started{false};
        std::atomic<bool> a_saw_b{false}, b_saw_a{false};
        std::atomic<int> both_progressed{0};
        prefill_wave(
            [&] {
                a_started.store(true);
                a_saw_b.store(wait_until([&] { return b_started.load(); }));
                if (a_saw_b.load()) both_progressed.fetch_add(1);
            },
            [&] {
                b_started.store(true);
                b_saw_a.store(wait_until([&] { return a_started.load(); }));
                if (b_saw_a.load()) both_progressed.fetch_add(1);
            });
        assert(a_saw_b.load() && b_saw_a.load() && both_progressed.load() == 2);
    }

    // prefill_wave must wait for the worker before returning.
    {
        std::atomic<bool> worker_done{false};
        const auto begin = std::chrono::steady_clock::now();
        prefill_wave([] {},
                      [&] {
                          std::this_thread::sleep_for(40ms);
                          worker_done.store(true);
                      });
        assert(worker_done.load());
        assert(std::chrono::steady_clock::now() - begin >= 30ms);
    }

    // Caller exception is propagated only after the worker is joined.
    {
        std::atomic<bool> worker_done{false};
        bool caught = false;
        try {
            prefill_wave(
                [] { throw std::runtime_error("caller failure"); },
                [&] {
                    std::this_thread::sleep_for(40ms);
                    worker_done.store(true);
                });
        } catch (const std::runtime_error& error) {
            caught = std::string(error.what()) == "caller failure";
        }
        assert(caught && worker_done.load());
    }

    // Worker exception is propagated after the caller finishes and joins.
    {
        std::atomic<bool> caller_done{false};
        bool caught = false;
        try {
            prefill_wave(
                [&] {
                    std::this_thread::sleep_for(20ms);
                    caller_done.store(true);
                },
                [] { throw std::runtime_error("worker failure"); });
        } catch (const std::runtime_error& error) {
            caught = std::string(error.what()) == "worker failure";
        }
        assert(caught && caller_done.load());
    }

    // Both sides throw: both run and join before one exception propagates.
    {
        std::atomic<bool> caller_ran{false}, worker_ran{false};
        bool caught = false;
        try {
            prefill_wave(
                [&] {
                    std::this_thread::sleep_for(20ms);
                    caller_ran.store(true);
                    throw std::runtime_error("caller error");
                },
                [&] {
                    worker_ran.store(true);
                    throw std::runtime_error("worker error");
                });
        } catch (const std::runtime_error& error) {
            caught = std::string(error.what()) == "caller error";
        }
        assert(caught && caller_ran.load() && worker_ran.load());
    }

    // Non-std exceptions from the worker must also propagate.
    {
        bool caught = false;
        try {
            prefill_wave([] {}, [] { throw 7; });
        } catch (int value) {
            caught = value == 7;
        }
        assert(caught);
    }

    return 0;
}
