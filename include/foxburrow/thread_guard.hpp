#pragma once

// Exception discipline for threads.
//
// An exception that escapes a std::thread's entry function calls std::terminate
// IMMEDIATELY. There is no unwinding to the creator, and — this is the part that
// keeps catching people — a try/catch around the join() cannot see it. The
// joining thread is blocked inside join; the throw happens on the joined thread;
// the two stacks are unrelated. Code that reads as if it were protected:
//
//     try {                                   // <-- looks like the guard
//         std::vector<std::thread> pool;
//         for (...) pool.emplace_back(worker);
//         for (auto& t : pool) t.join();
//     } catch (const c10::Error& e) { ... }    // <-- can NEVER fire for `worker`
//
// is not protected at all. This cost a production daemon: LoRA bake workers were
// launched exactly like that, and a c10::Error inside one (a host allocator
// failure, a shape mismatch, a malformed file) killed the process outright with
// no job attribution and no usable report.
//
// Two helpers, for the two shapes of thread in this codebase.

#include <spdlog/spdlog.h>
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace foxburrow {

// Fan `fn` out over `n` threads and join them, then RETHROW the first exception
// any worker raised — on the caller's thread, where the caller's existing
// try/catch can actually see it.
//
// This deliberately preserves the semantics the call sites were already written
// for: they wrap the fan-out in a catch and expect a failed bake/load to surface
// as a thrown error. The only thing that changes is that the throw now arrives
// instead of taking the process down on its way.
//
// Later exceptions are logged and dropped — one failure is enough to fail the
// operation, and the first is the one with the real cause.
template <typename F>
void run_pool(unsigned n, F&& fn, const char* what = "pool") {
    if (n <= 1) { fn(); return; }        // no thread, no terminate hazard
    std::mutex mu;
    std::exception_ptr first;
    const auto execution = fb::ExecutionScope::current();
    const auto resource_plan = StageResourcePlanScope::current();
    auto guarded = [&] {
        fb::ExecutionScope scope(execution);
        StageResourcePlanScope plan_scope(resource_plan);
        try {
            fn();
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu);
            if (!first) {
                first = std::current_exception();
            } else {
                try { std::rethrow_exception(std::current_exception()); }
                catch (const std::exception& e) {
                    try { spdlog::warn("[{}] additional worker error: {}", what, e.what()); }
                    catch (...) {}
                } catch (...) {}
            }
        }
    };
    // Joinable owners are declared last so partial thread creation joins every
    // worker before destroying the closure and state those workers reference.
    std::vector<std::jthread> pool;
    pool.reserve(n);
    for (unsigned t = 0; t < n; ++t) pool.emplace_back(guarded);
    for (auto& th : pool) th.join();
    if (first) std::rethrow_exception(first);
}

// Body for a LONG-LIVED thread (a runner loop, a broadcaster, a watchdog).
//
// These have no caller left to rethrow to — the creator moved on long ago — so
// the only correct behaviour is to swallow, log loudly, and let the thread decide
// whether to continue or exit. What must NOT happen is terminate: a periodic
// status broadcaster hitting a transient CUDA fault should not take down nine
// GPUs' worth of in-flight work.
//
// Returns false if `body` threw, so a loop can count failures and back off.
template <typename F>
bool guarded_iteration(const char* name, F&& body) noexcept {
    try {
        body();
        return true;
    } catch (const std::exception& e) {
        spdlog::error("[{}] exception escaped a thread body (suppressed to avoid "
                      "std::terminate): {}", name, e.what());
    } catch (...) {
        spdlog::error("[{}] non-std exception escaped a thread body (suppressed to "
                      "avoid std::terminate)", name);
    }
    return false;
}

}  // namespace foxburrow
