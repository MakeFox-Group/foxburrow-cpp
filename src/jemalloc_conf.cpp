// jemalloc tuning, baked into the daemon binary.
//
// jemalloc reads the weak global symbol `malloc_conf` at startup. Defining it in
// the executable configures the allocator process-wide without any env var, so
// the behaviour ships with the build:
//
//   background_thread:true   — run purger threads that return freed (dirty/muzzy)
//                              pages to the OS asynchronously, instead of letting
//                              RSS sit high. Critical on this shared, RAM-tight
//                              box: when a model is evicted from the cache the
//                              memory actually goes back to the kernel.
//   dirty_decay_ms:10000     — return pages freed but not yet reused after ~10 s.
//   muzzy_decay_ms:10000     — second-stage decay for muzzy pages, same window.
//
// 10 s is a deliberate balance: long enough that back-to-back loads of the same
// model reuse hot pages (no churn), short enough that idle freed memory doesn't
// linger and pressure the box / the co-resident A1111 workers.
//
// If the daemon is ever linked WITHOUT jemalloc this symbol is simply unused.
extern "C" {
const char* malloc_conf =
    "background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:10000";
}
