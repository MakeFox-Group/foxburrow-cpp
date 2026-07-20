#pragma once

// crash_context — a lock-free "black box" of what each GPU was doing, plus the
// fatal-signal handlers that print it.
//
// WHY THIS EXISTS. foxburrowd has SIGABRT'd in prod five times since 2026-05 and
// produced nothing usable each time. A full core is not the answer and never will
// be: the host checkpoint cache is tens of GB of ANONYMOUS memory, coredump_filter
// already drops file-backed pages, and the 2026-07-19 dump was 14.5 GB, truncated,
// with a shared-library list gdb refused to walk. Diagnosis has to happen
// in-process, at the instant of death.
//
// Two independent nets, because they catch different things:
//   * std::set_terminate (installed in main) — C++ terminate: uncaught throw,
//     throw out of a destructor, noexcept violation.
//   * these signal handlers — SIGSEGV / SIGBUS / SIGILL / SIGFPE / SIGABRT, which
//     bypass the terminate path entirely.
//
// Both print the per-GPU slots below. Knowing "cuda:6 was in sdxl_denoise_base on
// yiffymix_v52XL" is frequently worth more than the stack, because it says which
// job to replay.
//
// ASYNC-SIGNAL-SAFETY. dump() uses only write(2) on preformatted fixed buffers —
// no locks, no malloc, no stdio. note() runs in NORMAL context (the runner thread,
// before a stage executes) and may use snprintf. A torn read during a crash is
// acceptable: a slightly garbled slot still names the model and stage.

#include <atomic>
#include <cstdio>
#include <cstring>
#include <csignal>
#include <initializer_list>   // the for(int sig : {...}) loop below
#include <unistd.h>
#include <execinfo.h>

namespace foxburrow::crash {

inline constexpr int kMaxSlots = 32;   // GPUs; far above any real host

struct Slot {
    std::atomic<bool> live{false};
    char text[192]{};
};

inline Slot* slots() {
    static Slot s[kMaxSlots];
    return s;
}

// Record what this GPU is about to do. Called from the runner before stage.run().
inline void note(int gpu, const char* op_tag, const char* model, const char* job) {
    if (gpu < 0 || gpu >= kMaxSlots) return;
    Slot& s = slots()[gpu];
    std::snprintf(s.text, sizeof(s.text), "  cuda:%d  op=%-28s model=%-32s job=%s\n",
                  gpu, op_tag ? op_tag : "?", model ? model : "?", job ? job : "?");
    s.live.store(true, std::memory_order_release);
}

// Mark a GPU idle so the dump doesn't blame a stage that already finished.
inline void clear(int gpu) {
    if (gpu < 0 || gpu >= kMaxSlots) return;
    slots()[gpu].live.store(false, std::memory_order_release);
}

// write(2) only — safe from a signal handler.
inline void raw(int fd, const char* s) { (void)!::write(fd, s, std::strlen(s)); }

inline void dump(int fd) {
    raw(fd, "\n--- in-flight work at crash ---\n");
    bool any = false;
    Slot* s = slots();
    for (int i = 0; i < kMaxSlots; ++i) {
        if (!s[i].live.load(std::memory_order_acquire)) continue;
        raw(fd, s[i].text);
        any = true;
    }
    if (!any) raw(fd, "  (no GPU stage in flight)\n");
}

// ---------------------------------------------------------------------------

inline const char* signame(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV (invalid memory access)";
        case SIGBUS:  return "SIGBUS (bad address / mmap fault)";
        case SIGILL:  return "SIGILL (illegal instruction)";
        case SIGFPE:  return "SIGFPE (arithmetic fault)";
        case SIGABRT: return "SIGABRT (abort/assert/terminate)";
        default:      return "fatal signal";
    }
}

inline void fatal_signal_handler(int sig, siginfo_t* info, void*) {
    static std::atomic<bool> in_handler{false};
    if (in_handler.exchange(true)) _exit(128 + sig);   // never recurse

    raw(STDERR_FILENO, "\nFATAL ");
    raw(STDERR_FILENO, signame(sig));
    raw(STDERR_FILENO, "\n");

    if (info && (sig == SIGSEGV || sig == SIGBUS)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "  faulting address: %p\n", info->si_addr);
        raw(STDERR_FILENO, buf);
    }

    dump(STDERR_FILENO);

    raw(STDERR_FILENO, "--- backtrace ---\n");
    void* frames[64];
    const int n = ::backtrace(frames, 64);
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);

    // Restore the default disposition and re-raise so the exit status and any
    // coredump policy still reflect the real signal.
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    ::sigaction(sig, &dfl, nullptr);
    ::raise(sig);
}

// Install on an ALTERNATE STACK so a stack-overflow SIGSEGV — where the normal
// stack is by definition unusable — can still run the handler.
inline void install_fatal_signal_handlers() {
    // Fixed literal: glibc >= 2.34 makes SIGSTKSZ a sysconf() call, not a
    // compile-time constant, so it cannot size a static array. 256 KiB is far more
    // than the handler needs (backtrace of 64 frames + a few fixed buffers).
    static char altstack[256 * 1024];
    stack_t ss{};
    ss.ss_sp    = altstack;
    ss.ss_size  = sizeof(altstack);
    ss.ss_flags = 0;
    ::sigaltstack(&ss, nullptr);

    struct sigaction sa{};
    sa.sa_sigaction = fatal_signal_handler;
    sa.sa_flags     = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
    ::sigemptyset(&sa.sa_mask);
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT})
        ::sigaction(sig, &sa, nullptr);
}

}  // namespace foxburrow::crash
