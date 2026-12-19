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
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <csignal>
#include <initializer_list>   // the for(int sig : {...}) loop below
#include <unistd.h>
#include <execinfo.h>
#include <fcntl.h>            // open() for the crash log
#include <poll.h>             // poll(): async-signal-safe bounded park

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

// Record what a lane is about to do. Called from the runner before stage.run().
// `slot` is the lane's own note (one per runner thread); `lane` is the
// scheduler slot the dump names, `cuda` the physical card, and `tagger` says
// the lane is that card's tagger lane, which is no scheduler slot at all.
inline void note(int slot, int lane, int cuda, bool tagger,
                 const char* op_tag, const char* model, const char* job) {
    if (slot < 0 || slot >= kMaxSlots) return;
    Slot& s = slots()[slot];
    char where[32];
    if (tagger) std::snprintf(where, sizeof(where), "cuda:%d tagger", cuda);
    else std::snprintf(where, sizeof(where), "cuda:%d lane %d", cuda, lane);
    std::snprintf(s.text, sizeof(s.text), "  %-18s op=%-28s model=%-32s job=%s\n",
                  where, op_tag ? op_tag : "?", model ? model : "?", job ? job : "?");
    s.live.store(true, std::memory_order_release);
}

// Mark a GPU idle so the dump doesn't blame a stage that already finished.
inline void clear(int gpu) {
    if (gpu < 0 || gpu >= kMaxSlots) return;
    slots()[gpu].live.store(false, std::memory_order_release);
}

// A dedicated always-append crash log, kept open (log::open opens it in the
// log directory). A report goes to stderr, which is the log's live segment,
// AND here: segments are rotated and the oldest removed (log_sink.hpp), and
// this file is neither, so a post-mortem outlives the log's kept history.
inline std::atomic<int>& crash_fd() { static std::atomic<int> fd{-1}; return fd; }

// Opens (creates, appends to) the crash log; 0, or the errno that stopped it (the caller says so: a crash log
// that is not there is never silent).
inline int open_crash_log(const char* path) {
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return errno;
    crash_fd().store(fd, std::memory_order_release);
    return 0;
}

// write(2) only — safe from a signal handler. Goes to stderr AND the crash log.
inline void raw(int fd, const char* s) {
    const std::size_t n = std::strlen(s);
    (void)!::write(fd, s, n);
    const int cf = crash_fd().load(std::memory_order_acquire);
    if (cf >= 0 && cf != fd) (void)!::write(cf, s, n);
}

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
        case SIGHUP:  return "SIGHUP (controlling terminal closed — tmux pane/ssh session died?)";
        case SIGQUIT: return "SIGQUIT (quit from keyboard)";
        case SIGTERM: return "SIGTERM (polite termination request)";
        case SIGINT:  return "SIGINT (interrupt / ctrl-c)";
        case SIGXCPU: return "SIGXCPU (CPU time limit exceeded)";
        case SIGXFSZ: return "SIGXFSZ (file size limit exceeded)";
        case SIGALRM: return "SIGALRM (timer)";
        case SIGUSR1: return "SIGUSR1";
        case SIGUSR2: return "SIGUSR2";
        case SIGTRAP: return "SIGTRAP";
        case SIGSYS:  return "SIGSYS (bad syscall / seccomp)";
        default:      return "fatal signal";
    }
}

// Decimal itoa into a caller buffer. snprintf is not async-signal-safe; this is.
inline void utoa(unsigned long v, char* out, std::size_t cap) {
    char tmp[24]; std::size_t n = 0;
    if (v == 0) tmp[n++] = '0';
    while (v && n < sizeof(tmp)) { tmp[n++] = char('0' + (v % 10)); v /= 10; }
    std::size_t i = 0;
    while (n && i + 1 < cap) out[i++] = tmp[--n];
    out[i] = '\0';
}
// Hex, for the fault address: it was printed in DECIMAL under an "0x" prefix,
// which made the post-mortem's key field read as a different address.
inline void utoa_hex(unsigned long v, char* out, std::size_t cap) {
    static constexpr char kDigits[] = "0123456789abcdef";
    char tmp[24]; std::size_t n = 0;
    if (v == 0) tmp[n++] = '0';
    while (v && n < sizeof(tmp)) { tmp[n++] = kDigits[v & 0xF]; v >>= 4; }
    std::size_t i = 0;
    while (n && i + 1 < cap) out[i++] = tmp[--n];
    out[i] = '\0';
}

inline void fatal_signal_handler(int sig, siginfo_t* info, void*) {
    static std::atomic<bool> in_handler{false};
    if (in_handler.exchange(true)) {
        // A SECOND fatal signal on ANOTHER thread (a multi-lane cascade on
        // one poisoned context) used to _exit here at once, truncating the
        // first thread's report mid-write — the same truncation race the
        // set_terminate handler parks for (main.cpp). Park bounded, then
        // exit; the first thread's re-raise with SIG_DFL normally tears the
        // process down long before. poll(2) is async-signal-safe (nanosleep
        // is not listed in signal-safety(7) on this system).
        for (int i = 0; i < 10000; ++i) ::poll(nullptr, 0, 1);
        _exit(128 + sig);
    }

    raw(STDERR_FILENO, "\n================ FATAL: foxburrowd died ================\n");
    raw(STDERR_FILENO, "signal: ");
    raw(STDERR_FILENO, signame(sig));
    raw(STDERR_FILENO, "\n");

    char num[24];

    // WHO SENT IT. This is the field that answers "something killed it, what?".
    // si_code tells us whether the signal came from the kernel (a genuine fault)
    // or from a kill()/sigqueue() by another process — and in the latter case
    // si_pid/si_uid name the sender outright. Without this a `pkill`, a stray
    // script, or a supervisor looks exactly like a spontaneous crash.
    if (info) {
        if (info->si_code == SI_USER || info->si_code == SI_QUEUE) {
            raw(STDERR_FILENO, "sent by: pid ");
            utoa(static_cast<unsigned long>(info->si_pid), num, sizeof(num));
            raw(STDERR_FILENO, num);
            raw(STDERR_FILENO, " uid ");
            utoa(static_cast<unsigned long>(info->si_uid), num, sizeof(num));
            raw(STDERR_FILENO, num);
            raw(STDERR_FILENO, "  (external kill, NOT a fault in our code)\n");
        } else if (sig == SIGSEGV || sig == SIGBUS || sig == SIGILL || sig == SIGFPE) {
            raw(STDERR_FILENO, "origin: kernel (genuine fault), address 0x");
            utoa_hex(reinterpret_cast<unsigned long>(info->si_addr), num, sizeof(num));
            raw(STDERR_FILENO, num);
            raw(STDERR_FILENO, "\n");
        } else {
            raw(STDERR_FILENO, "origin: kernel\n");
        }
    }

    dump(STDERR_FILENO);

    raw(STDERR_FILENO, "--- backtrace ---\n");
    void* frames[64];
    const int n = ::backtrace(frames, 64);
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    if (const int cf = crash_fd().load(std::memory_order_acquire); cf >= 0)
        ::backtrace_symbols_fd(frames, n, cf);
    raw(STDERR_FILENO, "========================================================\n");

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
    // NO SA_RESETHAND (round-6 audit): with it, thread A's SIGSEGV reset the
    // disposition to SIG_DFL, so a second SIGSEGV on thread B milliseconds
    // later never entered the handler at all — the kernel killed the process
    // and truncated A's report by a second path. The handler restores
    // SIG_DFL and re-raises itself once the report is written; same-thread
    // recursion is impossible because the signal is blocked during its own
    // handler (no SA_NODEFER). A FULL mask, so a different fatal signal
    // cannot land on the reporting thread mid-report and park it.
    sa.sa_flags     = SA_SIGINFO | SA_ONSTACK;
    ::sigfillset(&sa.sa_mask);
    // SIGHUP and SIGQUIT are in this list for DIAGNOSIS, not because they are
    // faults. Both terminate by default and SIGHUP leaves no core, so a daemon
    // launched in a tmux pane or over ssh can vanish mid-job with absolutely
    // nothing in the log — which is exactly how Maltose disappeared at
    // 2026-07-19 23:45:37. Catching them means the reason is always written down.
    //
    // SIGPIPE is deliberately NOT here: it is set to SIG_IGN in main() instead,
    // because for a network daemon a dead peer must surface as an EPIPE return
    // the socket layer can handle, not as a process-terminating event at all.
    // EVERY catchable signal whose default action terminates the process. The
    // point is that foxburrowd can never again exit without saying why: whatever
    // the cause, the last thing it does is write the signal, the sender, the
    // in-flight GPU work and a stack trace.
    //
    // SIGKILL and SIGSTOP are absent because they are uncatchable by definition —
    // if the daemon disappears with NOTHING in the crash log, that absence is
    // itself the diagnosis: it was SIGKILL (OOM killer, or `kill -9`).
    //
    // SIGPIPE is absent deliberately: main() sets it to SIG_IGN so a dead peer
    // surfaces as an EPIPE return the socket layer handles, rather than being an
    // event that can end the process at all. Catching it here would log nicely
    // and still die, which is strictly worse.
    //
    // SIGINT/SIGTERM request ordinary shutdown through main's signal notifier.
    // They must not bypass stream completion and thread retirement here.
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGHUP, SIGQUIT,
                    SIGXCPU, SIGXFSZ, SIGALRM,
                    SIGUSR1, SIGUSR2, SIGTRAP, SIGSYS})
        ::sigaction(sig, &sa, nullptr);
}

}  // namespace foxburrow::crash
